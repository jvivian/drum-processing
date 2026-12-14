"""Consensus sync on synthetic drum audio (deterministic, seeded).

The camera path: the studio performance read through a clock running at
``1 + drift`` (-190 ppm, what the DJI measures), a crude room, and noise.
"""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from drum_processing.config import Config, SyncConfig
from drum_processing.manifest import Clip, Manifest, SyncResult, SyncWindow
from drum_processing.onset import onset_envelope
from drum_processing.stages import sync as sync_stage
from drum_processing.stages.sync import (
    Fit,
    Windows,
    _accept_refine,
    _classify,
    _decide,
    _independent,
    apply_drift_prior,
    consensus,
    inlier_span,
    reanchor,
    slope_se_ppm,
    sync_clip,
    window_grid,
)

from ._synth import FS, camera, performance, voice_band_am

DRIFT = -190.0
REF_S = 420.0


@pytest.fixture(scope="module")
def studio():
    """(audio, envelope, env_fs) of a 7-minute performance."""
    audio = performance(np.random.default_rng(1), REF_S)
    env, efs = onset_envelope(audio, FS)
    return audio, env, efs


def _sync(cam: np.ndarray, ref_env: np.ndarray, efs: float, dur: float,
          cfg: Config | None = None) -> SyncResult:
    env, _ = onset_envelope(cam, FS)
    return sync_clip(env, ref_env, efs, dur, "DJI_20261212142604_0001_D.MP4",
                     cfg or Config())


# ---- consensus ------------------------------------------------------------

def _true_windows(rng, n=20, offset=55.0, drift=DRIFT):
    t = 30.0 + 30.0 * np.arange(n)  # 60 s windows, 30 s hop: centres
    o = offset + drift * 1e-6 * t + rng.normal(0, 0.002, n)
    return t, o


def test_consensus_selects_all_true_windows_among_junk():
    rng = np.random.default_rng(0)
    t, o = _true_windows(rng)
    junk = rng.choice(t.size, size=int(0.3 * t.size), replace=False)
    o[junk] = rng.uniform(-50, 2000, junk.size)
    ratio = np.where(np.isin(np.arange(t.size), junk), 1.2, 2.0)
    mask = consensus(t, o, ratio, SyncConfig())
    truth = ~np.isin(np.arange(t.size), junk)
    np.testing.assert_array_equal(mask, truth)


def test_a_junk_pair_never_beats_three_true_windows():
    """Two windows agreeing by chance, however distinctive their peaks, lose to
    three that agree — membership counts before peak ratio does."""
    rng = np.random.default_rng(1)
    t, o = _true_windows(rng, n=8)
    ratio = np.full(t.size, 1.1)
    o[3:8] = [900.0, 900.01, 1400.0, 70.0, 300.0]  # 3 true left (0..2), a junk pair
    ratio[3:5] = 6.0
    mask = consensus(t, o, ratio, SyncConfig())
    assert mask.tolist() == [True] * 3 + [False] * 5


def test_consensus_tolerance_is_drift_aware():
    """Windows 20 min apart differ by 228 ms at -190 ppm — still one cluster."""
    t = np.array([30.0, 600.0, 1230.0])
    o = 10.0 + DRIFT * 1e-6 * t
    assert consensus(t, o, np.ones(3), SyncConfig()).all()


# ---- sync_clip ------------------------------------------------------------

def test_drift_is_recovered_and_offset_refers_to_clip_zero(studio):
    """ok, offset within 3 ms of the true t=0 offset, drift within 15 ppm.

    20 dB SNR: heavier white noise biases the onset envelope itself by up to
    ~-4.5 ms (measured; the envelope is unchanged by this work), which would
    swamp the 3 ms check on the centre-time attribution being tested here.
    """
    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(2), offset_s=50.0, dur_s=300.0,
                 drift_ppm=DRIFT, snr_db=20)
    res = _sync(cam, env, efs, 300.0)
    assert res.status == "ok"
    assert res.method == "consensus"
    assert res.offset_s == pytest.approx(50.0, abs=0.003)
    assert res.drift_ppm == pytest.approx(DRIFT, abs=15)
    # The stored mapping is what consumers use: check it at the clip's far end.
    assert res.audio_time(290.0) == pytest.approx(50.0 + (1 + DRIFT / 1e6) * 290.0,
                                                  abs=0.003)
    assert res.n_inliers >= 3 and res.n_windows == len(res.windows)


def test_refine_never_loses_inliers(studio):
    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(3), offset_s=80.0, dur_s=300.0,
                 drift_ppm=DRIFT, snr_db=0)
    plain = Config()
    plain.sync.refine = False
    a = _sync(cam, env, efs, 300.0, plain)
    b = _sync(cam, env, efs, 300.0)
    assert a.status == b.status == "ok"
    assert b.n_inliers >= a.n_inliers
    assert b.offset_s == pytest.approx(a.offset_s, abs=0.01)
    # Pass 2 actually ran (its offsets differ) and tightened the fit.
    assert [w.offset_s for w in b.windows] != [w.offset_s for w in a.windows]
    assert b.residual_ms < a.residual_ms
    assert abs(b.drift_ppm - DRIFT) <= abs(a.drift_ppm - DRIFT) + 1.0


def test_non_playing_gaps(studio):
    """40% of the clip is silence on both sides: those windows are junk, and
    there is no per-window gate to fail on — agreement does the work."""
    rng = np.random.default_rng(4)
    gaps = [(t0, t0 + 40.0) for t0 in np.arange(60.0, REF_S, 100.0)]
    audio = performance(rng, REF_S, gaps=gaps)
    env, efs = onset_envelope(audio, FS)
    cam = camera(audio, rng, offset_s=60.0, dur_s=300.0, drift_ppm=DRIFT, snr_db=10)
    res = _sync(cam, env, efs, 300.0)
    assert res.status == "ok"
    assert res.offset_s == pytest.approx(60.0, abs=0.01)


def test_voice_band_interference_at_0db(studio):
    audio, env, efs = studio
    rng = np.random.default_rng(5)
    cam = camera(audio, rng, offset_s=40.0, dur_s=300.0, drift_ppm=DRIFT, snr_db=20)
    voice = voice_band_am(rng, cam.size)
    voice *= np.sqrt(np.mean(cam**2) / np.mean(voice**2))  # 0 dB
    res = _sync(cam + voice, env, efs, 300.0)
    assert res.status == "ok"
    assert res.offset_s == pytest.approx(40.0, abs=0.01)


# ---- short clips ----------------------------------------------------------

@pytest.mark.parametrize("dur", [59.0, 60.0, 61.0])
def test_three_windows_fit_around_60s(studio, dur):
    """A 60.0 s clip's envelope is ~59.94 s, too short for the 30/15 grid's third
    window; the grid must adapt rather than leave it unable to reach `ok`."""
    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(13), offset_s=100.0, dur_s=dur,
                 drift_ppm=DRIFT, snr_db=10)
    clip_env, _ = onset_envelope(cam, FS)
    res = sync_clip(clip_env, env, efs, dur, "c", Config())
    avail = (clip_env.size - 1) / efs
    win_s, _ = window_grid(dur, SyncConfig(), avail)
    assert res.n_windows >= 3
    assert all(w.t_s + win_s / 2 <= clip_env.size / efs + 1e-9 for w in res.windows)
    assert res.status == ("low_confidence" if dur < 60.0 else "ok")


def test_window_grid_by_clip_length():
    sc = SyncConfig()
    assert window_grid(600.0, sc) == (60.0, 30.0)
    assert window_grid(90.0, sc) == (30.0, 15.0)
    assert window_grid(45.0, sc) == (22.5, 11.25)
    assert window_grid(16.0, sc) == (10.0, 5.0)


def test_90s_clip_ok_via_short_windows(studio):
    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(6), offset_s=100.0, dur_s=90.0,
                 drift_ppm=DRIFT, snr_db=10)
    res = _sync(cam, env, efs, 90.0)
    assert res.status == "ok"
    assert res.n_windows >= 4  # 30 s windows, not 60 s
    assert res.drift_ppm == 0.0  # inliers span < 120 s: drift is not fitted
    # Unfitted drift costs |b| * (clip centre) ~ 9 ms at the centre-time median.
    assert res.offset_s == pytest.approx(100.0, abs=0.02)


def test_45s_strong_match_is_capped_by_policy(studio):
    """Clips under min_auto_clip_s are never accepted automatically — by
    explicit policy, not because the grid happened to lose a window: all three
    dur/2 windows are scanned and agree, and only the cap stops `ok`."""
    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(7), offset_s=200.0, dur_s=45.0,
                 drift_ppm=DRIFT, snr_db=10)
    res = _sync(cam, env, efs, 45.0)
    assert res.n_windows == 3 and res.n_inliers == 3
    assert res.status == "low_confidence"
    assert res.offset_s == pytest.approx(200.0, abs=0.02)
    assert not res.is_usable

    uncapped = Config()
    uncapped.sync.min_auto_clip_s = 0.0
    assert _sync(cam, env, efs, 45.0, uncapped).status == "ok"


def test_single_window_path_is_never_ok():
    """Whole-clip correlation alone gave wrong `ok`s in the prototype: however
    strong its peak, it only ever nominates a candidate for review."""
    sc = SyncConfig()
    fit = Fit(0.0, 0.0, 0.0, fitted=False, plausible=True)
    assert _classify(0, 0, fit, 0.0, 50.0, sc) == ("low_confidence", "single")
    assert _classify(1, 1, fit, 1.1, 1.4, sc) == ("no_match", "consensus")


def test_ok_needs_two_non_overlapping_windows():
    sc = SyncConfig()
    fit = Fit(0.0, 0.0, 0.0, fitted=False, plausible=True)
    assert _classify(3, 1, fit, 5.0, None, sc)[0] == "low_confidence"
    assert _classify(3, 2, fit, 1.0, None, sc)[0] == "ok"
    bad = Fit(0.0, -190.0, 25.0, fitted=True, plausible=True)  # residual too high
    assert _classify(10, 5, bad, 5.0, None, sc)[0] == "low_confidence"


def test_20s_noise_is_no_match(studio):
    _, env, efs = studio
    noise = np.random.default_rng(8).standard_normal(20 * FS).astype(np.float32)
    res = _sync(noise, env, efs, 20.0)
    assert res.status == "no_match"


# ---- negative controls ----------------------------------------------------

@pytest.mark.parametrize("control", ["unrelated", "reversed"])
def test_negative_control_is_no_match_with_a_best_guess(studio, control):
    audio, env, efs = studio
    if control == "unrelated":
        other = performance(np.random.default_rng(99), REF_S)
        cam = camera(other, np.random.default_rng(9), offset_s=60.0, dur_s=300.0,
                     drift_ppm=DRIFT, snr_db=10)
        ref_env = env
    else:
        cam = camera(audio, np.random.default_rng(9), offset_s=60.0, dur_s=300.0,
                     drift_ppm=DRIFT, snr_db=10)
        ref_env, _ = onset_envelope(audio[::-1].copy(), FS)
    res = _sync(cam, ref_env, efs, 300.0)
    assert res.status == "no_match"
    assert not res.is_usable
    assert res.n_windows > 0 and len(res.windows) == res.n_windows
    assert res.peak_ratio > 0 and res.has_estimate
    assert max(w.peak_ratio for w in res.windows) < 1.5


# ---- re-running sync -------------------------------------------------------

class _Stage:
    pane = False

    def __init__(self):
        self.synced: list[str] = []

    @contextmanager
    def step(self, label):
        self.synced.append(label)
        yield

    def item(self, *args):
        pass


def test_rerun_preserves_skip_and_manual(monkeypatch, tmp_path: Path, studio):
    audio, _, _ = studio
    m = Manifest(session_dir=str(tmp_path))
    for name in ("DJI_1_0001_D.MP4", "DJI_1_0002_D.MP4", "DJI_1_0003_D.MP4"):
        m.clips.append(Clip(name=name, src_path=name, duration_s=300.0,
                            video_codec="hevc", width=1, height=1, fps=1.0,
                            avg_fps=1.0, is_vfr=False))
    m.sync = [
        SyncResult(clip="DJI_1_0001_D.MP4", status="skip"),
        SyncResult(clip="DJI_1_0002_D.MP4", offset_s=12.345, status="ok", method="manual"),
        SyncResult(clip="DJI_1_0003_D.MP4", status="low_confidence"),
    ]
    cam = camera(audio, np.random.default_rng(10), offset_s=50.0, dur_s=300.0,
                 drift_ppm=DRIFT, snr_db=20)
    monkeypatch.setattr(sync_stage, "ensure_reference", lambda *a: "ref")
    monkeypatch.setattr(sync_stage, "ensure_scratch", lambda *a: "cam")
    monkeypatch.setattr(sync_stage, "_load_mono",
                        lambda p: audio if p == "ref" else cam)

    st = _Stage()
    sync_stage.run(tmp_path, m, Config(), st)
    assert [r.status for r in m.sync] == ["skip", "ok", "ok"]
    assert m.sync[1].offset_s == 12.345 and m.sync[1].method == "manual"
    assert m.sync[2].method == "consensus"
    assert sum("syncing" in s for s in st.synced) == 1  # only the third was redone
    assert Manifest.load(tmp_path).sync[0].status == "skip"


# ---- review fixes: residual, collapse, refine guard, drift prior -----------

def test_collapsed_refit_is_no_cluster():
    """0 / +45 / -45 ms all agree with the middle seed under the loose pairwise
    tolerance, but no line fits them within refit_tol_s. That used to keep the
    loose seed cluster and return `ok` at a 36.7 ms residual."""
    t = np.array([15.0, 30.0, 45.0])
    o = np.array([0.0, 0.045, -0.045]) + 100.0
    assert not consensus(t, o, np.full(3, 3.0), SyncConfig()).any()
    w = Windows(t, o, np.full(3, 20.0), np.full(3, 3.0), np.ones(3, bool))
    _, _, status, _ = _decide(w, 30.0, None, SyncConfig())
    assert status != "ok"


def test_residual_gates_unfitted_fits_too():
    sc = SyncConfig()
    loose = Fit(100.0, 0.0, 36.7, fitted=False, plausible=True)
    assert _classify(3, 2, loose, 3.0, None, sc)[0] != "ok"
    tight = Fit(100.0, 0.0, 4.0, fitted=False, plausible=True)
    assert _classify(3, 2, tight, 3.0, None, sc)[0] == "ok"


def test_refine_must_stay_on_the_pass1_line():
    """Pass 2 searches +-1 s around pass 1's line: it may tighten the line, not
    move it. More than refit_tol_s at either end of the clip is a relocation."""
    sc = SyncConfig()
    f1 = Fit(50.0, -190.0, 2.0, True, True)

    def ok(f2, status="ok", n1=8, n2=8):
        return _accept_refine(f1, f2, status, 300.0, sc, n1, n2)

    assert ok(Fit(50.004, -190.0, 1.0, True, True))
    assert not ok(Fit(50.030, -190.0, 1.0, True, True))
    # Same start, but a slope 120 ppm off moves the clip's end by 36 ms.
    assert not ok(Fit(50.0, -70.0, 1.0, True, True))
    # Never worse, never a weaker verdict.
    assert not ok(Fit(50.0, -190.0, 2.5, True, True))
    assert not ok(f1, status="low_confidence")


def test_refine_needs_most_pass1_inliers_to_survive():
    """A line through 3 of 30 re-measured windows can be perfect and tilted."""
    sc = SyncConfig()
    f1 = Fit(50.0, -190.0, 2.0, True, True)
    f2 = Fit(50.0, -190.0, 0.1, True, True)
    assert not _accept_refine(f1, f2, "ok", 1000.0, sc, 30, 3)
    assert not _accept_refine(f1, f2, "ok", 1000.0, sc, 30, 23)  # < ceil(0.8 * 30)
    assert _accept_refine(f1, f2, "ok", 1000.0, sc, 30, 24)
    assert _accept_refine(f1, f2, "ok", 1000.0, sc, 30, 29)  # one dropped: fine
    assert not _accept_refine(f1, f2, "ok", 1000.0, sc, 3, 2)  # min_inliers floor


def test_sync_clip_rejects_a_pass2_carried_by_few_windows(studio, monkeypatch):
    """Pass 2 keeps 3 of 8 inliers, on a line tilted 15 ms by the clip's end
    (inside the location guard), and fits them perfectly. Pass 1 must stand —
    offset, drift, residual and every window row."""
    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(3), offset_s=80.0, dur_s=300.0,
                 drift_ppm=DRIFT, snr_db=10)
    plain = Config()
    plain.sync.refine = False
    a = _sync(cam, env, efs, 300.0, plain)
    assert a.n_inliers == 8

    def tilted(clip_env, ref_env, efs_, clip_dur, centres, win_s, fit, sc):
        t = np.asarray(centres, float)
        line = fit.offset_s + fit.drift_ppm * 1e-6 * t + 0.015 * t / clip_dur
        keep = np.isin(np.arange(t.size), [0, 3, 6])  # non-overlapping, 180 s span
        off = np.where(keep, line, line + 0.3 + 0.2 * np.arange(t.size))  # scattered
        return Windows(t, off, np.zeros(t.size), np.zeros(t.size), np.ones(t.size, bool))

    monkeypatch.setattr(sync_stage, "_refine", tilted)
    b = _sync(cam, env, efs, 300.0)
    assert (b.offset_s, b.drift_ppm, b.residual_ms) == (a.offset_s, a.drift_ppm,
                                                        a.residual_ms)
    assert b.windows == a.windows


def _interfered(studio, level: float = 3.0):
    """Camera hearing an unrelated, louder performance (think backing track)."""
    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(11), offset_s=50.0, dur_s=300.0,
                 drift_ppm=DRIFT, snr_db=0)
    other = performance(np.random.default_rng(77), 300.0)[: cam.size]
    other *= level * np.sqrt(np.mean(cam**2) / np.mean(other**2))
    return cam + other, env, efs


def test_refine_cannot_add_junk_windows(studio, monkeypatch):
    """Pass 2's forced search returns a value for every window. Here pass 1's
    inliers re-measure exactly on its line and every junk window lands 0.5 ms
    off it — close enough to join any cluster. Only pass-1 inliers may shape
    the fit, so the line (and every junk row) must come out unchanged."""
    cam, env, efs = _interfered(studio)
    plain = Config()
    plain.sync.refine = False
    a = _sync(cam, env, efs, 300.0, plain)
    assert a.status == "ok" and a.n_inliers < a.n_windows  # there is junk to join
    pass1 = np.array([w.inlier for w in a.windows])

    real = sync_stage._refine

    def on_the_line(clip_env, ref_env, efs_, clip_dur, centres, win_s, fit, sc):
        w2 = real(clip_env, ref_env, efs_, clip_dur, centres, win_s, fit, sc)
        line = fit.offset_s + fit.drift_ppm * 1e-6 * w2.t + np.where(pass1, 0.0, 0.0005)
        return Windows(w2.t, line, w2.conf, w2.ratio, np.ones(w2.size, bool))

    monkeypatch.setattr(sync_stage, "_refine", on_the_line)
    b = _sync(cam, env, efs, 300.0)
    assert b.n_inliers == a.n_inliers
    assert [w.inlier for w in b.windows] == pass1.tolist()
    assert b.offset_s == pytest.approx(a.offset_s, abs=1e-6)
    assert b.drift_ppm == pytest.approx(a.drift_ppm, abs=1e-3)
    junk = ~pass1
    assert [w.offset_s for w, j in zip(b.windows, junk, strict=True) if j] == \
        [w.offset_s for w, j in zip(a.windows, junk, strict=True) if j]
    assert b.residual_ms < 1e-6  # pass 2 was accepted: its line, exactly


def test_accepts_windows_below_the_old_confidence_gate(studio):
    """The motivating failure: correct windows scoring under the old
    per-window floor of 27, so the old rule found no usable window at all.
    Agreement accepts them."""
    cam, env, efs = _interfered(studio, level=2.0)
    res = _sync(cam, env, efs, 300.0)
    inl = [w for w in res.windows if w.inlier]
    assert len(inl) >= 3
    assert all(w.confidence < 27.0 for w in inl)  # the old gate would drop each one
    assert res.status == "ok"
    assert res.offset_s == pytest.approx(50.0, abs=0.01)


def test_independent_counts_non_overlapping_real_windows(studio):
    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(6), offset_s=100.0, dur_s=90.0,
                 drift_ppm=DRIFT, snr_db=10)
    res = _sync(cam, env, efs, 90.0)
    t = np.array([w.t_s for w in res.windows if w.inlier])
    assert t.size == 4  # centres 15, 30, 45, 60 of 30 s windows, 15 s hop
    assert _independent(t, 30.0) == 2  # 15 and 45 (or 30 and 60) — never more
    assert _independent(t[:2], 30.0) == 1  # two overlapping windows: one


# ---- session drift prior ----------------------------------------------------

def test_reanchor_keeps_the_centroid_and_fixes_the_start():
    """A -190 ppm clip audible only in its last 110 s of 1000: unfitted, its
    median offset is ~180 ms wrong at clip start. Pivoting about the inlier
    centroid onto the session drift keeps audio(t_c) and recovers the start."""
    a, b = 50.0, DRIFT
    t = np.arange(900.0, 991.0, 15.0)  # inlier window centres
    o = a + b * 1e-6 * t  # what windows measure: audio(t) - t
    med = float(np.median(o))
    assert abs(med - a) > 0.15  # the failure: ~-177 ms at clip start
    t_c = float(t.mean())
    new = reanchor(med, 0.0, t_c, b)
    before = SyncResult(clip="c", offset_s=med, drift_ppm=0.0)
    after = SyncResult(clip="c", offset_s=new, drift_ppm=b)
    assert after.audio_time(t_c) == pytest.approx(before.audio_time(t_c), abs=1e-9)
    assert new == pytest.approx(a, abs=0.003)
    assert after.audio_time(0.0) == pytest.approx(a, abs=0.003)


def _result(name, span_s, drift, offset=10.0, *, status="ok", method="consensus",
            jitter_ms=0.0, true_drift=None):
    """An `ok` result whose inlier windows span ``span_s`` on a known line."""
    true_drift = drift if true_drift is None else true_drift
    t = np.linspace(30.0, 30.0 + span_s, 6)
    o = offset + true_drift * 1e-6 * t + np.array([1, -1, 1, -1, 1, -1]) * jitter_ms / 1e3
    # Stored like sync_clip does: the line with the result's slope through the
    # windows (for drift 0, their median).
    stored = float(np.median(o - drift * 1e-6 * t))
    return SyncResult(
        clip=name, offset_s=stored, drift_ppm=drift, status=status, method=method,
        n_windows=6, n_inliers=6,
        windows=[SyncWindow(t_s=ti, offset_s=oi, inlier=True) for ti, oi in zip(t, o, strict=True)])


def test_drift_prior_from_long_clips():
    sc = SyncConfig()
    results = [_result("long1", 900.0, -188.0), _result("long2", 1200.0, -190.0),
               _result("short", 60.0, 0.0, offset=20.0, true_drift=-189.0),
               _result("manual", 60.0, 0.0, method="manual"),
               _result("skip", 60.0, 0.0, status="skip")]
    changed = apply_drift_prior(results, sc)
    assert [r.clip for r in changed] == ["short"]
    short = results[2]
    assert short.drift_from_prior and short.drift_ppm == pytest.approx(-189.0)
    assert short.residual_ms < 0.1
    assert not results[0].drift_from_prior and results[0].drift_ppm == -188.0
    assert results[3].drift_ppm == 0.0 and not results[3].drift_from_prior
    assert results[4].drift_ppm == 0.0 and not results[4].drift_from_prior


def test_drift_prior_falls_back_to_config_or_does_nothing():
    sc = SyncConfig()
    results = [_result("short", 60.0, 0.0)]
    assert apply_drift_prior(results, sc) == [] and results[0].drift_ppm == 0.0
    sc.drift_prior_ppm = -190.0
    assert len(apply_drift_prior(results, sc)) == 1
    assert results[0].drift_ppm == -190.0


def test_drift_prior_is_refused_when_the_clip_disagrees():
    """If the clip's own windows fit the prior's slope badly, keep its result."""
    sc = SyncConfig()
    sc.drift_prior_ppm = -190.0
    r = _result("short", 500.0, 0.0, true_drift=0.0)  # 95 ms of slope mismatch
    assert apply_drift_prior([r], sc) == []
    assert r.drift_ppm == 0.0 and not r.drift_from_prior


def test_run_applies_the_drift_prior(monkeypatch, tmp_path: Path, studio):
    audio, _, _ = studio
    m = Manifest(session_dir=str(tmp_path))
    m.clips.append(Clip(name="DJI_1_0001_D.MP4", src_path="x", duration_s=90.0,
                        video_codec="hevc", width=1, height=1, fps=1.0, avg_fps=1.0,
                        is_vfr=False))
    cam = camera(audio, np.random.default_rng(12), offset_s=100.0, dur_s=90.0,
                 drift_ppm=DRIFT, snr_db=20)
    monkeypatch.setattr(sync_stage, "ensure_reference", lambda *a: "ref")
    monkeypatch.setattr(sync_stage, "ensure_scratch", lambda *a: "cam")
    monkeypatch.setattr(sync_stage, "_load_mono", lambda p: audio if p == "ref" else cam)
    cfg = Config()
    cfg.sync.drift_prior_ppm = DRIFT
    sync_stage.run(tmp_path, m, cfg, _Stage())
    res = m.sync[0]
    assert res.status == "ok" and res.drift_from_prior
    assert res.drift_ppm == DRIFT
    assert res.offset_s == pytest.approx(100.0, abs=0.003)  # was ~9 ms off unfitted


def test_sync_clip_rejects_a_relocating_pass2(studio, monkeypatch):
    """End to end: a pass 2 that moves the whole line 30 ms (an internally
    perfect fit, so only the location guard can object) is discarded."""
    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(3), offset_s=80.0, dur_s=300.0,
                 drift_ppm=DRIFT, snr_db=10)
    plain = Config()
    plain.sync.refine = False
    a = _sync(cam, env, efs, 300.0, plain)

    def shifted(clip_env, ref_env, efs_, clip_dur, centres, win_s, fit, sc):
        t = np.asarray(centres, float)
        line = fit.offset_s + 0.030 + fit.drift_ppm * 1e-6 * t
        return Windows(t, line, np.zeros(t.size), np.zeros(t.size), np.ones(t.size, bool))

    monkeypatch.setattr(sync_stage, "_refine", shifted)
    b = _sync(cam, env, efs, 300.0)
    assert b.status == "ok"
    assert b.offset_s == pytest.approx(a.offset_s, abs=1e-9)
    assert b.residual_ms == pytest.approx(a.residual_ms)


@pytest.fixture(scope="module")
def long_studio():
    """A 12-minute performance, for a clip whose drift is well measured."""
    audio = performance(np.random.default_rng(21), 720.0)
    env, efs = onset_envelope(audio, FS)
    return audio, env, efs


def test_drift_prior_does_not_override_a_well_measured_slope(long_studio):
    """A 640 s clip genuinely at -150 ppm (inliers spanning ~570 s, under the
    600 s prior span) next to a session prior of -188: its own slope is far
    outside 3 standard errors of it, so the clip keeps its own fit."""
    audio, env, efs = long_studio
    cam = camera(audio, np.random.default_rng(22), offset_s=40.0, dur_s=640.0,
                 drift_ppm=-150.0, snr_db=20)
    res = _sync(cam, env, efs, 640.0)
    assert res.status == "ok" and inlier_span(res) < SyncConfig().drift_prior_span_s
    results = [_result("long", 900.0, -188.0), res]
    apply_drift_prior(results, SyncConfig())
    kept = results[1]
    assert not kept.drift_from_prior
    assert kept.drift_ppm == pytest.approx(-150.0, abs=5.0)
    for t in (0.0, 640.0):
        assert kept.audio_time(t) == pytest.approx(40.0 + (1 - 150e-6) * t, abs=0.003)


def test_drift_prior_replaces_a_noisy_compatible_slope():
    """Fitted over only 200 s with 3 ms jitter, -205 ppm is within 3 SE of
    the session's -188: the session value is the better estimate."""
    sc = SyncConfig()
    short = _result("short", 200.0, -205.0, jitter_ms=3.0)
    inl = [w for w in short.windows if w.inlier]
    se = slope_se_ppm([w.t_s for w in inl], [w.offset_s for w in inl],
                      short.offset_s, short.drift_ppm)
    assert 17.0 <= 3 * se  # compatible by construction
    results = [_result("long", 900.0, -188.0), short]
    assert [r.clip for r in apply_drift_prior(results, sc)] == ["short"]
    assert results[1].drift_ppm == -188.0 and results[1].drift_from_prior


def test_drift_prior_keeps_a_clean_incompatible_slope():
    sc = SyncConfig()
    clean = _result("short", 200.0, -150.0, jitter_ms=0.2)  # SE ~1 ppm
    results = [_result("long", 900.0, -188.0), clean]
    assert apply_drift_prior(results, sc) == []
    assert results[1].drift_ppm == -150.0


def test_scan_reuses_one_reference_transform(studio, monkeypatch):
    """Pass 1 transforms the reference once per clip, not once per window."""
    import drum_processing.gcc_phat as G

    audio, env, efs = studio
    cam = camera(audio, np.random.default_rng(2), offset_s=50.0, dur_s=300.0,
                 drift_ppm=DRIFT, snr_db=20)
    ref_ffts = []
    real = np.fft.rfft

    def counting(x, *a, **kw):
        if x is env:
            ref_ffts.append(kw.get("n"))
        return real(x, *a, **kw)

    monkeypatch.setattr(G.np.fft, "rfft", counting)
    res = _sync(cam, env, efs, 300.0)
    assert res.n_windows >= 8
    assert len(ref_ffts) == 1
