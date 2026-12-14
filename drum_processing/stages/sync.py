"""Stage 3 — sync: align each clip to the studio audio via onset-envelope correlation.

Per clip:
  1. Compute the spectral-flux onset envelope of the camera scratch track.
  2. Correlate windows spread across the clip against the reference envelope
     (``_scan_windows``); each window measures the offset at its *centre*.
  3. Find the largest set of windows that agree under a drift-aware tolerance
     (``consensus``), and line-fit them for clock drift (``_fit``).
  4. Decide ``ok`` / ``low_confidence`` / ``no_match`` from the amount of
     independent agreement (``_classify``), then optionally re-correlate each
     window in a narrow, drift-compensated search to tighten the fit (``_refine``).

No single window's score decides anything: correct windows routinely score below
any fixed floor, while two windows agreeing by chance happens and three
(at least two of them non-overlapping) essentially never does.

Camera↔studio share onset timing but not waveform shape, so we align on envelopes,
not raw audio (see onset.py). The studio audio is never resampled; drift is corrected
at render time by retiming the video.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.table import Table
from rich.text import Text

from ..config import Config, SyncConfig
from ..gcc_phat import RefSpectrum, fit_drift, gcc_phat
from ..manifest import Manifest, SyncResult, SyncWindow
from ..onset import onset_envelope
from ..tui import chrome, theme
from ..tui.timeline import clip_short
from .reference import CORRELATION_FS, ensure_reference
from .scratch import ensure_scratch

_EPS = 1e-6  # float slack on window-grid bounds


def _load_mono(path: Path) -> np.ndarray:
    data, _ = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32)


@dataclass
class Windows:
    """Per-window measurements, all arrays of equal length."""

    t: np.ndarray  # window centre, clip time (s)
    offset: np.ndarray  # audio time - clip time at the centre (s)
    conf: np.ndarray  # peak / median
    ratio: np.ndarray  # peak ratio
    valid: np.ndarray  # passes the physical range check

    @property
    def size(self) -> int:
        return int(self.t.size)


@dataclass
class Fit:
    offset_s: float  # audio time at clip t = 0
    drift_ppm: float
    residual_ms: float
    fitted: bool  # drift was fitted (else drift_ppm = 0 by rule)
    plausible: bool  # fitted drift within bounds


def window_grid(clip_dur: float, sc: SyncConfig,
                avail_s: float | None = None) -> tuple[float, float]:
    """``(window_s, hop_s)`` for a clip of ``clip_dur`` seconds.

    ``avail_s`` is the envelope's actual length (a few bins short of the clip).
    Whenever the fixed short grid would not fit three windows into it — under
    60 s, or a clip of almost exactly 60 s — the windows are sized from it
    instead, so that all three (at 0, 1/4 and 1/2) fit.
    """
    if clip_dur >= sc.short_clip_s:
        return sc.window_s, sc.window_hop_s
    d = clip_dur if avail_s is None else avail_s
    if clip_dur >= 60.0 and len(_starts(d, sc.short_window_s, sc.short_hop_s)) >= 3:
        return sc.short_window_s, sc.short_hop_s
    return max(10.0, d / 2), max(5.0, d / 4)


def _starts(clip_dur: float, win_s: float, hop_s: float) -> list[float]:
    out, t = [], 0.0
    while t + win_s <= clip_dur + _EPS:
        out.append(t)
        t += hop_s
    return out


def _scan_windows(clip_env: np.ndarray, ref_env: np.ndarray, efs: float,
                  clip_dur: float, win_s: float, hop_s: float,
                  sc: SyncConfig, spectrum: RefSpectrum | None = None) -> Windows:
    """Correlate each grid window against the whole reference.

    All windows share one FFT length, so ``spectrum`` transforms the reference
    once rather than per window.
    """
    spectrum = spectrum or RefSpectrum(ref_env)
    ref_dur = ref_env.size / efs
    win = int(round(win_s * efs))
    rows: list[tuple[float, float, float, float, bool]] = []
    for t0 in _starts(clip_dur, win_s, hop_s):
        i0 = int(round(t0 * efs))
        seg = clip_env[i0: i0 + win]
        if seg.size < win or seg.size == 0:
            continue
        est = gcc_phat(seg, ref_env, efs, exclude_s=sc.peak_exclude_s, spectrum=spectrum)
        # Under drift a window measures the offset at its centre, so attribute it
        # there; the offset value itself is (ref position of seg start) - t0.
        off = est.lag_s - i0 / efs
        valid = -clip_dur <= off <= ref_dur  # the overlap must lie inside the audio
        rows.append((i0 / efs + win / efs / 2, off, est.confidence, est.peak_ratio, valid))
    return _windows(rows)


def _windows(rows: list[tuple[float, float, float, float, bool]]) -> Windows:
    if not rows:
        z = np.zeros(0)
        return Windows(z, z, z, z, np.zeros(0, dtype=bool))
    t, o, c, r, v = (np.array(col) for col in zip(*rows, strict=True))
    return Windows(t.astype(float), o.astype(float), c.astype(float), r.astype(float),
                   v.astype(bool))


def _line(t: np.ndarray, o: np.ndarray, max_drift_ppm: float) -> tuple[float, float]:
    """Least-squares ``o = a + b t`` with ``|b|`` clamped to the drift bound."""
    if t.size < 2 or np.ptp(t) <= 0:
        return float(np.median(o)), 0.0
    b = float(np.polyfit(t, o, 1)[0])
    lim = max_drift_ppm * 1e-6
    b = min(max(b, -lim), lim)
    return float(np.mean(o - b * t)), b


def consensus(t: np.ndarray, offsets: np.ndarray, ratios: np.ndarray,
              sc: SyncConfig) -> np.ndarray:
    """Boolean mask of the windows that agree on one offset line.

    Two windows agree if ``|d offset| <= consensus_tol_s + max_drift * |d t|`` —
    the most two correct windows can differ under the largest plausible drift.
    The seed is the window agreeing with the most others (ties: summed peak
    ratio); then a line is refitted through the cluster and every window within
    ``refit_tol_s`` of it is kept, until the set stops changing. If the refit
    leaves fewer than two windows, the seed's agreement was too loose to describe
    one line and there is no cluster (all False).
    """
    n = t.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    t = np.asarray(t, float)
    o = np.asarray(offsets, float)
    r = np.asarray(ratios, float)
    dt = np.abs(t[:, None] - t[None, :])
    agree = np.abs(o[:, None] - o[None, :]) <= sc.consensus_tol_s + sc.max_drift_ppm * 1e-6 * dt
    sizes = agree.sum(axis=1)
    scores = (agree * r[None, :]).sum(axis=1)
    seed = int(np.lexsort((-scores, -sizes))[0])  # most members, then most ratio
    mask = agree[seed].copy()
    if mask.sum() < 2:
        return mask

    for _ in range(10):
        a, b = _line(t[mask], o[mask], sc.max_drift_ppm)
        new = np.abs(o - (a + b * t)) <= sc.refit_tol_s
        if new.sum() < 2:
            return np.zeros(n, dtype=bool)
        if np.array_equal(new, mask):
            break
        mask = new
    return mask


def _independent(t: np.ndarray, win_s: float) -> int:
    """Size of the largest set of mutually non-overlapping windows (greedy)."""
    count, last = 0, -np.inf
    for tc in np.sort(t):
        if tc - last >= win_s - _EPS:
            count, last = count + 1, tc
    return count


def _fit(t: np.ndarray, o: np.ndarray, sc: SyncConfig) -> Fit:
    """Offset (at clip t = 0) and drift from inlier windows at centre times.

    Drift is fitted only from >= min_inliers windows spanning >= min_drift_span_s;
    shorter evidence cannot separate drift from jitter, so drift is 0 and the
    offset is their median.
    """
    if t.size >= sc.min_inliers and np.ptp(t) >= sc.min_drift_span_s:
        fit = fit_drift(t, o)
        plausible = fit.ok and abs(fit.drift_ppm) <= sc.max_drift_ppm
        return Fit(fit.offset_s, fit.drift_ppm, fit.residual_ms, True, plausible)
    med = float(np.median(o)) if o.size else 0.0
    resid = float(np.sqrt(np.mean((o - med) ** 2)) * 1000.0) if o.size else 0.0
    return Fit(med, 0.0, resid, False, True)


def _classify(n_inliers: int, n_independent: int, fit: Fit, best_ratio: float,
              single_ratio: float | None, sc: SyncConfig,
              capped: bool = False) -> tuple[str, str]:
    """``(status, method)`` from the consensus evidence.

    ``ok`` needs >= min_inliers agreeing windows, >= min_independent of them
    non-overlapping, a plausible drift (if fitted) and a residual within
    max_residual_ms (fitted or not). ``capped`` (a clip under min_auto_clip_s)
    turns what would be ``ok`` into ``low_confidence``.
    A weaker cluster of >= 2 with a distinctive peak, or — on short clips — a
    distinctive whole-clip peak, is a candidate for review, never ``ok``: the
    whole-clip path gave wrong ``ok`` results in the prototype.
    """
    fit_good = fit.plausible and fit.residual_ms <= sc.max_residual_ms
    if n_inliers >= sc.min_inliers and n_independent >= sc.min_independent and fit_good:
        return ("low_confidence" if capped else "ok"), "consensus"
    if n_inliers >= 2 and best_ratio >= sc.review_ratio:
        return "low_confidence", "consensus"
    if single_ratio is not None and single_ratio >= sc.review_ratio:
        return "low_confidence", "single"
    return "no_match", "consensus"


def _refine(clip_env: np.ndarray, ref_env: np.ndarray, efs: float, clip_dur: float,
            centres: np.ndarray, win_s: float, fit: Fit, sc: SyncConfig) -> Windows:
    """Re-correlate each pass-1 window within +-refine_search_s of the fitted line.

    The clip envelope is first resampled onto the audio clock (undoing the fitted
    drift), so a window no longer smears by ``drift * window`` across its length.
    Rows correspond one-to-one, in order, with pass 1's ``centres``.
    """
    rate = 1.0 + fit.drift_ppm / 1e6
    ref_dur = ref_env.size / efs
    win = int(round(win_s * efs))
    s_bins = int(np.ceil(sc.refine_search_s * efs))
    # comp[k] = clip envelope at clip time (k / efs) / rate, i.e. audio-clock samples.
    n_comp = int(np.floor(clip_env.size * rate))
    comp = np.interp(np.arange(n_comp) / rate, np.arange(clip_env.size),
                     clip_env).astype(np.float32)
    rows: list[tuple[float, float, float, float, bool]] = []
    for tc0 in centres:
        t0 = tc0 - win / efs / 2  # pass-1 window start, clip time
        k0 = int(round(t0 * rate * efs))
        seg = comp[k0: k0 + win]
        if seg.size < win:
            # Keep the rows aligned with pass 1: mark the window unusable.
            rows.append((tc0, 0.0, 0.0, 0.0, False))
            continue
        # Expected ref index of seg[0]: audio(t) = offset + rate * t = offset + k0/efs.
        s0 = int(np.floor((fit.offset_s + k0 / efs) * efs))
        ref_slice = np.zeros(win + 2 * s_bins, dtype=np.float32)
        lo, hi = s0 - s_bins, s0 + win + s_bins
        src_lo, src_hi = max(lo, 0), min(hi, ref_env.size)
        if src_hi > src_lo:
            ref_slice[src_lo - lo: src_hi - lo] = ref_env[src_lo:src_hi]
        # Pad seg by s_bins so a lag of 0 means "seg[0] lands at s0".
        sig = np.concatenate([np.zeros(s_bins, np.float32), seg])
        est = gcc_phat(sig, ref_slice, efs, max_lag_s=sc.refine_search_s,
                       exclude_s=sc.peak_exclude_s)
        pos = s0 / efs + est.lag_s  # audio time of seg[0]
        centre_audio = pos + win / efs / 2
        tc = (k0 / efs + win / efs / 2) / rate  # clip time of the window centre
        off = centre_audio - tc
        rows.append((tc, off, est.confidence, est.peak_ratio, -clip_dur <= off <= ref_dur))
    return _windows(rows)


def _decide(w: Windows, win_s: float, single_ratio: float | None, sc: SyncConfig,
            capped: bool = False,
            among: np.ndarray | None = None) -> tuple[np.ndarray, Fit, str, str]:
    """Consensus -> fit -> classify over the valid windows of ``w``
    (restricted to ``among`` if given)."""
    pool = w.valid if among is None else w.valid & among
    idx = np.flatnonzero(pool)
    inl = np.zeros(w.size, dtype=bool)
    inl[idx] = consensus(w.t[idx], w.offset[idx], w.ratio[idx], sc)
    fit = _fit(w.t[inl], w.offset[inl], sc)
    best_ratio = float(w.ratio[inl].max()) if inl.any() else 0.0
    status, method = _classify(int(inl.sum()), _independent(w.t[inl], win_s), fit,
                               best_ratio, single_ratio, sc, capped)
    return inl, fit, status, method


def _audio_at(fit: Fit, t: float) -> float:
    """Audio time of clip time ``t`` under ``fit`` (the SyncResult mapping)."""
    return fit.offset_s + (1.0 + fit.drift_ppm / 1e6) * t


def _accept_refine(fit1: Fit, fit2: Fit, status2: str, clip_dur: float,
                   sc: SyncConfig, n1: int, n2: int) -> bool:
    """Whether pass 2's line may replace pass 1's.

    Pass 2 searches only +-refine_search_s around pass 1's line, so it can
    tighten that line but not relocate it: it must still be ``ok`` by the same
    rule, keep most of pass 1's inliers (``n2 >= max(min_inliers, 0.8 n1)``:
    real clips drop at most one, while a line through a few survivors can be
    tilted), fit no worse, and stay within refit_tol_s of pass 1's line at both
    ends of the clip.
    """
    if n2 < max(sc.min_inliers, int(np.ceil(0.8 * n1))):
        return False
    if status2 != "ok" or fit2.residual_ms > fit1.residual_ms:
        return False
    return all(abs(_audio_at(fit2, t) - _audio_at(fit1, t)) <= sc.refit_tol_s
               for t in (0.0, clip_dur))


def sync_clip(clip_env: np.ndarray, ref_env: np.ndarray, efs: float,
              clip_dur: float, clip_name: str, cfg: Config) -> SyncResult:
    """Robustly locate ``clip_env`` within ``ref_env`` and estimate drift."""
    sc = cfg.sync
    ref_dur = ref_env.size / efs
    # The envelope ends ~nfft/hop bins before the clip does; lay the grid over
    # what is actually there so the last window of a short clip is not lost.
    avail = min(clip_dur, max(clip_env.size - 1, 0) / efs)
    win_s, hop_s = window_grid(clip_dur, sc, avail)
    spectrum = RefSpectrum(ref_env)
    w = _scan_windows(clip_env, ref_env, efs, avail, win_s, hop_s, sc, spectrum)
    capped = clip_dur < sc.min_auto_clip_s

    # Short clips also get one whole-clip correlation: a candidate for review.
    single = None
    if clip_dur < sc.short_clip_s and clip_env.size:
        est = gcc_phat(clip_env, ref_env, efs, exclude_s=sc.peak_exclude_s,
                       spectrum=spectrum)
        if -clip_dur <= est.lag_s <= ref_dur:
            single = est

    inl, fit, status, method = _decide(w, win_s, single.peak_ratio if single else None,
                                       sc, capped)

    if status == "ok" and sc.refine:
        w2 = _refine(clip_env, ref_env, efs, clip_dur, w.t, win_s, fit, sc)
        # Pass 2 re-measures pass 1's inliers only: its forced +-1 s search
        # returns *something* for every window, so junk windows could otherwise
        # join. The evidence reported (inlier flags, n_inliers, peak scores) is
        # pass 1's; pass 2 only refines the line, from the pass-1 inliers that
        # still agree once re-measured (a window can catch a neighbouring local
        # peak inside the narrow search — that drops it from the fit, it does
        # not discard the refinement).
        w2 = Windows(w2.t, w2.offset, w.conf, w.ratio, w2.valid)
        inl2, fit2, status2, _ = _decide(w2, win_s, None, sc, among=inl)
        if _accept_refine(fit, fit2, status2, clip_dur, sc, int(inl.sum()),
                          int(inl2.sum())):
            # Rows not used by the pass-2 fit keep their pass-1 measurements.
            w = Windows(np.where(inl2, w2.t, w.t), np.where(inl2, w2.offset, w.offset),
                        w.conf, w.ratio, w.valid)
            fit = fit2

    if status == "ok" or (status == "low_confidence" and method == "consensus"):
        offset_s, drift, resid = fit.offset_s, fit.drift_ppm, fit.residual_ms
        conf = float(np.median(w.conf[inl]))
        ratio = float(w.ratio[inl].max())
    elif method == "single":
        assert single is not None
        # Drift unknown, so taken as 0. Under real drift the whole-clip lag is
        # the offset at the clip's *centre*, so this is off at t = 0 by about
        # drift * clip_dur / 2 (~ -9 ms for 90 s at -190 ppm) — fine for review.
        offset_s, drift, resid = single.lag_s, 0.0, 0.0
        conf, ratio = single.confidence, single.peak_ratio
        tol = sc.consensus_tol_s + sc.max_drift_ppm * 1e-6 * np.abs(w.t - clip_dur / 2)
        inl = w.valid & (np.abs(w.offset - offset_s) <= tol)
    else:
        offset_s, drift, resid, conf, ratio, inl = _best_guess(w, inl, fit, single)

    return SyncResult(
        clip=clip_name, offset_s=float(offset_s), drift_ppm=float(drift),
        confidence=float(conf), residual_ms=float(resid), status=status,
        peak_ratio=float(ratio), n_windows=w.size, n_inliers=int(inl.sum()),
        method=method,
        windows=[SyncWindow(t_s=float(w.t[i]), offset_s=float(w.offset[i]),
                            confidence=float(w.conf[i]), peak_ratio=float(w.ratio[i]),
                            inlier=bool(inl[i])) for i in range(w.size)],
    )


def _best_guess(w: Windows, inl: np.ndarray, fit: Fit, single):
    """For ``no_match``: still record the most plausible offset for review.

    A cluster of >= 2 if there is one, else the single most distinctive peak.
    """
    if inl.sum() >= 2:
        return (fit.offset_s, fit.drift_ppm, fit.residual_ms,
                float(np.median(w.conf[inl])), float(w.ratio[inl].max()), inl)
    none = np.zeros(w.size, dtype=bool)
    idx = np.flatnonzero(w.valid)
    best_w = int(idx[np.argmax(w.ratio[idx])]) if idx.size else None
    if single is not None and (best_w is None or single.peak_ratio >= w.ratio[best_w]):
        return single.lag_s, 0.0, 0.0, single.confidence, single.peak_ratio, none
    if best_w is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0, none
    return (float(w.offset[best_w]), 0.0, 0.0, float(w.conf[best_w]),
            float(w.ratio[best_w]), none)


# ---- session drift prior ---------------------------------------------------

def inlier_span(res: SyncResult) -> float:
    """Clip-time span of the windows that agreed on ``res``'s offset."""
    t = [w.t_s for w in res.windows if w.inlier]
    return max(t) - min(t) if t else 0.0


def reanchor(offset_s: float, drift_ppm: float, t_c: float,
             new_drift_ppm: float) -> float:
    """Offset (audio time at clip 0) of the line with slope ``new_drift_ppm``
    that predicts the same audio time at clip time ``t_c``.

    ``audio(t) = offset + (1 + b) t``, so holding ``audio(t_c)`` fixed gives
    ``offset' = offset + (b - b') t_c``.
    """
    return offset_s + (drift_ppm - new_drift_ppm) * 1e-6 * t_c


def session_drift_prior(results: list[SyncResult], sc: SyncConfig) -> float | None:
    """Median drift of this run's well-spanned ``ok`` clips, else the config value."""
    long = [r.drift_ppm for r in results
            if r.status == "ok" and r.method == "consensus" and not r.drift_from_prior
            and inlier_span(r) >= sc.drift_prior_span_s]
    return float(np.median(long)) if long else sc.drift_prior_ppm


def slope_se_ppm(t: np.ndarray, o: np.ndarray, offset_s: float, drift_ppm: float) -> float:
    """Standard error (ppm) of a line's slope, from the offsets about that line.

    ``sqrt(SSR / (n - 2)) / sqrt(sum((t - mean t)^2))``. Overlapping windows are
    not independent, so this understates the true uncertainty somewhat. Infinite
    when the slope is not constrained at all (fewer than 3 points, or no spread).
    """
    t = np.asarray(t, float)
    o = np.asarray(o, float)
    sxx = float(np.sum((t - t.mean()) ** 2)) if t.size else 0.0
    if t.size < 3 or sxx <= 0:
        return float("inf")
    ssr = float(np.sum((o - (offset_s + drift_ppm * 1e-6 * t)) ** 2))
    return float(np.sqrt(ssr / (t.size - 2) / sxx) * 1e6)


def apply_drift_prior(results: list[SyncResult], sc: SyncConfig) -> list[SyncResult]:
    """Give short-span ``ok`` clips the session drift. Returns the changed ones.

    - Drift not fitted (inliers span < min_drift_span_s): the clip has no slope
      of its own, so it takes the prior.
    - Drift fitted, span < drift_prior_span_s: the prior replaces the clip's own
      slope only if the two are compatible — within 3 standard errors of the
      clip's slope. A clip that clearly measures a different drift keeps it.

    The line is pivoted about the inlier centroid (where the clip's own
    evidence pins the offset best), so the predicted audio time there is
    unchanged. If the clip's own windows then fit worse than max_residual_ms,
    the original result stands. Manual and skipped results are never touched.
    """
    prior = session_drift_prior(results, sc)
    if prior is None:
        return []
    changed = []
    for i, r in enumerate(results):
        if r.status != "ok" or r.method != "consensus" or r.drift_from_prior:
            continue
        inl = [w for w in r.windows if w.inlier]
        span = inlier_span(r)
        if not inl or span >= sc.drift_prior_span_s:
            continue
        t = np.array([w.t_s for w in inl])
        o = np.array([w.offset_s for w in inl])
        fitted = t.size >= sc.min_inliers and span >= sc.min_drift_span_s
        if fitted and abs(prior - r.drift_ppm) > 3.0 * slope_se_ppm(t, o, r.offset_s,
                                                                    r.drift_ppm):
            continue
        # Unfitted clips have drift 0 and a median offset; pivot about the
        # point that line predicts at the centroid either way.
        t_c = float(t.mean())
        offset = reanchor(r.offset_s, r.drift_ppm, t_c, prior)
        resid = float(np.sqrt(np.mean((o - (offset + prior * 1e-6 * t)) ** 2)) * 1000.0)
        if resid > sc.max_residual_ms:
            continue
        results[i] = r.model_copy(update={"offset_s": offset, "drift_ppm": prior,
                                          "residual_ms": resid, "drift_from_prior": True})
        changed.append(results[i])
    return changed


def _result_detail(res: SyncResult) -> Text:
    """``offset 20.383s   drift -192 ppm   resid 2 ms   agree 37/43   ratio 2.1``

    Labels dim, figures bright: the eye should land on the numbers, and the units
    should not compete with them. Widths are fixed so the columns line up across
    clips without needing a table.
    """
    text = Text()
    for label, value, unit in (
        ("offset", f"{res.offset_s:9.3f}", "s"),
        ("drift", f"{res.drift_ppm:+5.0f}", " ppm" + ("*" if res.drift_from_prior else " ")),
        ("resid", f"{res.residual_ms:3.0f}", " ms"),
        ("agree", f"{res.n_inliers:>3d}/{res.n_windows:<3d}", ""),
        ("ratio", f"{res.peak_ratio:4.1f}", ""),
    ):
        text.append(f"{label} ", style="label")
        text.append(value, style="metric")
        if unit:
            text.append(unit, style="unit")
        text.append("   ")
    return text


def _checklist(st, clips, results: dict) -> Table:
    """Every clip up front, each resolving in place as it is aligned.

    Only worth drawing in a pane: in scrollback a pending row would still be
    there, stale, after the clip finished — so the log keeps one line per
    completed clip instead.
    """
    # No header: a status glyph, a clip name and its numbers need no labelling,
    # and empty header cells read as a mistake.
    t = chrome.table(chrome.c_text(""), chrome.c_name(""), chrome.c_name(""),
                     show_header=False)
    for clip in clips:
        res = results.get(clip.name)
        if res is None:
            t.add_row(Text(theme.GLYPHS["pending"], style="pending"),
                      Text(clip_short(clip.name), style="faint"),
                      Text("waiting", style="faint"))
        else:
            t.add_row(theme.status_text(st.console, res.status),
                      Text(clip_short(clip.name), style="value"),
                      _result_detail(res))
    return t


def _keep_on_rerun(res: SyncResult) -> bool:
    """Skipped clips and manually set offsets survive a re-run of sync."""
    return res.status == "skip" or res.method == "manual"


def run(session_dir: Path, manifest: Manifest, config: Config, st) -> None:
    session_dir = Path(session_dir)
    hop, nfft = config.sync.env_hop, config.sync.env_nfft

    with st.step("building correlation reference…"):
        ref_path = ensure_reference(session_dir, manifest)
        ref_env, efs = onset_envelope(_load_mono(ref_path), CORRELATION_FS, hop, nfft)

    results: list[SyncResult] = []
    done: dict[str, SyncResult] = {}
    if st.pane:
        st.set_body(_checklist(st, manifest.clips, done))
    for clip in manifest.clips:
        prev = manifest.sync_for(clip.name)
        if prev is not None and _keep_on_rerun(prev):
            res = prev  # a decision made in review outranks a fresh estimate
        else:
            with st.step(f"syncing {clip.name}"):
                scratch = ensure_scratch(session_dir, clip)
                clip_env, _ = onset_envelope(_load_mono(scratch), CORRELATION_FS, hop,
                                             nfft)
                res = sync_clip(clip_env, ref_env, efs, clip.duration_s, clip.name,
                                config)
        results.append(res)
        done[clip.name] = res
        if st.pane:
            st.set_body(_checklist(st, manifest.clips, done))
        else:
            st.item(res.status, f"{clip_short(clip.name)}  ", _result_detail(res))

    # Short-span clips borrow the session's drift (see apply_drift_prior).
    for res in apply_drift_prior(results, config.sync):
        done[res.clip] = res
        if not st.pane:
            st.item(res.status, f"{clip_short(res.clip)}  ", _result_detail(res))
    if st.pane:
        st.set_body(_checklist(st, manifest.clips, done))

    manifest.sync = results
    manifest.mark_done("sync")
    manifest.save(session_dir)
