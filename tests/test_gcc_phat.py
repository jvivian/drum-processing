"""Tests for the GCC-PHAT alignment core (pure, no I/O)."""

import numpy as np
import pytest

from drum_processing.gcc_phat import MAX_ABS_DRIFT_PPM, fit_drift, gcc_phat


def _rng():
    return np.random.default_rng(1234)


def _bandlimited_noise(n, rng):
    x = rng.standard_normal(n).astype(np.float32)
    # crude low-pass so it resembles drum-band energy
    k = np.ones(32, dtype=np.float32) / 32
    return np.convolve(x, k, mode="same")


def test_recovers_known_offset():
    """A clip cut from a reference at position O should report lag ≈ +O seconds."""
    fs = 16000
    ref = _bandlimited_noise(fs * 60, _rng())  # 60 s reference
    offset_samples = fs * 12  # clip starts 12 s into the reference
    clip = ref[offset_samples: offset_samples + fs * 20].copy()  # 20 s clip

    est = gcc_phat(clip, ref, fs)
    assert est.lag_s == pytest.approx(12.0, abs=0.01)
    assert est.confidence > 20


def test_offset_with_noise_and_bandlimit():
    """Robust to a noisy, band-limited camera mic (0 dB-ish SNR)."""
    fs = 16000
    rng = _rng()
    ref = _bandlimited_noise(fs * 40, rng)
    offset_samples = fs * 7
    clip = ref[offset_samples: offset_samples + fs * 15].copy()
    clip += rng.standard_normal(clip.size).astype(np.float32) * clip.std()

    est = gcc_phat(clip, ref, fs)
    assert est.lag_s == pytest.approx(7.0, abs=0.02)


@pytest.mark.parametrize("offset_s", [-2.0, 2.0, 45.0, 58.0])
def test_recovers_offset_past_half_fft(offset_s):
    """Positions beyond nfft/2 must not wrap negative (a late clip in a long session).

    ref 60 s + clip 4 s -> nfft = 2^20 samples = 65.5 s, so nfft/2 = 32.8 s.
    """
    fs = 16000
    ref = _bandlimited_noise(fs * 60, _rng())
    start = int(offset_s * fs)
    clip = np.zeros(fs * 4, dtype=np.float32)
    lo, hi = max(start, 0), min(start + clip.size, ref.size)
    clip[lo - start: hi - start] = ref[lo:hi]

    est = gcc_phat(clip, ref, fs)
    assert est.lag_s == pytest.approx(offset_s, abs=0.01)


def test_drift_fit_slope():
    times = np.array([0.0, 100.0, 200.0, 300.0])
    # 50 ppm drift: offset grows 50e-6 s per second
    offsets = 3.0 + 50e-6 * times
    fit = fit_drift(times, offsets)
    assert fit.ok
    assert fit.offset_s == pytest.approx(3.0, abs=1e-3)
    assert fit.drift_ppm == pytest.approx(50.0, abs=1.0)


def test_drift_fit_rejects_implausible_slope():
    times = np.array([0.0, 1.0, 2.0])
    offsets = np.array([0.0, 0.5, 1.0])  # 500,000 ppm — absurd
    fit = fit_drift(times, offsets)
    assert not fit.ok
    assert fit.drift_ppm == 0.0
    assert abs(fit.drift_ppm) <= MAX_ABS_DRIFT_PPM


# ---- valid-lag confidence and peak ratio ----------------------------------

def _envelopes(seed: int = 3):
    """A studio envelope and a 60 s camera-window envelope from it (at 300 s)."""
    from drum_processing.onset import onset_envelope

    from ._synth import FS, camera, performance

    rng = np.random.default_rng(seed)
    perf = performance(rng, 700)
    ref_env, efs = onset_envelope(perf, FS)
    sig, _ = onset_envelope(camera(perf, rng, offset_s=300, dur_s=60, snr_db=10), FS)
    return sig, ref_env, efs


def test_confidence_does_not_depend_on_fft_padding():
    """Two refs 2 s apart in length, straddling a power of two: one is padded by
    ~0.1%, the other by ~50%. Restricting the median to valid lags makes the
    score a property of the signals, not of where nfft happens to round to: the
    old all-lags median roughly doubled across this boundary (106 -> 210 here).

    A residual ~5% step remains (measured 4.5-6.1% over seeds 3-8) because PHAT
    whitens on the padded, finer frequency grid — that is the transform, not
    the summary statistic — hence 10% rather than 5%."""
    sig, ref_env, efs = _envelopes()
    edge = (1 << 17) - sig.size
    a = gcc_phat(sig, ref_env[: edge - 200], efs)
    b = gcc_phat(sig, ref_env[: edge + 200], efs)
    assert a.lag_s == pytest.approx(300.0, abs=0.02)
    assert b.lag_s == pytest.approx(300.0, abs=0.02)
    assert b.confidence == pytest.approx(a.confidence, rel=0.10)


def test_peak_ratio_separates_match_from_noise():
    sig, ref_env, efs = _envelopes()
    assert gcc_phat(sig, ref_env, efs).peak_ratio > 2.0
    rng = np.random.default_rng(11)
    for _ in range(5):
        noise = rng.standard_normal(sig.size).astype(np.float32)
        assert gcc_phat(noise, ref_env, efs).peak_ratio < 1.5


def test_max_lag_restricts_the_search():
    """A weaker copy near lag 0 wins once the stronger, distant one is masked."""
    fs = 16000
    rng = _rng()
    sig = _bandlimited_noise(fs * 2, rng)
    ref = _bandlimited_noise(fs * 40, rng) * 0.1
    ref[fs * 30: fs * 32] += sig  # clean copy at 30 s
    ref[fs * 3: fs * 5] += sig + rng.standard_normal(sig.size).astype(np.float32)  # noisy, 3 s
    assert gcc_phat(sig, ref, fs).lag_s == pytest.approx(30.0, abs=0.01)
    assert gcc_phat(sig, ref, fs, max_lag_s=10.0).lag_s == pytest.approx(3.0, abs=0.01)


# ---- reference-spectrum cache ---------------------------------------------------

def test_cached_reference_spectrum_gives_the_same_estimate():
    """sync correlates every window against one RefSpectrum; that must be the
    same estimate as transforming the reference per call — across FFT lengths
    (window vs whole clip) and with a restricted search."""
    from drum_processing.gcc_phat import RefSpectrum

    sig, ref_env, efs = _envelopes()
    spectrum = RefSpectrum(ref_env)
    for seg, kw in ((sig, {}), (sig[:3000], {}), (sig[:3000], {"max_lag_s": 400.0}),
                    (np.tile(sig, 11), {})):  # long enough for a larger nfft
        a = gcc_phat(seg, ref_env, efs, **kw)
        b = gcc_phat(seg, ref_env, efs, spectrum=spectrum, **kw)
        assert b.lag_s == pytest.approx(a.lag_s, abs=1e-9)
        assert b.confidence == pytest.approx(a.confidence, rel=1e-6)
        assert b.peak_ratio == pytest.approx(a.peak_ratio, rel=1e-6)
    assert len(spectrum._conj) == 2  # one transform per distinct nfft, reused


def test_spectrum_of_another_reference_is_refused():
    from drum_processing.gcc_phat import RefSpectrum

    sig, ref_env, efs = _envelopes()
    with pytest.raises(ValueError):
        gcc_phat(sig, ref_env, efs, spectrum=RefSpectrum(ref_env.copy()))
