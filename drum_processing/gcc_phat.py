"""GCC-PHAT cross-correlation for aligning camera scratch audio to studio stems.

Phase-transform weighting (``R /= |R|``) whitens the cross-spectrum, making the
result structurally insensitive to the frequency-response gap between a tinny
across-the-room action-cam mic and close-mic'd studio stems — exactly our case.

Pure numpy/scipy, no I/O, so it unit-tests on synthetic signals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Reject fits beyond this as failures; fall back to offset-only. The DJI camera
# measures a consistent -182..-199 ppm (12-10 `_0002` fits at -197.9), so 200 was
# too close to the real value to serve as a plausibility bound.
MAX_ABS_DRIFT_PPM = 300.0


@dataclass
class OffsetEstimate:
    lag_s: float  # position of `sig` within `ref`: sig[0] aligns to ref at +lag_s seconds
    confidence: float  # peak / median of the correlation magnitude over valid lags
    peak_ratio: float = 1.0  # peak / highest value more than `exclude_s` away from it


class RefSpectrum:
    """``conj(rfft(ref, nfft))``, computed once per FFT length and reused.

    Every 60 s window of a clip is correlated against the same reference with the
    same nfft, so transforming the reference per window repeated a third of the
    FFT work. Pass one to :func:`gcc_phat` along with the same ``ref`` array.
    """

    def __init__(self, ref: np.ndarray):
        self.ref = ref
        self._conj: dict[int, np.ndarray] = {}

    def conj_rfft(self, nfft: int) -> np.ndarray:
        if nfft not in self._conj:
            self._conj[nfft] = np.conj(np.fft.rfft(self.ref, n=nfft))
        return self._conj[nfft]


def gcc_phat(sig: np.ndarray, ref: np.ndarray, fs: float,
             max_lag_s: float | None = None, exclude_s: float = 0.5,
             spectrum: RefSpectrum | None = None) -> OffsetEstimate:
    """Estimate the lag of ``sig`` relative to ``ref`` (both mono at ``fs`` Hz).

    Returns a sub-sample lag (via parabolic interpolation of the correlation peak),
    a confidence = peak / median of the correlation magnitude, and a peak ratio =
    peak / the strongest competitor more than ``exclude_s`` away.

    Only *valid* lags — positions ``[-(len(sig)-1), len(ref)-1]`` — are searched or
    summarised. The FFT is zero-padded to a power of two, and the padded lags
    carry no overlap at all; letting them into the median made the confidence
    depend on how close ``len(sig)+len(ref)`` happened to sit below a power of two
    (the same windows scored 18 at 5% padding and 37 at 52%). ``max_lag_s``
    further restricts the search to ``|lag| <= max_lag_s``; the median and the
    competitor for ``peak_ratio`` come from the same searched region.

    ``spectrum`` (a :class:`RefSpectrum` of this same ``ref``) skips re-transforming
    the reference; the result is identical.
    """
    n = sig.shape[0] + ref.shape[0]
    nfft = 1 << (int(n - 1).bit_length())  # next power of two >= n

    if spectrum is None:
        spectrum = RefSpectrum(ref)
    elif spectrum.ref is not ref:
        raise ValueError("spectrum was computed for a different reference")
    # conj(REF) * SIG in that operand order: float32 complex products round
    # differently when swapped (FMA), and this order matches the uncached form.
    R = np.multiply(spectrum.conj_rfft(nfft), np.fft.rfft(sig, n=nfft))
    denom = np.abs(R)
    denom[denom < 1e-12] = 1e-12
    R /= denom  # PHAT weighting

    cc = np.fft.irfft(R, n=nfft)
    # cc[k] peaks at k ≡ -p (mod nfft), where p is sig's start position in ref.
    # Valid positions span [-(len(sig)-1), len(ref)-1], which fits in nfft without
    # ambiguity — so reorder by p directly. (Folding to ±nfft/2 instead wraps any
    # p > nfft/2 negative: a clip starting late in a long reference gets lost.)
    neg = nfft - ref.shape[0]  # index j <-> position p = j - neg
    cc = np.roll(cc[::-1], neg + 1)  # cc[(neg - j) % nfft], without an index array
    mag = np.abs(cc)

    # Valid positions p in [-(len(sig)-1), len(ref)-1] <-> indices [lo, hi).
    lo, hi = neg - (sig.shape[0] - 1), nfft
    if max_lag_s is not None:
        lim = int(round(max_lag_s * fs))
        lo, hi = max(lo, neg - lim), min(hi, neg + lim + 1)
    if hi <= lo:  # max_lag_s excludes every valid lag
        return OffsetEstimate(lag_s=0.0, confidence=0.0, peak_ratio=1.0)
    region = mag[lo:hi]

    peak = lo + int(np.argmax(region))
    # Parabolic interpolation for sub-sample precision.
    delta = _parabolic_offset(mag, peak)
    # +lag_s means "sig begins lag_s seconds into ref" (offset convention).
    lag_s = float((peak - neg + delta) / fs)

    median = float(np.median(region))
    confidence = float(mag[peak] / median) if median > 0 else 0.0

    # Strongest competitor outside +-exclude_s of the peak, within the same region.
    ex = int(round(exclude_s * fs))
    rival = region.copy()
    rival[max(0, peak - ex - lo): max(0, peak + ex + 1 - lo)] = 0.0
    second = float(rival.max()) if rival.size else 0.0
    peak_ratio = float(mag[peak] / second) if second > 0 else 1.0
    return OffsetEstimate(lag_s=lag_s, confidence=confidence, peak_ratio=peak_ratio)


def _parabolic_offset(y: np.ndarray, i: int) -> float:
    """Sub-sample peak offset from a 3-point parabola around index ``i``."""
    if i <= 0 or i >= len(y) - 1:
        return 0.0
    a, b, c = y[i - 1], y[i], y[i + 1]
    denom = a - 2 * b + c
    if abs(denom) < 1e-12:
        return 0.0
    return 0.5 * (a - c) / denom


@dataclass
class DriftFit:
    offset_s: float  # intercept a in offset(t) = a + b*t
    drift_ppm: float  # slope b, in parts-per-million
    residual_ms: float  # RMS fit residual, a QC number
    ok: bool  # False => |drift| implausible, fall back to offset-only


def fit_drift(window_times_s: np.ndarray, offsets_s: np.ndarray) -> DriftFit:
    """Linear-fit per-window offsets to recover clock drift.

    ``offset(t) = a + b*t``; ``b`` is the rate error. Rejects |b| > MAX_ABS_DRIFT_PPM as a
    fit failure (consumer crystals rarely exceed this) and falls back to a
    constant offset = the median.
    """
    t = np.asarray(window_times_s, dtype=float)
    o = np.asarray(offsets_s, dtype=float)
    if t.size < 2:
        return DriftFit(offset_s=float(o[0]) if o.size else 0.0,
                        drift_ppm=0.0, residual_ms=0.0, ok=True)

    b, a = np.polyfit(t, o, 1)  # slope, intercept
    resid = o - (a + b * t)
    residual_ms = float(np.sqrt(np.mean(resid**2)) * 1000.0)
    drift_ppm = float(b * 1e6)

    if abs(drift_ppm) > MAX_ABS_DRIFT_PPM:
        return DriftFit(offset_s=float(np.median(o)), drift_ppm=0.0,
                        residual_ms=residual_ms, ok=False)
    return DriftFit(offset_s=float(a), drift_ppm=drift_ppm,
                    residual_ms=residual_ms, ok=True)
