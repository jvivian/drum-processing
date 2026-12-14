"""Synthetic drum-like audio for sync tests (deterministic, seeded).

A "performance" is a random click train convolved with short decaying noise
bursts — onset timing is all the sync stage relies on. The camera path is the
same performance read through a different clock (drift), plus noise.
"""

from __future__ import annotations

import numpy as np

FS = 16000


def burst(rng: np.random.Generator, fs: int = FS, dur_s: float = 0.06) -> np.ndarray:
    """A short noise burst with an exponential decay (a drum hit)."""
    n = int(dur_s * fs)
    return (rng.standard_normal(n) * np.exp(-np.arange(n) / (0.012 * fs))).astype(np.float32)


def click_times(rng: np.random.Generator, dur_s: float, *, mean_ioi_s: float = 0.25,
                gaps: list[tuple[float, float]] | None = None) -> np.ndarray:
    """Random onset times over ``[0, dur_s)``, none inside any ``gaps`` span."""
    times = np.cumsum(rng.uniform(0.4, 1.6, int(dur_s / mean_ioi_s * 1.5)) * mean_ioi_s)
    times = times[times < dur_s - 0.1]
    for lo, hi in gaps or []:
        times = times[(times < lo) | (times >= hi)]
    return times


def performance(rng: np.random.Generator, dur_s: float, fs: int = FS,
                gaps: list[tuple[float, float]] | None = None) -> np.ndarray:
    """Click train convolved with a decaying noise burst, at ``fs``."""
    x = np.zeros(int(dur_s * fs), dtype=np.float32)
    times = click_times(rng, dur_s, gaps=gaps)
    idx = (times * fs).astype(int)
    x[idx] = rng.uniform(0.3, 1.0, idx.size).astype(np.float32)
    return np.convolve(x, burst(rng, fs), mode="full")[: x.size].astype(np.float32)


def camera(ref: np.ndarray, rng: np.random.Generator, *, offset_s: float, dur_s: float,
           drift_ppm: float = 0.0, snr_db: float = 10.0, fs: int = FS) -> np.ndarray:
    """What a camera recording ``ref`` would capture.

    Clip sample at clip time ``t`` holds the audio at ``offset_s + (1 + b) t``
    (``b = drift_ppm / 1e6``) — the mapping ``SyncResult.audio_time`` encodes.
    Audio outside the reference is silence; white noise is added at ``snr_db``.
    """
    t = np.arange(int(dur_s * fs)) / fs
    pos = (offset_s + (1.0 + drift_ppm / 1e6) * t) * fs
    clip = np.interp(pos, np.arange(ref.size), ref, left=0.0, right=0.0).astype(np.float32)
    # A crude room: smear by a short random reflection tail.
    room = np.zeros(int(0.02 * fs), np.float32)
    room[0] = 1.0
    room[rng.integers(1, room.size, 6)] = rng.uniform(0.1, 0.4, 6)
    clip = np.convolve(clip, room, mode="full")[: clip.size]
    p = float(np.mean(clip**2)) or 1e-6
    clip += rng.standard_normal(clip.size).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))
    return clip.astype(np.float32)


def voice_band_am(rng: np.random.Generator, n: int, fs: int = FS) -> np.ndarray:
    """Speech-like interference: 300-3000 Hz noise, amplitude-modulated at ~4 Hz."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    spec[(f < 300) | (f > 3000)] = 0
    x = np.fft.irfft(spec, n)
    t = np.arange(n) / fs
    env = np.clip(np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 2 * np.pi))
                  + 0.5 * np.sin(2 * np.pi * 1.3 * t), 0, None)
    return (x * env).astype(np.float32)
