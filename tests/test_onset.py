"""Onset-envelope tests: timing, length, gain invariance."""

import numpy as np

from drum_processing.onset import DEFAULT_HOP, DEFAULT_NFFT, onset_envelope

from ._synth import FS, burst


def _clicks(times_s, n_s: float = 10.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(int(n_s * FS), np.float32)
    b = burst(rng)
    for t in times_s:
        i = int(t * FS)
        x[i:i + b.size] += b
    return x


def _peaks(env: np.ndarray, n: int) -> np.ndarray:
    """Indices of the ``n`` largest local maxima, in time order."""
    local = np.flatnonzero((env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:])) + 1
    return np.sort(local[np.argsort(env[local])[::-1][:n]])


def test_peaks_track_clicks_within_one_bin():
    """Every click shows up as a peak at the same latency (+-1 bin).

    The latency is constant (frame ``i`` starts at sample ``i*hop``, and a hit
    registers as it enters the Hann window), so it cancels between camera and
    studio envelopes; only its consistency matters.
    """
    times = np.sort(np.random.default_rng(1).uniform(0.3, 9.5, 20))
    times = times[np.diff(times, prepend=-1) > 0.15]  # keep hits resolvable
    env, efs = onset_envelope(_clicks(times), FS)
    pk = _peaks(env, times.size)
    lat = pk - times * efs
    assert abs(np.median(lat)) <= DEFAULT_NFFT / DEFAULT_HOP
    assert np.all(np.abs(lat - np.median(lat)) <= 1.0)


def test_expected_length_and_rate():
    x = _clicks([1.0, 2.0], n_s=3.0)
    env, efs = onset_envelope(x, FS)
    assert efs == FS / DEFAULT_HOP
    assert env.size == 1 + (x.size - DEFAULT_NFFT) // DEFAULT_HOP


def test_shorter_than_one_frame_is_empty():
    env, _ = onset_envelope(np.zeros(DEFAULT_NFFT - 1, np.float32), FS)
    assert env.size == 0


def test_gain_invariance():
    """Flux is linear in amplitude and the mean is removed, so a constant gain
    only scales the envelope — and PHAT correlation ignores scale entirely."""
    x = _clicks(np.arange(0.5, 9.5, 0.37))
    env1, _ = onset_envelope(x, FS)
    env2, _ = onset_envelope(x * 0.05, FS)
    np.testing.assert_allclose(env2, env1 * 0.05, rtol=1e-3, atol=1e-4 * np.abs(env1).max())


def test_chunking_does_not_change_the_result():
    x = _clicks(np.arange(0.5, 9.5, 0.37))
    env1, _ = onset_envelope(x, FS)
    env2, _ = onset_envelope(x, FS, chunk_frames=37)
    np.testing.assert_allclose(env1, env2, rtol=1e-5, atol=1e-5 * np.abs(env1).max())
