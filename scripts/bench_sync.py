"""Benchmark clip sync on real sessions — read-only, decodes in memory.

    python scripts/bench_sync.py /mnt/e/Music-Videos/12-12 [more session dirs...]

For each session, builds the correlation reference and each clip's camera audio
exactly as the tool does (ffmpeg: stems summed with ``amix=normalize=0``, mono,
16 kHz, 16-bit PCM — the format ``work/ref_mix.wav`` and the scratch WAVs hold),
but pipes it to memory instead of writing ``work/``. Runs ``onset_envelope`` +
``sync_clip`` per clip and the same session drift-prior post-pass as
``stages.sync.run`` (``apply_drift_prior``), plus a negative control against the
time-reversed reference, which must come back ``no_match``.

Nothing is written to the session directory.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drum_processing.config import Config  # noqa: E402
from drum_processing.media import probe  # noqa: E402
from drum_processing.onset import onset_envelope  # noqa: E402
from drum_processing.stages.ingest import discover  # noqa: E402
from drum_processing.stages.reference import CORRELATION_FS  # noqa: E402
from drum_processing.stages.sync import apply_drift_prior, sync_clip  # noqa: E402


def _pcm(args: list[str]) -> np.ndarray:
    """Run ffmpeg with ``args`` (inputs + filters) and read s16 mono PCM from stdout."""
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", *args,
           "-ac", "1", "-ar", str(CORRELATION_FS), "-f", "s16le", "-acodec", "pcm_s16le",
           "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{proc.stderr.decode()[-2000:]}")
    # soundfile reads 16-bit WAV as float32 by dividing by 32768; match it.
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


def reference_audio(stems: list[Path]) -> np.ndarray:
    """Same recipe as ``stages.reference.ensure_reference``."""
    args: list[str] = []
    for s in stems:
        args += ["-i", str(s)]
    if len(stems) > 1:
        args += ["-filter_complex", f"amix=inputs={len(stems)}:normalize=0[a]",
                 "-map", "[a]"]
    return _pcm(args)


def clip_audio(clip: Path) -> np.ndarray:
    """Same recipe as ``media.decode_mono`` (used by ``stages.scratch``)."""
    return _pcm(["-i", str(clip), "-vn"])


HEADER = (f"{'session':<8} {'clip':<6} {'dur':>7} {'status':<15} {'method':<9} "
          f"{'offset_s':>10} {'drift':>7} {'prior':>5} {'resid':>6} {'agree':>7} {'ratio':>6} "
          f"{'conf':>6} | {'null':<15} {'null_max_ratio':>14}")


def _max_ratio(res) -> float:
    return max([w.peak_ratio for w in res.windows] + [res.peak_ratio])


def bench(session_dir: Path) -> list[str]:
    cfg = Config.load(session_dir)  # read-only, as the tool does
    hop, nfft = cfg.sync.env_hop, cfg.sync.env_nfft
    clips, stems = discover(session_dir)
    t0 = time.monotonic()
    ref = reference_audio(stems)
    ref_env, efs = onset_envelope(ref, CORRELATION_FS, hop, nfft)
    null_env, _ = onset_envelope(ref[::-1].copy(), CORRELATION_FS, hop, nfft)
    del ref
    print(f"# {session_dir}: {len(stems)} stems, ref {ref_env.size / efs:.1f} s "
          f"({time.monotonic() - t0:.0f} s to decode)", file=sys.stderr, flush=True)

    rows = []
    for clip in clips:
        t1 = time.monotonic()
        dur = probe(clip).duration_s  # what ingest records as Clip.duration_s
        clip_env, _ = onset_envelope(clip_audio(clip), CORRELATION_FS, hop, nfft)
        res = sync_clip(clip_env, ref_env, efs, dur, clip.name, cfg)
        null = sync_clip(clip_env, null_env, efs, dur, clip.name, cfg)
        rows.append((clip, dur, res, null))
        print(f"#   {clip.name}: {time.monotonic() - t1:.0f} s", file=sys.stderr, flush=True)

    # The session post-pass needs every clip's result, as in stages.sync.run.
    results = [r for _, _, r, _ in rows]
    apply_drift_prior(results, cfg.sync)
    lines = []
    for (clip, dur, _, null), res in zip(rows, results, strict=True):
        short = clip.stem.split("_")[-2] if clip.stem.count("_") >= 2 else clip.stem
        line = (f"{session_dir.name:<8} {short:<6} {dur:7.1f} {res.status:<15} "
                f"{res.method:<9} {res.offset_s:10.3f} {res.drift_ppm:+7.1f} "
                f"{'yes' if res.drift_from_prior else '':>5} "
                f"{res.residual_ms:6.2f} {f'{res.n_inliers}/{res.n_windows}':>7} "
                f"{res.peak_ratio:6.2f} {res.confidence:6.1f} | {null.status:<15} "
                f"{_max_ratio(null):14.2f}")
        lines.append(line)
        print(line, flush=True)
    return lines


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    print(HEADER, flush=True)
    for d in argv:
        bench(Path(d).expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
