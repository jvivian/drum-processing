"""Stage 4 — interactive sync review with an A/B preview clip.

The preview writes a 10 s MP4 at the loudest moment of the overlap with the audio
hard-panned: camera left, studio right. In sync it sounds like one drummer; out of
sync it flams. Fastest possible verification.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import questionary
import soundfile as sf
from rich.console import Console
from rich.table import Table
from rich.text import Text

from ..config import Config
from ..manifest import Manifest, SyncResult
from ..media import run
from ..stages.reference import CORRELATION_FS, REF_REL
from ..stages.report import agree_text, drift_text, exclusion_warning, offset_text
from ..stages.scratch import scratch_path
from . import chrome, theme
from .timeline import clip_short

PREVIEW_S = 10.0


def _loudest_overlap_start(scratch: np.ndarray, fs: float, res: SyncResult,
                           clip_dur: float, ref_dur: float) -> float:
    """Clip time of the loudest PREVIEW_S window that also lands inside the audio."""
    win = int(PREVIEW_S * fs)
    if scratch.size <= win:
        return 0.0
    # Overlap in clip time: 0 <= offset + t <= ref_dur, and window fits in the clip.
    t_lo = max(0.0, -res.offset_s)
    t_hi = min(clip_dur - PREVIEW_S, ref_dur - PREVIEW_S - res.offset_s)
    if t_hi <= t_lo:
        return max(0.0, min(clip_dur - PREVIEW_S, t_lo))
    step = max(1, win // 2)
    best_t, best_rms = t_lo, -1.0
    t = t_lo
    while t <= t_hi:
        i = int(t * fs)
        seg = scratch[i:i + win]
        rms = float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0
        if rms > best_rms:
            best_rms, best_t = rms, t
        t += step / fs
    return best_t


def build_preview(session_dir: Path, manifest: Manifest, res: SyncResult) -> Path:
    session_dir = Path(session_dir)
    clip = manifest.clip(res.clip)
    assert clip is not None
    ref_path = session_dir / REF_REL
    scratch = sf.read(str(scratch_path(session_dir, clip)), dtype="float32")[0]
    ref_info = sf.info(str(ref_path))
    cam_t = _loudest_overlap_start(scratch, CORRELATION_FS, res, clip.duration_s,
                                   ref_info.frames / ref_info.samplerate)
    std_t = max(0.0, res.offset_s + cam_t)

    out = session_dir / "work" / f"preview_{Path(clip.name).stem}.mp4"
    args = [
        "-ss", f"{cam_t}", "-i", str(session_dir / clip.src_path),
        "-ss", f"{std_t}", "-i", str(ref_path),
        "-t", f"{PREVIEW_S}",
        "-filter_complex",
        "[0:a]aresample=48000,pan=mono|c0=c0[l];"
        "[1:a]aresample=48000,pan=mono|c0=c0[r];"
        "[l][r]join=inputs=2:channel_layout=stereo[a];"
        "[0:v:0]scale=640:-2,hue=s=0[v]",
        "-map", "[v]", "-map", "[a]", "-shortest",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
        "-c:a", "aac", str(out),
    ]
    run(args)
    return out


def build_table(console: Console, manifest: Manifest) -> Table:
    """The review table. Returns rather than prints, so it can be tested.

    Every status shows its candidate offset and how many windows agree on it:
    a ``no_match`` with 2 agreeing windows is worth a preview, one with 0 is not.
    """
    t = chrome.table(
        chrome.c_num("#"), chrome.c_name("clip"), chrome.c_time("offset"),
        chrome.c_num("drift"), chrome.c_num("agree"), chrome.c_num("ratio"),
        chrome.c_text("status"),
    )
    for i, r in enumerate(manifest.sync):
        status = theme.status_text(console, r.status, label=True)
        if r.method == "manual":
            status.append(" (manual)", style="faint")
        t.add_row(str(i), clip_short(r.clip),
                  offset_text(r, f"{r.offset_s:.3f}s"),
                  drift_text(r) if r.has_estimate and r.drift_ppm else "—",
                  agree_text(r),
                  f"{r.peak_ratio:.1f}" if r.n_windows else "—",
                  status)
    return t


def _set_manual(res: SyncResult, offset_s: float) -> None:
    """A human decided this offset: it is ``ok``, and sync re-runs keep it."""
    res.offset_s = offset_s
    res.status = "ok"
    res.method = "manual"


def _reestimate(res: SyncResult) -> None:
    """Drop a review decision so the next ``drumprep sync`` recomputes the clip.

    Recomputing here would need the reference envelope (a full decode of the
    session's stems), so it is deferred to the sync stage, which already does that.
    """
    res.status = "pending"
    res.method = "consensus"


def accept_warning(res: SyncResult) -> str | None:
    """The confirmation an unsupported candidate needs before it is accepted.

    A ``no_match`` offset is a best guess that nothing corroborated (often a
    single window's peak), so accepting it blind is how a clip ends up rendered
    against the wrong music.
    """
    if res.status != "no_match":
        return None
    return (f"{clip_short(res.clip)} is a no-match guess (agree {agree_text(res)}). "
            "Preview it first. Accept anyway?")


DONE = "done (only ok clips are used)"
ACTIONS = [DONE, "preview a clip", "accept candidate", "nudge a clip",
           "set absolute offset", "skip a clip", "re-estimate a clip", "quit"]


def review(session_dir: Path, manifest: Manifest, config: Config, console: Console) -> None:
    session_dir = Path(session_dir)
    style = theme.questionary_style(console)
    qmark = theme.glyphs(console)["step"]
    while True:
        chrome.section(console, "sync review", build_table(console, manifest))
        chrome.blank(console)
        action = questionary.select(
            "Sync review", choices=ACTIONS, style=style, qmark=qmark,
        ).ask()
        if action in (None, DONE):
            break
        if action == "quit":
            raise SystemExit(0)

        idx = questionary.select(
            "Which clip?",
            choices=[questionary.Choice(f"{i}: {r.clip}", value=i)
                     for i, r in enumerate(manifest.sync)],
            style=style, qmark=qmark,
        ).ask()
        if idx is None:
            continue
        res = manifest.sync[idx]

        if action == "preview a clip":
            with console.status(Text("building A/B preview…", style="muted")):
                path = build_preview(session_dir, manifest, res)
            chrome.write(console, Text.assemble(("preview  ", "label"),
                                                (str(path), "path")))
            chrome.write(console, Text("camera=L, studio=R — a flam means out of sync",
                                       style="faint"))
        elif action == "accept candidate":
            if not res.has_estimate:
                chrome.write(console, Text("No candidate offset for this clip.",
                                           style="error"))
                continue
            warning = accept_warning(res)
            if warning and not questionary.confirm(warning, default=False, style=style,
                                                   qmark=qmark).ask():
                continue
            _set_manual(res, res.offset_s)
            manifest.save(session_dir)
            chrome.write(console, Text.assemble(
                ("accepted  ", "label"), (clip_short(res.clip), "value"),
                ("  → offset ", "label"), (f"{res.offset_s:.3f}s", "metric")))
        elif action in ("nudge a clip", "set absolute offset"):
            nudge = action == "nudge a clip"
            prompt, default = (("Offset nudge in ms (+ = clip later in audio):", "0")
                               if nudge else
                               ("Absolute offset in s (audio time at clip 0:00):",
                                f"{res.offset_s:.3f}"))
            value = questionary.text(prompt, default=default, style=style,
                                     qmark=qmark).ask()
            try:
                v = float(value)
            except (TypeError, ValueError):
                chrome.write(console, Text("Not a number.", style="error"))
                continue
            _set_manual(res, res.offset_s + v / 1000.0 if nudge else v)
            manifest.save(session_dir)
            chrome.write(console, Text.assemble(
                ("nudged  " if nudge else "set  ", "label"),
                (clip_short(res.clip), "value"),
                ("  → offset ", "label"), (f"{res.offset_s:.3f}s", "metric")))
        elif action == "skip a clip":
            res.status = "skip"
            manifest.save(session_dir)
        elif action == "re-estimate a clip":
            _reestimate(res)
            manifest.save(session_dir)
            chrome.write(console, Text.assemble(
                (clip_short(res.clip), "value"),
                ("  will be re-estimated by the next `drumprep sync`", "label")))

    manifest.save(session_dir)
    warning = exclusion_warning(manifest)
    if warning:
        chrome.write(console, Text.assemble((f"{theme.GLYPHS['warn']} ", "warn"),
                                            (warning, "value")))
