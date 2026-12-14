"""Manifest and config round-trip / persistence tests."""

from pathlib import Path

import pytest

from drum_processing.config import Config
from drum_processing.manifest import Clip, Manifest, SyncResult, Take


def test_manifest_roundtrip(tmp_path: Path):
    m = Manifest(session_dir=str(tmp_path))
    m.clips.append(Clip(
        name="DJI_0001.MP4", src_path="DJI_0001.MP4", duration_s=100.0,
        video_codec="hevc", width=1920, height=1080, fps=59.94, avg_fps=59.94,
        is_vfr=False, audio_codec="aac", audio_sample_rate=48000,
    ))
    m.sync.append(SyncResult(clip="DJI_0001.MP4", offset_s=12.5, drift_ppm=-40.0,
                             confidence=42.0, status="ok"))
    m.takes.append(Take(index=1, clip="DJI_0001.MP4", start_s=1.0, end_s=30.0, starred=True))
    m.mark_done("ingest")
    m.save(tmp_path)

    loaded = Manifest.load(tmp_path)
    assert loaded.clips[0].video_codec == "hevc"
    assert loaded.sync_for("DJI_0001.MP4").offset_s == 12.5
    assert loaded.clip("DJI_0001.MP4").width == 1920
    assert loaded.takes[0].starred is True
    assert loaded.takes[0].duration_s == 29.0
    assert "ingest" in loaded.stages_done


def test_mark_done_is_idempotent(tmp_path: Path):
    m = Manifest(session_dir=str(tmp_path))
    m.mark_done("sync")
    m.mark_done("sync")
    assert m.stages_done.count("sync") == 1


def test_config_defaults_and_load(tmp_path: Path):
    cfg = Config.load(tmp_path)  # no toml => defaults
    assert cfg.mix.target_lufs == -14.0
    assert {s.match for s in cfg.mix.stems} == {"STL", "STR", "Addictive Drums"}

    (tmp_path / "drumprep.toml").write_text(
        "[mix]\ntarget_lufs = -16.0\n[takes]\nmin_take_s = 30.0\n"
    )
    cfg2 = Config.load(tmp_path)
    assert cfg2.mix.target_lufs == -16.0
    assert cfg2.takes.min_take_s == 30.0


OLD_SYNC_JSON = """{
  "schema_version": 1, "session_dir": "/x", "stages_done": ["ingest", "sync"],
  "clips": [], "stems": [],
  "sync": [
    {"clip": "DJI_1_0001_D.MP4", "offset_s": 20.383, "drift_ppm": -192.0,
     "confidence": 48.8, "residual_ms": 2.0, "status": "ok"},
    {"clip": "DJI_1_0002_D.MP4", "offset_s": 0.0, "drift_ppm": 0.0,
     "confidence": 39.2, "residual_ms": 0.0, "status": "no_match"}
  ]
}"""


def test_old_manifest_loads_unchanged(tmp_path: Path):
    """drumprep.json written before consensus sync has none of the new fields."""
    (tmp_path / "drumprep.json").write_text(OLD_SYNC_JSON)
    m = Manifest.load(tmp_path)
    ok, miss = m.sync
    assert ok.offset_s == 20.383 and ok.is_usable
    assert ok.method == "consensus" and ok.windows == [] and ok.n_windows == 0
    assert ok.has_estimate
    assert not miss.has_estimate  # an old no_match's 0.0 is a placeholder


def test_sync_windows_round_trip(tmp_path: Path):
    from drum_processing.manifest import SyncWindow

    m = Manifest(session_dir=str(tmp_path))
    m.sync.append(SyncResult(
        clip="c", offset_s=-54.98, drift_ppm=-190.0, status="ok", peak_ratio=4.7,
        n_windows=2, n_inliers=1, method="consensus",
        windows=[SyncWindow(t_s=30.0, offset_s=-54.986, confidence=18.2,
                            peak_ratio=4.7, inlier=True),
                 SyncWindow(t_s=60.0, offset_s=812.0, confidence=9.0,
                            peak_ratio=1.1, inlier=False)]))
    m.save(tmp_path)
    assert Manifest.load(tmp_path).sync == m.sync


@pytest.mark.parametrize("status,usable", [
    ("ok", True), ("low_confidence", False), ("no_match", False),
    ("skip", False), ("pending", False),
])
def test_only_ok_is_usable(status, usable):
    """low_confidence used to render unchecked; now it must be accepted first."""
    assert SyncResult(clip="c", status=status, offset_s=5.0).is_usable is usable


def test_old_sync_config_still_loads(tmp_path: Path):
    """Deprecated keys are accepted so an existing drumprep.toml keeps working."""
    (tmp_path / "drumprep.toml").write_text(
        "[sync]\nmin_confidence = 20.0\ninlier_tol_s = 0.5\nwindow_s = 45.0\n")
    cfg = Config.load(tmp_path)
    assert cfg.sync.window_s == 45.0
    assert cfg.sync.min_confidence == 20.0
    assert cfg.sync.consensus_tol_s == 0.05 and cfg.sync.refine is True
