"""Review screens share the project's status vocabulary and table style."""

import io

import pytest
from rich.console import Console

from drum_processing.manifest import Clip, Manifest, SyncResult, Take
from drum_processing.tui import review_sync, review_takes, theme


@pytest.fixture
def console():
    return Console(file=io.StringIO(), width=100, theme=theme.THEME, highlight=False)


@pytest.fixture
def manifest():
    m = Manifest(session_dir=".")
    m.clips.append(Clip(name="DJI_20261011152550_0012_D.MP4", src_path="x",
                        duration_s=598.0, video_codec="hevc", width=1920,
                        height=1080, fps=100.0, avg_fps=100.0, is_vfr=False))
    m.takes.append(Take(index=1, clip="DJI_20261011152550_0012_D.MP4",
                        start_s=88.0, end_s=256.0, starred=True))
    m.takes.append(Take(index=2, clip="DJI_20261011152550_0012_D.MP4",
                        start_s=300.0, end_s=400.0, dropped=True))
    return m


@pytest.mark.parametrize("status", sorted(theme.STATUS))
def test_sync_review_handles_every_status(console, manifest, status):
    """`sync` and the review screen kept separate status maps, and the sync one
    was missing `skip`/`pending` — so skipping a clip in review then re-running
    sync raised KeyError."""
    manifest.sync.append(SyncResult(clip="DJI_20261011152550_0012_D.MP4",
                                    status=status))
    table = review_sync.build_table(console, manifest)
    assert table.row_count == 1


def test_take_review_excludes_dropped(console, manifest):
    assert review_takes.build_table(console, manifest).row_count == 1


def test_review_tables_use_the_shared_style(console, manifest):
    import rich.box as box

    manifest.sync.append(SyncResult(clip="DJI_20261011152550_0012_D.MP4", status="ok"))
    for table in (review_sync.build_table(console, manifest),
                  review_takes.build_table(console, manifest)):
        assert table.box is box.SIMPLE_HEAD
        assert table.show_edge is False


def test_star_glyph_is_single_width():
    """The star doubles as a menu choice label, so the two must stay in step."""
    from rich.cells import cell_len

    assert cell_len(review_takes.STAR) == 1
    assert review_takes.STAR in review_takes.TOGGLE_STAR


@pytest.mark.parametrize("status", ["ok", "low_confidence", "no_match", "skip"])
def test_sync_review_shows_candidate_and_agreement(console, manifest, status):
    manifest.sync.append(SyncResult(clip="DJI_20261011152550_0012_D.MP4",
                                    offset_s=-54.976, status=status, n_windows=43,
                                    n_inliers=37, peak_ratio=4.68))
    console.print(review_sync.build_table(console, manifest))
    out = console.file.getvalue()
    assert "-54.976s" in out and "37/43" in out


def test_review_decisions_are_manual():
    res = SyncResult(clip="c", offset_s=3.0, status="low_confidence", n_windows=5)
    review_sync._set_manual(res, 3.25)
    assert (res.offset_s, res.status, res.method) == (3.25, "ok", "manual")
    assert res.is_usable


# ---- driving the review loop ---------------------------------------------------

class _Answer:
    def __init__(self, value):
        self.value = value

    def ask(self):
        return self.value


@pytest.fixture
def scripted(monkeypatch):
    """Replace questionary with a queue of answers, recording confirm prompts."""
    import questionary

    answers: list = []
    confirms: list[str] = []

    def pop(*a, **kw):
        return _Answer(answers.pop(0))

    def confirm(message, **kw):
        confirms.append(message)
        return _Answer(answers.pop(0))

    monkeypatch.setattr(questionary, "select", pop)
    monkeypatch.setattr(questionary, "text", pop)
    monkeypatch.setattr(questionary, "confirm", confirm)
    return answers, confirms


def _review(console, manifest, tmp_path):
    from drum_processing.config import Config

    review_sync.review(tmp_path, manifest, Config(), console)
    return console.file.getvalue()


def test_done_warns_about_clips_left_out(console, manifest, tmp_path, scripted):
    """Leaving review used to be "accept all", which silently left
    low_confidence clips out of the render."""
    answers, _ = scripted
    manifest.sync.append(SyncResult(clip="DJI_20261011152550_0012_D.MP4",
                                    status="low_confidence", n_windows=5))
    answers += [review_sync.DONE]
    out = _review(console, manifest, tmp_path)
    assert "accept all" not in review_sync.ACTIONS
    assert "1 clip excluded from takes/render" in out


def test_accepting_a_no_match_guess_needs_confirmation(console, manifest, tmp_path,
                                                       scripted):
    answers, confirms = scripted
    res = SyncResult(clip="DJI_20261011152550_0012_D.MP4", offset_s=812.0,
                     status="no_match", n_windows=43, n_inliers=0)
    manifest.sync.append(res)
    answers += ["accept candidate", 0, False, review_sync.DONE]
    _review(console, manifest, tmp_path)
    assert len(confirms) == 1 and "Preview it first" in confirms[0]
    assert res.status == "no_match"  # declined

    answers += ["accept candidate", 0, True, review_sync.DONE]
    _review(console, manifest, tmp_path)
    assert (res.status, res.method) == ("ok", "manual")


def test_accepting_a_low_confidence_candidate_needs_no_confirmation(
        console, manifest, tmp_path, scripted):
    answers, confirms = scripted
    res = SyncResult(clip="DJI_20261011152550_0012_D.MP4", offset_s=5.0,
                     status="low_confidence", n_windows=4, n_inliers=2)
    manifest.sync.append(res)
    answers += ["accept candidate", 0, review_sync.DONE]
    _review(console, manifest, tmp_path)
    assert confirms == [] and res.status == "ok"


def test_reestimate_clears_a_review_decision(console, manifest, tmp_path, scripted):
    from drum_processing.stages.sync import _keep_on_rerun

    answers, _ = scripted
    res = SyncResult(clip="DJI_20261011152550_0012_D.MP4", offset_s=5.0,
                     status="ok", method="manual")
    manifest.sync.append(res)
    assert _keep_on_rerun(res)
    answers += ["re-estimate a clip", 0, review_sync.DONE]
    _review(console, manifest, tmp_path)
    assert not _keep_on_rerun(res) and res.status == "pending"


def test_take_review_marks_takes_held_for_sync_review(console, manifest):
    manifest.sync.append(SyncResult(clip="DJI_20261011152550_0012_D.MP4",
                                    status="no_match"))
    console.print(review_takes.build_table(console, manifest))
    assert "needs sync review" in console.file.getvalue()
    manifest.sync[0].status = "ok"
    console.file.truncate(0)
    console.print(review_takes.build_table(console, manifest))
    assert "needs sync review" not in console.file.getvalue()
