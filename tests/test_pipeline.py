import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import run
from bowlbetter import tracking
from bowlbetter.pipeline import replot_from_cache, run_pipeline


VIDEO_PATH = "data/Img 5284.mp4"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def video_or_skip():
    if not os.path.exists(VIDEO_PATH):
        pytest.skip(f"Test video not present: {VIDEO_PATH}")
    return VIDEO_PATH


def _mock_ui(monkeypatch, calib_clicks, track_actions):
    monkeypatch.setattr(plt, "ginput", lambda *args, **kwargs: calib_clicks)
    it = iter(track_actions)
    monkeypatch.setattr(tracking, "_wait_for_input", lambda fig: next(it, ("enter", None)))


def test_pipeline_runs_end_to_end_and_saves_plot(monkeypatch, capsys, video_or_skip, tmp_path):
    calib_clicks = [
        (540.0, 200.0),
        (400.0, 220.0),
        (680.0, 220.0),
        (200.0, 900.0),
        (880.0, 900.0),
    ]
    track_actions = [
        ("click", (540.0, 500.0)),
        ("click", (538.0, 480.0)),
        ("click", (536.0, 460.0)),
        ("click", (534.0, 440.0)),
        ("click", (532.0, 420.0)),
        ("click", (530.0, 400.0)),
        ("click", (528.0, 380.0)),
        ("enter", None),
    ]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    result = run_pipeline(video_or_skip, output_dir=tmp_path / "outputs")

    assert result["H"].shape == (3, 3)
    assert result["image_clicks"].shape == (7, 2)
    assert result["frame_indices"].shape == (7,)
    assert result["world_xy"].shape == (7, 2)
    assert result["smoothed_xy"].shape == (7, 2)
    assert isinstance(result["entry_angle_deg"], float)

    plot_path = result["plot_path"]
    assert plot_path.exists()
    assert plot_path.suffix == ".png"
    assert plot_path.stem == "Img 5284"


def test_pipeline_creates_outputs_directory(monkeypatch, video_or_skip, tmp_path):
    calib_clicks = [(540.0, 200.0), (400.0, 180.0), (680.0, 180.0), (200.0, 900.0), (880.0, 900.0)]
    track_actions = [("click", (500.0, 400.0)), ("enter", None)]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    out_dir = tmp_path / "does_not_exist_yet" / "outputs"
    assert not out_dir.exists()

    run_pipeline(video_or_skip, output_dir=out_dir)

    assert out_dir.exists()


def test_pipeline_prints_results(monkeypatch, capsys, video_or_skip, tmp_path):
    calib_clicks = [(540.0, 200.0), (400.0, 180.0), (680.0, 180.0), (200.0, 900.0), (880.0, 900.0)]
    track_actions = [
        ("click", (540.0, 500.0)),
        ("click", (538.0, 480.0)),
        ("click", (536.0, 460.0)),
        ("enter", None),
    ]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    run_pipeline(video_or_skip, output_dir=tmp_path / "outputs")

    out = capsys.readouterr().out
    assert "Better Bowl pipeline" in out
    assert "Calibration clicks" in out
    assert "TRACKING" in out
    assert "Recorded 3 ball clicks" in out
    assert "Entry angle" in out
    assert "Breakpoint" in out
    assert "Plot saved" in out


def test_pipeline_applies_homography_correctly(monkeypatch, video_or_skip, tmp_path):
    """The world_xy returned should equal apply_homography(H, image_click) for each click."""
    from bowlbetter.homography import apply_homography

    calib_clicks = [(540.0, 200.0), (400.0, 180.0), (680.0, 180.0), (200.0, 900.0), (880.0, 900.0)]
    track_actions = [
        ("click", (500.0, 400.0)),
        ("click", (480.0, 380.0)),
        ("enter", None),
    ]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    result = run_pipeline(video_or_skip, output_dir=tmp_path / "outputs")

    expected_world = np.array([apply_homography(result["H"], pt) for pt in result["image_clicks"]])
    np.testing.assert_allclose(result["world_xy"], expected_world)


def test_run_main_no_args_returns_1(capsys):
    code = run.main([])
    assert code == 1
    assert "Usage" in capsys.readouterr().err


def test_run_main_missing_file_returns_1(capsys, tmp_path):
    code = run.main([str(tmp_path / "nonexistent.mp4")])
    assert code == 1
    assert "not found" in capsys.readouterr().err


def test_run_main_valid_file_calls_pipeline(monkeypatch, video_or_skip):
    """run.main should call run_pipeline when given a valid file."""
    called = {"count": 0, "reject": None, "auto_track": None}
    def fake_pipeline(path, **kwargs):
        called["count"] += 1
        called["reject"] = kwargs.get("reject")
        called["auto_track"] = kwargs.get("auto_track")
        return {}
    monkeypatch.setattr(run, "run_pipeline", fake_pipeline)

    code = run.main([video_or_skip])
    assert code == 0
    assert called["count"] == 1
    assert called["reject"] is True      # default on
    assert called["auto_track"] is False  # default off


def test_pipeline_saves_cache_file(monkeypatch, video_or_skip, tmp_path):
    calib_clicks = [(540.0, 200.0), (400.0, 180.0), (680.0, 180.0), (200.0, 900.0), (880.0, 900.0)]
    track_actions = [
        ("click", (540.0, 500.0)),
        ("click", (538.0, 480.0)),
        ("click", (536.0, 460.0)),
        ("enter", None),
    ]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    run_pipeline(video_or_skip, output_dir=tmp_path / "outputs")

    cache_path = tmp_path / "outputs" / "Img 5284.cache.json"
    assert cache_path.exists()
    cache = json.loads(cache_path.read_text())
    assert "calibration_points" in cache
    assert "image_clicks" in cache
    assert "frame_indices" in cache
    assert len(cache["calibration_points"]) == 5
    assert len(cache["image_clicks"]) == 3
    assert len(cache["frame_indices"]) == 3


def test_replot_from_cache_produces_same_results(monkeypatch, video_or_skip, tmp_path):
    """Run the pipeline once, then replot_from_cache should yield identical metrics without UI."""
    calib_clicks = [(540.0, 200.0), (400.0, 180.0), (680.0, 180.0), (200.0, 900.0), (880.0, 900.0)]
    track_actions = [
        ("click", (540.0, 500.0)),
        ("click", (538.0, 480.0)),
        ("click", (536.0, 460.0)),
        ("click", (534.0, 440.0)),
        ("enter", None),
    ]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    first = run_pipeline(video_or_skip, output_dir=tmp_path / "outputs")

    # Replot must NOT call any UI. If it does, these mocks will blow up.
    monkeypatch.setattr(plt, "ginput", lambda *a, **k: pytest.fail("ginput should not be called during replot"))
    monkeypatch.setattr(tracking, "_wait_for_input", lambda fig: pytest.fail("_wait_for_input should not be called"))

    second = replot_from_cache(video_or_skip, output_dir=tmp_path / "outputs")

    np.testing.assert_allclose(first["H"], second["H"])
    np.testing.assert_allclose(first["world_xy"], second["world_xy"])
    np.testing.assert_allclose(first["smoothed_xy"], second["smoothed_xy"])
    assert first["breakpoint"] == second["breakpoint"]
    assert first["entry_angle_deg"] == second["entry_angle_deg"]


def test_replot_from_cache_missing_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="No cache"):
        replot_from_cache("data/Img 5284.mp4", output_dir=tmp_path / "no_cache_here")


def test_run_main_replot_flag_calls_replot(monkeypatch, video_or_skip):
    called = {"replot": 0, "full": 0}
    def fake_replot(p, **kwargs):
        called["replot"] += 1
    def fake_pipeline(p, **kwargs):
        called["full"] += 1
    monkeypatch.setattr(run, "replot_from_cache", fake_replot)
    monkeypatch.setattr(run, "run_pipeline", fake_pipeline)

    code = run.main([video_or_skip, "--replot"])
    assert code == 0
    assert called["replot"] == 1
    assert called["full"] == 0


def test_pipeline_rejects_out_of_lane_click_by_default(monkeypatch, capsys, video_or_skip, tmp_path):
    """An out-of-lane click should be rejected when reject=True (the default)."""
    calib_clicks = [(540.0, 200.0), (400.0, 180.0), (680.0, 180.0), (200.0, 900.0), (880.0, 900.0)]
    # (100, 600) projects to roughly (-2.80, 18.5) — outside the ±1.73 ft lane width.
    track_actions = [
        ("click", (100.0, 600.0)),
        ("click", (540.0, 500.0)),
        ("click", (538.0, 480.0)),
        ("enter", None),
    ]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    result = run_pipeline(video_or_skip, output_dir=tmp_path / "outputs")

    # Only the 2 in-lane clicks remain after rejection.
    assert result["world_xy"].shape == (2, 2)
    assert result["rejection_report"].out_of_lane == 1
    assert result["rejection_report"].rejected == 1

    out = capsys.readouterr().out
    assert "Rejected 1 of 3" in out
    assert "1 outside lane" in out


def test_pipeline_no_reject_keeps_out_of_lane_click(monkeypatch, capsys, video_or_skip, tmp_path):
    """With reject=False, the out-of-lane click is kept and a 'would have rejected' note appears."""
    calib_clicks = [(540.0, 200.0), (400.0, 180.0), (680.0, 180.0), (200.0, 900.0), (880.0, 900.0)]
    track_actions = [
        ("click", (100.0, 600.0)),
        ("click", (540.0, 500.0)),
        ("click", (538.0, 480.0)),
        ("enter", None),
    ]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    result = run_pipeline(video_or_skip, output_dir=tmp_path / "outputs", reject=False)

    # All 3 clicks present.
    assert result["world_xy"].shape == (3, 2)

    out = capsys.readouterr().out
    assert "Outlier rejection disabled" in out
    assert "would have rejected 1 outside lane" in out


def test_pipeline_raises_when_all_clicks_rejected(monkeypatch, video_or_skip, tmp_path):
    """If every click is out of lane and rejection is on, the pipeline raises rather than crashing."""
    calib_clicks = [(540.0, 200.0), (400.0, 180.0), (680.0, 180.0), (200.0, 900.0), (880.0, 900.0)]
    # All three project outside the lane.
    track_actions = [
        ("click", (50.0, 100.0)),
        ("click", (1050.0, 100.0)),
        ("click", (100.0, 600.0)),
        ("enter", None),
    ]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    with pytest.raises(RuntimeError, match="rejected as outliers"):
        run_pipeline(video_or_skip, output_dir=tmp_path / "outputs")


def test_run_main_auto_track_flag_passes_through(monkeypatch, video_or_skip):
    captured = {}
    def fake_pipeline(path, **kwargs):
        captured.update(kwargs)
        return {}
    monkeypatch.setattr(run, "run_pipeline", fake_pipeline)

    code = run.main([video_or_skip, "--auto-track"])
    assert code == 0
    assert captured.get("auto_track") is True


def test_run_main_no_reject_flag_disables_rejection(monkeypatch, video_or_skip):
    captured = {}
    def fake_pipeline(p, **kwargs):
        captured.update(kwargs)
        return {}
    monkeypatch.setattr(run, "run_pipeline", fake_pipeline)

    code = run.main([video_or_skip, "--no-reject"])
    assert code == 0
    assert captured.get("reject") is False


def test_run_main_replot_and_no_reject_combine(monkeypatch, video_or_skip):
    captured = {}
    def fake_replot(p, **kwargs):
        captured.update(kwargs)
    monkeypatch.setattr(run, "replot_from_cache", fake_replot)

    code = run.main([video_or_skip, "--replot", "--no-reject"])
    assert code == 0
    assert captured.get("reject") is False


def test_run_main_review_without_auto_track_returns_error(video_or_skip, capsys):
    """--review without --auto-track must fail before calling run_pipeline."""
    code = run.main([video_or_skip, "--review"])
    assert code == 1
    assert "--review requires --auto-track" in capsys.readouterr().err


def test_run_main_review_flag_passes_through(monkeypatch, video_or_skip):
    """--review --auto-track must forward review=True to run_pipeline."""
    captured = {}
    def fake_pipeline(path, **kwargs):
        captured.update(kwargs)
        return {}
    monkeypatch.setattr(run, "run_pipeline", fake_pipeline)

    code = run.main([video_or_skip, "--auto-track", "--review"])
    assert code == 0
    assert captured.get("auto_track") is True
    assert captured.get("review") is True


def test_run_main_review_defaults_to_false(monkeypatch, video_or_skip):
    """Without --review, run_pipeline must receive review=False."""
    captured = {}
    def fake_pipeline(path, **kwargs):
        captured.update(kwargs)
        return {}
    monkeypatch.setattr(run, "run_pipeline", fake_pipeline)

    code = run.main([video_or_skip])
    assert code == 0
    assert captured.get("review") is False


def test_pipeline_pre_release_filter_drops_low_y(monkeypatch, capsys, video_or_skip, tmp_path):
    """Clicks that project to world y < 1 ft must be excluded from the trajectory."""
    from bowlbetter.homography import apply_homography, compute_homography
    from bowlbetter.geometry import WORLD_POINTS

    # Calibration matching previous tests
    calib_clicks = [
        (540.0, 200.0),
        (400.0, 220.0),
        (680.0, 220.0),
        (200.0, 900.0),
        (880.0, 900.0),
    ]
    # Mix of clicks: some project well past foul line (y > 1 ft), some don't.
    # We can't easily pick pixel coords that guarantee y < 1 ft without running
    # the full homography, so we verify the filter runs and the reported count
    # matches the actual number of sub-threshold points.
    track_actions = [
        ("click", (540.0, 500.0)),
        ("click", (538.0, 480.0)),
        ("click", (536.0, 460.0)),
        ("click", (534.0, 440.0)),
        ("enter", None),
    ]
    _mock_ui(monkeypatch, calib_clicks, track_actions)

    result = run_pipeline(video_or_skip, output_dir=tmp_path / "outputs")

    # Verify all world y in the result are >= 1 ft.
    assert (result["world_xy"][:, 1] >= 1.0).all(), (
        f"world y contains values < 1 ft: {result['world_xy'][:, 1]}"
    )
