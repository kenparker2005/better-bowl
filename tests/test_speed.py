import numpy as np
import pytest

from bowlbetter.speed import compute_speed


_MPH_TO_FPS = 5_280.0 / 3_600.0


def test_constant_velocity_returns_expected_speed():
    """20 mph straight downlane, 60 fps, 10 frames."""
    fps = 60.0
    target_mph = 20.0
    target_fps = target_mph * _MPH_TO_FPS  # 29.333 ft/s
    n_frames = 10

    frame_indices = np.arange(n_frames)
    dy = target_fps / fps  # ft per frame
    world_xy = np.column_stack([np.zeros(n_frames), np.arange(n_frames) * dy])

    result = compute_speed(world_xy, frame_indices, fps)

    assert result["avg_fps"] == pytest.approx(target_fps, rel=0.05)
    assert result["avg_mph"] == pytest.approx(target_mph, rel=0.05)
    assert result["per_frame_fps"].shape == (n_frames - 1,)
    assert np.allclose(result["per_frame_fps"], target_fps, rtol=0.05)


def test_decelerating_trajectory_per_segment_speeds():
    """4 segments at 25, 24, 23, 22 mph; check per-frame speeds match."""
    fps = 60.0
    speeds_mph = np.array([25.0, 24.0, 23.0, 22.0])
    speeds_fps = speeds_mph * _MPH_TO_FPS

    frame_indices = np.arange(5)
    dy = speeds_fps / fps
    y = np.concatenate([[0.0], np.cumsum(dy)])
    world_xy = np.column_stack([np.zeros(5), y])

    result = compute_speed(world_xy, frame_indices, fps)

    assert np.allclose(result["per_frame_fps"], speeds_fps, rtol=0.01)
    assert result["avg_mph"] == pytest.approx(float(np.mean(speeds_mph)), rel=0.01)


def test_skipped_frames_use_correct_dt():
    """Frames spaced 2 apart at 60 fps = 30 effective Hz; speed must account for gap."""
    fps = 60.0
    target_fps = 25.0
    frame_indices = np.array([0, 2, 4, 6])  # 2-frame gaps
    dt_per_step = 2 / fps                     # 0.0333 s
    dy = target_fps * dt_per_step             # ft per step
    y = np.arange(4, dtype=float) * dy
    world_xy = np.column_stack([np.zeros(4), y])

    result = compute_speed(world_xy, frame_indices, fps)

    assert result["avg_fps"] == pytest.approx(target_fps, rel=0.01)


def test_too_few_points_raises():
    with pytest.raises(ValueError, match="at least 2"):
        compute_speed(np.array([[0.0, 0.0]]), np.array([0]), fps=60.0)


def test_invalid_fps_raises():
    with pytest.raises(ValueError, match="fps"):
        compute_speed(
            np.array([[0.0, 0.0], [0.0, 1.0]]),
            np.array([0, 1]),
            fps=0.0,
        )


def test_non_monotonic_frames_raises():
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_speed(
            np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]),
            np.array([0, 2, 1]),
            fps=60.0,
        )
