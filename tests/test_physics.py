"""Tests for bowlbetter.physics — each validator rule and the self-correction."""
import os

import numpy as np
import pytest

from bowlbetter.physics import (
    PhysicsReport,
    _interp_candidate,
    _score_candidate,
    remove_physics_violations,
    suggest_corrections,
    validate_trajectory,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

FPS = 30.0
# At 30 fps, valid speed (5–25 mph) → 0.244–1.222 ft/frame
_DY_VALID = 22.0 / FPS          # ≈ 0.733 ft/frame  (15 mph)
_DY_FAST  = 2.0                  # 40.9 mph  — speed violation
_DY_SLOW  = 0.03                 # 0.6 mph   — speed violation


def _straight_trajectory(n: int = 20, dy: float = _DY_VALID, x0: float = 1.0):
    """Clean straight-line trajectory starting at (x0, 5 ft)."""
    indices  = np.arange(60, 60 + n, dtype=int)
    ys = 5.0 + np.arange(n) * dy
    xs = np.full(n, x0)
    return np.column_stack([xs, ys]), indices


# ---------------------------------------------------------------------------
# validate_trajectory — happy path
# ---------------------------------------------------------------------------

def test_valid_trajectory_passes_all_checks():
    wxy, idx = _straight_trajectory(30)
    r = validate_trajectory(wxy, idx, FPS)
    assert r.is_valid
    assert r.monotonic_violations == []
    assert r.speed_violations     == []
    assert r.lateral_violations   == []
    assert r.hook_violations      == []
    assert "OK" in r.summary


def test_single_point_returns_skipped():
    wxy = np.array([[1.0, 5.0]])
    idx = np.array([60])
    r   = validate_trajectory(wxy, idx, FPS)
    assert r.is_valid
    assert "Skipped" in r.summary


def test_zero_fps_returns_skipped():
    wxy, idx = _straight_trajectory(5)
    r = validate_trajectory(wxy, idx, fps=0.0)
    assert r.is_valid
    assert "Skipped" in r.summary


# ---------------------------------------------------------------------------
# Rule 1 — monotonic
# ---------------------------------------------------------------------------

def test_monotonic_violation_detected():
    wxy, idx = _straight_trajectory(5)
    wxy[2, 1] = wxy[1, 1] - 0.5   # frame 62: y goes backward
    r = validate_trajectory(wxy, idx, FPS)
    assert not r.is_valid
    assert 62 in r.monotonic_violations


def test_monotonic_violation_only_at_regressing_frame():
    wxy, idx = _straight_trajectory(5)
    wxy[3, 1] = wxy[2, 1] - 1.0   # only frame 63 regresses
    r = validate_trajectory(wxy, idx, FPS)
    assert 63 in r.monotonic_violations
    assert 60 not in r.monotonic_violations
    assert 61 not in r.monotonic_violations


# ---------------------------------------------------------------------------
# Rule 2 — speed
# ---------------------------------------------------------------------------

def test_speed_violation_too_fast():
    wxy, idx = _straight_trajectory(4)
    wxy[2, 1] = wxy[1, 1] + _DY_FAST   # frame 62 teleports
    r = validate_trajectory(wxy, idx, FPS)
    assert 62 in r.speed_violations


def test_speed_violation_too_slow():
    wxy, idx = _straight_trajectory(4)
    wxy[2, 1] = wxy[1, 1] + _DY_SLOW   # frame 62 barely moves
    r = validate_trajectory(wxy, idx, FPS)
    assert 62 in r.speed_violations


def test_speed_accounts_for_frame_gap():
    """With a 3-frame gap the per-frame distance is tripled → speed still valid."""
    # frames 60, 63 only (gap=3). At 15 mph for 3 frames: 3 × 0.733 = 2.2 ft
    dist = 3 * _DY_VALID
    wxy = np.array([[1.0, 5.0], [1.0, 5.0 + dist]])
    idx = np.array([60, 63])
    r = validate_trajectory(wxy, idx, FPS)
    assert r.speed_violations == [], f"speed_violations={r.speed_violations}"


# ---------------------------------------------------------------------------
# Rule 3 — lateral
# ---------------------------------------------------------------------------

def test_lateral_violation_detected():
    wxy, idx = _straight_trajectory(5)
    wxy[2, 0] = wxy[1, 0] + 0.4    # frame 62: 0.4 ft lateral jump (> 0.3)
    r = validate_trajectory(wxy, idx, FPS)
    assert 62 in r.lateral_violations


def test_lateral_within_tolerance_not_flagged():
    wxy, idx = _straight_trajectory(5)
    wxy[2, 0] = wxy[1, 0] + 0.25   # 0.25 ft — within 0.3 ft limit
    r = validate_trajectory(wxy, idx, FPS)
    assert 62 not in r.lateral_violations


# ---------------------------------------------------------------------------
# Rule 4 — early-hook
# ---------------------------------------------------------------------------

def test_hook_violation_in_early_zone():
    # Ball starts at x=1.0, drifts to x=-0.5 in first 20 ft → 1.5 ft hook
    wxy = np.array([
        [1.0,   5.0],
        [-0.5,  8.0],   # hook of 1.5 ft while still y < 20 ft
        [-0.5, 15.0],
    ])
    idx = np.array([60, 61, 62])
    r   = validate_trajectory(wxy, idx, FPS)
    assert r.hook_violations, "Expected early-hook violation"
    assert any(fi in [61, 62] for fi in r.hook_violations)


def test_hook_beyond_20ft_not_flagged():
    # Ball hooks at y=25 ft — past the early zone
    wxy, idx = _straight_trajectory(10)
    # Force a large x shift at the 8th frame (y ≈ 5 + 7*0.733 = 10.1 ft)
    # — still in early zone, but shift is 0.4 ft > 0.5? No: 0.4 < 0.5.
    # Let's put the hook at y=25 ft by using a longer trajectory
    n  = 40
    ys = 5.0 + np.arange(n) * _DY_VALID   # y goes up to ≈ 34 ft
    xs = np.where(ys >= 25.0, -1.5, 1.0)   # big hook only after y=25
    wxy2 = np.column_stack([xs, ys])
    idx2 = np.arange(60, 60 + n)
    r = validate_trajectory(wxy2, idx2, FPS)
    assert r.hook_violations == [], f"Should not flag hook at y>20 ft: {r.hook_violations}"


# ---------------------------------------------------------------------------
# Multiple violations
# ---------------------------------------------------------------------------

def test_multiple_violations_all_reported():
    wxy, idx = _straight_trajectory(6)
    wxy[2, 0] += 0.6        # lateral violation at frame 62
    wxy[3, 1] -= 1.0        # monotonic violation at frame 63
    r = validate_trajectory(wxy, idx, FPS)
    assert 62 in r.lateral_violations
    assert 63 in r.monotonic_violations
    assert not r.is_valid
    assert "FAIL" in r.summary


# ---------------------------------------------------------------------------
# remove_physics_violations
# ---------------------------------------------------------------------------

def test_remove_keeps_clean_trajectory():
    wxy, idx = _straight_trajectory(10)
    from bowlbetter.ball_detection import BallDetection
    dets = [
        BallDetection(frame_idx=int(fi), centroid=(100., 500.),
                      bbox=(90, 490, 20, 20), area=314)
        for fi in idx
    ]
    d2, w2, i2, rep = remove_physics_violations(dets, wxy, idx, FPS)
    assert rep.is_valid
    assert len(d2) == len(dets)
    np.testing.assert_array_equal(i2, idx)


def test_remove_drops_violated_frame():
    wxy, idx = _straight_trajectory(5)
    wxy[2, 1] = wxy[1, 1] - 1.0   # monotonic violation at frame 62
    from bowlbetter.ball_detection import BallDetection
    dets = [
        BallDetection(frame_idx=int(fi), centroid=(100., 500.),
                      bbox=(90, 490, 20, 20), area=314)
        for fi in idx
    ]
    d2, w2, i2, rep = remove_physics_violations(dets, wxy, idx, FPS)
    assert 62 not in i2
    assert len(d2) < len(dets)


# ---------------------------------------------------------------------------
# _interp_candidate
# ---------------------------------------------------------------------------

def test_interp_candidate_midpoint():
    wxy = np.array([[0.0, 10.0], [0.0, 14.0], [0.0, 20.0]])
    idx = np.array([60, 62, 64])   # frame 62 is i=1, gap=2 on each side
    cand = _interp_candidate(1, wxy, idx)
    assert cand is not None
    # t = (62-60)/(64-60) = 0.5 → midpoint = (10+20)/2 = 15
    assert float(cand[1]) == pytest.approx(15.0)


def test_interp_candidate_extrapolates_at_end():
    # Frame 62 has a jump to y=15 but extrapolation from 60→61 (vel=1) predicts y=12.
    wxy = np.array([[0.0, 10.0], [0.0, 11.0], [0.0, 15.0]])
    idx = np.array([60, 61, 62])
    cand = _interp_candidate(2, wxy, idx)   # last index — extrapolate
    assert cand is not None
    # velocity 60→61 = 1 ft/frame; extrapolated 62 = wxy[1] + vel*1 = 12.0
    assert float(cand[1]) == pytest.approx(12.0)


def test_interp_candidate_none_at_first_index_with_only_one_previous():
    wxy = np.array([[0.0, 10.0], [0.0, 11.0]])
    idx = np.array([60, 61])
    # i=1, only one previous frame (i >= 2 required for extrapolation)
    cand = _interp_candidate(1, wxy, idx)
    # i is at the boundary: > 0, == N-1 → falls through to i>=2 check (False) → None
    assert cand is None


# ---------------------------------------------------------------------------
# _score_candidate
# ---------------------------------------------------------------------------

def test_score_is_positive_when_lateral_fixed():
    """A candidate that removes a lateral violation should score > 0."""
    wxy = np.array([[1.0, 10.0], [1.5, 10.7], [1.0, 11.4]])  # big lateral jump at i=1
    idx = np.array([60, 61, 62])
    cand = np.array([1.0, 10.7])   # same y, x fixed to 1.0
    score = _score_candidate(cand, 1, wxy, idx, FPS)
    assert score > 0


def test_score_is_negative_when_violation_introduced():
    """A candidate that introduces a lateral jump should score ≤ 0."""
    wxy = np.array([[1.0, 10.0], [1.0, 10.7], [1.0, 11.4]])  # clean
    idx = np.array([60, 61, 62])
    cand = np.array([1.8, 10.7])   # large x jump
    score = _score_candidate(cand, 1, wxy, idx, FPS)
    assert score <= 0


# ---------------------------------------------------------------------------
# suggest_corrections — with synthetic data (no real video required)
# ---------------------------------------------------------------------------

_FAKE_CALIB_PTS = np.array([
    [540.0, 200.0],   # 1-pin
    [400.0, 220.0],   # 7-pin
    [680.0, 220.0],   # 10-pin
    [200.0, 900.0],   # foul-left
    [880.0, 900.0],   # foul-right
])


def _make_dets(frame_indices):
    from bowlbetter.ball_detection import BallDetection
    return [
        BallDetection(
            frame_idx=int(fi),
            centroid=(640.0, 600.0),
            bbox=(620, 580, 40, 40), area=1256,
            radius=10.0,
        )
        for fi in frame_indices
    ]


def test_suggest_corrections_fixes_lateral_via_interpolation(tmp_path):
    """Lateral violation at frame 62 is fixed by interpolation (no video needed)."""
    fps = FPS
    idx = np.array([60, 61, 62, 63, 64], dtype=int)
    dy  = _DY_VALID
    wxy = np.array([
        [1.0, 5.0],
        [1.0, 5.0 + dy],
        [1.6, 5.0 + 2 * dy],   # 0.6 ft lateral → violation at frame 62
        [1.0, 5.0 + 3 * dy],
        [1.0, 5.0 + 4 * dy],
    ])

    dets = _make_dets(idx)
    fake_video = tmp_path / "nonexistent.mp4"   # Hough will silently fail

    new_dets, new_wxy, new_idx, log = suggest_corrections(
        fake_video, dets, wxy, idx, fps, _FAKE_CALIB_PTS
    )

    report = validate_trajectory(new_wxy, new_idx, fps)
    # Either the lateral violation is fixed OR frame 62 is removed
    assert report.is_valid or 62 not in new_idx


def test_suggest_corrections_removes_unfixable_monotonic(tmp_path):
    """A non-monotonic frame with no good interpolation candidate is removed."""
    fps = FPS
    # Sequence that goes backward at frame 62 and keeps going backward at 63
    wxy = np.array([
        [1.0, 20.0],
        [1.0, 19.0],   # frame 61: y < 60 → monotonic violation
        [1.0, 18.0],   # frame 62: y < 61 → monotonic violation
    ])
    idx = np.array([60, 61, 62], dtype=int)
    dets = _make_dets(idx)
    fake_video = tmp_path / "nonexistent.mp4"

    new_dets, new_wxy, new_idx, log = suggest_corrections(
        fake_video, dets, wxy, idx, fps, _FAKE_CALIB_PTS
    )

    # After correction the output trajectory must be valid or shorter
    assert len(new_idx) <= len(idx)
    if len(new_idx) >= 2:
        report = validate_trajectory(new_wxy, new_idx, fps)
        assert report.is_valid


def test_suggest_corrections_returns_valid_log(tmp_path):
    """Log entries must have the required keys."""
    fps = FPS
    wxy, idx = _straight_trajectory(4)
    wxy[1, 0] += 0.5   # lateral violation at frame 61
    dets = _make_dets(idx)
    _, _, _, log = suggest_corrections(
        tmp_path / "nope.mp4", dets, wxy, idx, fps, _FAKE_CALIB_PTS
    )
    for entry in log:
        assert "frame"  in entry
        assert "action" in entry
        assert entry["action"] in ("substituted", "removed")


def test_suggest_corrections_no_op_on_clean_trajectory(tmp_path):
    """A clean trajectory should produce an empty log."""
    fps = FPS
    wxy, idx = _straight_trajectory(10)
    dets = _make_dets(idx)
    _, new_wxy, new_idx, log = suggest_corrections(
        tmp_path / "nope.mp4", dets, wxy, idx, fps, _FAKE_CALIB_PTS
    )
    assert log == []
    assert len(new_idx) == len(idx)
