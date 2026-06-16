"""Wire calibration -> tracking -> homography -> reject -> smooth -> metrics -> plot."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bowlbetter.calibration import calibrate
from bowlbetter.geometry import HALF_LANE_FT, WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography
from bowlbetter.metrics import breakpoint_xy, entry_angle
from bowlbetter.outliers import RejectionReport, reject_outliers
from bowlbetter.plotting import plot_top_down
from bowlbetter.smoothing import moving_average
from bowlbetter.tracking import track_ball


def run_pipeline(
    video_path: str | Path,
    output_dir: str | Path = "outputs",
    smoothing_window: int = 5,
    reject: bool = True,
    auto_track: bool = False,
    save_video: bool = False,
    review: bool = False,
    calib_pts: np.ndarray | None = None,
) -> dict:
    """Run the full pipeline. Calibration is interactive (5 clicks) by default;
    pass ``calib_pts`` to skip the interactive step (used by the Streamlit web app
    which derives calib_pts from a 3-click flow).
    Ball tracking is manual by default; pass auto_track=True to use the detector.
    Pass review=True (requires auto_track=True) to step through each detection
    interactively for confirmation or correction before computing the trajectory.
    Pass save_video=True to render a tracking video after the plot is saved.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Better Bowl pipeline: {video_path.name} ===\n")

    if calib_pts is None:
        _, calib_pts = calibrate(video_path)
    else:
        calib_pts = np.asarray(calib_pts, dtype=float)

    if auto_track:
        from bowlbetter.ball_detection import (
            detect_ball_in_window, fill_detection_gaps, search_box_from_calibration,
        )
        from bowlbetter.ball_size import (
            BallSizeModel, calibrate_ball_size,
            load_ball_size_model, save_ball_size_model,
        )
        search_box = search_box_from_calibration(calib_pts)
        early_box  = (500, search_box[1], 850, search_box[3])

        # --- Ball size calibration (runs once; cached as .ballsize.json) ---
        ball_size_path  = _ball_size_path(video_path, output_dir)
        ball_size_model = load_ball_size_model(ball_size_path)
        if ball_size_model is None:
            # Quick probe to find first detection frame for the calibration UI.
            # Filter to a genuine on-lane frame: real detection (not interpolated)
            # whose homography-projected position lies past world y = 5 ft AND
            # within the lane laterally (|x| < HALF_LANE_FT = 1.73 ft). The
            # x-bound rejects false positives outside the lane edges; the
            # y-bound rejects false positives in front of the foul line.
            try:
                probe = detect_ball_in_window(
                    video_path, early_box,
                    detect_start=30, detect_end=60,
                    max_area=8000, stop_at_pin_deck=False,
                    use_hough=False,
                )
                H_probe = compute_homography(calib_pts, WORLD_POINTS)
                first_det_frame = None
                for det in probe:
                    if not det.detected:
                        continue
                    wx, wy = apply_homography(H_probe, np.asarray(det.centroid))
                    if wy > 5.0 and abs(wx) < HALF_LANE_FT:
                        first_det_frame = det.frame_idx
                        print(
                            f"Ball size calibration: using frame {first_det_frame} "
                            f"(world y = {wy:.2f} ft, x = {wx:.2f} ft)"
                        )
                        break
                if first_det_frame is None:
                    first_det_frame = 38  # safe fallback
                    print(
                        f"Ball size calibration: no probe frame passed "
                        f"world y > 5 ft and |x| < {HALF_LANE_FT:.2f} ft; "
                        f"falling back to frame {first_det_frame}"
                    )
            except RuntimeError:
                first_det_frame = 38  # safe fallback
                print(
                    f"Ball size calibration: probe failed; "
                    f"falling back to frame {first_det_frame}"
                )
            print(f"\n=== BALL SIZE CALIBRATION ===")
            ball_size_model = calibrate_ball_size(
                video_path, first_det_frame, calib_pts
            )
            save_ball_size_model(ball_size_path, ball_size_model)
            print(
                f"Ball size: {ball_size_model.cal_radius_px:.1f} px radius "
                f"at image y={ball_size_model.cal_image_y:.0f}  "
                f"(VP y={ball_size_model.vp_image_y:.0f})"
            )
        else:
            print(
                f"Ball size: {ball_size_model.cal_radius_px:.1f} px radius "
                f"at y={ball_size_model.cal_image_y:.0f} (loaded)"
            )

        print(f"\n=== AUTO-TRACKING ===")

        # --- Early pass: frames 30-59, wider x range, larger max_area for close-up ball ---
        try:
            early_dets = detect_ball_in_window(
                video_path, early_box,
                detect_start=30, detect_end=60,
                max_area=8000, stop_at_pin_deck=False,
                use_hough=False,   # ball is large close up; keep MOG2 for early pass
                size_model=ball_size_model,
            )
            print(f"Early pass (30-59):  {len(early_dets)} positions "
                  f"(frames {early_dets[0].frame_idx}-{early_dets[-1].frame_idx})")
        except RuntimeError:
            early_dets = []
            print("Early pass (30-59):  no detections")

        # --- Main pass: frames 60-119, calibration-derived search box.
        # The size_model-based radius sanity check in _find_best_ball_blob keeps
        # late pin-debris blobs out while letting genuine late ball frames through.
        print(f"Main pass  (60-119): search box "
              f"x=[{search_box[0]}, {search_box[2]}], y=[{search_box[1]}, {search_box[3]}]")
        main_dets = detect_ball_in_window(
            video_path, search_box, size_model=ball_size_model
        )
        print(f"Main pass  (60-119): {len(main_dets)} positions "
              f"(frames {main_dets[0].frame_idx}-{main_dets[-1].frame_idx})")

        # --- Merge, apply corrections, gap-fill ---
        merged = sorted(early_dets + main_dets, key=lambda d: d.frame_idx)

        corrections_path = _corrections_path(video_path, output_dir)
        if review:
            from bowlbetter.review import review_detections
            corrections = review_detections(video_path, merged, corrections_path)
        else:
            corrections = _load_corrections(corrections_path)

        if corrections:
            from bowlbetter.ball_detection import apply_corrections
            n_before = len(merged)
            merged = apply_corrections(merged, corrections)
            n_skip = n_before - len(merged)
            if n_skip:
                print(f"Corrections applied: {n_skip} frame(s) removed (skipped)")

        if not merged:
            raise RuntimeError(
                "No detections remain after applying corrections. "
                "Cannot compute trajectory."
            )

        # Populate expected_radius for every real detection (corrections don't carry it).
        for det in merged:
            if det.detected and det.expected_radius is None:
                det.expected_radius = ball_size_model.expected_radius(det.visual_center[1])

        # Kalman smooth in image space before gap-fill so interpolated frames
        # are anchored to smooth endpoints.
        if len(merged) >= 2:
            from bowlbetter.ball_detection import kalman_smooth_detections
            merged = kalman_smooth_detections(merged)

        # ── Physics validation & self-correction ──────────────────────────
        from bowlbetter.physics import (
            get_fps, validate_trajectory, suggest_corrections,
        )
        fps = get_fps(video_path)

        real_merged = [d for d in merged if d.detected]
        phys_world  = np.array([
            apply_homography(compute_homography(calib_pts, WORLD_POINTS), d.centroid)
            for d in real_merged
        ])
        phys_idx = np.array([d.frame_idx for d in real_merged], dtype=int)

        print(f"\n=== PHYSICS VALIDATION (pre-correction, {fps:.1f} fps) ===")
        report_pre = validate_trajectory(phys_world, phys_idx, fps)
        print(report_pre.summary)

        if not report_pre.is_valid:
            real_merged, phys_world, phys_idx, corr_log = suggest_corrections(
                video_path, real_merged, phys_world, phys_idx, fps, calib_pts
            )
            # Rebuild merged with corrected real detections + existing interps removed
            merged = real_merged   # gap-fill will regenerate interpolated frames

            print(f"\n=== PHYSICS VALIDATION (post-correction) ===")
            report_post = validate_trajectory(phys_world, phys_idx, fps)
            print(report_post.summary)

            if not report_post.is_valid:
                still_bad = sorted(set(
                    report_post.monotonic_violations + report_post.speed_violations
                    + report_post.lateral_violations + report_post.hook_violations
                ))
                print(f"  Frames not fixed: {still_bad}")
        else:
            corr_log = []

        if not merged:
            raise RuntimeError(
                "No detections remain after physics correction. "
                "Cannot compute trajectory."
            )
        # ─────────────────────────────────────────────────────────────────

        all_dets = fill_detection_gaps(merged, max_gap=3)
        n_real   = sum(d.detected for d in all_dets)
        n_interp = len(all_dets) - n_real
        print(f"After gap fill:      {len(all_dets)} total "
              f"({n_real} detected + {n_interp} interpolated), "
              f"frames {all_dets[0].frame_idx}-{all_dets[-1].frame_idx}")

        # Extract real-detection arrays for pipeline math (homography, metrics)
        math_dets    = [d for d in all_dets if d.detected]
        image_clicks = np.array([d.centroid      for d in math_dets])
        frame_indices = np.array([d.frame_idx    for d in math_dets])
    else:
        print("\n=== TRACKING ===")
        print("LEFT CLICK = bottom of ball (where it touches the lane) | SPACE = skip | ENTER = done\n")
        image_clicks, frame_indices = track_ball(video_path)
        all_dets = None
        print(
            f"Recorded {len(image_clicks)} ball clicks "
            f"(frames {frame_indices[0]} - {frame_indices[-1]})"
        )

    cache_path = _cache_path(video_path, output_dir)
    _save_cache(cache_path, calib_pts, image_clicks, frame_indices)
    print(f"Cache saved:  {cache_path}")

    result = process_and_plot(
        video_path, output_dir, calib_pts, image_clicks, frame_indices,
        smoothing_window, reject, all_detections=all_dets,
    )

    if save_video:
        from bowlbetter.video_export import render_tracking_video
        tracked_path = output_dir / f"{video_path.stem}_tracked.mp4"
        render_tracking_video(
            video_path,
            tracked_path,
            calib_pts,
            result["all_detections"] or [],
            result["all_world_xy"] if result["all_world_xy"] is not None else result["world_xy"],
        )

    return result


def replot_from_cache(
    video_path: str | Path,
    output_dir: str | Path = "outputs",
    smoothing_window: int = 5,
    reject: bool = True,
) -> dict:
    """Skip interactive UI; load cached clicks and regenerate the plot + metrics."""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    cache_path = _cache_path(video_path, output_dir)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"No cache at {cache_path}. Run the pipeline interactively first."
        )

    print(f"=== Replotting from cache: {cache_path} ===")
    calib_pts, image_clicks, frame_indices = _load_cache(cache_path)
    print(f"Loaded {len(image_clicks)} ball clicks from cache.\n")

    return process_and_plot(
        video_path, output_dir, calib_pts, image_clicks, frame_indices,
        smoothing_window, reject,
    )


def _cache_path(video_path: Path, output_dir: Path) -> Path:
    return output_dir / f"{video_path.stem}.cache.json"


def _save_cache(
    path: Path,
    calibration_points: np.ndarray,
    image_clicks: np.ndarray,
    frame_indices: np.ndarray,
) -> None:
    cache = {
        "calibration_points": np.asarray(calibration_points).tolist(),
        "image_clicks": np.asarray(image_clicks).tolist(),
        "frame_indices": np.asarray(frame_indices).tolist(),
    }
    with open(path, "w") as f:
        json.dump(cache, f, indent=2)


def _corrections_path(video_path: Path, output_dir: Path) -> Path:
    return output_dir / f"{video_path.stem}.corrections.json"


def _ball_size_path(video_path: Path, output_dir: Path) -> Path:
    return output_dir / f"{video_path.stem}.ballsize.json"


def _load_corrections(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _load_cache(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path) as f:
        cache = json.load(f)
    return (
        np.array(cache["calibration_points"], dtype=float),
        np.array(cache["image_clicks"], dtype=float),
        np.array(cache["frame_indices"], dtype=int),
    )


def process_and_plot(
    video_path: Path,
    output_dir: Path,
    calib_pts: np.ndarray,
    image_clicks: np.ndarray,
    frame_indices: np.ndarray,
    smoothing_window: int,
    reject: bool,
    all_detections: list | None = None,
) -> dict:
    H = compute_homography(calib_pts, WORLD_POINTS)
    world_xy = np.array([apply_homography(H, pt) for pt in image_clicks])

    # Drop pre-release frames (ball not yet past foul line).
    # World y < 1 ft means the ball is behind or just at the foul line.
    # These frames are kept in all_detections for the tracking video.
    pre_mask = world_xy[:, 1] < 1.0
    if pre_mask.any():
        n_pre = int(pre_mask.sum())
        print(f"Pre-release filter:  dropped {n_pre} frame(s) with world y < 1 ft")
        keep = ~pre_mask
        world_xy      = world_xy[keep]
        frame_indices = frame_indices[keep]
        image_clicks  = image_clicks[keep]

    # Warn about frames that survived the pre-release filter but sit on the
    # wrong side of the lane (world x < -0.2 ft when most frames are positive).
    # These are usually false positives from the early-pass MOG2 detector.
    bad = [
        (int(frame_indices[i]), float(image_clicks[i, 0]), float(image_clicks[i, 1]),
         float(world_xy[i, 0]), float(world_xy[i, 1]))
        for i in range(len(world_xy))
        if world_xy[i, 0] < -0.2
    ]
    if bad:
        print("Suspicious frames (world x < -0.2 ft):")
        for fidx, ix, iy, wx, wy in bad:
            print(
                f"  frame {fidx:3d}  image=({ix:.0f}, {iy:.0f})  "
                f"world=({wx:.2f}, {wy:.2f}) ft  — skip in --review"
            )

    cleaned_xy, cleaned_indices, report = reject_outliers(world_xy, frame_indices)

    if reject:
        if len(cleaned_xy) == 0:
            raise RuntimeError(
                f"All {report.total} ball clicks were rejected as outliers. "
                "Try --no-reject or fix the input data."
            )
        analysis_xy = cleaned_xy
        analysis_indices = cleaned_indices
        keep_mask = np.isin(frame_indices, cleaned_indices)
        analysis_image_clicks = image_clicks[keep_mask]
    else:
        analysis_xy = world_xy
        analysis_indices = frame_indices
        analysis_image_clicks = image_clicks

    # Visual-centre array for the result dict (real detections only, post-rejection).
    if all_detections is not None:
        kept_frames = set(analysis_indices.tolist())
        analysis_visual_clicks = np.array([
            d.visual_center for d in all_detections
            if d.detected and d.frame_idx in kept_frames
        ])
    else:
        analysis_visual_clicks = analysis_image_clicks

    # World coords for all detections (including interpolated), used by video export.
    if all_detections is not None:
        all_world_xy: np.ndarray | None = np.array([
            apply_homography(H, np.array(d.centroid)) for d in all_detections
        ])
    else:
        all_world_xy = None

    smoothed_xy = np.column_stack([
        moving_average(analysis_xy[:, 0], window=smoothing_window),
        moving_average(analysis_xy[:, 1], window=smoothing_window),
    ])

    bp = breakpoint_xy(smoothed_xy[:, 0], smoothed_xy[:, 1])
    angle = entry_angle(smoothed_xy[:, 0], smoothed_xy[:, 1])

    plot_path = output_dir / f"{video_path.stem}.png"
    fig = plot_top_down(analysis_xy, smoothed_xy, bp, angle, plot_path)
    plt.close(fig)

    _print_rejection_summary(report, reject)

    print("\n=== RESULTS ===")
    print(f"Entry angle:  {angle:7.2f} deg")
    print(f"Breakpoint:   x = {bp[0]:6.2f} ft, y = {bp[1]:6.2f} ft")
    print(f"Plot saved:   {plot_path}")

    return {
        "H": H,
        "image_clicks": image_clicks,
        "detection_image_xy": analysis_image_clicks,
        "detection_visual_xy": analysis_visual_clicks,
        "all_detections": all_detections,
        "all_world_xy": all_world_xy,
        "frame_indices": analysis_indices,
        "world_xy": analysis_xy,
        "smoothed_xy": smoothed_xy,
        "breakpoint": bp,
        "entry_angle_deg": angle,
        "plot_path": plot_path,
        "rejection_report": report,
    }


def _print_rejection_summary(report: RejectionReport, reject_enabled: bool) -> None:
    raw_lo, raw_hi = report.raw_x_range
    if reject_enabled:
        if report.rejected == 0:
            print(f"\nRejected 0 of {report.total} clicks.")
            print(f"Raw x range: [{raw_lo:.2f}, {raw_hi:.2f}] ft  (lane is +/-{HALF_LANE_FT:.2f})")
        else:
            cleaned_lo, cleaned_hi = report.cleaned_x_range
            print(
                f"\nRejected {report.rejected} of {report.total} clicks "
                f"({report.out_of_lane} outside lane, {report.statistical} statistical outliers)."
            )
            print(
                f"Raw x range: [{raw_lo:.2f}, {raw_hi:.2f}] ft "
                f"-> cleaned: [{cleaned_lo:.2f}, {cleaned_hi:.2f}] ft  "
                f"(lane is +/-{HALF_LANE_FT:.2f})"
            )
    else:
        print("\nOutlier rejection disabled (--no-reject).")
        print(f"Raw x range: [{raw_lo:.2f}, {raw_hi:.2f}] ft  (lane is +/-{HALF_LANE_FT:.2f})")
        if report.out_of_lane > 0 or report.statistical > 0:
            print(
                f"Note: would have rejected {report.out_of_lane} outside lane and "
                f"{report.statistical} statistical outliers."
            )
