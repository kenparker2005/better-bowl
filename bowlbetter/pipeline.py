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
) -> dict:
    """Run the full pipeline. Calibration is always interactive (5 clicks).
    Ball tracking is manual by default; pass auto_track=True to use the MOG2 detector.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Better Bowl pipeline: {video_path.name} ===\n")

    H_i2w, calib_pts = calibrate(video_path)

    if auto_track:
        from bowlbetter.ball_detection import detect_ball_in_window, search_box_from_calibration
        search_box = search_box_from_calibration(calib_pts)
        print(f"\n=== AUTO-TRACKING (frames 60-120) ===")
        print(f"Search box: x=[{search_box[0]}, {search_box[2]}], y=[{search_box[1]}, {search_box[3]}]")
        image_clicks, frame_indices = detect_ball_in_window(video_path, search_box)
        print(
            f"Detected {len(image_clicks)} ball positions "
            f"(frames {frame_indices[0]} - {frame_indices[-1]})"
        )
    else:
        print("\n=== TRACKING ===")
        print("LEFT CLICK = bottom of ball (where it touches the lane) | SPACE = skip | ENTER = done\n")
        image_clicks, frame_indices = track_ball(video_path)
        print(
            f"Recorded {len(image_clicks)} ball clicks "
            f"(frames {frame_indices[0]} - {frame_indices[-1]})"
        )

    cache_path = _cache_path(video_path, output_dir)
    _save_cache(cache_path, calib_pts, image_clicks, frame_indices)
    print(f"Cache saved:  {cache_path}")

    return _process_and_plot(
        video_path, output_dir, calib_pts, image_clicks, frame_indices,
        smoothing_window, reject,
    )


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

    return _process_and_plot(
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


def _load_cache(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path) as f:
        cache = json.load(f)
    return (
        np.array(cache["calibration_points"], dtype=float),
        np.array(cache["image_clicks"], dtype=float),
        np.array(cache["frame_indices"], dtype=int),
    )


def _process_and_plot(
    video_path: Path,
    output_dir: Path,
    calib_pts: np.ndarray,
    image_clicks: np.ndarray,
    frame_indices: np.ndarray,
    smoothing_window: int,
    reject: bool,
) -> dict:
    H = compute_homography(calib_pts, WORLD_POINTS)
    world_xy = np.array([apply_homography(H, pt) for pt in image_clicks])

    cleaned_xy, cleaned_indices, report = reject_outliers(world_xy, frame_indices)

    if reject:
        if len(cleaned_xy) == 0:
            raise RuntimeError(
                f"All {report.total} ball clicks were rejected as outliers. "
                "Try --no-reject or fix the input data."
            )
        analysis_xy = cleaned_xy
        analysis_indices = cleaned_indices
    else:
        analysis_xy = world_xy
        analysis_indices = frame_indices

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
