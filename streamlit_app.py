"""Streamlit web app: upload a bowling shot, tap 5 calibration points, see analysis.

Run with:
    streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501

Then from a phone on the same wifi: open  http://<laptop-lan-ip>:8501

v1 uses straight 5-point manual calibration (BL, BR, 1-pin, 7-pin, 10-pin)
because auto-detected foul-line/lane-edge geometry breaks when the camera is
angled relative to the lane.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import pandas as pd

from bowlbetter.analysis_video import render_analysis_video
from bowlbetter.ball_detection import (
    detect_ball_in_window,
    search_box_from_calibration,
)
from bowlbetter.ball_size import BallSizeModel, fit_ball_size_model
from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT, WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography
from bowlbetter.kinematics import (
    densify_trajectory,
    fit_trajectory,
    gate_detections,
    robust_speed_mph,
    speed_profile,
    trajectory_metrics,
)
from bowlbetter.physics import get_fps
from bowlbetter.plotting import plot_top_down

_GENERIC_ERROR = "Couldn't analyze this video. Try a different calibration frame or upload a clearer shot."

_CLICK_PROMPTS = [
    ("BL corner", "Tap the LEFT corner of the foul line (where the foul line meets the left gutter)."),
    ("BR corner", "Tap the RIGHT corner of the foul line (where the foul line meets the right gutter)."),
    ("1-pin", "Tap the BOTTOM of the 1-pin (the centered front pin / headpin)."),
    ("7-pin", "Tap the BOTTOM of the 7-pin (back-LEFT corner pin of the triangle)."),
    ("10-pin", "Tap the BOTTOM of the 10-pin (back-RIGHT corner pin of the triangle)."),
]
_TOTAL_CLICKS = len(_CLICK_PROMPTS)

# Zoom-calibration: after a rough click, a square crop of this half-size (px in
# the original frame) is magnified for a precise second click. half-size sets
# how far the rough click may be from the true point (must be < half-size).
_ZOOM_HALF_PX = 100
_ZOOM_DISPLAY_WIDTH = 440   # the crop is shown this wide → ~2.2x magnification

# Displayed image width. Larger = more precise clicks on distant pins (the
# homography is hypersensitive to pin-click error), at the cost of more
# on-screen scrolling. streamlit-image-coordinates returns clicks in RENDERED
# CSS-pixel space, so we scale them back to original-frame coordinates after.
_DISPLAY_WIDTH = 600

# Reference calibration for the bundled sample video (data/Img 5284.mp4),
# in WORLD_POINTS order [1-pin, 7-pin, 10-pin, BL, BR] image px. Lets a user
# see the full correct analysis without fighting manual click precision.
_REFERENCE_CALIB = {
    "Img 5284": np.array([
        [726.61, 499.85],   # 1-pin
        [674.39, 498.40],   # 7-pin
        [781.73, 495.50],   # 10-pin
        [65.20, 808.80],    # BL
        [699.05, 811.70],   # BR
    ]),
}

# Default ball-size model — v1 hack to skip the interactive 2-click calibration
# in bowlbetter/ball_size.py. cal_image_y + cal_radius_px taken from the test
# video data/Img 5284.mp4's hand-tuned calibration; vp_image_y is computed
# per-video from calib_pts. Works for phone-from-behind shots; off for very
# different camera setups. v2: 4th tap for ball-size, or auto-detect.
_DEFAULT_CAL_IMAGE_Y = 664.8
_DEFAULT_CAL_RADIUS_PX = 24.0


def _save_upload_to_temp(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(uploaded_file.read())
        return Path(f.name)


def _frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(n, 1)


def _extract_frame_at(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def _annotated_frame(frame_rgb: np.ndarray, clicks: list[tuple[float, float]]) -> np.ndarray:
    """Copy frame with yellow numeric labels at each prior click position."""
    out = frame_rgb.copy()
    for i, (x, y) in enumerate(clicks):
        cv2.circle(out, (int(x), int(y)), 12, (255, 255, 0), 3)
        cv2.putText(
            out, str(i + 1), (int(x) + 18, int(y) + 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2, cv2.LINE_AA,
        )
    return out


def zoom_crop_box(
    center: tuple[float, float],
    frame_shape: tuple[int, ...],
    half_size: int = _ZOOM_HALF_PX,
) -> tuple[int, int, int, int]:
    """Square crop (x0, y0, x1, y1) of side 2*half_size around ``center``,
    shifted to stay fully inside the frame. Used to magnify a rough click."""
    h, w = frame_shape[:2]
    side = min(2 * half_size, w, h)
    cx, cy = center
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = max(0, min(x0, w - side))
    y0 = max(0, min(y0, h - side))
    return (x0, y0, x0 + side, y0 + side)


def fine_click_to_image(
    fine_xy: tuple[float, float],
    crop_box: tuple[int, int, int, int],
    display_width: int,
) -> tuple[float, float]:
    """Map a click on the magnified crop (rendered at ``display_width`` px) back
    to original-frame coordinates. The crop is square, shown aspect-preserved,
    so a single scale applies to both axes."""
    x0, y0, x1, _ = crop_box
    scale = (x1 - x0) / display_width
    return (x0 + float(fine_xy[0]) * scale, y0 + float(fine_xy[1]) * scale)


def _capture_clicks(frame_rgb: np.ndarray) -> list[tuple[float, float]] | None:
    """Two-stage capture of the 5 calibration points: a rough click on the full
    frame, then a precise click on a magnified crop. Returns clicks when all 5 done.

    The two-stage flow exists because the homography is hypersensitive to click
    error on the distant pins — a few pixels off warps the whole world projection.
    """
    if "clicks" not in st.session_state:
        st.session_state.clicks = []
    clicks: list[tuple[float, float]] = st.session_state.clicks

    if len(clicks) >= _TOTAL_CLICKS:
        return clicks

    i = len(clicks)
    label, prompt = _CLICK_PROMPTS[i]
    coarse = st.session_state.get("coarse_pending")

    if coarse is None:
        st.subheader(f"Point {i + 1} of {_TOTAL_CLICKS}: {label} — step 1: rough click")
        st.write(prompt + "  Click roughly near it; you'll fine-tune on a zoomed view next.")
        annotated = _annotated_frame(frame_rgb, clicks)
        result = streamlit_image_coordinates(annotated, key=f"coarse_{i}", width=_DISPLAY_WIDTH)
        if result is not None:
            scale = frame_rgb.shape[1] / _DISPLAY_WIDTH
            st.session_state.coarse_pending = (
                float(result["x"]) * scale, float(result["y"]) * scale,
            )
            st.rerun()
        return None

    # Fine stage: magnified crop around the rough click.
    st.subheader(f"Point {i + 1} of {_TOTAL_CLICKS}: {label} — step 2: fine-tune")
    st.write("Click the EXACT spot on the magnified view. The red cross marks your rough click.")
    box = zoom_crop_box(coarse, frame_rgb.shape)
    x0, y0, x1, y1 = box
    crop = frame_rgb[y0:y1, x0:x1].copy()
    cv2.drawMarker(
        crop, (int(round(coarse[0] - x0)), int(round(coarse[1] - y0))),
        (255, 0, 0), cv2.MARKER_CROSS, 24, 2,
    )
    result = streamlit_image_coordinates(crop, key=f"fine_{i}", width=_ZOOM_DISPLAY_WIDTH)
    if st.button("Use rough point as-is", key=f"use_coarse_{i}"):
        clicks.append(coarse)
        st.session_state.clicks = clicks
        st.session_state.pop("coarse_pending", None)
        st.rerun()
    if result is not None:
        clicks.append(fine_click_to_image((result["x"], result["y"]), box, _ZOOM_DISPLAY_WIDTH))
        st.session_state.clicks = clicks
        st.session_state.pop("coarse_pending", None)
        st.rerun()
    return None


def _reset_clicks_button() -> None:
    if st.button("Start over"):
        st.session_state.clicks = []
        st.session_state.pop("coarse_pending", None)
        st.session_state.pop("calibration_confirmed", None)
        st.rerun()


def _build_calib_pts(clicks: list[tuple[float, float]]) -> np.ndarray:
    """Reorder clicks from UI order [BL, BR, pin1, pin7, pin10] to WORLD_POINTS order
    [pin1, pin7, pin10, BL, BR]."""
    bl, br, pin1, pin7, pin10 = clicks
    return np.array([pin1, pin7, pin10, bl, br], dtype=float)


def _draw_calibration_preview(
    frame_rgb: np.ndarray, calib_pts: np.ndarray,
) -> np.ndarray | None:
    """Overlay the projected lane outline and the 5 click positions on the frame."""
    try:
        H_i2w = compute_homography(calib_pts, WORLD_POINTS)
        H_w2i = np.linalg.inv(H_i2w)
    except np.linalg.LinAlgError:
        return None

    out = frame_rgb.copy()

    # Project the lane outline corners (world space) to image space.
    world_corners = np.array([
        [-HALF_LANE_FT, 0.0],
        [HALF_LANE_FT, 0.0],
        [HALF_LANE_FT, PIN_DISTANCE_FT],
        [-HALF_LANE_FT, PIN_DISTANCE_FT],
    ])
    img_corners = np.array([apply_homography(H_w2i, p) for p in world_corners])
    pts = np.array(
        [[int(round(x)), int(round(y))] for x, y in img_corners], dtype=np.int32,
    )
    cv2.polylines(out, [pts], isClosed=True, color=(0, 255, 255), thickness=4)

    # Re-mark the 5 user-clicked positions.
    labels = ["1", "7", "10", "BL", "BR"]
    for (x, y), label in zip(calib_pts, labels):
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(out, (cx, cy), 14, (255, 0, 255), 3)
        cv2.putText(
            out, label, (cx + 18, cy + 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2, cv2.LINE_AA,
        )
    return out


def _vanishing_point_y_from_calib_pts(calib_pts: np.ndarray) -> float:
    """Image-y of where left and right lane edges converge. Mirrors the helper in ball_size.py."""
    _, pin7, pin10, fl_l, fl_r = calib_pts
    dx1 = float(pin7[0] - fl_l[0]); dy1 = float(pin7[1] - fl_l[1])
    dx2 = float(pin10[0] - fl_r[0]); dy2 = float(pin10[1] - fl_r[1])
    ddx = float(fl_r[0] - fl_l[0]); ddy = float(fl_r[1] - fl_l[1])
    det = dx1 * (-dy2) - (-dx2) * dy1
    if abs(det) < 1e-6:
        return float(min(pin7[1], pin10[1])) - 200.0
    t = (ddx * (-dy2) - (-dx2) * ddy) / det
    return float(fl_l[1]) + t * dy1


def _ball_size_model(calib_pts: np.ndarray) -> BallSizeModel:
    """Default perspective ball-size model (skips the interactive 2-click step).

    cal_image_y / cal_radius_px are hand-tuned defaults; vp_image_y is computed
    per-video from calib_pts so the foreshortening scale tracks the camera.
    """
    return BallSizeModel(
        cal_image_y=_DEFAULT_CAL_IMAGE_Y,
        cal_radius_px=_DEFAULT_CAL_RADIUS_PX,
        vp_image_y=_vanishing_point_y_from_calib_pts(calib_pts),
    )


def _detect_world_trajectory(
    video_path: Path, calib_pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, BallSizeModel]:
    """Two-pass detection -> data-fitted size model -> world contact trajectory.

    Returns (world_xy [N,2], frame_indices [N], size_model) BEFORE gating.
    World positions use each detection's bottom-contact point (on the lane
    plane) so the homography and metrics stay accurate. The fitted size model
    gives the right ball radius at every depth for the video overlay.

    Bypasses run_pipeline's physics-correction stage, which deletes good
    early-ball frames when out-of-lane false positives poison its statistics.
    """
    H = compute_homography(calib_pts, WORLD_POINTS)
    default_model = _ball_size_model(calib_pts)
    vp_y = _vanishing_point_y_from_calib_pts(calib_pts)

    search_box = search_box_from_calibration(calib_pts)
    early_box = (500, search_box[1], 850, search_box[3])

    dets = []
    try:
        dets += detect_ball_in_window(
            video_path, early_box, detect_start=30, detect_end=60,
            max_area=8000, stop_at_pin_deck=False, use_hough=False, size_model=default_model,
        )
    except RuntimeError:
        pass
    try:
        dets += detect_ball_in_window(video_path, search_box, size_model=default_model)
    except RuntimeError:
        pass

    dets.sort(key=lambda d: d.frame_idx)
    if not dets:
        return np.zeros((0, 2)), np.zeros(0, dtype=int), default_model

    world_all = [apply_homography(H, np.array(d.centroid)) for d in dets]
    frames_all = np.array([d.frame_idx for d in dets], dtype=int)

    # Fit the ball-size model to the ACTUAL detected radii (in-lane only, so the
    # out-of-lane false positives don't skew it). Gives the right ball size at
    # every depth instead of a hardcoded default tuned to one video.
    samples = [
        (d.visual_center[1], d.radius)
        for d, w in zip(dets, world_all)
        if d.radius and d.radius > 1.0 and abs(w[0]) < 2.0 and 0.0 < w[1] < 62.0
    ]
    model = fit_ball_size_model(samples, vp_y, fallback=default_model)
    return np.array(world_all), frames_all, model


def main() -> None:
    st.set_page_config(page_title="Better Bowl", page_icon=":bowling:")
    st.title("Better Bowl")
    st.caption("Upload your shot. Tap 5 calibration points. Get your trajectory.")

    uploaded = st.file_uploader("Upload your bowling shot", type=["mp4", "mov"])
    if uploaded is None:
        return

    video_path = _save_upload_to_temp(uploaded)
    total_frames = _frame_count(video_path)

    # Reference-calibration shortcut for the bundled sample video.
    ref_key = next((k for k in _REFERENCE_CALIB if k in uploaded.name), None)
    use_reference = False
    if ref_key is not None:
        use_reference = st.checkbox(
            f"Use reference calibration for the sample video ({ref_key}) — "
            "skips manual clicking",
            value=True,
        )

    if use_reference and ref_key is not None:
        calib_pts = _REFERENCE_CALIB[ref_key]
        st.session_state.calibration_confirmed = True
    else:
        default_idx = min(total_frames - 1, max(0, total_frames // 4))
        frame_idx = st.slider(
            "Calibration frame (slide to a clean lane view with no bowler in shot)",
            min_value=0,
            max_value=max(total_frames - 1, 0),
            value=default_idx,
        )
        if st.session_state.get("calib_frame_idx") != frame_idx:
            st.session_state.clicks = []
            st.session_state.pop("coarse_pending", None)
            st.session_state.pop("calibration_confirmed", None)
            st.session_state.calib_frame_idx = frame_idx

        frame = _extract_frame_at(video_path, frame_idx)
        if frame is None:
            st.error(_GENERIC_ERROR)
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        clicks = _capture_clicks(frame_rgb)
        if clicks is None:
            return

        calib_pts = _build_calib_pts(clicks)

        preview = _draw_calibration_preview(frame_rgb, calib_pts)
        if preview is None:
            st.error("Calibration math failed (degenerate point arrangement). Start over.")
            _reset_clicks_button()
            return

        st.success("Got all 5 calibration points.")
        st.subheader("Calibration preview")
        st.write(
            "Cyan quadrilateral = projected lane outline. Magenta circles = your 5 click "
            "positions labeled 1, 7, 10, BL, BR. The cyan box should hug the actual lane, "
            "and the pin circles should sit on the actual pins."
        )
        st.image(preview, width=_DISPLAY_WIDTH, caption="Calibration preview")

        if not st.session_state.get("calibration_confirmed", False):
            col_continue, col_reset = st.columns(2)
            if col_continue.button("Looks right - run analysis"):
                st.session_state.calibration_confirmed = True
                st.rerun()
            with col_reset:
                _reset_clicks_button()
            return

        _reset_clicks_button()

    output_dir = Path(tempfile.mkdtemp(prefix="bowlbetter_"))
    with st.spinner("Tracking the ball..."):
        raw_xy, raw_frames, size_model = _detect_world_trajectory(video_path, calib_pts)

    if len(raw_xy) == 0:
        st.error(_GENERIC_ERROR)
        return

    # Hard kinematic gate: drop out-of-lane false positives + backward jumps,
    # THEN fit. This is what keeps the full foul-line-to-pins trajectory instead
    # of the partial one the legacy physics-correction stage produces.
    clean_xy, clean_frames = gate_detections(raw_xy, raw_frames)
    if len(clean_xy) < 4:
        st.error(
            "Tracked the ball but too few points survived physics checks to "
            "draw a trajectory. Try a clearer shot or a different calibration frame."
        )
        return

    fps = get_fps(video_path)
    m = trajectory_metrics(clean_xy, clean_frames, fps)
    prof = speed_profile(clean_xy, clean_frames, fps)
    bp = (m["breakpoint_x_ft"], m["breakpoint_y_ft"])

    plot_path = output_dir / f"{video_path.stem}_trajectory.png"
    fig = plot_top_down(clean_xy, m["smoothed_xy"], bp, m["entry_angle_deg"], plot_path)
    plt.close(fig)

    st.subheader("Results")

    # --- Headline metrics ---
    r1 = st.columns(3)
    r1[0].metric("Entry angle", f"{m['entry_angle_deg']:.1f}°")
    r1[1].metric("Entry board", f"{m['entry_board']:.0f}")
    r1[2].metric("Total hook", f"{m['total_hook_ft']:.2f} ft")
    r2 = st.columns(3)
    r2[0].metric("Release speed", f"{m['release_speed_mph']:.1f} mph")
    r2[1].metric("Entry speed", f"{m['entry_speed_mph']:.1f} mph")
    r2[2].metric("Avg speed", f"{m['avg_speed_mph']:.1f} mph")
    r3 = st.columns(3)
    r3[0].metric("Breakpoint", f"({bp[0]:+.2f}, {bp[1]:.0f} ft)")
    r3[1].metric("Max speed", f"{m['max_speed_mph']:.1f} mph")
    r3[2].metric("Tracked points", f"{m['n_points']}")
    st.caption(
        f"{len(raw_frames)} raw detections; {len(clean_xy)} passed physics gating "
        f"(in-lane, moving down-lane). Trajectory spans "
        f"y = {m['y_min_ft']:.0f}-{m['y_max_ft']:.0f} ft."
    )

    # --- Annotated tracking video (ball + path + top-down minimap) ---
    st.subheader("Tracked video")
    try:
        with st.spinner("Rendering tracked video..."):
            # Draw the SMOOTH fitted trajectory, not the jittery raw detections:
            # the ball glides along one clean curve and the trail is smooth.
            dense_frames, dense_world = densify_trajectory(clean_xy, clean_frames, fps)
            H_w2i = np.linalg.inv(compute_homography(calib_pts, WORLD_POINTS))
            track = {}
            for f, w in zip(dense_frames, dense_world):
                contact = apply_homography(H_w2i, w)   # bottom of ball (lane plane)
                r = float(size_model.expected_radius(contact[1]))
                center = (float(contact[0]), float(contact[1]) - r)  # ball center above contact
                track[int(f)] = (center, (float(w[0]), float(w[1])), r)

            # Trim to the throw window so the clip is the action, not empty lane.
            f_lo = int(dense_frames[0]) - 20
            f_hi = int(dense_frames[-1]) + 25
            video_out = output_dir / f"{video_path.stem}_tracked.mp4"
            render_analysis_video(
                video_path, video_out, calib_pts, track, fps=fps,
                start_frame=max(0, f_lo), end_frame=f_hi,
            )
        st.video(str(video_out))
        st.caption(
            "Green circle = tracked ball. Cyan line = trajectory drawing itself. "
            "Top-right = top-down view building up as the ball travels."
        )
    except Exception as e:  # rendering is a bonus; never block the metrics
        st.warning(f"Couldn't render the tracked video ({e}). Showing the plot only.")

    # --- Top-down trajectory plot ---
    st.subheader("Top-down trajectory")
    st.image(str(plot_path))

    # --- Speed vs distance graph ---
    st.subheader("Speed down the lane")
    if len(prof["y_ft"]) >= 3:
        fig2, ax = plt.subplots(figsize=(7, 3))
        ax.scatter(prof["raw_y_ft"], prof["speed_mph_raw"], s=14, alpha=0.30,
                   color="tab:blue", label="per-frame (raw)")
        ax.plot(prof["y_ft"], prof["speed_mph"], color="tab:red", lw=2,
                label="physics model")
        ax.set_xlabel("distance down lane (ft)")
        ax.set_ylabel("ball speed (mph)")
        ax.grid(alpha=0.3)
        ax.legend()
        st.pyplot(fig2)
        plt.close(fig2)
        st.caption(
            "Red line = constant-deceleration physics fit (the reliable speed). "
            "Blue dots = noisy frame-to-frame estimates. The ball slows from "
            "release to the pins."
        )
    else:
        st.info("Not enough points for a speed graph.")

    # --- Full per-point data + CSV download ---
    st.subheader("All the data")
    times = (clean_frames - clean_frames[0]) / fps
    board = 20.0 - (clean_xy[:, 0] * 12.0) / (41.5 / 39.0)
    data = pd.DataFrame({
        "frame": clean_frames,
        "time_s": np.round(times, 3),
        "x_ft": np.round(clean_xy[:, 0], 3),
        "y_ft": np.round(clean_xy[:, 1], 2),
        "board": np.round(board, 1),
    })
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button(
        "Download data (CSV)",
        data.to_csv(index=False),
        file_name=f"{video_path.stem}_data.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
