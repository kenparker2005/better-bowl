"""Per-frame ball tracking via matplotlib click/space/enter input."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _wait_for_input(fig):
    """Block until the user clicks, presses space, or presses enter.

    Returns ("click", (x, y)) | ("space", None) | ("enter", None) | None.
    None means the figure was closed before any input was given.
    """
    result = {"value": None}

    def on_click(event):
        if event.button == 1 and event.inaxes is not None:
            result["value"] = ("click", (event.xdata, event.ydata))
            fig.canvas.stop_event_loop()

    def on_key(event):
        if event.key == " ":
            result["value"] = ("space", None)
            fig.canvas.stop_event_loop()
        elif event.key == "enter":
            result["value"] = ("enter", None)
            fig.canvas.stop_event_loop()

    def on_close(event):
        fig.canvas.stop_event_loop()

    cid_click = fig.canvas.mpl_connect("button_press_event", on_click)
    cid_key = fig.canvas.mpl_connect("key_press_event", on_key)
    cid_close = fig.canvas.mpl_connect("close_event", on_close)
    try:
        fig.canvas.start_event_loop(timeout=-1)
    finally:
        fig.canvas.mpl_disconnect(cid_click)
        fig.canvas.mpl_disconnect(cid_key)
        fig.canvas.mpl_disconnect(cid_close)
    return result["value"]


def track_ball(video_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Show each frame and collect ball clicks.

    Returns (image_xy, frame_indices): an (N, 2) array of clicked (x, y) pixel
    coordinates and an (N,) array of the 0-indexed frame indices they came from.

    Controls: left click = bottom of ball (where it touches the lane), space = skip frame, enter = done.
    """
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)

        fig, ax = plt.subplots()
        ax.set_axis_off()
        img_artist = None

        # ginput shows internally; our event loop must do it on GUI backends.
        if plt.get_backend().lower() != "agg":
            plt.show(block=False)

        image_xy: list[tuple[float, float]] = []
        frame_indices: list[int] = []
        frame_idx = -1

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_idx += 1
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                if img_artist is None:
                    img_artist = ax.imshow(frame_rgb)
                else:
                    img_artist.set_data(frame_rgb)

                ax.set_title(
                    f"Frame {frame_idx + 1} | Time {frame_idx / fps:.3f} s\n"
                    "LEFT CLICK = bottom of ball (where it touches the lane) | SPACE = skip | ENTER = done"
                )
                fig.canvas.draw_idle()

                action = _wait_for_input(fig)
                if action is None:
                    break

                kind, payload = action
                if kind == "click":
                    x, y = payload
                    image_xy.append((x, y))
                    frame_indices.append(frame_idx)
                elif kind == "enter":
                    break
                # "space" → fall through to next iteration without recording
        finally:
            plt.close(fig)
    finally:
        cap.release()

    if not image_xy:
        raise RuntimeError(
            "No ball clicks recorded. You must left-click the ball at least once."
        )

    return np.array(image_xy, dtype=float), np.array(frame_indices, dtype=int)
