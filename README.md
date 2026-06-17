# Better Bowl

A Python computer-vision tool that turns a video of a bowling shot into analysis:
top-down ball trajectory, entry angle, breakpoint, and ball speed — plus an
annotated tracking video.

You calibrate the lane once (mark its 4 corners), the tool automatically tracks
the ball down the lane, and it reports the shot. There's a **Streamlit web app**
for interactive use (upload a video on your phone, get results) and a **headless
batch harness** for analyzing many shots and grading them automatically.

> Scope: this repo is the **backend CV / analysis pipeline only** — there is no
> iOS app or marketing website here.

## What it produces

- **Top-down trajectory plot** rendered as a real bowling lane: numbered pins
  (1–10 in USBC layout), board-number axis along the top (board 20 = center),
  and a stats panel with release board, breakpoint board, entry board, and
  entry angle
- **Entry angle** (degrees into the pocket) and **breakpoint** (where the ball
  is furthest out before hooking) — both in feet *and* as a board number
- **Ball speed** — release, entry, and average (mph), plus a speed-vs-distance
  graph fit with a constant-deceleration physics model
- **Total hook** and entry-board number
- An **annotated tracking video** (H.264 via imageio-ffmpeg): the ball circled
  and tracked with a snapped, smoothed center; the trajectory drawing itself;
  a top-down minimap filling in as the ball travels; trimmed to the throw
  window so you're watching action, not empty lane
- A **per-frame data table** (downloadable CSV) — frame, time, x, y, board

## Requirements

- Python 3.11+ (works on 3.13)
- The packages in `requirements.txt`

```bash
pip install -r requirements.txt
```

On Windows with Anaconda, install into and run from your `(base)` environment
(use `python`, not `py`). The H.264 tracking video needs `imageio-ffmpeg`, which
`requirements.txt` includes.

## Running the web app

```bash
streamlit run streamlit_app.py
```

This opens `http://localhost:8501` in your browser. Then:

1. Upload a bowling shot video (`.mp4` / `.mov`, recorded from behind the bowler down the lane).
2. Pick a calibration frame where the bowler isn't blocking the lane.
3. Mark the **4 corners of the lane** (two at the foul line, two at the back by the pins). Each corner is a rough click followed by a precise click on a magnified view. "Try auto-detect" attempts to pre-fill them, but it's best-effort — verify and fix any corner that's off.
4. Confirm the preview, then read the results: tracked video, top-down plot, speed graph, metrics, and data table.

For the bundled sample (`data/Img 5284.mp4`), keep "Use reference calibration"
checked to skip manual calibration.

To use it from a phone on the same Wi-Fi:

```bash
streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

then open `http://<your-laptop-ip>:8501` on the phone.

## Running the command-line pipeline

```bash
python run.py "data/Img 5284.mp4" --auto-track
```

## Batch harness (analyze + grade many shots)

Run the analysis headlessly on one or more shots and grade each on a
**plausibility score** (0–100) — how physically believable the result is
(decelerates, stays in the lane, covers the lane, sane speed and entry angle).
No browser, no clicking; it's the fast loop for improving the analysis.

```bash
python scripts/batch_analyze.py                 # the bundled sample
python scripts/batch_analyze.py --calib calib.json --csv results.csv
python scripts/batch_analyze.py --sweep         # tune detection knobs by score
```

`calib.json` maps a video path to its 5-row calibration points (image px, in
`[1-pin, 7-pin, 10-pin, BL, BR]` order).

## Project structure

```
better-bowl-app/
├── streamlit_app.py        # web app (upload → calibrate → results)
├── run.py                  # command-line entry point
├── bowlbetter/             # the analysis library
│   ├── analyze.py          # headless detection → gate → metrics (shared core)
│   ├── ball_detection.py   # per-frame ball detection (Hough + MOG2)
│   ├── ball_size.py        # perspective ball-size model
│   ├── autocalibrate.py    # lane detection + 4-corner calibration
│   ├── homography.py       # image ↔ lane-plane mapping
│   ├── kinematics.py       # physics gate, trajectory fit, speed, smoothing
│   ├── plausibility.py     # 0–100 quality score (no ground truth needed)
│   ├── analysis_video.py   # annotated H.264 tracking video
│   ├── plotting.py         # top-down trajectory plot
│   ├── geometry.py         # USBC lane/pin constants
│   └── ...
├── scripts/
│   └── batch_analyze.py    # batch harness + parameter sweep
├── tests/                  # pytest suite (run: pytest)
└── data/                   # sample video
```

## How it works (short version)

1. **Calibrate** — 4 clicked lane corners fit a homography mapping the camera
   image to the flat lane in real-world feet.
2. **Detect** — the ball is detected each frame (Hough circles with an MOG2
   fallback), constrained by a data-fitted perspective size model.
3. **Gate** — hard physics rules drop anything that can't be the ball: out of
   the lane, or moving backward up the lane.
4. **Fit + measure** — a smooth curve is fit to the surviving points; entry
   angle, breakpoint, and speed are read off it.
5. **Render** — results, plots, and the annotated tracking video.

## Tests

```bash
pytest
```

303 tests covering the geometry, ball detection, kinematic gate, smoothing,
plot rendering (pin numbers, board axis, stats panel), plausibility score, and
calibration math.

## Restore points

The current working state is tagged so future changes can't quietly break it.

```bash
git tag                          # list restore points
git checkout v1-working          # look at the v1 known-good
git reset --hard v1-working      # restore back to v1
```

## Common gotchas

- **Use `python`, not `py`, on Windows with Anaconda.** The `(base)` env has
  numpy / opencv / streamlit / imageio-ffmpeg installed; the bare `py` launcher
  doesn't. Same for the app: `python -m streamlit run streamlit_app.py`.
- **Stale Streamlit server.** Closing the terminal can leave a Python process
  listening on port 8501 with old code in memory, so a fresh `streamlit run`
  silently picks port 8502 and your browser at 8501 still shows the old code.
  Always restart with:
  ```powershell
  Get-Process python,streamlit -ErrorAction SilentlyContinue | Stop-Process -Force
  python -m streamlit run streamlit_app.py
  ```
  Confirm it prints `Local URL: http://localhost:8501` (not 8502).

## Reference

`BowlBetterV1.m` is the original MATLAB prototype the Python port is based on;
MATLAB is the source of truth for the core trajectory math.
