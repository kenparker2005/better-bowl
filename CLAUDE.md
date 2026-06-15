# Better Bowl App — Backend Pipeline

## Project Overview

Better Bowl is a bowling coaching tool. The goal of this codebase is a **Python pipeline** that takes a video of a bowling throw as input and produces analysis as output — top-down trajectory, entry angle, ball speed, and breakpoint location.

There is no iOS app in scope for this repo. We are building the backend CV/analysis pipeline only.

## Project Phases

- **Phase 1 — Manual pipeline (complete)**: port of the MATLAB reference. User clicks 5 calibration points and the ball center on each tracked frame; pipeline computes homography, smooths the trajectory, rejects outliers (Hampel + lane-bounds), and produces a top-down plot + entry angle + breakpoint. Includes a cache + `--replot` for fast iteration.
- **Phase 2 — Calibration autodetection (complete, semi-auto)**: full pin-blob detection didn't pan out (back-row pins occluded behind front pins), so Phase 2 landed as a **three-click flow split across two frames**: lane-6 BL/BR clicked on the clean lane frame (foul line + VP + lane outline detected from there), then 1-pin clicked on the standing-pins frame. 7- and 10-pin world positions are computed from USBC geometry (1.5 ft off centerline, 60 + 1.5·√3 ft downlane) and projected through the fitted homography. Lives in `bowlbetter/autocalibrate.py` and `scripts/three_click_calibration.py`. **Not yet wired into `run.py`** — the main pipeline still uses the Phase 1 5-click flow.
- **Phase 3 — Ball-tracking autodetection (current)**: replace per-frame ball clicks with automatic detection over the throw window (frames 60-120 for `data/Img 5284.mp4`). Stationary camera; lane-6 outline already available from Phase 2 as a spatial filter.

### Known gaps carried forward

- **Auto clean-frame picker.** Autocalibration is run against single still frames (lane geometry on frame 200, 1-pin click on frame 0 for `data/Img 5284.mp4`); both are hardcoded. Generalizing to arbitrary videos needs a helper that scans for the cleanest frame (no person in the approach area, minimal motion, foul line and pin deck both visible) and a separate scan for the frame range with a ball in flight.
- **Phase 2 → `run.py` integration.** The three-click calibration is a standalone script; the production pipeline still routes through Phase 1's `calibrate()` in `bowlbetter/calibration.py`. Wiring it in is a separate task once we trust the homography output.
- **Phase 1 `WORLD_POINTS` legacy values.** `geometry.py` still uses the MATLAB-port 7-pin at `(-1, 59)` / 10-pin at `(+1, 59)` for backward compat with Phase 1 caches. Phase 2 uses the correct USBC values `(±1.5, 60+1.5·√3)`. The discrepancy is acceptable as long as the two phases don't get mixed inside a single run.

## Owner Context

The owner (Ken) is new to Python and CV. Explain decisions in plain language. Propose plans before writing code. Work in small, reviewable increments.

## Reference Implementation

`BowlBetterV1.m` is a working MATLAB prototype that proves the core math works. It:
1. Loads a video
2. Prompts the user to click 5 calibration points: bottom of 1-pin, 7-pin, 10-pin, foul line left corner, foul line right corner
3. Computes a homography matrix from those 5 points to a top-down lane view
4. Prompts the user to click the ball center in each frame
5. Applies the homography to the clicked ball positions
6. Smooths the trajectory with a moving average
7. Outputs: top-down plot, entry angle, breakpoint coordinates

The Python port must produce output equivalent to MATLAB on the same inputs. MATLAB is the source of truth for correctness.

## Lane Geometry (USBC standard)

- Lane width: 41.5 inches (3.46 ft)
- Pin distance from foul line: 60 ft
- Pin spacing: 12 inches (1 ft) between adjacent pins
- The 1-pin is centered. The 7-pin is back-left corner of the pin triangle. The 10-pin is back-right corner.

## Pipeline Architecture

### Click convention

Calibration and tracking clicks must land on the **point that touches the lane plane**, not the geometric center of the object:

- Calibration: bottom of each pin, foul-line corners.
- Tracking: bottom of the ball (where it contacts the lane).

The homography maps points on the lane plane to top-down world coordinates. A bowling ball's center sits ~4 inches above the lane, so a center-click projects to a position slightly offset from the ball's actual location on the lane. Clicking the bottom keeps the input on the plane the homography assumes, eliminating that bias.

## gstack

For all web browsing, use the `/browse` skill from gstack. Never use `mcp__claude-in-chrome__*` tools.

Available gstack skills:

`/office-hours`, `/plan-ceo-review`, `/plan-eng-review`, `/plan-design-review`, `/design-consultation`, `/design-shotgun`, `/design-html`, `/review`, `/ship`, `/land-and-deploy`, `/canary`, `/benchmark`, `/browse`, `/connect-chrome`, `/qa`, `/qa-only`, `/design-review`, `/setup-browser-cookies`, `/setup-deploy`, `/setup-gbrain`, `/retro`, `/investigate`, `/document-release`, `/document-generate`, `/codex`, `/cso`, `/autoplan`, `/plan-devex-review`, `/devex-review`, `/careful`, `/freeze`, `/guard`, `/unfreeze`, `/gstack-upgrade`, `/learn`