"""Batch harness: run the shot analysis on many videos, grade each, print a table.

Usage:
    py scripts/batch_analyze.py                      # runs the bundled sample
    py scripts/batch_analyze.py --calib calib.json   # your own videos
    py scripts/batch_analyze.py --csv results.csv    # also write a CSV
    py scripts/batch_analyze.py --sweep              # tune detection knobs

calib.json maps a video path to its 5-row calib_pts (image px), in
WORLD_POINTS order [1-pin, 7-pin, 10-pin, BL, BR]:

    { "data/Img 5284.mp4": [[726.6,499.9],[674.4,498.4],[781.7,495.5],
                            [65.2,808.8],[699.1,811.7]] }

No browser, no clicking — this is the fast loop for improving the analysis.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bowlbetter.analyze import analyze_shot  # noqa: E402
from bowlbetter.plausibility import plausibility_score  # noqa: E402

# Reference calibration for the bundled sample, so the harness runs out of the box.
_REFERENCE_CALIB = {
    "data/Img 5284.mp4": [
        [726.61, 499.85], [674.39, 498.40], [781.73, 495.50],
        [65.20, 808.80], [699.05, 811.70],
    ],
}


def _load_calibs(calib_json: str | None) -> dict[str, np.ndarray]:
    raw = dict(_REFERENCE_CALIB)
    if calib_json:
        with open(calib_json) as f:
            raw.update(json.load(f))
    return {v: np.array(pts, dtype=float) for v, pts in raw.items()}


def _run_one(video: str, calib: np.ndarray, **detect_kwargs) -> dict:
    result = analyze_shot(video, calib, **detect_kwargs)
    grade = plausibility_score(result["metrics"], result["clean_xy"], result["n_raw"])
    m = result["metrics"]
    return {
        "video": Path(video).name,
        "ok": result["ok"],
        "n_clean": result["n_clean"],
        "n_raw": result["n_raw"],
        "entry_angle": round(m.get("entry_angle_deg", float("nan")), 1),
        "avg_mph": round(m.get("avg_speed_mph", float("nan")), 1),
        "y_span_ft": round(m.get("y_max_ft", 0) - m.get("y_min_ft", 0), 0),
        "score": grade["score"],
        "notes": "; ".join(grade["notes"]),
    }


def _print_table(rows: list[dict]) -> None:
    cols = ["video", "ok", "n_clean", "entry_angle", "avg_mph", "y_span_ft", "score", "notes"]
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    line = "  ".join(c.ljust(widths[c]) for c in cols)
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
    if rows:
        avg = sum(r["score"] for r in rows) / len(rows)
        print(f"\nMean plausibility score: {avg:.1f} / 100   ({len(rows)} shots)")


def _sweep(calibs: dict[str, np.ndarray]) -> None:
    """Vary detection-window knobs and report the setting with the best mean score."""
    early_starts = [20, 25, 30, 35]
    early_box_xs = [(450, 850), (500, 850), (500, 900)]
    print("Sweeping detection knobs (early_start x early_box_x)...\n")
    best = None
    for start, box_x in itertools.product(early_starts, early_box_xs):
        scores = []
        for video, calib in calibs.items():
            if not Path(video).exists():
                continue
            r = _run_one(
                video, calib,
                early_window=(start, 60), early_box_x=box_x,
            )
            scores.append(r["score"])
        if not scores:
            continue
        mean = sum(scores) / len(scores)
        print(f"  early_start={start:>2}  early_box_x={box_x}  ->  mean score {mean:.1f}")
        if best is None or mean > best[0]:
            best = (mean, start, box_x)
    if best:
        print(f"\nBest: early_start={best[1]}, early_box_x={best[2]}  (mean score {best[0]:.1f})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Batch-analyze bowling shots and grade them.")
    ap.add_argument("--calib", help="JSON mapping video path -> 5-row calib_pts")
    ap.add_argument("--csv", help="write results to this CSV file")
    ap.add_argument("--sweep", action="store_true", help="sweep detection knobs for the best score")
    args = ap.parse_args(argv)

    calibs = _load_calibs(args.calib)

    if args.sweep:
        _sweep(calibs)
        return 0

    rows = []
    for video, calib in calibs.items():
        if not Path(video).exists():
            print(f"(skip, not found) {video}")
            continue
        rows.append(_run_one(video, calib))

    if not rows:
        print("No videos analyzed. Pass --calib with paths that exist.")
        return 1

    _print_table(rows)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
