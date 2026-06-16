"""CLI entry point. Usage: python run.py <video_path> [--replot] [--no-reject] [--auto-track]"""

import sys
from pathlib import Path

from bowlbetter.pipeline import replot_from_cache, run_pipeline


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    replot     = "--replot"     in argv;  argv = [a for a in argv if a != "--replot"]
    reject     = "--no-reject" not in argv; argv = [a for a in argv if a != "--no-reject"]
    auto_track = "--auto-track" in argv;  argv = [a for a in argv if a != "--auto-track"]
    save_video = "--save-video" in argv;  argv = [a for a in argv if a != "--save-video"]
    review     = "--review"     in argv;  argv = [a for a in argv if a != "--review"]

    if review and not auto_track:
        print("Error: --review requires --auto-track", file=sys.stderr)
        return 1

    if len(argv) != 1:
        print(
            "Usage: python run.py <video_path> "
            "[--replot] [--no-reject] [--auto-track] [--save-video] [--review]",
            file=sys.stderr,
        )
        return 1

    video_path = Path(argv[0])
    if not video_path.exists():
        print(f"Video not found: {video_path}", file=sys.stderr)
        return 1

    try:
        if replot:
            replot_from_cache(video_path, reject=reject)
        else:
            run_pipeline(
                video_path,
                reject=reject,
                auto_track=auto_track,
                save_video=save_video,
                review=review,
            )
    except (RuntimeError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
