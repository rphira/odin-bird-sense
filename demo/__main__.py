"""Run Odin Seen and Heard concurrently on a downloaded video."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from . import description, heard, media, seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tiled-seen", action="store_true")
    parser.add_argument("--seen-threshold", type=float, default=0.25)
    for name in ("detector", "vision-model", "vision-labels", "audio-model", "audio-labels", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.seconds <= 0 or args.fps <= 0 or not all(0 <= score <= 1 for score in (args.threshold, args.seen_threshold)):
        parser.error("Use positive duration and frame rate, and a threshold in [0, 1]")

    report = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def analyze(args):
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as workers:
        visible = workers.submit(lambda: seen.run(
            media.frames(args.ffmpeg, args.video, args.seconds, args.fps), args.fps,
            args.detector, args.vision_model, args.vision_labels, args.seen_threshold, args.tiled_seen))
        audible = workers.submit(heard.run, media.windows(args.ffmpeg, args.video, args.seconds),
                                 args.audio_model, args.audio_labels, args.threshold)
        report = {"video": str(args.video), "fps": args.fps, "audio_threshold": args.threshold,
                  "seen_threshold": args.seen_threshold,
                  "seen": visible.result(), "heard": audible.result(), "elapsed_s": perf_counter() - started}
    if not report["seen"] or not report["heard"]:
        raise RuntimeError("Expected decoded frames and audio from the source file")
    report["description"] = description.describe(report, description.load_index())
    return report


if __name__ == "__main__":
    main()
