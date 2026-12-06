"""Run BirdNET on live three-second microphone windows on Jetson."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from run_birdnet import RATE, WINDOW, predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--capture-device", default="plughw:CARD=WEBCAM,DEV=0")
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()
    if args.seconds <= 0 or args.seconds % 3:
        parser.error("--seconds must be a positive multiple of three")
    args.lite = args.trace = False
    evaluate = predictor(args)
    evaluate(np.zeros((1, WINDOW), dtype=np.float32))
    labels = args.labels.read_text(encoding="utf-8-sig").splitlines()
    command = ["arecord", "-q", "-D", args.capture_device, "-t", "raw",
               "-c", "1", "-r", str(RATE), "-f", "S16_LE", "-d", str(args.seconds)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with subprocess.Popen(command, stdout=subprocess.PIPE) as capture, args.out.open("w") as report:
        try:
            for start in range(0, args.seconds, 3):
                raw = capture.stdout.read(WINDOW * 2)
                if len(raw) != WINDOW * 2:
                    raise RuntimeError(f"Short microphone read at {start} s ({len(raw)} bytes)")
                audio = np.frombuffer(raw, dtype="<i2").astype(np.float32)[None, :] / 32768
                tick = time.monotonic()
                logits = evaluate(audio)
                finished = time.monotonic()
                if logits.shape != (len(labels),) or not np.isfinite(logits).all():
                    raise RuntimeError(f"Invalid model scores at {start} s")
                scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
                row = dict(start=start, end=start + 3, inference_s=finished - tick,
                           arrival_lag_s=tick - started - (start + 3),
                           detections={labels[i]: float(scores[i]) for i in np.flatnonzero(scores >= 0.5)})
                report.write(json.dumps(row) + "\n")
                report.flush()
            if capture.wait(timeout=5):
                raise RuntimeError("arecord exited with an error")
        finally:
            if capture.poll() is None:
                capture.terminate()


if __name__ == "__main__":
    main()
