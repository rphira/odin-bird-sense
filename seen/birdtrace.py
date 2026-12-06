"""Run BirdTrace ONNX on labeled photos or video-frame crops."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

from .images import prepare_frame


class BirdTrace:
    def __init__(self, model, labels, device="cpu"):
        classes = json.loads(Path(labels).read_text(encoding="utf-8"))
        if [row["index"] for row in classes] != list(range(len(classes))):
            raise ValueError("BirdTrace classes must be ordered by output index")
        self.labels = [row["species_name"].replace("_", " ") for row in classes]
        provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[device]
        self.session = ort.InferenceSession(str(model), providers=[provider])
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"Could not initialize {provider}")

    def classify_frame(self, frame):
        pixels = prepare_frame(frame, np.float32, size=384)
        logits = self.session.run(["visual_logits"], {"image": pixels})[0][0]
        if logits.shape != (len(self.labels),) or not np.isfinite(logits).all():
            raise ValueError("Invalid BirdTrace output or class list")
        return [(self.labels[i], float(logits[i])) for i in np.argsort(-logits, kind="stable")[:5]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    classifier = BirdTrace(args.model, args.labels, args.device)
    for path in args.images:
        frame = cv2.imread(str(path))
        if frame is None:
            parser.error(f"Cannot decode {path}")
        started = perf_counter()
        predictions = classifier.classify_frame(frame)
        print(json.dumps({"image": str(path), "elapsed_ms": round((perf_counter() - started) * 1000, 1),
                          "predictions": predictions}))


if __name__ == "__main__":
    main()
