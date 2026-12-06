"""Compare ODIN pilot outputs, preserving file and window alignment."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    outputs = [json.loads(p.read_text()) for p in args.reports]
    reference = outputs[0]
    for path, report in zip(args.reports, outputs):
        timings = [w["inference_s"] for f in report["files"] for w in f["windows"]]
        print(f"{path.stem}: {len(timings)} windows, median inference {1000 * median(timings):.1f} ms")
        reference_ids = [f["id"] for f in reference["files"]]
        if [f["id"] for f in report["files"]] != reference_ids:
            raise ValueError(f"{path}: different manifest")
        for first, current in zip(reference["files"], report["files"]):
            if first["sha256"] != current["sha256"]:
                raise ValueError("Mismatched audio")
            def boundaries(item):
                return [(w["start"], w["end"]) for w in item["windows"]]
            if boundaries(first) != boundaries(current):
                raise ValueError("Mismatched window boundaries")
            print(" ", current["id"], [w["detections"] for w in current["windows"]])
    pb = [(path, report) for path, report in zip(args.reports, outputs) if report["backend"] == "savedmodel"]
    if len(pb) == 2:
        (a, first), (b, second) = pb
        for key in ["host", "model_sha256", "labels_sha256", "hop_samples", "threshold"]:
            if first[key] != second[key]:
                raise ValueError(f"Unmatched Jetson {key}")
        with np.load(a.with_suffix(".npz")) as x, np.load(b.with_suffix(".npz")) as y:
            for name in x.files:
                print(name, "max score difference", float(np.max(np.abs(x[name] - y[name]))),
                      "threshold crossings", np.count_nonzero((x[name] >= 0.5) != (y[name] >= 0.5)))


if __name__ == "__main__":
    main()
