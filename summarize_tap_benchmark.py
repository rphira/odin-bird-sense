"""Compare threshold decisions on paired tap trials."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np


def main():
    rows = json.loads(Path("data/benchmark/tap-expanded/manifest.json").read_text())
    reports = [json.loads(Path(f"results/tap-expanded-{d}.json").read_text()) for d in ("cpu","gpu")]
    cpu, gpu = reports
    for key in ("host", "model_sha256", "labels_sha256", "hop_samples", "threshold"):
        assert cpu[key] == gpu[key], key
    labels = Path(".stage/labels/en_us.txt").read_text(encoding="utf-8").splitlines()
    indices = {label.split("_",1)[0]:i for i,label in enumerate(labels)}
    clean = {}
    counts = defaultdict(list)
    differences = []
    disagreements = 0
    with np.load("results/tap-expanded-cpu.npz") as x, np.load("results/tap-expanded-gpu.npz") as y:
        for row, a, b in zip(rows,cpu["files"],gpu["files"],strict=True):
            name = row["id"]
            assert name == a["id"] == b["id"]
            assert row["sha256"] == a["sha256"] == b["sha256"]
            assert len(a["windows"]) == len(b["windows"]) == 1
            wa, wb = a["windows"][0], b["windows"][0]
            assert (wa["start"],wa["end"]) == (wb["start"],wb["end"])
            target = row["target"]
            i = indices[target]
            scores = float(x[name][0,i]),float(y[name][0,i])
            classes = set(wa["detections"]),set(wb["detections"])
            differences.append(float(np.max(np.abs(x[name]-y[name]))))
            disagreements += classes[0] != classes[1]
            parent = row["parent"]
            position = row["position"]
            if position == "clean":
                clean[parent] = scores, classes
            base_scores, base_classes = clean[parent]
            level = row["tap_db_relative_to_loud_segment"]
            result = scores[0]>=0.5,scores[1]>=0.5,scores[1]-base_scores[1],bool(classes[1]-base_classes[1])
            counts[("All",position,level)].append(result)
            counts[(target,position,level)].append(result)
    print("# Jetson digital tap benchmark\n")
    print("| Species | Placement | Tap level | Clips | CPU hits | GPU hits | Median GPU score change | GPU clips with a new alert |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (species,position,db), values in sorted(counts.items()):
        c,g,delta,extra = zip(*values)
        print(f"| {species} | {position} | {db if db is not None else 'n/a'} | {len(values)} | {sum(c)} | {sum(g)} | {median(delta):+.3f} | {sum(extra)} |")
    print(f"\nCPU/GPU differed on the above-threshold class set in {disagreements} of {len(rows)} windows. Maximum absolute score difference was {max(differences):.4f}.")


if __name__ == "__main__":
    main()
