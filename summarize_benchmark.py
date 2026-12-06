"""Summarize paired ODIN benchmark outputs at confidence 0.5."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

root = Path("results")
manifest = json.loads(Path("data/benchmark/manifest.json").read_text())
cpu, gpu = [json.loads((root / f"benchmark-{device}.json").read_text()) for device in ("cpu", "gpu")]
for key in ("host", "model_sha256", "labels_sha256", "hop_samples", "threshold"):
    assert cpu[key] == gpu[key], key
counts = defaultdict(lambda: [0, 0, 0])
controls = defaultdict(lambda: [0, 0, 0])
alerts_differ = 0
benchmark_species = {row['target'] for row in manifest if row['target']}
for row, c, g in zip(manifest, cpu["files"], gpu["files"], strict=True):
    assert row["id"] == c["id"] == g["id"]
    assert row["sha256"] == c["sha256"] == g["sha256"]
    assert [(w["start"], w["end"]) for w in c["windows"]] == [(w["start"], w["end"]) for w in g["windows"]]
    detected = [{name.split("_", 1)[0] for w in f["windows"] for name in w["detections"]} for f in (c, g)]
    alerts_differ += sum(a["detections"].keys() != b["detections"].keys() for a, b in zip(c["windows"], g["windows"]))
    if row["target"]:
        bucket = counts[(row["condition"], row.get("snr_db"))]
        hits = [row["target"] in names for names in detected]
    else:
        bucket = controls[row["condition"]]
        hits = [bool(names & benchmark_species) for names in detected]
    bucket[0] += 1
    bucket[1] += hits[0]
    bucket[2] += hits[1]
print("| Condition | dB | Files | CPU target detected | GPU target detected |")
print("| --- | ---: | ---: | ---: | ---: |")
for (condition, db), (n, c, g) in counts.items():
    print(f"| {condition} | {db if db is not None else 'n/a'} | {n} | {c} | {g} |")
print("\nControls with an alert for one of the three target species, total / CPU / GPU:", dict(controls))
for report in (cpu, gpu):
    times = np.array([window["inference_s"] for f in report["files"] for window in f["windows"]])
    print(f"{report['device'].upper()} {len(times)} windows, median {np.median(times)*1000:.1f} ms, p95 {np.percentile(times,95)*1000:.1f} ms")
print("Windows with different above-threshold class sets:", alerts_differ)
