"""Identify birds in 32 kHz audio windows with BirdNET v3."""
import csv
from functools import lru_cache

import numpy as np

from run_jetson_v3_benchmark import session


@lru_cache(maxsize=1)
def load_model(model, labels):
    with open(labels, encoding="utf-8-sig", newline="") as stream:
        classes = {int(row["ix"]): row for row in csv.DictReader(stream)}
    return session(model), classes


def run(windows, model, labels, threshold):
    runner, classes = load_model(model, labels)
    input_name = runner.get_inputs()[0].name
    output_name = next(output.name for output in runner.get_outputs() if output.shape[-1] == len(classes))
    rows = []
    for start, end, samples in windows:
        scores = runner.run([output_name], {input_name: samples})[0][0]
        if not np.isfinite(scores).all():
            raise ValueError(f"Invalid BirdNET output at {start}s")
        detections = [
            {"species": classes[i]["common_name"], "score": float(scores[i])}
            for i in np.argsort(-scores)
            if scores[i] >= threshold and classes[i]["taxon_group"] == "Aves"
        ][:5]
        rows.append({"start_s": start, "end_s": end, "birds": detections})
    return rows
