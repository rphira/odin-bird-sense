"""Prepare BGR camera frames and map probability vectors to species."""
import cv2
import numpy as np


def prepare_frame(frame, dtype, size=224):
    rgb = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None], dtype=dtype)


def top_predictions(scores, labels):
    scores = scores.ravel()
    if scores.size != len(labels):
        raise ValueError(f"{scores.size} scores for {len(labels)} labels")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected finite classifier probabilities in [0, 1]")
    return [(labels[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:5]]
