"""Detect COCO birds and classify the detected crops."""
from functools import lru_cache

import cv2
import numpy as np
import onnxruntime as ort

from seen.birdtrace import BirdTrace


def detect(frame, detector, input_name, threshold, tiled):
    regions = [(0, 0, 640)]
    if tiled:
        regions += [(x, y, 400) for y in (0, 240) for x in (0, 240)]
    boxes, confidences = [], []
    for x, y, size in regions:
        crop = frame[y:y + size, x:x + size]
        pixels = cv2.dnn.blobFromImage(crop, 1 / 255, (640, 640), swapRB=True)
        scores = detector.run(None, {input_name: pixels})[0][0]
        if scores.shape[0] != 84:
            raise ValueError(f"Expected raw YOLOv8 COCO output, got {scores.shape}")
        candidates = np.flatnonzero((scores[4:].argmax(axis=0) == 14) & (scores[18] >= threshold))
        local = scores[:4, candidates].T * (size / 640)
        local[:, :2] += [x, y]
        local[:, :2] -= local[:, 2:] / 2
        boxes.extend(local.tolist())
        confidences.extend(scores[18, candidates].tolist())
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, confidences, threshold, 0.35)
    return [(boxes[i], confidences[i]) for i in np.asarray(keep, dtype=int).ravel()]


@lru_cache(maxsize=1)
def load_models(detector_path, model, labels):
    detector = ort.InferenceSession(str(detector_path), providers=[("CUDAExecutionProvider", {
        "cudnn_conv_algo_search": "HEURISTIC", "cudnn_conv_use_max_workspace": "0",
    })])
    if detector.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA unavailable for bird detector")
    classifier = BirdTrace(model, labels, "cuda")
    return detector, classifier


def run(frames, fps, detector_path, model, labels, threshold=0.25, tiled=False):
    detector, classifier = load_models(detector_path, model, labels)
    input_name = detector.get_inputs()[0].name
    rows = []
    for index, frame in enumerate(frames):
        birds = []
        for (x, y, w, h), confidence in detect(frame, detector, input_name, threshold, tiled):
            x1, y1, x2, y2 = np.clip(np.round([x, y, x + w, y + h]), 0, 640).astype(int)
            if x2 > x1 and y2 > y1:
                birds.append({"box": [int(v) for v in (x1, y1, x2, y2)],
                              "detection_score": confidence,
                              "predictions": classifier.classify_frame(frame[y1:y2, x1:x2])})
        rows.append({"time_s": index / fps, "birds": birds})
    return rows
