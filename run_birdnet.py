"""Score 48 kHz mono PCM WAVs using identical windows across devices."""
import argparse
import hashlib
import json
import platform
import time
import wave
from pathlib import Path

import numpy as np
import tensorflow as tf

RATE = 48000
WINDOW = 3 * RATE


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def windows(path, hop):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path} requires 48 kHz mono PCM16")
        total = wav.getnframes()
        start = 0
        while start < total:
            wav.setpos(start)
            audio = np.frombuffer(wav.readframes(WINDOW), dtype="<i2").astype(np.float32) / 32768
            end = start + audio.size
            yield start / RATE, end / RATE, np.pad(audio, (0, WINDOW - audio.size))[None, :]
            if end == total:
                break
            start += hop


def predictor(args):
    if args.device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    else:
        devices = tf.config.list_physical_devices("GPU")
        if not devices:
            raise RuntimeError("GPU requested but TensorFlow cannot see a GPU")
        for device in devices:
            tf.config.experimental.set_memory_growth(device, True)
    tf.debugging.set_log_device_placement(args.trace)
    if args.lite:
        if args.device != "cpu":
            raise ValueError("The reference TFLite interpreter requires --device cpu")
        interpreter = tf.lite.Interpreter(model_path=str(args.model))
        interpreter.allocate_tensors()
        input_id = interpreter.get_input_details()[0]["index"]
        output_id = interpreter.get_output_details()[0]["index"]

        def evaluate(audio):
            interpreter.set_tensor(input_id, audio)
            interpreter.invoke()
            return interpreter.get_tensor(output_id)[0]
    else:
        device = "/GPU:0" if args.device == "gpu" else "/CPU:0"
        with tf.device(device):
            model = tf.saved_model.load(str(args.model))
            signature = model.signatures["basic"]

        def evaluate(audio):
            with tf.device(device):
                return signature(inputs=tf.convert_to_tensor(audio))["scores"].numpy()[0]
    return evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "model", "labels", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lite", action="store_true")
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--hop-seconds", type=float, default=3.0)
    args = parser.parse_args()
    hop = round(args.hop_seconds * RATE)
    if not 1 <= hop <= WINDOW:
        parser.error("hop must be between one sample and three seconds")
    labels = args.labels.read_text(encoding="utf-8-sig").splitlines()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    begin = time.perf_counter()
    evaluate = predictor(args)
    evaluate(np.zeros((1, WINDOW), dtype=np.float32))
    model_files = [args.model] if args.lite else sorted(p for p in args.model.rglob("*") if p.is_file())
    report = dict(device=args.device, host=platform.node(), tensorflow=tf.__version__,
                  backend="tflite" if args.lite else "savedmodel", hop_samples=hop, threshold=0.5,
                  startup_and_warmup_s=time.perf_counter() - begin, labels_sha256=digest(args.labels),
                  model_sha256={str(p.relative_to(args.model.parent)): digest(p) for p in model_files},
                  files=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores_by_file = {}
    for row in manifest:
        path = args.manifest.parent / row["wav"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Hash mismatch for {path}")
        records, raw = [], []
        begin = time.perf_counter()
        for start, end, audio in windows(path, hop):
            tick = time.perf_counter()
            logits = evaluate(audio)
            elapsed = time.perf_counter() - tick
            if logits.shape != (len(labels),) or not np.isfinite(logits).all():
                raise ValueError(f"Invalid scores for {path} at {start}")
            scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
            raw.append(scores)
            records.append(dict(start=start, end=end, inference_s=elapsed,
                                detections={labels[i]: float(scores[i]) for i in np.flatnonzero(scores >= 0.5)}))
        report["files"].append(dict(id=row["id"], sha256=row["sha256"], windows=records,
                                    processing_s=time.perf_counter() - begin))
        scores_by_file[row["id"]] = np.asarray(raw)
    np.savez_compressed(args.out.with_suffix(".npz"), **scores_by_file)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
