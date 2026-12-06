"""Mix a labeled target interval with one or more aligned interference tracks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def read(path):
    signal, rate = sf.read(path, dtype="float64")
    if rate != 48000 or signal.ndim != 1:
        raise ValueError(f"{path} requires mono 48 kHz audio")
    return signal


def source(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--interval", nargs=2, type=float, required=True, metavar=("START", "END"))
    parser.add_argument("--background", type=Path, nargs="+", required=True)
    parser.add_argument("--snr-db", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    target = read(args.target)
    start, end = [round(s * 48000) for s in args.interval]
    if not 0 <= start < end <= len(target):
        parser.error("Target interval must lie inside the target WAV")
    noise = np.zeros_like(target)
    for path in args.background:
        track = read(path)
        if len(track) < len(target):
            parser.error(f"{path} must cover the target duration")
        noise += track[:len(target)]
    target_rms = np.sqrt(np.mean(target[start:end] ** 2))
    noise_rms = np.sqrt(np.mean(noise[start:end] ** 2))
    if min(target_rms, noise_rms) == 0:
        parser.error("Both target and background must contain energy in the labeled interval")
    gain = target_rms / noise_rms * 10 ** (-args.snr_db / 20)
    mixed = target + gain * noise
    attenuation = min(1.0, 0.99 / np.max(np.abs(mixed))) if mixed.any() else 1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, attenuation * mixed, 48000, subtype="PCM_16")
    recipe = dict(id=args.out.stem, wav=args.out.name, sha256=source(args.out)["sha256"],
                  target=args.species, interval=args.interval, target_source=source(args.target),
                  backgrounds=[source(p) for p in args.background], source_offset_s=0,
                  background_gain=gain, common_gain=attenuation,
                  achieved_snr_db=20 * np.log10(target_rms / (gain * noise_rms)))
    args.out.with_suffix(".json").write_text(json.dumps([recipe], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
