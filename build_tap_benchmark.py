"""Build paired digital tap trials from correctly detected source windows."""
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("data/benchmark")
OUT = ROOT / "tap-expanded"
RATE = 48000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms(audio):
    return float(np.sqrt(np.mean(audio**2)))


def main():
    OUT.mkdir(exist_ok=True)
    tap_path = ROOT / "tap-test/tap-excerpt.wav"
    tap, rate = sf.read(tap_path)
    assert rate == RATE
    reference = json.loads(Path("results/benchmark-gpu.json").read_text())
    source_rows = json.loads((ROOT / "manifest.json").read_text())
    rows = []
    for source, result in zip(source_rows, reference["files"], strict=True):
        if source["condition"] != "clean":
            continue
        assert source["id"] == result["id"]
        target = source["target"]
        candidates = [
            (score, window) for window in result["windows"]
            for label, score in window["detections"].items() if label.split("_", 1)[0] == target
        ]
        if not candidates:
            continue
        _, window = max(candidates, key=lambda pair: pair[0])
        path = ROOT / source["wav"]
        recording, rate = sf.read(path)
        assert rate == RATE
        bird = recording[round(window["start"]*RATE):round(window["end"]*RATE)]
        step = RATE // 40
        offsets = list(range(0, len(bird)-len(tap)+1, step))
        energy = {i:rms(bird[i:i+len(tap)]) for i in offsets}
        over = max(offsets, key=energy.get)
        gaps = [i for i in offsets if abs(i-over) >= len(tap)]
        if not gaps:
            raise ValueError(f"No non-overlapping gap candidate for {source['id']}")
        gap = min(gaps, key=energy.get)
        mixes = [("clean", None, None, 0.0, bird)]
        for position, offset in (("over", over), ("gap", gap)):
            for level in (-12, -6, 0):
                gain = energy[over] / rms(tap) * 10**(level/20)
                mixed = bird.copy()
                mixed[offset:offset+len(tap)] += gain*tap
                mixes.append((position, level, offset, gain, mixed))
        attenuation = min(1.0, 0.98 / max(np.max(np.abs(m[-1])) for m in mixes))
        for position, level, offset, gain, audio in mixes:
            name = f"{source['parent']}-{position}" + (f"-{level:+d}dB" if level is not None else "")
            wav = OUT / (name + ".wav")
            sf.write(wav, audio*attenuation, RATE, subtype="PCM_16")
            rows.append(dict(id=name, wav=wav.name, sha256=sha(wav), target=target,
                             parent=source["parent"], source=source["source"], source_sha256=sha(path),
                             source_start_s=source["source_offset_s"]+window["start"],
                             position=position, tap_db_relative_to_loud_segment=level,
                             tap_offset_s=offset/RATE if offset is not None else None,
                             tap_sha256=sha(tap_path), tap_gain=gain, common_gain=attenuation,
                             loud_segment_rms=energy[over], quiet_segment_rms=energy[gap],
                             placement_basis="highest and lowest non-overlapping 150 ms RMS; no manual call boundaries"))
    (OUT / "manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print("Source clips by species:", {s:sum(r["position"]=="clean" and r["target"]==s for r in rows) for s in sorted({r["target"] for r in rows})})
    print("Total WAVs:", len(rows))


if __name__ == "__main__":
    main()
