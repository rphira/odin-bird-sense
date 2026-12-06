"""Build the ODIN two-file pilot (run from the project directory)."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd

directory = Path("data/pilot")
directory.mkdir(parents=True, exist_ok=True)
original = directory / "XC1002645.mp3"
if not original.exists():
    urlretrieve("https://xeno-canto.org/1002645/download", original)
samples, rate = sf.read(original, dtype="float32", always_2d=True)
factor = gcd(rate, 48000)
signal = resample_poly(samples.mean(axis=1), 48000 // factor, rate // factor)
# Preserve headroom after resampling. Both inputs have identical durations.
signal /= max(1.0, np.max(np.abs(signal)) / 0.99)
noise = np.random.default_rng(42).normal(0, 0.005, len(signal))
rows = []
for name, audio, metadata in [
    ("XC1002645", signal, dict(target="Troglodytes troglodytes", annotation="recording-level",
        recordist="W. Agster", date="2025-04-13", location="Miesbach near Schliersee, Germany",
        license="CC BY-NC-SA 4.0", source="https://xeno-canto.org/1002645")),
    ("noise-control", noise, dict(target=None, source="Synthetic Gaussian noise, seed 42")),
]:
    path = directory / (name + ".wav")
    sf.write(path, audio, 48000, subtype="PCM_16")
    rows.append(dict(id=name, wav=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     **metadata))
(directory / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
