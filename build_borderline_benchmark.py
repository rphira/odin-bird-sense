"""Build paired borderline windows with real interference and recorded taps."""
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("data/benchmark")
OUT = ROOT / "tap-borderline"
RATE = 48000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms(audio):
    return float(np.sqrt(np.mean(audio**2)))


def main():
    OUT.mkdir(exist_ok=True)
    tap_path = ROOT / "tap-test/tap-excerpt.wav"
    tap, sr = sf.read(tap_path)
    assert sr == RATE
    report = json.loads(Path("results/benchmark-gpu.json").read_text())
    manifest = json.loads((ROOT / "manifest.json").read_text())
    results = {file["id"]:file for file in report["files"]}
    by_id = {row["id"]:row for row in manifest}
    candidates = {}
    for row in manifest:
        if row["condition"] != "clean":
            continue
        target = row["target"]
        hits = [(score, window) for window in results[row["id"]]["windows"]
                for label, score in window["detections"].items() if label.split("_",1)[0] == target]
        if hits:
            score, window = min(hits,key=lambda hit: hit[0])
            candidates.setdefault(target,[]).append((score,window,row))
    rows = []
    for target, sources in candidates.items():
        for clean_score, window, row in sorted(sources,key=lambda item:item[0])[:3]:
            parent = row["parent"]
            start, end = [round(window[k]*RATE) for k in ("start","end")]
            clean, sr = sf.read(ROOT / row["wav"],start=start,stop=end)
            assert sr == RATE
            offsets = range(0,len(clean)-len(tap)+1,RATE//40)
            energy = {i:rms(clean[i:i+len(tap)]) for i in offsets}
            loud = max(energy,key=energy.get)
            gap = min((i for i in offsets if abs(i-loud)>=len(tap)),key=energy.get)
            trials = [("clean",None,None,None,clean,row)]
            for noise_db in (10,5,0):
                mixed_row = by_id[f"{parent}-both-{noise_db}"]
                mixed, sr = sf.read(ROOT/mixed_row["wav"],start=start,stop=end)
                assert sr == RATE and len(mixed)==len(clean)
                trials.append(("noise",noise_db,None,None,mixed,mixed_row))
                for position, offset in (("loud",loud),("quiet",gap)):
                    for tap_db in (-6,0):
                        gain=energy[loud]/rms(tap)*10**(tap_db/20)
                        audio=mixed.copy()
                        audio[offset:offset+len(tap)] += gain*tap
                        trials.append((position,noise_db,tap_db,offset,audio,mixed_row))
            attenuation=min(1.,.98/max(np.max(np.abs(t[4])) for t in trials))
            for position,noise_db,tap_db,offset,audio,source in trials:
                name=f"{parent}-{position}" if noise_db is None else f"{parent}-{position}-noise{noise_db}-tap{tap_db}"
                path=OUT/(name+".wav")
                sf.write(path,audio*attenuation,RATE,subtype="PCM_16")
                rows.append(dict(id=name,wav=path.name,sha256=sha(path),target=target,parent=parent,
                                 original_clean_score=clean_score,source=source["wav"],source_sha256=source["sha256"],
                                 excerpt_start_s=window["start"],position=position,noise_db=noise_db,tap_db=tap_db,
                                 tap_offset_s=offset/RATE if offset is not None else None,
                                 tap_sha256=sha(tap_path) if offset is not None else None,common_gain=attenuation))
            print(target,parent,round(clean_score,3),window["start"])
    (OUT/"manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(len(rows),"WAVs")


if __name__=="__main__":
    main()
