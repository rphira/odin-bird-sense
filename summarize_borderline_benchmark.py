"""Report paired threshold decisions for the speech, environment and tap tests."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np


def main():
    rows=json.loads(Path("data/benchmark/tap-borderline/manifest.json").read_text())
    cpu,gpu=[json.loads(Path(f"results/tap-borderline-{d}.json").read_text()) for d in ("cpu","gpu")]
    for key in ("host","model_sha256","labels_sha256","hop_samples","threshold"):
        assert cpu[key]==gpu[key], key
    labels=Path(".stage/labels/en_us.txt").read_text(encoding="utf-8").splitlines()
    indices={label.split("_",1)[0]:i for i,label in enumerate(labels)}
    clean_to_noise={}
    groups=defaultdict(list)
    species=defaultdict(list)
    class_disagreements=0
    score_delta=[]
    near_threshold=[]
    with np.load("results/tap-borderline-cpu.npz") as x, np.load("results/tap-borderline-gpu.npz") as y:
        for row,a,b in zip(rows,cpu["files"],gpu["files"],strict=True):
            name=row["id"]
            assert name==a["id"]==b["id"]
            assert row["sha256"]==a["sha256"]==b["sha256"]
            wa,=a["windows"]
            wb,=b["windows"]
            assert (wa["start"],wa["end"])==(wb["start"],wb["end"])
            target=row["target"]
            j=indices[target]
            ca,gb=float(x[name][0,j]),float(y[name][0,j])
            class_disagreements+=wa["detections"].keys()!=wb["detections"].keys()
            score_delta.append(float(np.max(np.abs(x[name]-y[name]))))
            pos,noise,tap=row["position"],row["noise_db"],row["tap_db"]
            pair=(row["parent"],noise)
            if pos=="noise":
                clean_to_noise[pair]=gb
                if .5 <= gb <= .75:
                    near_threshold.append((row["parent"],target,noise,gb))
            baseline=clean_to_noise.get(pair,gb)
            v=(ca>=.5,gb>=.5,baseline>=.5>gb,baseline<.5<=gb,gb-baseline)
            groups[(noise,pos,tap)].append(v)
            species[(target,noise,pos,tap)].append(v)
    print("# Jetson borderline digital tap benchmark")
    print()
    print("| Target-to-noise dB | Placement | Tap dB | CPU hits | GPU hits | Lost / regained vs noise-only GPU | Median GPU score change |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for (noise,pos,tap),v in groups.items():
        a,b,l,r,d=zip(*v)
        print(f"| {noise if noise is not None else 'n/a'} | {pos} | {tap if tap is not None else 'n/a'} | {sum(a)}/{len(v)} | {sum(b)}/{len(v)} | {sum(l)} / {sum(r)} | {median(d):+.3f} |")
    print()
    print("| Species | Tap-induced losses on GPU | Tap-induced gains on GPU |")
    print("| --- | ---: | ---: |")
    for target in sorted({r["target"] for r in rows}):
        comparisons=[v for (s,_,pos,_),values in species.items() if s==target and pos in ("quiet","loud") for v in values]
        print(f"| {target} | {sum(v[2] for v in comparisons)}/{len(comparisons)} | {sum(v[3] for v in comparisons)}/{len(comparisons)} |")
    print()
    print(f"CPU and GPU differed in above-threshold class sets for {class_disagreements}/{len(rows)} windows. Maximum absolute score difference was {max(score_delta):.4f}.")
    print()
    print("Noise-only GPU scores between 0.50 and 0.75:")
    for parent,target,db,score in near_threshold:
        print(f"- {parent}, {target}, +{db} dB, {score:.3f}")


if __name__=="__main__":
    main()
