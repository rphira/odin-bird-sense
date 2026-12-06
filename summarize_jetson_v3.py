"""Compare the two Jetson GPU runs and the laptop FP32 reference by clip."""
import json
from pathlib import Path

OUT=Path("results/jetson-v3")
BASE=Path("results/embedding-fresh-test/scores-with-v3.json")


def main():
    rows=json.loads(BASE.read_text())
    reports={p:json.loads((OUT/f"{p}.json").read_text()) for p in ("fp32","mixed")}
    names=("Laptop CPU FP32","Jetson GPU FP32","Jetson GPU mixed")
    all_scores=[]
    for base,a,b in zip(rows,reports["fp32"]["results"],reports["mixed"]["results"],strict=True):
        assert base["id"]==a["id"]==b["id"]
        assert base["sha256"]==a["sha256"]==b["sha256"]
        all_scores.append((base,(base["v3"],a["scores"],b["scores"])))
    text=["# BirdNET v3 on Jetson","", "| Metric | Jetson GPU FP32 | Jetson GPU mixed |",
          "| --- | ---: | ---: |"]
    for field,label in (("median_ms","Median batch-one latency, ms"),("p95_ms","P95 batch-one latency, ms"),
                        ("session_and_warmup_s","Session creation and warm-up, s"),("peak_process_rss_mib","Peak process RSS, MiB")):
        text.append(f"| {label} | "+" | ".join(f"{r[field]:.1f}" for r in reports.values())+" |")
    for field,label in (("baseline_shared_ram_mib","System RAM before load, MiB"),
                        ("peak_shared_ram_mib","Peak sampled system RAM, MiB"),
                        ("increase_from_baseline_mib","Peak increase over baseline, MiB")):
        text.append(f"| {label} | "+" | ".join(str(r["memory"][field]) for r in reports.values())+" |")
    text+=["","| Result at 0.5 | "+" | ".join(names)+" |","| --- | ---: | ---: | ---: |"]
    species=set(rows[0]["v3"])
    for category,label in (("positive","Target clips detected"),("background-only","Background-only clips with target alerts"),
                           ("other-bird","Other-bird clips with target alerts")):
        subset=[(row,s) for row,s in all_scores if row["category"]==category]
        counts=[]
        for i in range(len(names)):
            if category=="positive":
                n=sum(s[i][row["target"]]>=.5 for row,s in subset)
            else:
                n=sum(any(s[i][target]>=.5 for target in species) for _,s in subset)
            counts.append(f"{n}/{len(subset)}")
        text.append(f"| {label} | "+" | ".join(counts)+" |")
    flips=[(r["id"],target,s[1][target],s[2][target]) for r,s in all_scores for target in sorted(species)
           if (s[1][target]>=.5)!=(s[2][target]>=.5)]
    maximum=max(abs(s[1][target]-s[2][target]) for _,s in all_scores for target in species)
    text+=["",f"FP32 versus mixed precision changed {len(flips)} target threshold decisions. Maximum absolute change across clip-level target scores was {maximum:.4f}."]
    for id,target,a,b in flips:
        text.append(f"- {id}, {target}: {a:.4f} to {b:.4f}")
    text+=["","The Jetson uses shared RAM. System peaks are tegrastats samples taken every 100 ms and include other processes. Process RSS is reported separately. Latency times cover synchronous ONNX inference and score transfer after five warm-up calls. File decoding and resampling are excluded. The tests ran sequentially without an added video workload."]
    result="\n".join(text)+"\n"
    (OUT/"summary.md").write_text(result,encoding="utf-8")
    print(result)


if __name__=="__main__":
    main()
