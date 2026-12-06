import json
from pathlib import Path

p=Path("results/embedding-fresh-test")
with_v3=(p/"scores-with-v3.json").exists()
rows=json.loads((p/("scores-with-v3.json" if with_v3 else "scores.json")).read_text())
manifest=json.loads(Path("data/odin-fresh-test/manifest.json").read_text())
assert len(rows)==len(manifest)
species=sorted({row["target"] for row in rows if row["target"]})
models=("original","v3","linear","mlp") if with_v3 else ("original","linear","mlp")
lines=["# Fresh ODIN classifier comparison at 0.5","", "| Condition | Original BirdNET | Expanded linear | Expanded neural |","| --- | ---: | ---: | ---: |"]
if with_v3:
    lines[2]="| Condition | BirdNET v2.4 | BirdNET v3 | Expanded linear | Expanded neural |"
    lines[3]="| --- | ---: | ---: | ---: | ---: |"
positive=[row for row in rows if row["target"]]
def add(label,subset,false_alert=False):
    row=[label]
    for model in models:
        if false_alert:
            n=sum(any(r[model][s]>=.5 for s in species) for r in subset)
        else:
            n=sum(r[model][r["target"]]>=.5 for r in subset)
        row.append(f"{n}/{len(subset)}")
    lines.append("| "+" | ".join(row)+" |")
add("All target clips",positive)
add("Clean target clips",[r for r in positive if r["condition"]=="clean"])
for name in ("speech","environment","both"):
    add(f"Target with {name}",[r for r in positive if r["condition"]==name])
for target in species:
    add(target,[r for r in positive if r["target"]==target])
add("Target alerts on background-only controls",[r for r in rows if r["category"]=="background-only"],True)
add("Target alerts on other-bird clips",[r for r in rows if r["category"]=="other-bird"],True)
lines += ["","BirdNET v2.4 and v3 use the maximum score across three-second windows for each target. Both embedding heads pool three-second embeddings by clip mean and use their target probability. All systems use the fixed numerical threshold 0.5.",
          "","The background-only controls have no deliberately added bird audio. Field backgrounds and other-bird source clips were not independently annotated for incidental target birds. The reported false alerts are target-species alerts on nominal negatives.",
          "","Originals, voices and environmental tracks are independent of prior training. Augmented variants within each recording are correlated. Playback, microphone and physical vibration are outside this digital comparison."]
text="\n".join(lines)+"\n"
(p/("summary-with-v3.md" if with_v3 else "summary.md")).write_text(text,encoding="utf-8")
print(text)

