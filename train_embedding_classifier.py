"""Train a frozen-BirdNET embedding classifier and evaluate held-out audio."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

from run_birdnet import WINDOW, windows

DATA = Path("data/odin-dataset")
STAGE = Path(".stage")
OUT = Path("results/embedding-classifier")
CONTROL = "interference-only"
THRESHOLD = 0.5


def main():
    tf.config.set_visible_devices([], "GPU")
    manifest = json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    labels = (STAGE/"labels/en_us.txt").read_text(encoding="utf-8").splitlines()
    model = tf.saved_model.load(str(STAGE/"audio-model"))
    embed, predict = (model.signatures[name] for name in ("embeddings","basic"))
    species = sorted({row["target"] for row in manifest if row["target"]})
    indices = [next(i for i,label in enumerate(labels) if label.split("_",1)[0]==target)
               for target in species]
    features, original = [], []
    for row in manifest:
        wav = DATA/row["wav"]
        assert hashlib.sha256(wav.read_bytes()).hexdigest() == row["sha256"]
        encoded, baseline = [], []
        for _, _, audio in windows(wav,WINDOW):
            tensor = tf.convert_to_tensor(audio)
            encoded.append(embed(inputs=tensor)["embeddings"].numpy()[0])
            if row["split"]=="validation":
                logits = predict(inputs=tensor)["scores"].numpy()[0,indices]
                baseline.append(1/(1+np.exp(-np.clip(logits,-80,80))))
        feature = np.mean(encoded,axis=0)
        if not np.isfinite(feature).all():
            raise ValueError(f"Invalid embedding in {wav}")
        features.append(feature)
        original.append(np.max(baseline,axis=0) if baseline else None)
    x = np.asarray(features)
    y = np.array([row["target"] or CONTROL for row in manifest])
    train = np.array([row["split"]=="train" for row in manifest])
    val = ~train
    assert {row["parent"] for row,t in zip(manifest,train) if t}.isdisjoint(
        {row["parent"] for row,t in zip(manifest,train) if not t})
    weights = Counter((row["parent"],label) for row,label,t in zip(manifest,y,train) if t)
    weight = np.array([1/weights[(row["parent"],label)] for row,label,t in zip(manifest,y,train) if t])
    weight *= len(weight)/weight.sum()
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=0.1,class_weight="balanced",max_iter=1000))
    classifier.fit(x[train],y[train],logisticregression__sample_weight=weight)
    probabilities = classifier.predict_proba(x[val])
    validation = []
    for row, expected, base, prob in zip(
            (row for row,t in zip(manifest,train) if not t), y[val],
            (score for score in original if score is not None), probabilities, strict=True):
        base_scores = dict(zip(species,map(float,base)))
        custom_scores = dict(zip(classifier.classes_,map(float,prob)))
        validation.append(dict(id=row["id"],parent=row["parent"],expected=expected,
                               category=row["category"],family=row["family"],
                               original_scores=base_scores,classifier_scores=custom_scores))
    OUT.mkdir(parents=True,exist_ok=True)
    joblib.dump(classifier,OUT/"classifier.joblib")
    np.savez_compressed(OUT/"embeddings.npz",features=x.astype(np.float32),target=y,train=train,
                        ids=np.asarray([row["id"] for row in manifest]))
    (OUT/"validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    print(f"Trained on {train.sum()} clips from {len({r['parent'] for r,t in zip(manifest,train) if t})} source IDs.")
    print(f"Validated on {val.sum()} clips.")
    for name in ("original","classifier"):
        score_key = f"{name}_scores"
        print(name)
        for group in ("all-positive","clean","augmented",*species,CONTROL):
            subset=[r for r in validation if
                    (group=="all-positive" and r["expected"]!=CONTROL) or
                    r["category"]==group or r["expected"]==group]
            if group==CONTROL:
                n=sum(any(r[score_key][s]>=THRESHOLD for s in species) for r in subset)
                print(f"  control clips with target-species alert {n}/{len(subset)}")
            else:
                n=sum(r[score_key][r["expected"]]>=THRESHOLD for r in subset)
                print(f"  {group}: {n}/{len(subset)} target detections")


if __name__=="__main__":
    main()
