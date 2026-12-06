"""Compare a larger BirdNET embedding head on fresh recording sources."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

from run_birdnet import WINDOW, windows

DATA=Path("data/odin-expanded")
STAGE=Path(".stage")
OLD=Path("results/embedding-classifier")
OUT=Path("results/embedding-expanded")
CONTROL="interference-only"


def main():
    tf.config.set_visible_devices([], "GPU")
    OUT.mkdir(parents=True,exist_ok=True)
    rows=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    labels=(STAGE/"labels/en_us.txt").read_text(encoding="utf-8").splitlines()
    model=tf.saved_model.load(str(STAGE/"audio-model"))
    embed,predict=(model.signatures[name] for name in ("embeddings","basic"))
    species=sorted({r["target"] for r in rows if r["target"]})
    indices=[next(i for i,s in enumerate(labels) if s.split("_",1)[0]==name) for name in species]
    features, scores=[],[]
    for start in range(0,len(rows),8):
        batch=rows[start:start+8]
        audio=[]
        lengths=[]
        for row in batch:
            path=DATA/row["wav"]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
            wav=[window[2][0] for window in windows(path,WINDOW)]
            audio.extend(wav)
            lengths.append(len(wav))
        tensor=tf.convert_to_tensor(np.asarray(audio))
        encoding=embed(inputs=tensor)["embeddings"].numpy()
        logits=predict(inputs=tensor)["scores"].numpy()[:,indices] if any(r["split"]=="validation" for r in batch) else None
        cursor=0
        for n in lengths:
            features.append(encoding[cursor:cursor+n].mean(axis=0))
            scores.append(np.max(1/(1+np.exp(-np.clip(logits[cursor:cursor+n],-80,80))),axis=0)
                          if logits is not None else None)
            cursor+=n
        if start%80==0:
            print(f"Embedded {min(start+8,len(rows))}/{len(rows)} clips",flush=True)
    x=np.asarray(features)
    assert np.isfinite(x).all()
    y=np.asarray([r["target"] or CONTROL for r in rows])
    train=np.asarray([r["split"]=="train" for r in rows])
    old_manifest=json.loads(Path("data/odin-dataset/manifest.json").read_text())
    with np.load(OLD/"embeddings.npz") as old:
        assert list(old["ids"])==[r["id"] for r in old_manifest]
        train_x=np.concatenate([x[train],old["features"][old["train"]]])
        train_y=np.concatenate([y[train],old["target"][old["train"]]])
        groups=[r["parent"] for r,t in zip(rows,train) if t]
        groups += [r["parent"] for r,t in zip(old_manifest,old["train"]) if t]
    assert set(groups).isdisjoint({r["parent"] for r,t in zip(rows,train) if not t})
    counts=Counter(zip(groups,train_y))
    weight=np.array([1/counts[(a,b)] for a,b in zip(groups,train_y)])
    # Give classes equal total weight after preventing heavily augmented sources from dominating.
    totals=Counter()
    for label,w in zip(train_y,weight):
        totals[label]+=w
    weight/=np.array([totals[label] for label in train_y])
    weight*=len(weight)/weight.sum()
    models={"previous_linear":joblib.load(OLD/"classifier.joblib"),
            "expanded_linear":make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000)),
            "expanded_mlp":make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(256,64),
                            alpha=0.1,max_iter=150,random_state=42))}
    for name in ("expanded_linear","expanded_mlp"):
        model=models[name]
        step=model.steps[-1][0]
        model.fit(train_x,train_y,**{f"{step}__sample_weight":weight})
        joblib.dump(model,OUT/f"{name}.joblib")
    probabilities={name:model.predict_proba(x[~train]) for name,model in models.items()}
    validation=[]
    for i, index in enumerate(np.flatnonzero(~train)):
        row=rows[index]
        result=dict(id=row["id"],parent=row["parent"],target=row["target"],category=row["category"],
                    original=dict(zip(species,map(float,scores[index]))))
        for name,model in models.items():
            result[name]=dict(zip(model.classes_,map(float,probabilities[name][i])))
        validation.append(result)
    (OUT/"validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    np.savez_compressed(OUT/"new-embeddings.npz",features=x,target=y,train=train,ids=np.asarray([r["id"] for r in rows]))
    print(f"Training: {len(train_y)} clips from {len(set(groups))} source recordings")
    print(f"Validation: {len(validation)} clips from {len({r['parent'] for r in validation})} fresh recordings")
    print("| Model | Clean hits | Augmented hits | All target hits | Controls with target alerts |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name in ("original",*models):
        values=[]
        for kind in ("clean","augmented","positive","control"):
            subset=[r for r in validation if r["category"]==kind or (kind=="positive" and r["target"])]
            if kind=="control":
                hits=sum(any(r[name][s]>=.5 for s in species) for r in subset)
            else:
                hits=sum(r[name][r["target"]]>=.5 for r in subset)
            values.append(f"{hits}/{len(subset)}")
        print("| "+" | ".join([name]+values)+" |")
    mlp=models["expanded_mlp"].steps[-1][1]
    print("MLP parameters:",sum(a.size for a in mlp.coefs_+mlp.intercepts_))


if __name__=="__main__":
    main()
