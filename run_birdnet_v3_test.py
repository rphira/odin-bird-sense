"""Score the unchanged ODIN test set with the official BirdNET v3 FP32 export."""
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf

DATA=Path("data/odin-fresh-test")
RESULT=Path("results/embedding-fresh-test")
MODEL=Path(".stage/birdnet-v3")
TARGETS={"Parus major":"Parus major","Troglodytes troglodytes":"Nannus troglodytes",
         "Dendrocopos major":"Dendrocopos major"}
MODEL_MD5="07c6b4948d7b7bd1e963dcbd03aa7afa"
WINDOW=96000


def file_hash(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    rows=json.loads((DATA/"manifest.json").read_text())
    previous=json.loads((RESULT/"scores.json").read_text())
    assert len(rows)==len(previous)==204
    model=MODEL/"model.onnx"
    assert file_hash(model,"md5")==MODEL_MD5, "BirdNET v3 FP32 file checksum mismatch"
    with (MODEL/"labels.csv").open(newline="",encoding="utf-8-sig") as stream:
        labels={r["scientific_name"]:int(r["ix"]) for r in csv.DictReader(stream)}
    indices=[labels[name] for name in TARGETS.values()]
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    session=ort.InferenceSession(str(model),options,providers=["CPUExecutionProvider"])
    input_name=session.get_inputs()[0].name
    window_count=0
    elapsed=0.0
    for start in range(0,len(rows),8):
        batch=rows[start:start+8]
        audio,lengths=[],[]
        for row,old in zip(batch,previous[start:start+8],strict=True):
            path=DATA/row["wav"]
            assert row["id"]==old["id"] and row["sha256"]==old["sha256"]==file_hash(path)
            samples,sr=sf.read(path,dtype="float32")
            assert sr==48000 and samples.ndim==1
            samples=resample_poly(samples,2,3)
            n=(len(samples)+WINDOW-1)//WINDOW
            audio.extend(np.pad(samples,(0,n*WINDOW-len(samples))).reshape(n,WINDOW))
            lengths.append(n)
        tick=time.perf_counter()
        outputs=session.run(None,{input_name:np.asarray(audio,dtype=np.float32)})
        elapsed+=time.perf_counter()-tick
        window_count+=len(audio)
        scores=next(output for output in outputs if output.shape[-1]==11725)[:,indices]
        assert np.isfinite(scores).all() and (scores>=0).all() and (scores<=1).all()
        cursor=0
        for old,n in zip(previous[start:start+8],lengths,strict=True):
            old["v3"]=dict(zip(TARGETS,map(float,scores[cursor:cursor+n].max(axis=0))))
            cursor+=n
        if start%64==0:
            print(f"Scored {min(start+8,len(rows))}/{len(rows)} WAVs",flush=True)
    (RESULT/"scores-with-v3.json").write_text(json.dumps(previous,indent=2),encoding="utf-8")
    info=dict(model="BirdNET+ v3.0 Global 12K FP32",model_md5=MODEL_MD5,onnxruntime=ort.__version__,
              provider=session.get_providers(),label_mapping=TARGETS,files=len(rows),windows=window_count,
              inference_seconds=elapsed,threshold=0.5,sample_rate=32000)
    (RESULT/"birdnet-v3-run.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(info)


if __name__=="__main__":
    main()
