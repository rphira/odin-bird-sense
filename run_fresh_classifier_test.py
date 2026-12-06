"""Build and score a fresh, source-disjoint test for the frozen ODIN heads."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import tarfile

import joblib
import numpy as np
import soundfile as sf

from build_expanded_dataset import fetch,metadata,read,rms,sha,RATE

OUT=Path("data/odin-fresh-test")
RESULT=Path("results/embedding-fresh-test")
SPECIES=("Parus major","Troglodytes troglodytes","Dendrocopos major")
ENV={
 "wind-leaves":"https://freesound.org/people/teadrinker/sounds/403051/",
 "wind-gusts":"https://freesound.org/people/Anya_Media/sounds/523389/",
}


def make():
    for folder in ("originals","audio","backgrounds"):
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    old=json.loads(Path("data/odin-dataset/originals.json").read_text(encoding="utf-8"))
    old+=json.loads(Path("data/odin-expanded/sources.json").read_text(encoding="utf-8"))
    used={row["id"][2:] for row in old}
    names=set()
    for row in old:
        match=re.search(r"Recorded by (.+) on \d{4}-\d{2}-\d{2}",row["details"])
        if match:
            names.add(match[1].casefold())
    sources=[]
    for target in (*SPECIES,"Erithacus rubecula","Cyanistes caeruleus","Dryobates minor"):
        slug=target.replace(" ","-")
        pages=[fetch(f"https://xeno-canto.org/species/{slug}{suffix}").decode("utf-8") for suffix in ("?pg=3","?pg=5","?pg=7")]
        ids=list(dict.fromkeys(re.findall(r"https://xeno-canto.org/(\d{5,8})(?=[\x27\x22/?])","".join(pages))))
        ids=[xc for xc in ids if xc not in used]
        picked=[]
        with ThreadPoolExecutor(8) as pool:
            candidates=list(pool.map(metadata,ids[:55]))
        for row in candidates:
            if not row or target not in row["title"] or row["recordist"].casefold() in names:
                continue
            path=OUT/"originals"/(row["id"]+".audio")
            try:
                if not path.exists():
                    path.write_bytes(fetch(row["url"]+"/download"))
                if sf.info(path).duration<3:
                    continue
            except (OSError,ValueError,RuntimeError):
                continue
            names.add(row["recordist"].casefold())
            used.add(row["id"][2:])
            picked.append(dict(row,species=target,path=path.relative_to(OUT).as_posix(),sha256=sha(path)))
            if len(picked)==(4 if target in SPECIES else 2):
                break
        if not picked:
            raise RuntimeError(f"No fresh recordings for {target}")
        sources.extend(picked)
        print(target,len(picked),flush=True)
    (OUT/"sources.json").write_text(json.dumps(sources,indent=2,ensure_ascii=False),encoding="utf-8")
    speech=defaultdict(list)
    previous={p.stem.split("-")[0] for p in Path("data/odin-dataset/stems/speech").glob("*.flac")}
    with tarfile.open(".stage/dev-clean.tar.gz") as archive:
        for member in archive:
            if not member.name.endswith(".flac"):
                continue
            name=Path(member.name).name
            speaker=name.split("-")[0]
            if speaker in previous or len(speech[speaker])>=4:
                continue
            audio=archive.extractfile(member).read()
            (OUT/"backgrounds"/name).write_bytes(audio)
            speech[speaker].append((name,read(io.BytesIO(audio))))
            if len(speech)>=4 and all(len(v)>=3 for v in speech.values()):
                break
    voices=[(speaker,np.concatenate([a for _,a in clips])) for speaker,clips in speech.items() if len(clips)>=3]
    assert len(voices)>=4
    noise={}
    for name,url in ENV.items():
        path=OUT/"backgrounds"/(name+".mp3")
        if not path.exists():
            page=fetch(url).decode("utf-8")
            preview=re.search(r"https://cdn\.freesound\.org/previews/\d+/\d+_\d+-(?:lq|hq)\.mp3",page)
            if not preview:
                raise RuntimeError(f"Freesound preview missing: {url}")
            path.write_bytes(fetch(preview[0].replace("-lq.mp3","-hq.mp3")))
        noise[name]=read(path)
    rows=[]
    def write(id,audio,category,condition,target=None,**meta):
        path=OUT/"audio"/(id+".wav")
        gain=min(1.,.98/max(np.max(np.abs(audio)),1e-8))
        sf.write(path,audio*gain,RATE,subtype="PCM_16")
        rows.append(dict(id=id,wav=path.relative_to(OUT).as_posix(),sha256=sha(path),category=category,
                         condition=condition,target=target,common_gain=gain,**meta))
    def backgrounds(i,n):
        speaker,voice=voices[i%len(voices)]
        env=list(noise)[i%len(noise)]
        offset=i*RATE
        v=np.take(voice,np.arange(n)+offset,mode="wrap")
        a=np.take(noise[env],np.arange(n)+offset,mode="wrap")
        return speaker,env,v/max(rms(v),1e-8),a/max(rms(a),1e-8)
    for i,source in enumerate(sources):
        audio=read(OUT/source["path"])
        n=min(len(audio),9*RATE)
        offset=max(range(0,len(audio)-n+1,RATE),key=lambda j:rms(audio[j:j+n]))
        bird=audio[offset:offset+n]
        speaker,env,v,a=backgrounds(i,n)
        target=source["species"] if source["species"] in SPECIES else None
        cat="positive" if target else "other-bird"
        meta=dict(parent=source["id"],source_species=source["species"],source_offset_s=offset/RATE)
        write(f"{source['id']}-clean",bird,cat,"clean",target,**meta)
        for label,stem in (("speech",v),("environment",a),("both",v+a)):
            for db in (10,5,0):
                mixed=bird+stem*rms(bird)/max(rms(stem),1e-8)*10**(-db/20)
                write(f"{source['id']}-{label}-{db}",mixed,cat,label,target,noise_db=db,
                      speaker=speaker if label!="environment" else None,
                      environment=env if label!="speech" else None,**meta)
    for i in range(8):
        speaker,env,v,a=backgrounds(i+len(sources),9*RATE)
        for label,stem in (("speech",v),("environment",a),("both",v+a)):
            write(f"control-{i}-{label}",stem*.02/max(rms(stem),1e-8),"background-only",label,
                  speaker=speaker if label!="environment" else None,
                  environment=env if label!="speech" else None)
    (OUT/"manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    (OUT/"backgrounds/sources.json").write_text(json.dumps({"environment":ENV,"speech":"https://www.openslr.org/12/",
                                                           "speakers":list(speech)},indent=2),encoding="utf-8")
    print(f"{len(sources)} sources, {len(rows)} test WAVs",flush=True)


def evaluate():
    import tensorflow as tf
    from run_birdnet import windows, WINDOW
    tf.config.set_visible_devices([],"GPU")
    model=tf.saved_model.load(".stage/audio-model")
    f,g=(model.signatures[name] for name in ("embeddings","basic"))
    labels=Path(".stage/labels/en_us.txt").read_text(encoding="utf-8").splitlines()
    indices=[next(i for i,s in enumerate(labels) if s.split("_",1)[0]==name) for name in SPECIES]
    heads={name:joblib.load(Path("results/embedding-expanded")/f"expanded_{name}.joblib") for name in ("linear","mlp")}
    rows=json.loads((OUT/"manifest.json").read_text())
    results=[]
    for start in range(0,len(rows),8):
        batch=rows[start:start+8]
        audio,lengths=[],[]
        for row in batch:
            path=OUT/row["wav"]
            assert sha(path)==row["sha256"]
            wav=[window[2][0] for window in windows(path,WINDOW)]
            audio.extend(wav)
            lengths.append(len(wav))
        tensor=tf.convert_to_tensor(np.asarray(audio))
        encoding=f(inputs=tensor)["embeddings"].numpy()
        logits=g(inputs=tensor)["scores"].numpy()[:,indices]
        cursor=0
        for row,n in zip(batch,lengths,strict=True):
            raw=logits[cursor:cursor+n]
            pooled=encoding[cursor:cursor+n].mean(axis=0,keepdims=True)
            result=dict(row,original=dict(zip(SPECIES,map(float,(1/(1+np.exp(-np.clip(raw,-80,80)))).max(axis=0)))))
            for name,head in heads.items():
                result[name]=dict(zip(head.classes_,map(float,head.predict_proba(pooled)[0])))
            results.append(result)
            cursor+=n
        if start%80==0:
            print(f"Scored {min(start+8,len(rows))}/{len(rows)} WAVs",flush=True)
    RESULT.mkdir(parents=True,exist_ok=True)
    (RESULT/"scores.json").write_text(json.dumps(results,indent=2),encoding="utf-8")


if __name__=="__main__":
    import sys
    {"build":make,"score":evaluate}[sys.argv[1]]()

