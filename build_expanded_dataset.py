"""Download and augment an expanded, source-grouped ODIN corpus."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import io
import json
from math import gcd
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

OLD=Path("data/odin-dataset")
OUT=Path("data/odin-expanded")
RATE=48000


def fetch(url):
    with urlopen(url,timeout=18) as response:
        return response.read()


def metadata(xc):
    url=f"https://xeno-canto.org/{xc}"
    try:
        page=fetch(url).decode("utf-8")
    except (OSError,ValueError):
        return None
    def prop(name):
        match=re.search(r'<meta property=[\x27"]'+name+r'[\x27"] content=[\x27"](.*?)[\x27"]\s*/?>',page)
        return html.unescape(match[1]) if match else ""
    title,description=prop("og:title"),prop("og:description")
    recordist=re.search(r"Recorded by (.+) on \d{4}-\d{2}-\d{2}",description)
    license_url=re.search(r"https://creativecommons.org/(?:licenses|publicdomain)/[^/]+/[^/]+/",page)
    if recordist and license_url:
        return dict(id=f"XC{xc}",url=url,title=title,details=description,recordist=recordist[1],license=license_url[0])


def read(path):
    x,sr=sf.read(path,dtype="float32",always_2d=True)
    g=gcd(sr,RATE)
    return resample_poly(x.mean(axis=1),RATE//g,sr//g)


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64)**2)))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for directory in ("originals","audio"):
        (OUT/directory).mkdir(parents=True,exist_ok=True)
    old=json.loads((OLD/"originals.json").read_text(encoding="utf-8"))
    used={row["id"][2:] for row in old}
    old_recordists=set()
    for row in old:
        match=re.search(r"Recorded by (.+) on \d{4}-\d{2}-\d{2}",row["details"])
        if match:
            old_recordists.add(match[1].casefold())
    sources=[]
    for target in ("Parus major","Troglodytes troglodytes","Dendrocopos major"):
        slug=target.replace(" ","-")
        pages=[Path(f".stage/{slug}.html").read_text(encoding="utf-8")]
        try:
            pages.append(fetch(f"https://xeno-canto.org/species/{slug}?pg=2").decode("utf-8"))
        except OSError:
            pass
        ids=list(dict.fromkeys(re.findall(r"https://xeno-canto.org/(\d{5,8})(?=[\x27\x22/?])","".join(pages))))
        ids=[xc for xc in ids if xc not in used]
        with ThreadPoolExecutor(8) as pool:
            candidates=list(pool.map(metadata,ids[:45]))
        picked=[]
        for row in candidates:
            if not row or target not in row["title"] or row["recordist"].casefold() in old_recordists:
                continue
            path=OUT/"originals"/(row["id"]+".audio")
            try:
                if not path.exists():
                    path.write_bytes(fetch(row["url"]+"/download"))
                info=sf.info(path)
                if info.duration<3:
                    continue
            except (OSError,RuntimeError,ValueError):
                continue
            index=len(picked)
            picked.append(dict(row,target=target,split="validation" if index%4==0 else "train",
                               path=path.relative_to(OUT).as_posix(),sha256=sha(path)))
            old_recordists.add(row["recordist"].casefold())
            if len(picked)==12:
                break
        if len(picked)<9:
            raise RuntimeError(f"Only {len(picked)} eligible recordings for {target}")
        sources.extend(picked)
        print(target,len(picked),flush=True)
    (OUT/"sources.json").write_text(json.dumps(sources,indent=2,ensure_ascii=False),encoding="utf-8")
    voices={}
    for path in sorted((OLD/"stems/speech").glob("*.flac")):
        voices.setdefault(path.stem.split("-")[0],[]).append(path)
    speakers=[(k,np.concatenate([read(p) for p in paths])) for k,paths in voices.items()]
    noise=[read(OLD/"stems"/name) for name in ("rain-and-insects.mp3","XC752356.audio")]
    tap=read(OLD/"stems/tap-excerpt.wav")
    rows=[]
    def write(id, x, source, category, **details):
        path=OUT/"audio"/(id+".wav")
        gain=min(1.,.98/max(np.max(np.abs(x)),1e-8))
        sf.write(path,gain*x,RATE,subtype="PCM_16")
        rows.append(dict(id=id,wav=path.relative_to(OUT).as_posix(),sha256=sha(path),
                         parent=source["id"],split=source["split"],target=source["target"] if category!="control" else None,
                         category=category,common_gain=gain,**details))
    for k,source in enumerate(sources):
        audio=read(OUT/source["path"])
        n=min(len(audio),9*RATE)
        start=max(range(0,len(audio)-n+1,RATE),key=lambda j:rms(audio[j:j+n]))
        bird=audio[start:start+n]
        validation=source["split"]=="validation"
        speaker,voice=speakers[-1] if validation else speakers[k%(len(speakers)-1)]
        ambient=noise[int(validation)]
        v=np.take(voice,np.arange(n)+k*RATE//2,mode="wrap")
        a=np.take(ambient,np.arange(n)+k*RATE//2,mode="wrap")
        v,a=v/max(rms(v),1e-8),a/max(rms(a),1e-8)
        write(f"{source['id']}-clean",bird,source,"clean",source_offset_s=start/RATE)
        for condition,stem in (("speech",v),("environment",a),("both",v+a)):
            for db in (10,5,0):
                bg=stem*rms(bird)/max(rms(stem),1e-8)*10**(-db/20)
                mixed=bird+bg
                meta=dict(condition=condition,noise_db=db,source_offset_s=start/RATE,
                          speaker=speaker if condition!="environment" else None,
                          environment=("tree-cricket" if validation else "rain-and-insects") if condition!="speech" else None)
                write(f"{source['id']}-{condition}-{db}",mixed,source,"augmented",**meta)
                if condition=="both":
                    offset=(k*7111)%(n-len(tap))
                    local=rms(bird[offset:offset+len(tap)])
                    mixed[offset:offset+len(tap)] += tap*(max(local,rms(bird))/max(rms(tap),1e-8))*.5
                    write(f"{source['id']}-both-tap-{db}",mixed,source,"augmented",tap_offset_s=offset/RATE,**meta)
                    if db==5:
                        write(f"{source['id']}-control",bg,source,"control",**meta)
    assert len({r["id"] for r in rows})==len(rows)
    (OUT/"manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print("New source recordings",len(sources),"new WAVs",len(rows),flush=True)


if __name__=="__main__":
    main()
