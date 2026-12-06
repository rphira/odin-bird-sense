import hashlib, json, math, tarfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

root=Path("data/benchmark")
rate=48000
def read(path):
    x, sr=sf.read(path,dtype="float32",always_2d=True)
    g=math.gcd(sr,rate)
    return resample_poly(x.mean(axis=1), rate//g,sr//g)

species={
 "Parus major":[986668,949406,993501,991062,1198938],
 "Troglodytes troglodytes":[1002645,1198548,1198547,1193244,1191144],
 "Dendrocopos major":[979809,910118,905169,900650,899280],
}
with tarfile.open(".stage/dev-clean.tar.gz") as archive:
    speakers={}
    for member in archive:
        if member.name.endswith(".flac"):
            speaker=Path(member.name).stem.split("-")[0]
            if len(speakers.get(speaker, []))<5:
                import io
                speakers.setdefault(speaker,[]).append((member.name,read(io.BytesIO(archive.extractfile(member).read()))))
            if sum(len(v)>=3 for v in speakers.values())>=3:
                break
voices=[(list(xs), np.concatenate(list(ys))) for v in speakers.values() if len(v)>=3 for xs,ys in [zip(*v)]]
if len(voices)<3: raise RuntimeError("Need three speech speakers")
environment=[("https://freesound.org/people/msx2plus/sounds/678349/",read(".stage/rain.mp3")),
             ("https://xeno-canto.org/752356",read(root/"originals/XC752356.audio"))]
rows=[]
def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64)**2)))
def write(name,x,**meta):
    path=root/(name+".wav")
    sf.write(path,x*min(1,0.98/max(np.max(np.abs(x)),1e-8)),rate,subtype="PCM_16")
    rows.append(dict(id=name,wav=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**meta))
def segment(x,n,offset):
    return np.take(x,np.arange(offset,offset+n),mode="wrap")
for i,(taxon,xc) in enumerate((s,x) for s,ids in species.items() for x in ids):
    source=f"https://xeno-canto.org/{xc}"
    audio=read(root/f"originals/XC{xc}.audio")
    n=min(12*rate,len(audio))
    starts=range(0,len(audio)-n+1,3*rate)
    offset=max(starts,key=lambda start:rms(audio[start:start+n]))
    target=audio[offset:offset+n]
    meta=dict(target=taxon,parent=f"XC{xc}",source=source,source_offset_s=offset/rate,annotation="recording-level; excerpt selected by RMS")
    write(f"XC{xc}-clean",target,condition="clean",**meta)
    speaker, speech=voices[i%len(voices)]
    url, noise=environment[i%len(environment)]
    voice=segment(speech,n,rate)
    ambient=segment(noise,n,rate)
    stems={"speech":voice/rms(voice),"environment":ambient/rms(ambient)}
    stems["both"]=stems["speech"]+stems["environment"]
    for condition, background in stems.items():
        provenance=dict(speech=speaker if condition!="environment" else [],environment=url if condition!="speech" else None)
        for db in (10,5,0):
            gain=rms(target)/rms(background)*10**(-db/20)
            write(f"XC{xc}-{condition}-{db}", target+gain*background,
                  condition=condition,snr_db=db,interference_gain=gain,**provenance,**meta)
        if i<6:
            write(f"control-{xc}-{condition}",background*rms(target)/rms(background),
                  condition=condition,target=None,parent=f"XC{xc}",**provenance)
(root/"manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
print(len(rows),"WAV files")
