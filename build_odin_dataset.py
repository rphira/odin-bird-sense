"""Package original bird recordings and paired augmentation WAVs for ODIN."""
from collections import Counter
import hashlib
import json
from math import gcd
from pathlib import Path
import re
import shutil
import tarfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

SOURCE = Path("data/benchmark")
OUT = Path("data/odin-dataset")
RATE = 48000
VALIDATION = {"XC986668", "XC1002645", "XC910118"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def split(parent):
    return "validation" if parent in VALIDATION else "train"


def export_original(source):
    name = source["id"]
    raw = SOURCE / "originals" / f"{name}.audio"
    info = sf.info(raw)
    extension = {"WAV":".wav", "WAVEX":".wav", "FLAC":".flac", "MP3":".mp3",
                 "MPEG":".mp3"}.get(info.format, ".audio")
    archived = OUT / "originals" / f"{name}{extension}"
    shutil.copyfile(raw, archived)
    samples, sr = sf.read(raw, dtype="float32", always_2d=True)
    factor = gcd(sr,RATE)
    mono = resample_poly(samples.mean(axis=1), RATE//factor, sr//factor)
    peak = float(np.max(np.abs(mono)))
    gain = min(1.,.98/max(peak,1e-8))
    wav = OUT / "full-wav" / f"{name}.wav"
    sf.write(wav, mono*gain, RATE, subtype="PCM_16")
    return dict(source,split=split(name),raw=archived.relative_to(OUT).as_posix(),raw_sha256=sha(archived),
                wav=wav.relative_to(OUT).as_posix(),wav_sha256=sha(wav),wav_duration_s=len(mono)/RATE,
                wav_gain=gain,annotation="recording-level catalog label")


def main():
    for directory in ("originals","full-wav","audio","recipes","stems"):
        (OUT/directory).mkdir(parents=True,exist_ok=True)
    sources = read_json(SOURCE/"bird-sources.json")
    assert len(sources) == 15 and len({s["id"] for s in sources}) == 15
    groups = {}
    for source in sources:
        detail = source["details"]
        match = re.search(r"Recorded by (.+) on \d{4}-\d{2}-\d{2}",detail)
        group = match[1] if match else source["id"]
        assert groups.setdefault(group,split(source["id"])) == split(source["id"]), group
    originals = [export_original(s) for s in sources]
    by_parent = {s["id"]:s for s in originals}
    datasets = {"speech-environment":SOURCE,
                "tap":SOURCE/"tap-expanded",
                "speech-environment-tap":SOURCE/"tap-borderline"}
    examples = []
    seen = {}
    duplicates = 0
    for family, directory in datasets.items():
        recipes = read_json(directory/"manifest.json")
        write_json(OUT/"recipes"/f"{family}.json", recipes)
        for recipe in recipes:
            parent = recipe["parent"]
            source = by_parent[parent]
            inp = directory/recipe["wav"]
            checksum = sha(inp)
            assert checksum == recipe["sha256"], inp
            info = sf.info(inp)
            assert (info.samplerate, info.channels, info.subtype) == (RATE,1,"PCM_16"), inp
            subset = split(parent)
            if checksum in seen:
                assert seen[checksum] == subset, f"Duplicate audio across splits: {inp}"
                duplicates += 1
                continue
            seen[checksum] = subset
            kind = recipe.get("position",recipe.get("condition"))
            category = "control" if recipe["target"] is None else "clean" if kind=="clean" else "augmented"
            local = OUT/"audio"/subset/family/recipe["wav"]
            local.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(inp,local)
            assert sha(local) == checksum
            examples.append(dict(id=f"{family}/{recipe['id']}",wav=local.relative_to(OUT).as_posix(),
                                 sha256=checksum,split=subset,parent=parent,target=recipe["target"],
                                 category=category,family=family,duration_s=info.duration,
                                 annotation="source-level target; call boundaries unverified" if recipe["target"]
                                 else "interference-only control; incidental birds unverified",
                                 source_license=source["license"] if recipe["target"] else None,
                                 recipe=recipe))
    shutil.copyfile(SOURCE/"tap-test/tap-excerpt.wav",OUT/"stems/tap-excerpt.wav")
    shutil.copyfile(SOURCE/"tap-test/manifest.json",OUT/"recipes/tap-origin.json")
    for local_name, path in (("rain-and-insects.mp3",Path(".stage/rain.mp3")),
                             ("XC752356.audio",SOURCE/"originals/XC752356.audio")):
        shutil.copyfile(path,OUT/"stems"/local_name)
    speech_paths = {path for row in read_json(SOURCE/"manifest.json") for path in row.get("speech", [])}
    with tarfile.open(".stage/dev-clean.tar.gz") as archive:
        for member in archive:
            if member.name not in speech_paths:
                continue
            destination = OUT/"stems"/"speech"/Path(member.name).name
            destination.parent.mkdir(exist_ok=True)
            with archive.extractfile(member) as original, destination.open("wb") as saved:
                shutil.copyfileobj(original,saved)
            speech_paths.remove(member.name)
            if not speech_paths:
                break
    assert not speech_paths, speech_paths
    write_json(OUT/"stems/sources.json",{
        "speech":{"url":"https://www.openslr.org/12/","subset":"dev-clean","license":"CC BY 4.0",
                  "note":"Utterance paths are recorded in the speech-environment recipes."},
        "rain-and-insects":{"url":"https://freesound.org/people/msx2plus/sounds/678349/","license":"CC0"},
        "tree-cricket":{"url":"https://xeno-canto.org/752356","license":"CC BY-SA 4.0"},
        "tap":{"description":"Local C270 recording from the muted-playback trial; ESP32 reported STRONG vibration",
               "provenance":"recipes/tap-origin.json"}})
    write_json(OUT/"originals.json",originals)
    write_json(OUT/"manifest.json",examples)
    print("Originals:",Counter((s["split"],s["species"]) for s in originals))
    print("Examples:",Counter((x["split"],x["category"]) for x in examples))
    print("Families:",Counter(x["family"] for x in examples))
    print("Duplicate WAVs skipped:",duplicates)
    print("Source licenses requiring review:",[s["id"] for s in originals if not s["license"]])
    print("Hours of examples:",round(sum(x["duration_s"] for x in examples)/3600,3))


if __name__=="__main__":
    main()
