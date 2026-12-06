"""Run batch-one BirdNET v3 on Jetson and measure shared-memory usage."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf

from run_birdnet_v3_test import TARGETS, WINDOW, file_hash, MODEL_MD5

HASHES = {"fp32": MODEL_MD5, "mixed": "3f284bdeae7ffb38718c391839b58b60"}


def session(model, profile=False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_profiling = profile
    options.profile_file_prefix = "results/placement"
    runner = ort.InferenceSession(str(model), options, providers=[
        ("CUDAExecutionProvider", {"cudnn_conv_algo_search":"HEURISTIC", "use_tf32":"0"}),
        "CPUExecutionProvider",
    ])
    if runner.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA provider did not initialize: {runner.get_providers()}")
    return runner


def placement(model, sample):
    runner = session(model, profile=True)
    runner.run(None, {runner.get_inputs()[0].name: sample})
    path = Path(runner.end_profiling())
    trace = json.loads(path.read_text())
    kernels = Counter((event["args"]["provider"],event["args"].get("op_name","unknown"))
                      for event in trace if event.get("args",{}).get("provider"))
    gpu_conv = kernels["CUDAExecutionProvider","Conv"] + kernels["CUDAExecutionProvider","FusedConv"]
    if gpu_conv == 0:
        raise RuntimeError(f"No CUDA convolution in {path}")
    return {"trace":str(path),"cuda_convolutions":gpu_conv,
            "nodes":dict(Counter({provider:sum(n for (p,_),n in kernels.items() if p==provider)
                                  for provider,_ in kernels}))}


def audio_windows(path):
    audio,sr = sf.read(path,dtype="float32")
    if sr != 48000 or audio.ndim != 1:
        raise ValueError(f"{path} must be 48 kHz mono")
    samples = resample_poly(audio,2,3)
    count = (len(samples)+WINDOW-1)//WINDOW
    return np.pad(samples,(0,count*WINDOW-len(samples))).reshape(count,WINDOW)


def pressure(path):
    lines = path.read_text().splitlines()
    ram = [int(m[1]) for line in lines if (m:=re.search(r"\bRAM (\d+)/\d+MB",line))]
    gpu = [int(m[1]) for line in lines if (m:=re.search(r"GR3D_FREQ (\d+)%",line))]
    if not ram:
        raise RuntimeError("No Jetson RAM samples")
    return {"samples":len(ram),"baseline_shared_ram_mib":ram[0],
            "peak_shared_ram_mib":max(ram), "increase_from_baseline_mib":max(ram)-ram[0],
            "peak_sampled_gr3d_percent":max(gpu) if gpu else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision",choices=HASHES)
    parser.add_argument("--probe",action="store_true")
    args = parser.parse_args()
    model = Path("models") / f"{args.precision}.onnx"
    assert file_hash(model,"md5") == HASHES[args.precision], "Invalid model checksum"
    Path("results").mkdir(exist_ok=True)
    rows = json.loads(Path("manifest.json").read_text())
    first = audio_windows(Path(rows[0]["wav"]))[:1]
    if args.probe:
        info = placement(model,first)
        Path(f"results/{args.precision}-placement.json").write_text(json.dumps(info,indent=2))
        print(info,flush=True)
        return
    with Path("labels.csv").open(newline="",encoding="utf-8-sig") as stream:
        labels = {row["scientific_name"]:int(row["ix"]) for row in csv.DictReader(stream)}
    indices = [labels[name] for name in TARGETS.values()]
    stats = Path(f"results/{args.precision}-tegrastats.txt")
    with stats.open("w") as log:
        telemetry = subprocess.Popen(["tegrastats","--interval","100"],stdout=log,stderr=subprocess.STDOUT)
        try:
            time.sleep(.5)
            tick = time.perf_counter()
            runner = session(model)
            input_name = runner.get_inputs()[0].name
            output_name = next(output.name for output in runner.get_outputs() if output.shape[-1]==11725)
            for _ in range(5):
                runner.run([output_name],{input_name:first})
            setup = time.perf_counter()-tick
            times,results = [],[]
            for index,row in enumerate(rows):
                path = Path(row["wav"])
                assert file_hash(path)==row["sha256"]
                vectors = []
                for audio in audio_windows(path):
                    audio = audio[None,:]
                    begin = time.perf_counter()
                    scores = runner.run([output_name],{input_name:audio})[0]
                    times.append(time.perf_counter()-begin)
                    selected = scores[0,indices]
                    if not np.isfinite(selected).all():
                        raise ValueError(f"Invalid scores for {path}")
                    vectors.append(selected)
                results.append(dict(id=row["id"],sha256=row["sha256"],
                                    scores=dict(zip(TARGETS,map(float,np.max(vectors,axis=0))))))
                if (index+1)%64 == 0:
                    print(f"{args.precision}: {index+1}/{len(rows)} clips",flush=True)
            rss = int(re.search(r"VmHWM:\s+(\d+)",Path("/proc/self/status").read_text())[1])/1024
        finally:
            telemetry.terminate()
            telemetry.wait(timeout=5)
    assert len(rows)==len(results)==204
    summary = dict(precision=args.precision,model_md5=HASHES[args.precision],batch_size=1,threshold=.5,
                   providers=runner.get_providers(),ort=ort.__version__,session_and_warmup_s=setup,
                   files=len(results),windows=len(times),median_ms=float(np.median(times)*1000),
                   p95_ms=float(np.percentile(times,95)*1000),peak_process_rss_mib=rss,
                   memory=pressure(stats),results=results)
    Path(f"results/{args.precision}.json").write_text(json.dumps(summary,indent=2))
    print({k:v for k,v in summary.items() if k!="results"},flush=True)


if __name__=="__main__":
    main()
