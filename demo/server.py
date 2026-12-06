"""Serve Odin playback and run optional local explanations."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
import subprocess
from threading import Lock
from time import perf_counter
from types import SimpleNamespace
from urllib.parse import urlsplit

from . import description, heard, seen
from .live import LiveCapture
from .__main__ import analyze


PLAYBACK = Path(__file__).with_name("playback")
REPORTS = {"results.json", "off-camera.json", "outdoor.json", "field.json",
           "camera.json", "multiple.json", "pelicans.json", "live.json"}
CAPTURES = Path("captures").resolve()


class OdinServer(ThreadingHTTPServer):
    def __init__(self, address, settings):
        self.settings = settings
        self.inference_lock = Lock()
        self.live = LiveCapture(settings, PLAYBACK, self.inference_lock)
        super().__init__(address, partial(OdinHandler, directory=str(PLAYBACK)))


class OdinHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/api/live":
            return self.json_reply(200, self.server.live.snapshot())
        if route != "/api/live/preview":
            return super().do_GET()
        live = self.server.live
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        serial = -1
        try:
            while True:
                with live.condition:
                    live.condition.wait_for(
                    lambda: live.status not in {"recording", "stopping"} or
                        (live.preview is not None and live.serial != serial), timeout=3)
                    frame = live.preview if live.serial != serial else None
                    serial = live.serial
                    recording = live.status in {"recording", "stopping"}
                if frame is not None:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                     + f"Content-Length: {len(frame)}\r\n\r\n".encode()
                                     + frame + b"\r\n")
                if not recording:
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_head(self):
        # Chromium seeks within MP4 files using single byte-range requests.
        path = Path(self.translate_path(self.path))
        if path.suffix.casefold() != ".mp4" or not path.is_file():
            return super().send_head()
        length = path.stat().st_size
        start, end = 0, length - 1
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if not match or not any(match.groups()):
                self.send_error(400, "Invalid media range")
                return None
            first, last = match.groups()
            if first:
                start = int(first)
                if last:
                    end = min(end, int(last))
            else:
                start = max(0, length - int(last))
        if start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{length}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        stream = path.open("rb")
        stream.seek(start)
        self.media_bytes = end - start + 1
        self.send_response(206 if requested else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(self.media_bytes))
        if requested:
            self.send_header("Content-Range", f"bytes {start}-{end}/{length}")
        self.end_headers()
        return stream

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "media_bytes", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        while remaining:
            block = source.read(min(remaining, 65536))
            if not block:
                break
            outputfile.write(block)
            remaining -= len(block)

    def json_reply(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        route = urlsplit(self.path).path
        if route == "/api/live/start":
            if self.headers.get_content_type() != "application/json":
                return self.json_reply(415, {"error": "Expected JSON"})
            if not self.server.live.start():
                return self.json_reply(409, {"error": "Odin is processing another request."})
            return self.json_reply(202, {"status": "recording"})
        if route == "/api/live/stop":
            if self.headers.get_content_type() != "application/json":
                return self.json_reply(415, {"error": "Expected JSON"})
            if not self.server.live.stop():
                return self.json_reply(409, {"error": "There is no active recording to stop."})
            return self.json_reply(202, {"status": "stopping"})
        if route not in {"/api/explain", "/api/detect"}:
            return self.json_reply(404, {"error": "Unknown endpoint"})
        if route == "/api/detect" and self.client_address[0] not in {"127.0.0.1", self.server.server_address[0]}:
            return self.json_reply(403, {"error": "Detection requests must originate on the Jetson."})
        if self.headers.get_content_type() != "application/json":
            return self.json_reply(415, {"error": "Expected JSON"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
        except (ValueError, UnicodeError) as error:
            return self.json_reply(400, {"error": str(error)})
        if not self.server.inference_lock.acquire(blocking=False):
            return self.json_reply(409, {"error": "Odin is processing another request. Try again when it finishes."})
        try:
            if route == "/api/explain":
                result = self.explain(payload)
            else:
                result = self.detect(payload)
        except (ValueError, FileNotFoundError) as error:
            return self.json_reply(400, {"error": str(error)})
        except (RuntimeError, subprocess.SubprocessError) as error:
            self.log_error("Inference failed: %s", error)
            return self.json_reply(500, {"error": "Local inference failed. See the Odin server log."})
        finally:
            self.server.inference_lock.release()
        self.json_reply(200, result)

    def explain(self, payload):
        name = payload.get("report")
        if not isinstance(name, str) or name not in REPORTS:
            raise ValueError("Choose a clip in the player.")
        report = json.loads((PLAYBACK / name).read_text(encoding="utf-8"))
        summary = description.describe(report, description.load_index())
        facts = "\n".join(summary["lines"][:2])
        prompt = (
            "Explain these model predictions to a demo audience in two short sentences, one about Seen "
            "and one about Heard. Keep every listed name and count. Describe only which species "
            "were predicted and how often. Do not describe what a bird looked or sounded like.\n" + facts
        )
        settings = self.server.settings
        started = perf_counter()
        result = subprocess.run(
            [str(settings.llama), "-m", str(settings.llm_model), "-ngl", "0",
             "-t", "4", "-c", "512", "-n", "120", "--temp", "0",
             "-cnv", "-st", "--no-display-prompt", "-p", prompt],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=100, check=True,
        )
        answer = result.stdout.split("[end of text]")[0].strip()
        if not answer:
            raise RuntimeError("The LLM returned no explanation.")
        return {"text": answer, "seconds": round(perf_counter() - started, 1)}

    def detect(self, payload):
        name = payload.get("video")
        if not isinstance(name, str):
            raise ValueError("Supply the saved camera video path.")
        video = Path(name).resolve()
        if not video.is_relative_to(CAPTURES) or video.suffix.casefold() != ".mp4" or not video.is_file():
            raise ValueError("Choose an existing MP4 under captures.")
        settings = dict(vars(self.server.settings))
        settings["video"] = video
        return analyze(SimpleNamespace(**settings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--alsa-config", type=Path, default=".demo-deps/capture-alsa.conf")
    parser.add_argument("--live-source", type=Path, help="Replay a file at real-time pace for testing.")
    parser.add_argument("--ffmpeg", default=".demo-deps/imageio_ffmpeg/binaries/ffmpeg-linux-aarch64-v7.0.2")
    for option, default in {
        "detector": Path.home() / "p10/yolov8n.onnx",
        "vision-model": "birdtrace/model.onnx", "vision-labels": "birdtrace/classes.json",
        "audio-model": "v3-test/models/mixed.onnx", "audio-labels": "v3-test/labels.csv",
        "llama": ".demo-deps/llm/llama.cpp-b6500/build/bin/llama-cli",
        "llm-model": ".demo-deps/llm/qwen3b.gguf",
    }.items():
        parser.add_argument("--" + option, type=Path, default=default)
    parser.set_defaults(seconds=30, fps=2, threshold=0.5, seen_threshold=0.25, tiled_seen=False)
    args = parser.parse_args()
    seen.load_models(args.detector, args.vision_model, args.vision_labels)
    heard.load_model(args.audio_model, args.audio_labels)
    print("Seen and Heard loaded. Ready to serve Odin.", flush=True)
    with OdinServer((args.bind, args.port), args) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
