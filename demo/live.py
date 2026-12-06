"""Capture a live clip until stopped and publish predictions as inputs arrive."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import shutil
import subprocess
from tempfile import mkdtemp
from threading import Condition, Thread
from time import monotonic

import cv2
import numpy as np

from . import description, heard, seen


WIDTH, HEIGHT, PREVIEW_FPS = 640, 480, 8


class LiveCapture:
    def __init__(self, settings, playback, inference_lock):
        self.settings = settings
        self.playback = playback
        self.inference_lock = inference_lock
        self.condition = Condition()
        self.status = "idle"
        self.preview = None
        self.serial = 0
        self.visible = []
        self.audible = []
        self.error = ""
        self.process = None
        self.stop_requested = False

    def start(self):
        if not self.inference_lock.acquire(blocking=False):
            return False
        with self.condition:
            self.status = "recording"
            self.preview = None
            self.visible = []
            self.audible = []
            self.error = ""
            self.process = None
            self.stop_requested = False
        Thread(target=self.capture, daemon=True).start()
        return True

    def stop(self):
        with self.condition:
            if self.status != "recording":
                return False
            self.status = "stopping"
            self.stop_requested = True
            process = self.process
        if process is not None and process.poll() is None:
            self.quit_ffmpeg(process)
        return True

    @staticmethod
    def quit_ffmpeg(process):
        if process.stdin is None:
            process.terminate()
            return
        try:
            process.stdin.write(b"q\n")
            process.stdin.flush()
            process.stdin.close()
        except (BrokenPipeError, OSError):
            process.terminate()

    def snapshot(self):
        with self.condition:
            return dict(status=self.status, error=self.error,
                        seen=self.visible[-1] if self.visible else None,
                        heard=self.audible[-1] if self.audible else None)

    def capture(self):
        try:
            self.record()
        except Exception as error:
            with self.condition:
                self.error = str(error)
                self.status = "error"
        finally:
            self.inference_lock.release()
            with self.condition:
                if self.status in {"recording", "stopping"}:
                    self.status = "done"
                self.process = None
                self.condition.notify_all()

    def record(self):
        settings = self.settings
        captures = Path("captures")
        captures.mkdir(exist_ok=True)
        directory = Path(mkdtemp(prefix="live-", dir=captures))
        video = directory / "live.mp4"
        pending = Queue(maxsize=1)
        audio_read, audio_write = os.pipe()
        env = dict(os.environ)
        env["ALSA_CONFIG_PATH"] = str(settings.alsa_config.resolve())
        inputs = (
            ["-re", "-i", str(settings.live_source)] if settings.live_source else [
                "-thread_queue_size", "64", "-f", "v4l2", "-video_size", "640x480",
                "-framerate", "15", "-i", "/dev/video0",
                "-thread_queue_size", "64", "-f", "alsa", "-ar", "48000", "-i", "webcam",
            ]
        )
        audio_input = "0:a:0" if settings.live_source else "1:a:0"
        command = [
            settings.ffmpeg, "-v", "error", *inputs,
            "-map", "0:v:0", "-map", audio_input,
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(video),
            "-map", "0:v:0", "-vf",
            f"fps={PREVIEW_FPS},scale={WIDTH}:{HEIGHT}", "-pix_fmt", "bgr24",
            "-threads", "1", "-f", "rawvideo", "pipe:1",
            "-map", audio_input, "-ac", "1", "-ar", "32000",
            "-f", "f32le", f"pipe:{audio_write}",
        ]
        started = monotonic()
        with os.fdopen(audio_read, "rb") as audio, (directory / "capture.log").open("w") as log:
            try:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                           env=env, pass_fds=(audio_write,))
            finally:
                os.close(audio_write)
            with self.condition:
                self.process = process
                should_stop = self.stop_requested
            if should_stop:
                self.quit_ffmpeg(process)
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    vision = pool.submit(self.detect_frames, pending)
                    acoustic = pool.submit(self.detect_audio, audio)
                    self.preview_frames(process.stdout, pending, vision)
                    vision.result()
                    acoustic.result()
                returncode = process.wait(timeout=30)
                if returncode and not self.stop_requested:
                    raise RuntimeError(f"Capture failed. See {directory / 'capture.log'}.")
            finally:
                process.stdout.close()
                if process.poll() is None:
                    process.kill()
                    process.wait()

        if not self.visible or not self.audible or not video.is_file():
            raise RuntimeError("The camera or microphone produced no usable data.")
        report = {"video": video.as_posix(), "fps": 2, "audio_threshold": settings.threshold,
                  "seen_threshold": settings.seen_threshold, "elapsed_s": monotonic() - started,
                  "seen": self.visible, "heard": self.audible}
        report["description"] = description.describe(report, description.load_index())
        saved = directory / "live.json"
        saved.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for source in (video, saved):
            temporary = self.playback / (source.name + ".pending")
            shutil.copyfile(source, temporary)
            temporary.replace(self.playback / source.name)

    def preview_frames(self, stream, pending, vision):
        size = WIDTH * HEIGHT * 3
        index = 0
        try:
            while len(raw := stream.read(size)) == size:
                if vision.done():
                    vision.result()
                frame = np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, 3)
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with self.condition:
                        self.preview = jpeg.tobytes()
                        self.serial += 1
                        self.condition.notify_all()
                if index % (PREVIEW_FPS // 2) == 0:
                    self.offer(pending, (index / PREVIEW_FPS, frame))
                index += 1
        finally:
            self.offer(pending, None, preserve=True)

    @staticmethod
    def offer(pending, value, preserve=False):
        if preserve:
            try:
                pending.put(value, timeout=1)
                return
            except Full:
                pass
        try:
            pending.put_nowait(value)
        except Full:
            try:
                pending.get_nowait()
            except Empty:
                pass
            pending.put_nowait(value)

    def detect_frames(self, pending):
        settings = self.settings
        while (item := pending.get()) is not None:
            timestamp, frame = item
            padded = cv2.copyMakeBorder(frame, 80, 80, 0, 0, cv2.BORDER_CONSTANT)
            row = seen.run([padded], 2, settings.detector, settings.vision_model,
                           settings.vision_labels, settings.seen_threshold)[0]
            row["time_s"] = timestamp
            with self.condition:
                self.visible.append(row)

    def detect_audio(self, stream):
        settings = self.settings
        start = 0
        while raw := stream.read(96000 * 4):
            chunk = np.frombuffer(raw, "<f4")
            if not len(chunk):
                continue
            end = start + len(chunk) / 32000
            samples = np.pad(chunk[:96000], (0, max(0, 96000 - len(chunk))))[None]
            row = heard.run([(start, end, samples)], settings.audio_model,
                            settings.audio_labels, settings.threshold)[0]
            with self.condition:
                self.audible.append(row)
            start = end
