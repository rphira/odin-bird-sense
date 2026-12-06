"""Decode both streams from a common media timeline."""
import subprocess

import numpy as np


def decode(ffmpeg, video, seconds, *options):
    return subprocess.check_output([
        ffmpeg, "-nostdin", "-v", "error", "-copyts", "-start_at_zero",
        "-i", str(video), "-t", str(seconds), *options, "pipe:1",
    ])


def frames(ffmpeg, video, seconds, fps):
    raw = decode(ffmpeg, video, seconds, "-map", "0:v:0", "-an",
                 "-vf", f"fps={fps}:start_time=0,scale=640:640:force_original_aspect_ratio=decrease,pad=640:640:(ow-iw)/2:(oh-ih)/2",
                 "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo")
    return np.frombuffer(raw, np.uint8).reshape(-1, 640, 640, 3)


def windows(ffmpeg, video, seconds):
    raw = decode(ffmpeg, video, seconds, "-map", "0:a:0", "-vn",
                 "-af", "aresample=32000:async=1:first_pts=0", "-ac", "1", "-f", "f32le")
    samples = np.frombuffer(raw, "<f4")
    for start in range(0, len(samples), 96000):
        chunk = samples[start:start + 96000]
        yield start / 32000, (start + len(chunk)) / 32000, np.pad(chunk, (0, 96000 - len(chunk)))[None]
