"""Media decoding: video frames at a fixed rate and audio as 16 kHz mono float32.

Decoding is done with OpenCV (frames) and the ffmpeg command-line tool (audio
and probing), both available on ARM machines without a GPU.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


class MediaError(ValueError):
    """The file cannot be decoded or breaks the input policy."""


@dataclass
class Media:
    frames: list[np.ndarray] = field(default_factory=list)  # BGR uint8, at `fps`
    fps: float = 0.0
    audio: np.ndarray | None = None                          # float32 mono in [-1, 1]
    sample_rate: int = 16000
    duration_s: float = 0.0

    @property
    def has_video(self) -> bool:
        return len(self.frames) > 0

    @property
    def has_audio(self) -> bool:
        return self.audio is not None and self.audio.size > 0


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg is required (macOS: brew install ffmpeg, Debian: apt install ffmpeg)")
    return exe


def probe(path: Path) -> dict:
    """Return container duration and the list of stream types using ffprobe."""
    exe = shutil.which("ffprobe")
    if exe is None:
        raise RuntimeError("ffprobe is required (it ships with ffmpeg)")
    out = subprocess.run(
        [exe, "-v", "error", "-show_entries", "format=duration:stream=codec_type",
         "-of", "json", str(path)],
        capture_output=True, timeout=30,
    )
    if out.returncode != 0:
        raise MediaError("file cannot be parsed as media")
    info = json.loads(out.stdout or b"{}")
    streams = [s.get("codec_type") for s in info.get("streams", [])]
    try:
        duration = float(info.get("format", {}).get("duration", 0.0))
    except (TypeError, ValueError):
        duration = 0.0
    return {"duration_s": duration, "has_video": "video" in streams, "has_audio": "audio" in streams}


def load_audio(path: Path, sample_rate: int = 16000, max_seconds: float = 30.0) -> np.ndarray | None:
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-i", str(path), "-t", str(max_seconds),
           "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=60)
    if out.returncode != 0 or not out.stdout:
        return None
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def load_frames(path: Path, fps: float, max_seconds: float = 30.0) -> list[np.ndarray]:
    """Read frames and resample them to a constant `fps` by nearest timestamp."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    if not np.isfinite(src_fps) or src_fps <= 1e-3:
        src_fps = fps
    frames: list[np.ndarray] = []
    next_t, i = 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / src_fps
        if t > max_seconds:
            break
        while t + 0.5 / src_fps >= next_t:
            frames.append(frame)
            next_t += 1.0 / fps
        i += 1
    cap.release()
    return frames


def load_media(path: Path, fps: float = 25.0, sample_rate: int = 16000,
               max_seconds: float = 30.0) -> Media:
    path = Path(path)
    info = probe(path)
    frames = [] if path.suffix.lower() in AUDIO_EXTS or not info["has_video"] else load_frames(path, fps, max_seconds)
    audio = load_audio(path, sample_rate, max_seconds) if info["has_audio"] else None
    duration = info["duration_s"] or (len(frames) / fps if frames else 0.0)
    if not frames and audio is None:
        raise MediaError("no decodable video or audio stream")
    return Media(frames=frames, fps=fps, audio=audio, sample_rate=sample_rate, duration_s=duration)
