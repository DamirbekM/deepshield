"""Synthetic talking-face clips for the dry runs of the notebooks.

A dry run must reach every branch, so the clip needs a face that YuNet finds,
lips that move with the sound and speech-like audio. The face is the
"astronaut" test image shipped with scikit-image (public domain, NASA); the
mouth is opened in step with the audio envelope. Modes imitate the attacks:

* "real"   lips follow the sound;
* "lag"    the sound is 0.4 s late (a dubbed or re-voiced clip);
* "still"  the lips do not move (a photo with a cloned voice);
* "noisy"  pixel noise on the face (stands in for visual artefacts).

These clips test the code, not the detectors: no result on them means anything.
"""
from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

MODES = ("real", "lag", "still", "noisy")


def _face(size: int) -> np.ndarray | None:
    try:
        import cv2
        from skimage import data
    except ImportError:
        return None
    img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)[0:250, 98:348]   # head and shoulders
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def talking_video(path: str | Path, seconds: float = 4.0, mode: str = "real", seed: int = 0,
                  fps: int = 25, size: int = 224, sr: int = 16000) -> Path:
    import cv2

    if mode not in MODES:
        raise ValueError(mode)
    path = Path(path)
    rng = np.random.default_rng(seed)
    n = int(seconds * fps)
    env = np.clip(np.convolve(rng.random(n) > 0.6, np.ones(3) / 3, "same"), 0, 1)   # syllables
    audio = np.concatenate([rng.normal(0, 0.02 + 0.3 * e, sr // fps) for e in env])
    if mode == "lag":
        audio = np.roll(audio, int(0.4 * sr))
    base = _face(size)
    if base is None:
        base = np.full((size, size, 3), 128, np.uint8)
    # mouth position of the astronaut crop at this size
    mx, my, mw = int(121 * size / 250), int(143 * size / 250), max(4, int(18 * size / 250))
    with tempfile.TemporaryDirectory() as tmp:
        vid, wav = Path(tmp) / "v.avi", Path(tmp) / "a.wav"
        w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (size, size))
        for t in range(n):
            f = base.copy()
            opening = 0.0 if mode == "still" else env[t]
            h = int(1 + opening * mw * 0.6)
            cv2.ellipse(f, (mx, my), (mw, h), 0, 0, 360, (40, 30, 60), -1)
            if mode == "noisy":
                f = np.clip(f.astype(int) + rng.integers(-25, 25, f.shape), 0, 255).astype(np.uint8)
            w.write(f)
        w.release()
        with wave.open(str(wav), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
            wf.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vid), "-i", str(wav), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path
