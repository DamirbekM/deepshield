"""Face and mouth localisation for the spatial and sync branches.

Face detection uses YuNet (Wu et al., 2023), a ~75k-parameter CNN detector
that ships as an ONNX file and runs in milliseconds on a CPU through OpenCV's
FaceDetectorYN. Besides the box it returns five landmarks; the two mouth
corners give the mouth region for the sync branch. The face is re-detected
every N frames and held in between.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MOUTH_SIZE = (64, 32)  # width, height of the normalised mouth patch
SCORE_THRESHOLD = 0.7


@dataclass
class Face:
    box: tuple[int, int, int, int]           # x, y, w, h
    mouth: tuple[float, float, float]        # centre x, centre y, corner distance
    score: float


@dataclass
class FaceTrack:
    faces: list[Face | None]

    @property
    def boxes(self) -> list[tuple[int, int, int, int] | None]:
        return [f.box if f else None for f in self.faces]

    @property
    def coverage(self) -> float:
        return sum(f is not None for f in self.faces) / max(len(self.faces), 1)


class FaceDetector:
    def __init__(self, model_path: Path) -> None:
        self.model_path = str(model_path)
        self._det = None
        self._size: tuple[int, int] | None = None

    def detect(self, frame: np.ndarray) -> Face | None:
        h, w = frame.shape[:2]
        if self._det is None:
            self._det = cv2.FaceDetectorYN.create(self.model_path, "", (w, h), SCORE_THRESHOLD, 0.3, 5)
        if self._size != (w, h):
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._det.detect(frame)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3])  # largest face = the user
        x, y, fw, fh = (int(round(v)) for v in f[:4])
        rcx, rcy, lcx, lcy = f[10:14]  # right and left mouth corners
        mouth = ((rcx + lcx) / 2, (rcy + lcy) / 2, float(np.hypot(lcx - rcx, lcy - rcy)))
        return Face((x, y, fw, fh), mouth, float(f[14]))


def track_faces(frames: list[np.ndarray], detector: FaceDetector | None, every_n: int = 5) -> FaceTrack:
    if detector is None:
        return FaceTrack([None] * len(frames))
    faces: list[Face | None] = []
    current = None
    for i, frame in enumerate(frames):
        if i % every_n == 0:
            current = detector.detect(frame)
        faces.append(current)
    return FaceTrack(faces)


def crop_face(frame: np.ndarray, box: tuple[int, int, int, int], size: int,
              margin: float = 0.3) -> np.ndarray:
    """Square face crop with a margin, resized to `size`, returned as RGB uint8."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + margin)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    H, W = frame.shape[:2]
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def crop_mouth(frame: np.ndarray, face: Face) -> np.ndarray:
    """Grey mouth patch centred between the mouth corners, normalised to MOUTH_SIZE."""
    cx, cy, dist = face.mouth
    half_w = max(dist * 0.8, 6.0)
    half_h = half_w / 2
    H, W = frame.shape[:2]
    x0, x1 = int(max(0, cx - half_w)), int(min(W, cx + half_w))
    y0, y1 = int(max(0, cy - half_h)), int(min(H, cy + half_h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.zeros(MOUTH_SIZE[::-1], dtype=np.float32)
    patch = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    patch = cv2.resize(patch, MOUTH_SIZE, interpolation=cv2.INTER_AREA)
    return patch.astype(np.float32) / 255.0
