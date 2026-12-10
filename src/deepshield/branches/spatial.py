"""Phi_spatial: per-frame face-forgery classifier, averaged over the clip.

v0 model: MesoNet Meso4 (256x256 RGB in [0, 1]). A model trained in
ml/notebooks/01_spatial_efficientnet.ipynb declares its own input size and
ImageNet mean/std in the manifest and is used without code changes.
The clip logit is the mean of the frame logits unless the manifest entry sets
another pooling ("top25" for fakes that change only a short segment).
"""
from __future__ import annotations

import numpy as np

from deepshield.branches import BranchResult, pool, pooled
from deepshield.models import LoadedModel
from deepshield.preprocess import FaceTrack, crop_face

MIN_FACE_FRAMES = 3


def prepare(crop_rgb: np.ndarray, spec: dict) -> np.ndarray:
    x = crop_rgb.astype(np.float32) / 255.0
    inp = spec.get("input", {})
    if "mean" in inp and "std" in inp:
        x = (x - np.asarray(inp["mean"], np.float32)) / np.asarray(inp["std"], np.float32)
    return x.transpose(2, 0, 1)  # HWC -> CHW


def run(frames: list[np.ndarray], track: FaceTrack, model: LoadedModel | None,
        every_n: int = 5, batch: int = 16) -> BranchResult:
    if model is None:
        return BranchResult("spatial", None, reason="model_unavailable")
    if not frames:
        return BranchResult("spatial", None, reason="no_video")
    size = int(model.spec.get("input", {}).get("size", 256))
    crops = [prepare(crop_face(frames[i], track.boxes[i], size), model.spec)
             for i in range(0, len(frames), every_n) if track.boxes[i] is not None]
    if len(crops) < MIN_FACE_FRAMES:
        return BranchResult("spatial", None, details={"face_frames": len(crops)}, reason="no_face")
    logits = np.concatenate([model.run(np.stack(crops[i:i + batch])).reshape(-1)
                             for i in range(0, len(crops), batch)])
    mode = model.spec.get("pooling", "mean")
    return BranchResult(
        "spatial",
        pool(logits, mode),
        details={
            "pooling": mode,
            "pooled": pooled(logits),
            "face_frames": len(crops),
            "face_coverage": round(track.coverage, 3),
            "frame_logit_max": float(np.max(logits)),
            "frames_flagged": float(np.mean(logits > 0)),
            "model": model.spec.get("version"),
        },
    )
