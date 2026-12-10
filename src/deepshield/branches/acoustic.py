"""Phi_acoustic: anti-spoofing countermeasure on the raw waveform.

v0 model: AASIST (Jung et al., 2022) with the authors' ASVspoof 2019 LA
weights. The clip is cut into ~4 s windows (64,600 samples at 16 kHz, the
length AASIST was trained on), spread evenly from the start to the end of the
clip with at least 50% overlap, so the last seconds are always covered (a
replaced word at the end of a clip must not fall outside every window); short clips are repeated to
fill a window, as in the original evaluation code. The clip logit is the mean
over windows unless the manifest entry sets another pooling (see branches.pool).
"""
from __future__ import annotations

import numpy as np

from deepshield.branches import BranchResult, pool, pooled
from deepshield.models import LoadedModel

MIN_SPEECH_RMS = 1e-3  # below this the clip is treated as silence
MAX_WINDOWS = 9  # 20 s, the longest accepted clip, at 50% overlap


def windows(audio: np.ndarray, n: int, hop: int) -> list[np.ndarray]:
    if audio.size < n:
        reps = int(np.ceil(n / max(audio.size, 1)))
        return [np.tile(audio, reps)[:n]]
    k = min(MAX_WINDOWS, int(np.ceil((audio.size - n) / hop)) + 1)
    starts = np.linspace(0, audio.size - n, k).round().astype(int) if k > 1 else [0]
    return [audio[s:s + n] for s in starts]


def run(audio: np.ndarray | None, model: LoadedModel | None) -> BranchResult:
    if model is None:
        return BranchResult("acoustic", None, reason="model_unavailable")
    if audio is None or audio.size == 0:
        return BranchResult("acoustic", None, reason="no_audio")
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if rms < MIN_SPEECH_RMS:
        return BranchResult("acoustic", None, details={"rms": rms}, reason="silence")
    n = int(model.spec.get("input", {}).get("samples", 64600))
    logits = [float(model.run(w[None, :].astype(np.float32)).reshape(-1)[0])
              for w in windows(audio, n, n // 2)]
    mode = model.spec.get("pooling", "mean")
    return BranchResult(
        "acoustic",
        pool(logits, mode),
        details={"windows": len(logits), "window_logit_max": max(logits),
                 "pooling": mode, "pooled": pooled(logits),
                 "model": model.spec.get("version")},
    )
