"""Psi_sync: audio-visual synchrony between lip motion and speech.

A lip-synced or re-voiced deepfake can look and sound plausible separately
while the mouth does not move with the speech. Following the offset/confidence
idea of SyncNet (Chung & Zisserman, 2016), we

1. build a lip-motion signal m(t): mean absolute change of the mouth patch
   between consecutive frames;
2. build a speech-change signal a(t) = |e(t) - e(t-1)|, where e(t) is the log
   RMS of the audio in windows aligned to the video frames. Both signals then
   measure *change* (lips move when the sound changes: syllable onsets and
   offsets), which is what makes them comparable;
3. compute the normalised cross-correlation r(k) of m and a for lags
   k in [-max_lag, +max_lag] frames;
4. take offset = argmax r(k) and confidence = max r - median r.

Genuine speech gives a clear peak near zero lag; a mismatched mouth gives a
flat curve (low confidence) or a peak far from zero. A logistic head turns
(confidence, |offset|) into a logit of "fake". In v0 the head weights are
provisional priors; ml/notebooks/03_fusion_calibration.ipynb fits them on
labelled audio-visual data (LAV-DF dev split; FakeAVCeleb as an external test).
"""
from __future__ import annotations

import numpy as np

from deepshield.branches import BranchResult
from deepshield.preprocess import FaceTrack, crop_mouth

MAX_LAG_S = 0.6
MIN_VALID_S = 2.0
MIN_SPEECH_DYNAMICS = 0.15   # std of log-energy; a flat signal carries no timing
MIN_LIP_ACTIVITY = 2e-3      # mean |delta| of the mouth patch; below this the lips are still
DEFAULT_HEAD = {"bias": 1.0, "w_confidence": -8.0, "w_abs_offset_s": 3.0}


def _smooth(x: np.ndarray, k: int = 3) -> np.ndarray:
    return np.convolve(x, np.ones(k) / k, mode="same")


def mouth_motion(frames: list[np.ndarray], track: FaceTrack) -> np.ndarray:
    """m(t) with NaN where the face is not tracked."""
    m = np.full(len(frames), np.nan)
    prev = None
    for i, (frame, face) in enumerate(zip(frames, track.faces)):
        if face is None:
            prev = None
            continue
        patch = crop_mouth(frame, face)
        if prev is not None:
            m[i] = float(np.mean(np.abs(patch - prev)))
        prev = patch
    return m


def speech_energy(audio: np.ndarray, sample_rate: int, fps: float, n_frames: int) -> np.ndarray:
    hop = sample_rate / fps
    e = np.zeros(n_frames)
    for i in range(n_frames):
        a, b = int(round(i * hop)), int(round((i + 1) * hop))
        seg = audio[a:b]
        e[i] = np.log(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-4) if seg.size else np.nan
    return e


def sync_features(motion: np.ndarray, energy: np.ndarray, fps: float,
                  max_lag_s: float = MAX_LAG_S) -> dict | None:
    """Offset (s), peak correlation and SyncNet-style confidence of two signals."""
    n = min(len(motion), len(energy))
    m, e = motion[:n], energy[:n]
    valid = np.isfinite(m) & np.isfinite(e)
    if valid.sum() < MIN_VALID_S * fps:
        return None
    lip_activity = float(np.mean(m[valid]))
    speech_dynamics = float(np.std(e[valid]))
    if speech_dynamics < MIN_SPEECH_DYNAMICS:
        return None
    e = np.where(valid, e, np.nanmean(e[valid]))
    a = np.abs(np.diff(e, prepend=e[0]))
    m = _smooth(np.where(valid, m, np.nanmean(m[valid])))
    e = _smooth(a)
    max_lag = int(round(max_lag_s * fps))
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.empty(len(lags))
    for j, k in enumerate(lags):
        # positive k: audio is k frames later than video
        a = m[max(0, -k): n - max(0, k)]
        b = e[max(0, k): n - max(0, -k)]
        a, b = a - a.mean(), b - b.mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        r[j] = float((a * b).sum() / denom) if denom > 0 else 0.0
    best = int(np.argmax(r))
    confidence = float(r[best] - np.median(r))
    # Speech with motionless lips (a photo or frozen frame with a cloned voice)
    # has no synchrony at all, whatever compression noise correlates with.
    if lip_activity < MIN_LIP_ACTIVITY:
        confidence = 0.0
    return {
        "offset_s": float(lags[best] / fps),
        "peak_corr": float(r[best]),
        "confidence": confidence,
        "lip_activity": lip_activity,
        "speech_dynamics": speech_dynamics,
        "valid_s": float(valid.sum() / fps),
    }


def head_logit(feat: dict, head: dict | None = None) -> float:
    h = {**DEFAULT_HEAD, **(head or {})}
    return float(h["bias"] + h["w_confidence"] * feat["confidence"]
                 + h["w_abs_offset_s"] * abs(feat["offset_s"]))


def run(frames: list[np.ndarray], track: FaceTrack, audio: np.ndarray | None,
        sample_rate: int, fps: float, head: dict | None = None) -> BranchResult:
    if not frames:
        return BranchResult("sync", None, reason="no_video")
    if audio is None or audio.size == 0:
        return BranchResult("sync", None, reason="no_audio")
    if track.coverage == 0:
        return BranchResult("sync", None, reason="no_face")
    feat = sync_features(mouth_motion(frames, track),
                         speech_energy(audio, sample_rate, fps, len(frames)), fps)
    if feat is None:
        return BranchResult("sync", None, reason="too_little_tracked_speech_or_flat_audio")
    return BranchResult("sync", head_logit(feat, head), details=feat)
