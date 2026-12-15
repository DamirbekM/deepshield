"""Tests of the DeepShield prototype: fusion, sync features, security, models and the API."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from deepshield.branches import sync
from deepshield.fusion import (ACCEPT, BLOCK, STEP_UP, FusionModel, LogisticModel, eer,
                               fit_fusion, fit_logistic, roc_auc, select_thresholds)
from deepshield.preprocess import Face, FaceTrack
from deepshield.security.audit import AuditLog, load_or_create_signing_key
from deepshield.security.auth import issue_token, verify_token
from deepshield.security.crypto import MediaStore, load_or_create_key
from deepshield.security.ratelimit import RateLimiter

REPO = Path(__file__).resolve().parents[1]
HAS_FFMPEG = shutil.which("ffmpeg") is not None


# ------------------------------------------------------------------ fusion
def test_three_way_decision():
    m = FusionModel({"spatial": LogisticModel({"spatial": 1.0}, 0.0)}, tau1=0.3, tau2=0.8, calibrated=True)
    assert m.decide({"spatial": -3.0}).decision == ACCEPT     # p = 0.05
    assert m.decide({"spatial": 0.0}).decision == STEP_UP     # p = 0.5
    assert m.decide({"spatial": 3.0}).decision == BLOCK       # p = 0.95


def test_missing_modalities_use_subset_model():
    m = FusionModel.prior()
    d = m.decide({"spatial": None, "acoustic": 2.0, "sync": None})
    assert d.subset == "acoustic"
    assert "fusion_not_calibrated" in d.reasons
    assert m.decide({"spatial": None, "acoustic": None, "sync": None}).decision == STEP_UP


def test_video_without_face_is_never_accepted():
    m = FusionModel.prior()
    d = m.decide({"spatial": None, "acoustic": -20.0, "sync": None}, require_video=True)
    assert d.decision == STEP_UP and "face_not_analysed" in d.reasons


def test_fit_logistic_recovers_direction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(2 * X[:, 0] - 1 * X[:, 1] - 0.5)))).astype(int)
    w, tau = fit_logistic(X, y, l2=0.0)
    assert w[0] == pytest.approx(2, abs=0.3) and w[1] == pytest.approx(-1, abs=0.3)
    assert tau == pytest.approx(0.5, abs=0.3)


def test_fit_fusion_beats_single_weak_branch():
    rng = np.random.default_rng(1)
    n = 600
    y = rng.integers(0, 2, n)
    rows = [{"spatial": float(1.0 * yi + rng.normal()), "acoustic": float(1.0 * yi + rng.normal()),
             "sync": float(1.0 * yi + rng.normal())} for yi in y]
    model = fit_fusion(rows, list(y))
    assert model.calibrated and model.tau1 <= model.tau2
    full = model.subsets["spatial+acoustic+sync"]
    auc_fused = roc_auc([full.score(r) for r in rows], y)
    auc_single = roc_auc([r["spatial"] for r in rows], y)
    assert auc_fused > auc_single + 0.05


def test_thresholds_meet_error_budgets():
    rng = np.random.default_rng(2)
    p = np.concatenate([rng.beta(2, 8, 1000), rng.beta(8, 2, 1000)])
    y = np.r_[np.zeros(1000), np.ones(1000)].astype(int)
    tau1, tau2 = select_thresholds(p, y, 0.01, 0.01)
    assert (p[y == 0] >= tau2).mean() <= 0.01     # genuine users blocked
    assert (p[y == 1] < tau1).mean() <= 0.011     # fakes accepted outright


def test_metrics():
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert eer([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 0.0


# -------------------------------------------------------------------- sync
def _talking_frames(envelope: np.ndarray, lag_frames: int, size: int = 128):
    """Frames whose 'mouth' brightness follows the speech envelope shifted by lag."""
    frames, faces = [], []
    shifted = np.roll(envelope, lag_frames)
    for v in shifted:
        f = np.full((size, size, 3), 120, np.uint8)
        f[80:96, 44:84] = int(40 + 200 * v)  # mouth region
        frames.append(f)
        faces.append(Face((24, 16, 80, 96), (64.0, 88.0, 30.0), 0.9))
    return frames, FaceTrack(faces)


def _speech_like(fps=25, seconds=6, sr=16000, seed=0):
    rng = np.random.default_rng(seed)
    n = fps * seconds
    env = np.clip(np.convolve(rng.random(n) > 0.6, np.ones(3) / 3, "same"), 0, 1)
    audio = np.concatenate([rng.normal(0, 0.02 + 0.3 * e, sr // fps) for e in env]).astype(np.float32)
    return env, audio


def test_sync_in_sync_is_confident_near_zero_offset():
    env, audio = _speech_like()
    frames, track = _talking_frames(env, 0)
    feat = sync.sync_features(sync.mouth_motion(frames, track),
                              sync.speech_energy(audio, 16000, 25, len(frames)), 25)
    assert abs(feat["offset_s"]) <= 0.08
    assert feat["confidence"] > 0.3


def test_sync_detects_shifted_audio():
    env, audio = _speech_like(seed=3)
    frames, track = _talking_frames(env, 10)  # video 0.4 s late
    feat = sync.sync_features(sync.mouth_motion(frames, track),
                              sync.speech_energy(audio, 16000, 25, len(frames)), 25)
    assert abs(abs(feat["offset_s"]) - 0.4) <= 0.08


def test_sync_static_face_has_zero_confidence():
    env, audio = _speech_like(seed=4)
    frames, track = _talking_frames(np.zeros_like(env), 0)
    r = sync.run(frames, track, audio, 16000, 25)
    assert r.details["confidence"] == 0.0
    in_sync = sync.run(*_talking_frames(env, 0), audio, 16000, 25)
    assert r.logit > in_sync.logit


# ---------------------------------------------------------------- security
def test_media_store_roundtrip_and_binding(tmp_path):
    store = MediaStore(tmp_path / "m", load_or_create_key(tmp_path / "k"), ttl_s=1)
    store.put("abc123", b"secret biometric bytes")
    assert b"biometric" not in (tmp_path / "m" / "abc123.bin").read_bytes()
    assert store.get("abc123") == b"secret biometric bytes"
    # ciphertext moved to another job id must not decrypt (AAD binding)
    (tmp_path / "m" / "zzz999.bin").write_bytes((tmp_path / "m" / "abc123.bin").read_bytes())
    with pytest.raises(Exception):
        store.get("zzz999")
    assert store.purge_expired(now=time.time() + 5) == 2


def test_audit_chain_detects_tampering(tmp_path):
    key = load_or_create_signing_key(tmp_path / "a.pem")
    log = AuditLog(tmp_path / "audit.jsonl", key)
    for i in range(3):
        log.append({"job": i, "decision": "accept"})
    ok, _ = AuditLog.verify(tmp_path / "audit.jsonl", key.public_key())
    assert ok
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    e = json.loads(lines[1])
    e["event"]["decision"] = "block"
    lines[1] = json.dumps(e)
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n")
    ok, msg = AuditLog.verify(tmp_path / "audit.jsonl", key.public_key())
    assert not ok and "entry 1" in msg


def test_tokens_and_roles():
    secret = "x" * 32
    p = verify_token(secret, issue_token(secret, "alice", "client"))
    assert (p.subject, p.role) == ("alice", "client")
    with pytest.raises(Exception):
        verify_token("y" * 32, issue_token(secret, "alice", "client"))
    with pytest.raises(ValueError):
        issue_token(secret, "alice", "admin")


def test_rate_limiter():
    rl = RateLimiter(per_minute=2)
    assert rl.allow("u", 0.0) and rl.allow("u", 0.0) and not rl.allow("u", 0.0)
    assert rl.allow("u", 31.0)


# ------------------------------------------------------------------ models
def test_models_pass_integrity_check_and_run():
    from deepshield.models import ModelRegistry
    reg = ModelRegistry(REPO / "models")
    sp, ac = reg.get("spatial"), reg.get("acoustic")
    assert sp is not None and ac is not None
    assert sp.run(np.zeros((1, 3, sp.spec["input"]["size"], sp.spec["input"]["size"]), np.float32)).shape == (1, 1)
    assert ac.run(np.zeros((1, 64600), np.float32)).shape == (1, 1)


def test_tampered_model_is_refused(tmp_path):
    from deepshield.models import ModelIntegrityError, ModelRegistry
    for f in ("manifest.json", "spatial_effnet.onnx"):
        shutil.copy(REPO / "models" / f, tmp_path / f)
    with open(tmp_path / "spatial_effnet.onnx", "ab") as f:
        f.write(b"\0")
    with pytest.raises(ModelIntegrityError):
        ModelRegistry(tmp_path).get("spatial")


# --------------------------------------------------------------------- API
def _make_wav(path: Path, seconds: float = 3.0) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=200:sample_rate=16000", "-t", str(seconds), str(path)], check=True)


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_api_flow(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from deepshield.api.app import create_app
    from deepshield.config import Settings

    settings = Settings(data_dir=tmp_path / "var", jwt_secret="s" * 32)
    app = create_app(settings)
    client = TestClient(app)
    user = {"Authorization": f"Bearer {issue_token(settings.jwt_secret, 'alice', 'client')}"}
    other = {"Authorization": f"Bearer {issue_token(settings.jwt_secret, 'bob', 'client')}"}
    op = {"Authorization": f"Bearer {issue_token(settings.jwt_secret, 'sec', 'operator')}"}

    assert client.get("/healthz").json()["status"] == "ok"
    wav = tmp_path / "a.wav"
    _make_wav(wav)

    assert client.post("/v1/verify", files={"file": ("a.wav", wav.read_bytes())}).status_code == 401
    assert client.post("/v1/verify", headers=user,
                       files={"file": ("a.mp4", b"not a media file at all")}).status_code == 415
    short = tmp_path / "short.wav"
    _make_wav(short, 0.5)
    assert client.post("/v1/verify", headers=user,
                       files={"file": ("s.wav", short.read_bytes())}).status_code == 422

    r = client.post("/v1/verify", headers=user, files={"file": ("a.wav", wav.read_bytes())})
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    for _ in range(100):
        body = client.get(f"/v1/verify/{job_id}", headers=user).json()
        if body["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert body["status"] == "done"
    assert set(body) == {"job_id", "status", "decision"}            # no scores for clients
    assert body["decision"] in (ACCEPT, STEP_UP, BLOCK)
    assert client.get(f"/v1/verify/{job_id}", headers=other).status_code == 404
    assert client.get(f"/v1/operator/verify/{job_id}", headers=user).status_code == 403
    full = client.get(f"/v1/operator/verify/{job_id}", headers=op).json()
    assert full["result"]["branches"]["acoustic"]["logit"] is not None
    assert full["result"]["fusion_subset"] == "acoustic"

    # media is deleted after analysis, and the audit chain verifies
    assert not list((settings.data_dir / "media").glob("*.bin"))
    ok, _ = AuditLog.verify(settings.data_dir / "audit.jsonl", app.state.audit.public_key)
    assert ok
    app.state.worker.shutdown()


# ----------------------------------------------------------------- pooling
def test_pooling_keeps_a_short_fake_segment():
    from deepshield.branches import pool, pooled
    frames = [-3.0] * 12 + [4.0] * 4          # 4 of 16 frames manipulated
    p = pooled(frames)
    assert p["mean"] < 0 < p["top25"] == pool(frames, "top25")
    assert p["max"] == 4.0
    with pytest.raises(ValueError):
        pool(frames, "median")


def test_acoustic_windows_cover_the_end_of_the_clip():
    from deepshield.branches.acoustic import windows
    n = 64600
    audio = np.arange(7 * 16000, dtype=np.float32)
    ws = windows(audio, n, n // 2)
    assert ws[0][0] == 0 and ws[-1][-1] == audio[-1]
    assert len(windows(np.zeros(20 * 16000, np.float32), n, n // 2)) <= 9
    assert len(windows(np.zeros(1000, np.float32), n, n // 2)) == 1


def test_fusion_weights_are_never_negative():
    from deepshield.fusion import fit_logistic_nonneg
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = y * 2.0 + rng.normal(0, 1, 400)
    inverted = -y * 1.0 + rng.normal(0, 1, 400)          # a branch that points the wrong way
    w, _ = fit_logistic_nonneg(np.c_[good, inverted], y)
    assert w[0] > 0 and w[1] == 0.0
    m = fit_fusion([{"spatial": a, "acoustic": b, "sync": None} for a, b in zip(good, inverted)], list(y))
    assert all(v >= 0 for sub in m.subsets.values() for v in sub.weights.values())


def test_cli_summary_is_readable():
    from deepshield.cli import format_summary
    d = {"decision": "block", "p_fake": 0.97, "duration_s": 5.0, "reasons": [],
         "timings_ms": {"total": 900.0},
         "branches": {"spatial": {"logit": 3.0, "reason": None},
                      "acoustic": {"logit": -2.0, "reason": None},
                      "sync": {"logit": None, "reason": "no_face"}}}
    text = format_summary(d, "clip.mp4", 0.275, 0.948)
    assert "BLOCK" in text and "suspicious" in text and "looks real" in text and "no face found" in text
