"""DeepShield HTTP API (FastAPI).

POST /v1/verify                    submit media from the MFA flow -> 202 {job_id}
GET  /v1/verify/{job_id}           client view: status and decision only
GET  /v1/operator/verify/{job_id}  operator view: P_df, branch logits, model hashes
GET  /healthz                      liveness and loaded model versions

Run: DEEPSHIELD_JWT_SECRET=... uvicorn --factory deepshield.api.app:create_app
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, status

from deepshield import __version__
from deepshield.config import Settings
from deepshield.jobs import JobStore, Worker
from deepshield.media import MediaError, probe
from deepshield.pipeline import Analyzer
from deepshield.security.audit import AuditLog, load_or_create_signing_key
from deepshield.security.auth import Principal, verify_token
from deepshield.security.crypto import MediaStore, load_or_create_key
from deepshield.security.ratelimit import RateLimiter

log = logging.getLogger("deepshield")


# Accepted containers, recognised by their leading bytes rather than the file name.
def sniff_container(head: bytes) -> str | None:
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return ".mp4"          # MP4 / MOV / M4A family
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"         # Matroska / WebM
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return ".wav"
    return None


def create_app(settings: Settings | None = None, analyzer: Analyzer | None = None) -> FastAPI:
    settings = settings or Settings()
    if not settings.jwt_secret:
        raise RuntimeError("set DEEPSHIELD_JWT_SECRET (at least 32 random characters)")
    settings.ensure_dirs()
    analyzer = analyzer or Analyzer(settings)
    store = MediaStore(settings.data_dir / "media",
                       load_or_create_key(settings.keys_dir / "media.key"), settings.media_ttl_s)
    audit = AuditLog(settings.data_dir / "audit.jsonl",
                     load_or_create_signing_key(settings.keys_dir / "audit_ed25519.pem"))
    jobs = JobStore(settings.data_dir / "jobs.sqlite3")
    limiter = RateLimiter(settings.rate_limit_per_min)

    def process(job_id: str) -> None:
        job = jobs.get(job_id)
        jobs.update(job_id, status="running")
        try:
            with store.decrypted_file(job_id, job["suffix"]) as path:
                result = analyzer.analyze(path).to_dict()
            jobs.update(job_id, status="done", decision=result["decision"], result=result,
                        finished=time.time())
            audit.append({
                "type": "verification", "job_id": job_id, "subject": job["subject"],
                "media_sha256": job["media_sha256"], "decision": result["decision"],
                "p_fake": result["p_fake"], "fusion_subset": result["fusion_subset"],
                "branch_logits": {k: v["logit"] for k, v in result["branches"].items()},
                "models": {k: v["sha256"] for k, v in result["model_versions"].items()},
            })
        except Exception as exc:  # the job fails closed: no decision means no access
            log.exception("job %s failed", job_id)
            jobs.update(job_id, status="failed", error=type(exc).__name__)
            audit.append({"type": "verification_failed", "job_id": job_id, "error": type(exc).__name__})
        finally:
            store.delete(job_id)  # media is not kept after analysis

    worker = Worker(process)
    app = FastAPI(title="DeepShield", version=__version__,
                  description="Deepfake check for multi-factor authentication")
    app.state.settings, app.state.jobs, app.state.audit, app.state.worker = settings, jobs, audit, worker

    def principal(authorization: str = Header(default="")) -> Principal:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
        try:
            return verify_token(settings.jwt_secret, token)
        except Exception:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid token") from None

    def operator(p: Principal = Depends(principal)) -> Principal:
        if p.role != "operator":
            raise HTTPException(status.HTTP_403_FORBIDDEN, "operator role required")
        return p

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__, "models": analyzer.registry.versions(),
                "fusion_calibrated": analyzer.fusion.calibrated}

    @app.post("/v1/verify", status_code=status.HTTP_202_ACCEPTED)
    async def submit(file: UploadFile = File(...), p: Principal = Depends(principal)):
        if not limiter.allow(p.subject):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded")
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "file too large")
        suffix = sniff_container(data[:16])
        if suffix is None:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "expected MP4, MOV, WebM or WAV")
        digest = hashlib.sha256(data).hexdigest()
        job_id = jobs.create(p.subject, digest, suffix)
        store.purge_expired()
        store.put(job_id, data)
        del data
        try:
            with store.decrypted_file(job_id, suffix) as path:
                info = probe(path)
        except MediaError:
            info = None
        if info is None or not (settings.min_duration_s <= info["duration_s"] <= settings.max_duration_s):
            store.delete(job_id)
            jobs.update(job_id, status="failed", error="invalid_media")
            raise HTTPException(422,
                                f"media must decode and last {settings.min_duration_s:g}-{settings.max_duration_s:g} s")
        worker.submit(job_id)
        return {"job_id": job_id, "status": "queued"}

    def own_job(job_id: str, p: Principal) -> dict:
        job = jobs.get(job_id) if job_id.isalnum() else None
        if job is None or (p.role != "operator" and job["subject"] != p.subject):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
        return job

    @app.get("/v1/verify/{job_id}")
    def result_client(job_id: str, p: Principal = Depends(principal)):
        job = own_job(job_id, p)
        # Fail closed: a failed analysis is reported as step_up, never as accept.
        decision = job["decision"] if job["status"] == "done" else ("step_up" if job["status"] == "failed" else None)
        return {"job_id": job_id, "status": job["status"], "decision": decision}

    @app.get("/v1/operator/verify/{job_id}")
    def result_operator(job_id: str, p: Principal = Depends(operator)):
        job = own_job(job_id, p)
        return {"job_id": job_id, "status": job["status"], "subject": job["subject"],
                "media_sha256": job["media_sha256"], "error": job["error"], "result": job["result"]}

    return app

