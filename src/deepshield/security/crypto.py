"""Encrypted, short-lived storage for biometric media.

Uploaded media is personal data (biometrics). It is written to disk only as
AES-256-GCM ciphertext bound to its job id (associated data), decrypted into a
private temporary file for the time of the analysis, and removed by TTL.
"""
from __future__ import annotations

import os
import secrets
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def load_or_create_key(path: Path, size: int = 32) -> bytes:
    path = Path(path)
    if path.exists():
        key = path.read_bytes()
        if len(key) != size:
            raise ValueError(f"{path} does not hold a {size}-byte key")
        return key
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(size)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    return key


class MediaStore:
    def __init__(self, root: Path, key: bytes, ttl_s: int) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.aead = AESGCM(key)
        self.ttl_s = ttl_s

    def _path(self, job_id: str) -> Path:
        if not job_id.replace("-", "").isalnum():
            raise ValueError("bad job id")
        return self.root / f"{job_id}.bin"

    def put(self, job_id: str, data: bytes) -> None:
        nonce = secrets.token_bytes(12)
        ct = self.aead.encrypt(nonce, data, job_id.encode())
        self._path(job_id).write_bytes(nonce + ct)

    def get(self, job_id: str) -> bytes:
        blob = self._path(job_id).read_bytes()
        return self.aead.decrypt(blob[:12], blob[12:], job_id.encode())

    @contextmanager
    def decrypted_file(self, job_id: str, suffix: str):
        """Yield a 0600 temporary plaintext file that is removed afterwards."""
        fd, name = tempfile.mkstemp(suffix=suffix, prefix="ds-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(self.get(job_id))
            yield Path(name)
        finally:
            Path(name).unlink(missing_ok=True)

    def delete(self, job_id: str) -> None:
        self._path(job_id).unlink(missing_ok=True)

    def purge_expired(self, now: float | None = None) -> int:
        now = now or time.time()
        n = 0
        for p in self.root.glob("*.bin"):
            if now - p.stat().st_mtime > self.ttl_s:
                p.unlink(missing_ok=True)
                n += 1
        return n
