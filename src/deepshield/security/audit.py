"""Tamper-evident audit log: SHA-256 hash chain with Ed25519-signed entries.

Each entry stores the hash of the previous one, so editing, deleting or
reordering any past entry breaks every later link; the signature proves the
entry was written by the service key. An entry records who checked what
(media hash), with which models (their hashes), the scores and the decision.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

GENESIS = "0" * 64


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def load_or_create_signing_key(path: Path) -> Ed25519PrivateKey:
    path = Path(path)
    if path.exists():
        return serialization.load_pem_private_key(path.read_bytes(), password=None)
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    return key


class AuditLog:
    def __init__(self, path: Path, signing_key: Ed25519PrivateKey) -> None:
        self.path = Path(path)
        self.key = signing_key
        self._lock = threading.Lock()

    @property
    def public_key(self) -> Ed25519PublicKey:
        return self.key.public_key()

    def _last(self) -> tuple[int, str]:
        if not self.path.exists():
            return -1, GENESIS
        last = None
        with open(self.path, "rb") as f:
            for line in f:
                if line.strip():
                    last = line
        if last is None:
            return -1, GENESIS
        e = json.loads(last)
        return e["seq"], e["hash"]

    def append(self, event: dict) -> dict:
        with self._lock:
            seq, prev = self._last()
            body = {"seq": seq + 1, "ts": round(time.time(), 3), "prev": prev, "event": event}
            digest = hashlib.sha256(canonical(body)).hexdigest()
            entry = {**body, "hash": digest, "sig": self.key.sign(bytes.fromhex(digest)).hex()}
            with open(self.path, "ab") as f:
                f.write(canonical(entry) + b"\n")
            return entry

    @staticmethod
    def verify(path: Path, public_key: Ed25519PublicKey) -> tuple[bool, str]:
        """Walk the chain; return (ok, message naming the first bad entry)."""
        prev, expected_seq = GENESIS, 0
        if not Path(path).exists():
            return True, "empty log"
        with open(path, "rb") as f:
            for n, line in enumerate(f):
                if not line.strip():
                    continue
                e = json.loads(line)
                body = {k: e[k] for k in ("seq", "ts", "prev", "event")}
                if e["seq"] != expected_seq:
                    return False, f"line {n}: sequence gap (expected {expected_seq})"
                if e["prev"] != prev:
                    return False, f"entry {e['seq']}: broken link to previous entry"
                if hashlib.sha256(canonical(body)).hexdigest() != e["hash"]:
                    return False, f"entry {e['seq']}: content does not match its hash"
                try:
                    public_key.verify(bytes.fromhex(e["sig"]), bytes.fromhex(e["hash"]))
                except InvalidSignature:
                    return False, f"entry {e['seq']}: bad signature"
                prev, expected_seq = e["hash"], expected_seq + 1
        return True, f"{expected_seq} entries verified"
