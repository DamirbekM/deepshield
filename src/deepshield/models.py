"""Model registry: loads ONNX branch models and checks their integrity.

Every model file is listed in models/manifest.json with its SHA-256. A file
whose hash differs is refused (threat: weight substitution), so a tampered
model never produces a verdict.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort


class ModelIntegrityError(RuntimeError):
    pass


@dataclass
class LoadedModel:
    name: str
    session: ort.InferenceSession
    spec: dict
    sha256: str

    @property
    def input_name(self) -> str:
        return self.session.get_inputs()[0].name

    def run(self, x):
        return self.session.run(None, {self.input_name: x})[0]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        manifest_path = self.models_dir / "manifest.json"
        self.manifest: dict = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        self._loaded: dict[str, LoadedModel] = {}

    def available(self, name: str) -> bool:
        spec = self.manifest.get(name)
        return bool(spec) and (self.models_dir / spec["file"]).exists()

    def verified_path(self, name: str) -> Path | None:
        """Path of a listed file after its SHA-256 has been checked."""
        if not self.available(name):
            return None
        spec = self.manifest[name]
        path = self.models_dir / spec["file"]
        if file_sha256(path) != spec["sha256"]:
            raise ModelIntegrityError(f"{name}: SHA-256 mismatch for {path.name}")
        return path

    def get(self, name: str) -> LoadedModel | None:
        if name in self._loaded:
            return self._loaded[name]
        if not self.available(name):
            return None
        spec = self.manifest[name]
        path = self.verified_path(name)
        digest = spec["sha256"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        # Several worker processes on one machine (batch evaluation) each get one thread.
        opts.intra_op_num_threads = int(os.environ.get("DEEPSHIELD_ORT_THREADS", "0"))
        # Clips differ in length, so input shapes vary; with the arena and shape-pattern cache on, the
        # allocator keeps one buffer per shape seen and memory grows without bound in a long-lived process.
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        model = LoadedModel(name=name, session=session, spec=spec, sha256=digest)
        self._loaded[name] = model
        return model

    def versions(self) -> dict[str, dict]:
        return {k: {"version": v.get("version"), "sha256": v.get("sha256")} for k, v in self.manifest.items()}
