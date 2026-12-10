"""End-to-end analysis of one MFA media sample: decode, run branches, fuse, decide."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from deepshield import media as media_mod
from deepshield.branches import BranchResult, acoustic, spatial, sync
from deepshield.config import Settings
from deepshield.fusion import FusionDecision, FusionModel
from deepshield.models import ModelIntegrityError, ModelRegistry, file_sha256
from deepshield.preprocess import FaceDetector, track_faces


@dataclass
class AnalysisResult:
    decision: FusionDecision
    branches: dict[str, BranchResult]
    duration_s: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    model_versions: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "decision": self.decision.decision,
            "p_fake": self.decision.p_fake,
            "fusion_subset": self.decision.subset,
            "reasons": self.decision.reasons,
            "branches": {k: v.to_dict() for k, v in self.branches.items()},
            "duration_s": self.duration_s,
            "timings_ms": self.timings_ms,
            "model_versions": self.model_versions,
        }


class Analyzer:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.registry = ModelRegistry(self.settings.models_dir)
        fusion_spec = self.registry.manifest.get("fusion")
        if fusion_spec:  # the fusion parameters are hash-checked like the models
            path = self.settings.models_dir / fusion_spec["file"]
            if file_sha256(path) != fusion_spec["sha256"]:
                raise ModelIntegrityError("fusion: SHA-256 mismatch")
            self.fusion = FusionModel.load(path)
        else:
            self.fusion = FusionModel.prior()
        # load (and hash-check) models at start-up, not on the first request
        self.spatial_model = self.registry.get("spatial")
        self.acoustic_model = self.registry.get("acoustic")
        face_path = self.registry.verified_path("face_detector")
        self.face_detector = FaceDetector(face_path) if face_path else None

    def analyze(self, path: Path) -> AnalysisResult:
        s = self.settings
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        m = media_mod.load_media(Path(path), fps=s.video_fps, sample_rate=s.sample_rate,
                                 max_seconds=s.max_duration_s)
        t["decode"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        track = track_faces(m.frames, self.face_detector, every_n=s.face_detect_every_n)
        t["face_tracking"] = (time.perf_counter() - t0) * 1000

        results: dict[str, BranchResult] = {}
        t0 = time.perf_counter()
        results["spatial"] = spatial.run(m.frames, track, self.spatial_model, every_n=s.spatial_every_n)
        t["spatial"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        results["acoustic"] = acoustic.run(m.audio, self.acoustic_model)
        t["acoustic"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        results["sync"] = sync.run(m.frames, track, m.audio, m.sample_rate, m.fps, self.fusion.sync_head)
        t["sync"] = (time.perf_counter() - t0) * 1000

        decision = self.fusion.decide({k: r.logit for k, r in results.items()},
                                      require_video=m.has_video)
        t["total"] = sum(t.values())
        return AnalysisResult(decision, results, m.duration_s,
                              {k: round(v, 1) for k, v in t.items()}, self.registry.versions())
