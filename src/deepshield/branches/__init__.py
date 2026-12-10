"""The three detector branches. Each returns a logit of "fake" or None when its
modality is missing, so the fusion layer can tell absence from a low score."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class BranchResult:
    name: str
    logit: float | None
    details: dict = field(default_factory=dict)
    reason: str | None = None  # why logit is None

    def to_dict(self) -> dict:
        return {"logit": self.logit, "details": self.details, "reason": self.reason}


BRANCHES = ("spatial", "acoustic", "sync")


# How frame or window logits become one clip logit. "mean" suits fakes that are
# manipulated from start to end (FaceForensics++, DFDC, FakeAVCeleb); "top25"
# (mean of the highest quarter) keeps the signal of a fake that replaces only a
# word or two (LAV-DF), which a plain mean dilutes. The model's manifest entry
# selects one; the calibration notebook compares them on validation data.
POOLINGS = ("mean", "top25", "max")


def pooled(logits) -> dict[str, float]:
    x = np.sort(np.asarray(logits, dtype=np.float64).reshape(-1))[::-1]
    k = max(1, int(np.ceil(len(x) / 4)))
    return {"mean": float(x.mean()), "top25": float(x[:k].mean()), "max": float(x[0])}


def pool(logits, mode: str = "mean") -> float:
    if mode not in POOLINGS:
        raise ValueError(f"unknown pooling {mode!r}; expected one of {POOLINGS}")
    return pooled(logits)[mode]
