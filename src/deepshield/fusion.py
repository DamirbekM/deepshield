"""Late fusion and the three-way decision.

    P_df = sigma(w_v * s_v + w_a * s_a + w_av * s_av - tau)

s_v, s_a, s_av are the branch logits (spatial, acoustic, sync). One logistic
model is kept per subset of available branches (for example a voice-only check
has only s_a), because dropping a term from a model fitted on all three would
shift its calibration. Two thresholds turn P_df into a decision:

    P_df <  tau1          -> accept
    tau1 <= P_df < tau2   -> step_up  (ask for another factor / manual review)
    P_df >= tau2          -> block

The fitting code is plain NumPy so that the same functions run in the Kaggle
calibration notebook and in the service.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from deepshield.branches import BRANCHES

ACCEPT, STEP_UP, BLOCK = "accept", "step_up", "block"

# Provisional priors used until the fusion is calibrated on labelled data.
PRIOR_WEIGHTS = {"spatial": 0.35, "acoustic": 0.25, "sync": 0.8}
PRIOR_TAU = 0.5
PRIOR_THRESHOLDS = (0.35, 0.80)


def subset_key(names) -> str:
    return "+".join(b for b in BRANCHES if b in set(names))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


@dataclass
class LogisticModel:
    weights: dict[str, float]
    tau: float

    def score(self, logits: dict[str, float]) -> float:
        z = sum(self.weights[k] * logits[k] for k in self.weights) - self.tau
        return float(sigmoid(z))


@dataclass
class FusionDecision:
    p_fake: float | None
    decision: str
    subset: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class FusionModel:
    subsets: dict[str, LogisticModel]
    tau1: float
    tau2: float
    calibrated: bool = False
    sync_head: dict | None = None
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ io
    @classmethod
    def prior(cls) -> "FusionModel":
        subsets = {}
        for r in range(1, len(BRANCHES) + 1):
            for combo in itertools.combinations(BRANCHES, r):
                subsets[subset_key(combo)] = LogisticModel({b: PRIOR_WEIGHTS[b] for b in combo}, PRIOR_TAU)
        return cls(subsets, *PRIOR_THRESHOLDS, calibrated=False)

    @classmethod
    def load(cls, path: Path) -> "FusionModel":
        if not Path(path).exists():
            return cls.prior()
        d = json.loads(Path(path).read_text())
        subsets = {k: LogisticModel(v["weights"], v["tau"]) for k, v in d["subsets"].items()}
        return cls(subsets, d["tau1"], d["tau2"], d.get("calibrated", False),
                   d.get("sync_head"), d.get("meta", {}))

    def to_dict(self) -> dict:
        return {
            "calibrated": self.calibrated,
            "tau1": self.tau1,
            "tau2": self.tau2,
            "subsets": {k: {"weights": m.weights, "tau": m.tau} for k, m in self.subsets.items()},
            "sync_head": self.sync_head,
            "meta": self.meta,
        }

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    # ------------------------------------------------------------ decision
    def decide(self, logits: dict[str, float | None], require_video: bool = False) -> FusionDecision:
        present = {k: v for k, v in logits.items() if v is not None and np.isfinite(v)}
        key = subset_key(present)
        reasons: list[str] = []
        if not present:
            return FusionDecision(None, STEP_UP, "", ["no_branch_available"])
        model = self.subsets.get(key)
        if model is None:
            return FusionDecision(None, STEP_UP, key, ["no_fusion_model_for_subset"])
        p = model.score(present)
        if p >= self.tau2:
            decision = BLOCK
        elif p >= self.tau1:
            decision = STEP_UP
        else:
            decision = ACCEPT
        # A video check where the face could not be analysed is never accepted outright.
        if require_video and "spatial" not in present and decision == ACCEPT:
            decision = STEP_UP
            reasons.append("face_not_analysed")
        if not self.calibrated:
            reasons.append("fusion_not_calibrated")
        return FusionDecision(p, decision, key, reasons)


# ---------------------------------------------------------------- fitting
def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 50) -> tuple[np.ndarray, float]:
    """L2-regularised logistic regression by Newton's method (IRLS).

    Returns (weights, tau) in the convention P = sigma(X @ w - tau).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    beta = np.zeros(Xb.shape[1])
    reg = l2 * np.eye(Xb.shape[1])
    reg[-1, -1] = 0.0  # do not shrink the intercept
    for _ in range(iters):
        p = sigmoid(Xb @ beta)
        grad = Xb.T @ (p - y) + reg @ beta
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + reg
        step = np.linalg.solve(H + 1e-9 * np.eye(len(beta)), grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta[:-1], float(-beta[-1])


def fit_logistic_nonneg(X: np.ndarray, y: np.ndarray, **kw) -> tuple[np.ndarray, float]:
    """Logistic regression with every weight >= 0 (active-set: drop the most negative
    weight and refit until none is left).

    Each branch logit is oriented so that larger means "more likely fake". A negative
    weight would mean that a branch looking *more* fake makes the decision *less*
    fake: an artefact of correlated or weak branches on a small fitting set, and a
    gift to an attacker, who could push that branch up to lower P_df. A zero weight
    simply switches the branch off for that subset.
    """
    X = np.asarray(X, dtype=np.float64)
    active = list(range(X.shape[1]))
    while True:
        if not active:
            p = float(np.clip(np.mean(y), 1e-6, 1 - 1e-6))
            return np.zeros(X.shape[1]), float(-np.log(p / (1 - p)))
        w_a, tau = fit_logistic(X[:, active], y, **kw)
        if (w_a >= 0).all():
            w = np.zeros(X.shape[1])
            w[active] = w_a
            return w, tau
        active.pop(int(np.argmin(w_a)))


def select_thresholds(p: np.ndarray, y: np.ndarray, max_false_block: float = 0.01,
                      max_false_accept: float = 0.01) -> tuple[float, float]:
    """Pick tau2 so that at most `max_false_block` of genuine users are blocked,
    and tau1 so that at most `max_false_accept` of fakes are accepted outright.
    Everything in between goes to step-up."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    genuine, fake = np.sort(p[y == 0]), np.sort(p[y == 1])
    tau2 = float(np.quantile(genuine, 1 - max_false_block, method="higher")) + 1e-6 if genuine.size else 0.9
    tau1 = float(np.quantile(fake, max_false_accept, method="lower")) if fake.size else 0.1
    tau2 = min(max(tau2, 1e-6), 1.0)
    tau1 = min(tau1, tau2)
    return tau1, tau2


def fit_fusion(rows: list[dict], labels: list[int], min_rows: int = 20, **threshold_kw) -> FusionModel:
    """Fit one logistic model per subset of branches from per-clip branch logits.

    rows: [{"spatial": 1.2, "acoustic": None, "sync": -0.3}, ...]; labels: 1 = fake.
    For each subset we use every clip where at least those branches are present.
    """
    y_all = np.asarray(labels, int)
    subsets: dict[str, LogisticModel] = {}
    for r in range(1, len(BRANCHES) + 1):
        for combo in itertools.combinations(BRANCHES, r):
            idx = [i for i, row in enumerate(rows) if all(row.get(b) is not None for b in combo)]
            if len(idx) < min_rows or len(set(y_all[idx])) < 2:
                continue
            X = np.array([[rows[i][b] for b in combo] for i in idx])
            w, tau = fit_logistic_nonneg(X, y_all[idx])
            subsets[subset_key(combo)] = LogisticModel(dict(zip(combo, map(float, w))), tau)
    full = subset_key(BRANCHES)
    full_model = subsets.get(full)
    if full_model is not None:
        idx = [i for i, row in enumerate(rows) if all(row.get(b) is not None for b in BRANCHES)]
        p = np.array([full_model.score(rows[i]) for i in idx])
        tau1, tau2 = select_thresholds(p, y_all[idx], **threshold_kw)
    else:
        tau1, tau2 = PRIOR_THRESHOLDS
    return FusionModel(subsets, tau1, tau2, calibrated=full_model is not None)


# ---------------------------------------------------------------- metrics
def roc_auc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    for v in np.unique(s):
        m = s == v
        ranks[m] = ranks[m].mean()
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def eer(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    thr = np.unique(s)
    far = np.array([(s[y == 0] >= t).mean() for t in thr])  # genuine flagged
    frr = np.array([(s[y == 1] < t).mean() for t in thr])   # fakes missed
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)
