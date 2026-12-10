# DeepShield prototype v0.1 (pre-defence 1)

Early working prototype for criterion 3.7. It runs end to end on a CPU
(including ARM laptops): a client in the MFA flow uploads a short selfie video
or voice sample, the service checks it with three detector branches, fuses the
scores and returns `accept`, `step_up` or `block`.

## Flow

```
MFA client ──POST /v1/verify──► gateway: JWT, rate limit, size/type/duration checks
                                   │  media encrypted (AES-256-GCM) on disk
                                   ▼
                                worker: decode (OpenCV + ffmpeg) → 25 fps frames, 16 kHz mono audio
                                   │  YuNet face + mouth-corner landmarks
             ┌─────────────────────┼─────────────────────┐
             ▼                     ▼                     ▼
   Φ_spatial (face crops)   Φ_acoustic (waveform)   Ψ_sync (lips vs speech)
             └──────── logits ─────┴───────────────────────┘
                                   ▼
                fusion P_df = σ(w·s − τ), one model per available subset
                                   ▼
                τ1, τ2 → accept / step_up / block → audit log (hash chain, Ed25519)
                                   │  media deleted
MFA client ◄─GET /v1/verify/{id}── decision only      operator ◄─ scores, branch evidence, model hashes
```

## Components and why

| Module | What it does | Choice and reason |
|---|---|---|
| `media.py` | Decodes video frames at a fixed 25 fps and audio as 16 kHz mono | OpenCV + ffmpeg: available on every platform, no GPU |
| `preprocess.py` | Face box and mouth corners | YuNet (Wu et al., 2023): 75k parameters, milliseconds per frame on CPU, gives landmarks for the mouth crop |
| `branches/spatial.py` | Φ_spatial: per-frame classifier on face crops, clip logit = mean or mean of the top quarter (`pooling` in the manifest) | v0: MesoNet Meso4 (Afchar et al., 2018) with the authors' weights. v1: EfficientNet-B0 fine-tuned on DFDC + LAV-DF crops in notebook 01. Top-quarter pooling keeps a fake that changes only a word or two (LAV-DF) from being averaged away |
| `branches/acoustic.py` | Φ_acoustic: anti-spoofing on raw waveform, 4 s windows spread over the whole clip (the last seconds are always covered) | AASIST (Jung et al., 2022) with the authors' ASVspoof 2019 LA weights (published EER 0.83%); v1 fine-tuned on ASVspoof + LAV-DF windows with channel augmentation in notebook 02 |
| `branches/sync.py` | Ψ_sync: cross-correlation of lip motion and speech-energy change over ±0.6 s; features = offset and confidence (SyncNet idea, Chung & Zisserman, 2016) | No training needed; catches a still photo or replayed face with a cloned voice and dubbed lips. Head weights fitted in notebook 03 |
| `fusion.py` | Logistic fusion per branch subset, weights constrained to ≥ 0, two thresholds, fitting in NumPy | Interpretable weights; a negative weight would let an attacker lower P_df by making one modality look *more* fake, so such a branch is dropped from that subset; thresholds come from error budgets (≤1% genuine blocked, ≤1% fakes accepted) |
| `models.py` | Loads ONNX models after checking SHA-256 from `models/manifest.json` | Threat: weight substitution. A changed file is refused |
| `security/crypto.py` | Media stored only as AES-256-GCM ciphertext bound to the job id, deleted after analysis and by TTL | Biometrics are personal data (Law of RK "On personal data and their protection") |
| `security/audit.py` | Append-only log, each entry has the previous entry's SHA-256 and an Ed25519 signature | Any edit, deletion or reordering breaks the chain; `deepshield audit-verify` checks it |
| `security/auth.py` | JWT (HS256), roles `client` and `operator` | Clients get the decision only, which limits threshold probing |
| `jobs.py` | SQLite job table + one worker thread | Same contract as a Redis/RQ worker, so the queue can move out of process without changing the API |

## Decision rules

* `P_df < τ1` → accept; `τ1 ≤ P_df < τ2` → step_up; `P_df ≥ τ2` → block.
* A branch whose input is missing (no face, no audio, silence) returns no logit; the fusion uses the model fitted for the branches that are present.
* Fail closed: a video where the face could not be analysed is never accepted outright, and a failed job is reported to the client as `step_up`.

## Measured on the development machine (4 CPU cores, no GPU)

| Clip | Decode | Face tracking | Spatial | Acoustic | Sync | Total |
|---|---|---|---|---|---|---|
| 4 s, 512×512, 25 fps | ~230 ms | ~150 ms | ~100 ms | ~190 ms | ~25 ms | **~0.6 s** |

## Current limits (to be stated honestly in Chapter 3)

* **Fusion weights and the sync head are provisional priors** until notebook 03 is run on LAV-DF (pipeline 00 → 01 → 02 → 03 in `ml/README.md`); every result carries the reason `fusion_not_calibrated` until then. FakeAVCeleb is the external test once access is granted.
* **MesoNet is an old, small model** trained on 2018 face swaps; it is a baseline, and the EfficientNet from notebook 01 replaces it.
* The pipeline has so far been tested on synthetic clips and a still-photo attack (photo + speech-like audio → `block`), not yet on a labelled deepfake dataset. That evaluation is E1–E3 in the plan.
* No liveness/presentation-attack detection and no virtual-camera detection: out of scope, listed in the threat model.
* One process, in-memory rate limit, SQLite: enough for the demo, not for production.
* Grad-CAM explanations for the operator view are planned for v1.

## Licences of reused components

MesoNet weights: Apache-2.0 (D. Afchar et al.). AASIST code and weights: MIT (NAVER Corp.).
YuNet: MIT (S. Yu et al., OpenCV Zoo). Licence texts are in `models/`.
