# DeepShield

**Deepfake-resistant multi-factor authentication.**
Diploma work, Astana IT University, School of Cybersecurity, 2027:
*Development of AI-based cyberattack protection methods with a focus on deepfake threats.*
Authors: Damir Mukhamedkali, Erik Li (group CS-2412).

DeepShield is a forensic agent that checks the face video and voice presented during
multi-factor authentication (MFA) and returns a deepfake probability before the session
is authorised. Three detector branches are fused into one score:

```
P_df = σ(w_v·Φ_spatial + w_a·Φ_acoustic + w_av·Ψ_sync − τ)
```

| Branch | What it checks | Model |
|---|---|---|
| Spatial | face frames | EfficientNet-B0 (MesoNet Meso4 baseline) |
| Acoustic | voice | AASIST |
| Sync | lip motion vs. speech | cross-correlation of mouth motion and speech energy change |

Two thresholds turn the score into a decision: **accept**, **step-up** (extra check) or **block**.
Uploaded media is encrypted (AES-256-GCM), deleted after analysis, and every decision is
written to a hash-chained, Ed25519-signed audit log.

## Repository layout

| Folder | Contents |
|---|---|
| `src/deepshield/` | The service: API, detector branches, fusion, security ([design](docs/prototype.md)) |
| `ml/` | Kaggle notebooks for training and calibration (LAV-DF, DFDC, ASVspoof, FakeAVCeleb), ONNX export |
| `models/` | ONNX models used by the service and `manifest.json` with their SHA-256 |
| `data/` | Datasets used and where to get them; raw data is never committed |
| `tests/` | Unit and integration tests |

## Run it (CPU, works on ARM)

Needs Python 3.11+ and ffmpeg.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
deepshield analyze path/to/clip.mp4            # one file, full result as JSON

export DEEPSHIELD_JWT_SECRET=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
deepshield serve                                # API on http://127.0.0.1:8000, docs at /docs
TOKEN=$(deepshield token --sub alice)
curl -H "Authorization: Bearer $TOKEN" -F file=@clip.mp4 http://127.0.0.1:8000/v1/verify
pytest
```

## Status

Early prototype (v0.1). Fusion weights and thresholds are being calibrated; results and
the final thesis will be published here after the defence (June 2027).
