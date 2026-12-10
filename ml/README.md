# Training and calibration

Models are trained in Kaggle notebooks (GPU); the local ARM machine is used for
development and CPU inference only. Every trained model is exported to ONNX, so
the service needs neither PyTorch nor a GPU.

## Pipeline

Each notebook's output is the next notebook's input (*Add Input → Your Work →
Notebooks*). Files are found by name, so Kaggle's mount paths do not matter.

| Notebook | Accelerator | Data in | Output | Time (approx.) |
|---|---|---|---|---|
| `00_prepare_data.ipynb` | None (CPU) | LAV-DF (Hugging Face, streamed), DFDC (Kaggle competition) | `deepshield_data/`: LAV-DF subset + `crops/index.csv` face crops | 1–2 h |
| `01_spatial_efficientnet.ipynb` | GPU | 00 | `spatial_effnet.onnx` + manifest entry, validation AUC | 1–2 h |
| `02_acoustic_aasist.ipynb` | GPU | 00 + an ASVspoof 2019 LA copy | `acoustic_aasist_ft.onnx` + manifest entry, EER table (E2, E4) | 2–3 h |
| `03_fusion_calibration.ipynb` | None (CPU) | 00, 01, 02 (+ FakeAVCeleb when available) | `models_for_repo/` (manifest, `fusion.json`, models), `results.json` (H5) | 1–2 h |

Why the datasets are used the way they are:

* **LAV-DF** labels each modality and the time of the change (`modify_video`,
  `modify_audio`, `fake_periods`). Face crops of fakes are taken only inside the
  changed interval; audio windows of fakes are centred on it. Official splits:
  train → branches (01, 02), dev → fusion fit (03), test → final H5 test (03).
* **DFDC** labels the face only: converted voices were *not* labelled fake, so a
  "REAL" clip may have a fake voice. It trains the spatial branch only.
* **FakeAVCeleb** (on request, licence forbids sharing: upload it as a *private*
  Kaggle dataset) is the external test. Notebook 03 reports two numbers: the
  fusion fitted on LAV-DF applied to it **unchanged** (`fakeavceleb_cross`, the
  cross-dataset part of H5), and, as a reference, the sync head and fusion
  refitted on 70% of its identities and tested on the other 30%
  (`fakeavceleb_within`; the branches stay frozen). The split is by identity.

`ml/data.py` holds the dataset readers, the streaming LAV-DF subset, crop
extraction and audio windows; `ml/evaluate.py` runs the service pipeline over
many clips; `ml/kaggle.py` moves models between notebooks. They are covered by
`tests/test_ml_data.py`.

Each notebook starts with `DRY_RUN = True`: it then builds a few synthetic clips
(a test face with lips moving to synthetic speech, from scikit-image) and runs
every cell in a few minutes on a CPU, which checks the code before spending GPU
quota. Set `DRY_RUN = False` for the real run. The synthetic numbers mean nothing.

## Secrets (Kaggle → Add-ons → Secrets)

| Secret | Needed by | Where to get it |
|---|---|---|
| `HF_TOKEN` | 00 | huggingface.co → Settings → Access Tokens (read), after accepting the LAV-DF terms |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | 00, optional | kaggle.com → Settings → API → Create New Token (`kaggle.json`); only for DFDC parts beyond the 400-clip sample |
| `GITHUB_TOKEN` | all, only if the repository is private | github.com → Settings → Developer settings → fine-grained token, read-only, this repository |

## After the runs

Download `models_for_repo/` from notebook 03 and copy its files into `models/`.
The manifest in it already holds the SHA-256 of every file and the pooling chosen
on LAV-DF dev; the service refuses any file whose hash differs.

`export/export_pretrained.py` rebuilds the v0 ONNX models (MesoNet Meso4,
AASIST) from the authors' published weights:
`pip install -e ".[export]" && python -m ml.export.export_pretrained --out models`.
The AASIST network code in `export/third_party/` is the authors' file (MIT
licence, NAVER Corp.), kept unchanged.
