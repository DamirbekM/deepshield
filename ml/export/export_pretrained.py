"""Convert the published pretrained baselines to ONNX for CPU inference.

Baselines (v0 of the branches):
  * spatial  - MesoNet Meso4 (Afchar et al., 2018), Keras weights trained on the
               Deepfake subset, Apache-2.0, https://github.com/DariusAf/MesoNet
  * acoustic - AASIST (Jung et al., 2022), PyTorch weights trained on
               ASVspoof 2019 LA, MIT, https://github.com/clovaai/aasist
               (model code vendored in third_party/aasist_model.py)

Both networks are exported so that their single output is a *logit of the
input being fake* (higher = more suspicious), the convention used by every
DeepShield branch. Only weight files are downloaded; no remote code is run.

Usage (needs torch, h5py, onnx; run once on any machine):
    python -m ml.export.export_pretrained --out models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.export.third_party.aasist_model import Model as AasistModel

MESONET_URL = "https://raw.githubusercontent.com/DariusAf/MesoNet/master/weights/Meso4_DF.h5"
AASIST_W_URL = "https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST.pth"
AASIST_CONFIG = {
    "architecture": "AASIST",
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}


def fetch(url: str, dst: Path) -> Path:
    if not dst.exists():
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dst)
    return dst


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------- MesoNet
class Meso4(nn.Module):
    """PyTorch re-implementation of Meso4 that accepts the original Keras weights."""

    def __init__(self) -> None:
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8, eps=1e-3)
        self.c2, self.b2 = nn.Conv2d(8, 8, 5, padding=2), nn.BatchNorm2d(8, eps=1e-3)
        self.c3, self.b3 = nn.Conv2d(8, 16, 5, padding=2), nn.BatchNorm2d(16, eps=1e-3)
        self.c4, self.b4 = nn.Conv2d(16, 16, 5, padding=2), nn.BatchNorm2d(16, eps=1e-3)
        self.d1 = nn.Linear(1024, 16)
        self.d2 = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 3, 256, 256) RGB in [0, 1]
        x = F.max_pool2d(self.b1(F.relu(self.c1(x))), 2)
        x = F.max_pool2d(self.b2(F.relu(self.c2(x))), 2)
        x = F.max_pool2d(self.b3(F.relu(self.c3(x))), 2)
        x = F.max_pool2d(self.b4(F.relu(self.c4(x))), 4)
        x = x.permute(0, 2, 3, 1).flatten(1)  # Keras flattens in HWC order
        x = F.leaky_relu(self.d1(x), 0.1)
        real_logit = self.d2(x)  # the original sigmoid output is P(real)
        return -real_logit  # logit of "fake"


def load_meso4(h5_path: Path) -> Meso4:
    m = Meso4().eval()
    with h5py.File(h5_path, "r") as f:
        convs = sorted(k for k in f.keys() if k.startswith("conv2d"))
        bns = sorted(k for k in f.keys() if k.startswith("batch_normalization"))
        dense = sorted(k for k in f.keys() if k.startswith("dense"))

        def w(group: str, name: str) -> torch.Tensor:
            return torch.from_numpy(np.array(f[group][group][f"{name}:0"]))

        for layer, g in zip([m.c1, m.c2, m.c3, m.c4], convs):
            layer.weight.data = w(g, "kernel").permute(3, 2, 0, 1).contiguous()
            layer.bias.data = w(g, "bias")
        for layer, g in zip([m.b1, m.b2, m.b3, m.b4], bns):
            layer.weight.data, layer.bias.data = w(g, "gamma"), w(g, "beta")
            layer.running_mean.data = w(g, "moving_mean")
            layer.running_var.data = w(g, "moving_variance")
        for layer, g in zip([m.d1, m.d2], dense):
            layer.weight.data = w(g, "kernel").t().contiguous()
            layer.bias.data = w(g, "bias")
    return m


# ---------------------------------------------------------------------- AASIST
class AasistFakeLogit(nn.Module):
    """Wraps AASIST so that it outputs one logit of 'spoof'.

    AASIST returns two class logits [spoof, bona fide] (bona fide = class 1 in
    the original training code). We return spoof - bona fide, i.e. the
    log-odds of spoof under the softmax the network was trained with.
    """

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        _, out = self.net(wav)
        return (out[:, 0] - out[:, 1]).unsqueeze(1)


def load_aasist(tmp: Path) -> nn.Module:
    net = AasistModel(AASIST_CONFIG)
    state = torch.load(fetch(AASIST_W_URL, tmp / "AASIST.pth"), map_location="cpu",
                       weights_only=True)
    net.load_state_dict(state)
    return AasistFakeLogit(net).eval()


def export(model: nn.Module, example: torch.Tensor, path: Path, input_name: str,
           dynamic_batch: bool = True) -> None:
    torch.onnx.export(
        model,
        (example,),
        str(path),
        input_names=[input_name],
        output_names=["fake_logit"],
        dynamic_axes={input_name: {0: "batch"}, "fake_logit": {0: "batch"}} if dynamic_batch else None,
        opset_version=17,
        dynamo=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("models"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    torch.manual_seed(0)

    meso = load_meso4(fetch(MESONET_URL, tmp / "Meso4_DF.h5"))
    export(meso, torch.rand(1, 3, 256, 256), args.out / "spatial_meso4.onnx", "face")

    # AASIST uses its master node with batch size 1, so the export is fixed to batch 1.
    aasist = load_aasist(tmp)
    export(aasist, torch.randn(1, AASIST_CONFIG["nb_samp"]) * 0.1,
           args.out / "acoustic_aasist.onnx", "waveform", dynamic_batch=False)

    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest |= {
        "spatial": {
            "file": "spatial_meso4.onnx",
            "sha256": sha256(args.out / "spatial_meso4.onnx"),
            "version": "meso4-df-v0",
            "input": {"name": "face", "size": 256, "range": "rgb_0_1"},
            "source": "Afchar et al. 2018, MesoNet, Apache-2.0",
        },
        "acoustic": {
            "file": "acoustic_aasist.onnx",
            "sha256": sha256(args.out / "acoustic_aasist.onnx"),
            "version": "aasist-la19-v0",
            "input": {"name": "waveform", "sample_rate": 16000, "samples": 64600},
            "source": "Jung et al. 2022, AASIST, MIT",
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
