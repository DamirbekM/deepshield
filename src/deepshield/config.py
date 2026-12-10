"""Runtime settings, read from environment variables with safe defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


@dataclass
class Settings:
    models_dir: Path = field(default_factory=lambda: _env_path("DEEPSHIELD_MODELS_DIR", REPO_ROOT / "models"))
    data_dir: Path = field(default_factory=lambda: _env_path("DEEPSHIELD_DATA_DIR", REPO_ROOT / "var"))
    jwt_secret: str | None = field(default_factory=lambda: os.environ.get("DEEPSHIELD_JWT_SECRET"))

    # media validation (gateway)
    max_upload_bytes: int = 25 * 1024 * 1024
    min_duration_s: float = 2.0
    max_duration_s: float = 20.0

    # preprocessing
    video_fps: float = 25.0          # frame rate used by the sync branch
    spatial_every_n: int = 5         # spatial branch looks at every 5th frame (5 fps)
    face_detect_every_n: int = 5     # face box is re-detected every 5th frame
    sample_rate: int = 16000

    # storage and abuse limits
    media_ttl_s: int = 15 * 60
    rate_limit_per_min: int = 10

    @property
    def keys_dir(self) -> Path:
        return self.data_dir / "keys"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.keys_dir, self.data_dir / "media"):
            d.mkdir(parents=True, exist_ok=True)
        os.chmod(self.keys_dir, 0o700)
