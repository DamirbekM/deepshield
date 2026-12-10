"""Tests of the dataset readers and preparation used by the Kaggle notebooks."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

from ml.data import (Clip, audio_windows, dfdc_clips, extract_face_crops, fakeavceleb_clips,
                     frame_times, keep, lavdf_clips, split_by_group, stream_tar_subset)

REPO = Path(__file__).resolve().parents[1]
HAS_FFMPEG = shutil.which("ffmpeg") is not None

LAVDF_META = [
    {"file": "train/000001.mp4", "n_fakes": 0, "fake_periods": [], "duration": 3.0,
     "original": None, "modify_video": False, "modify_audio": False, "split": "train"},
    {"file": "train/000002.mp4", "n_fakes": 1, "fake_periods": [[1.0, 1.6]], "duration": 3.0,
     "original": "000001.mp4", "modify_video": True, "modify_audio": False, "split": "train"},
    {"file": "dev/000003.mp4", "n_fakes": 1, "fake_periods": [[0.2, 0.5]], "duration": 3.0,
     "original": "000009.mp4", "modify_video": False, "modify_audio": True, "split": "dev"},
    {"file": "test/000004.mp4", "n_fakes": 2, "fake_periods": [[0.5, 0.9], [2.0, 2.4]],
     "duration": 3.0, "original": "000010.mp4", "modify_video": True, "modify_audio": True,
     "split": "test"},
]


def _write_lavdf(root: Path) -> None:
    for m in LAVDF_META:
        p = root / m["file"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"video")
    (root / "metadata.json").write_text(json.dumps(LAVDF_META))


def test_lavdf_reader_labels_each_modality(tmp_path):
    _write_lavdf(tmp_path / "LAV-DF")
    (tmp_path / "LAV-DF" / "train" / "000002.mp4").unlink()          # a subset: missing files are skipped
    clips = {c.path.name: c for c in lavdf_clips(tmp_path)}
    assert set(clips) == {"000001.mp4", "000003.mp4", "000004.mp4"}
    assert clips["000001.mp4"].category == "real" and clips["000001.mp4"].label == 0
    assert clips["000003.mp4"].category == "audio_fake" and clips["000003.mp4"].split == "dev"
    assert clips["000004.mp4"].category == "both_fake"
    assert clips["000004.mp4"].fake_periods == [(0.5, 0.9), (2.0, 2.4)]
    assert clips["000003.mp4"].group == "000009"


def test_avdeepfake1m_fields_are_read(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "a.mp4").write_bytes(b"v")
    (tmp_path / "metadata.json").write_text(json.dumps([{
        "file": "train/a.mp4", "visual_fake_segments": [], "audio_fake_segments": [[1.0, 1.5]],
        "fake_segments": [[1.0, 1.5]], "original": "x.mp4", "split": "train"}]))
    (c,) = lavdf_clips(tmp_path, source="avdf1m")
    assert c.category == "audio_fake" and c.fake_periods == [(1.0, 1.5)]


def test_dfdc_never_claims_a_real_voice(tmp_path):
    d = tmp_path / "train_sample_videos"
    d.mkdir()
    for n in ("a.mp4", "b.mp4"):
        (d / n).write_bytes(b"v")
    (d / "metadata.json").write_text(json.dumps({
        "a.mp4": {"label": "REAL", "split": "train", "original": None},
        "b.mp4": {"label": "FAKE", "split": "train", "original": "a.mp4"}}))
    clips = {c.path.name: c for c in dfdc_clips(tmp_path)}
    assert clips["a.mp4"].audio_fake is None and clips["b.mp4"].video_fake
    assert clips["b.mp4"].group == "a.mp4" == clips["a.mp4"].group
    assert audio_windows(clips["a.mp4"], 10.0, 4.0) == []          # DFDC is not used for the voice


def test_fakeavceleb_layout(tmp_path):
    for cat in ("RealVideo-RealAudio", "FakeVideo-RealAudio", "RealVideo-FakeAudio", "FakeVideo-FakeAudio"):
        p = tmp_path / "FakeAVCeleb_v1.2" / cat / "African" / "men" / "id00076" / "00109.mp4"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"v")
    clips = fakeavceleb_clips(tmp_path)
    assert sorted(c.category for c in clips) == ["audio_fake", "both_fake", "real", "video_fake"]
    assert {c.group for c in clips} == {"id00076"}


def test_split_by_group_keeps_groups_together():
    clips = [Clip(Path(f"{g}_{i}.mp4"), bool(i), False, group=f"g{g}") for g in range(200) for i in range(3)]
    split_by_group(clips, {"train": 0.7, "dev": 0.15, "test": 0.15})
    by_group = {}
    for c in clips:
        by_group.setdefault(c.group, set()).add(c.split)
    assert all(len(s) == 1 for s in by_group.values())
    share = sum(c.split == "train" for c in clips) / len(clips)
    assert 0.6 < share < 0.8


def test_keep_is_deterministic_and_proportional():
    names = [f"train/{i:06d}.mp4" for i in range(5000)]
    assert [keep(n, 0.1) for n in names] == [keep(n, 0.1) for n in names]
    assert 0.08 < sum(keep(n, 0.1) for n in names) / len(names) < 0.12


def test_frame_times_label_frames_inside_fake_periods():
    fake = Clip(Path("x.mp4"), True, False, "g", fake_periods=[(1.0, 1.4), (3.0, 3.2)])
    plan = frame_times(fake, 5.0, 6)
    assert len(plan) == 6 and all(l == 1 for _, l in plan)
    assert all(1.0 <= t <= 1.4 or 3.0 <= t <= 3.2 for t, _ in plan)
    real = Clip(Path("y.mp4"), False, True, "g", fake_periods=[(1.0, 1.4)])   # voice fake: face is real
    assert all(l == 0 for _, l in frame_times(real, 5.0, 4))


def test_audio_windows_cover_the_replaced_words():
    c = Clip(Path("x.mp4"), False, True, "g", fake_periods=[(0.3, 0.6), (6.5, 7.0)])
    (s1, l1), (s2, l2) = audio_windows(c, 7.2, 4.0)
    assert l1 == l2 == 1 and s1 == 0.0 and s2 + 4.0 <= 7.2 + 1e-9 and s2 <= 6.5
    assert audio_windows(Clip(Path("r.mp4"), False, False, "g"), 7.2, 4.0) == [(0.0, 0)]


def _tar_bytes(files: dict[str, bytes]) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


def test_stream_tar_subset_keeps_metadata_and_a_share_of_videos(tmp_path):
    files = {f"LAV-DF/train/{i:06d}.mp4": b"x" * 10 for i in range(400)}
    files.update({f"LAV-DF/test/{i:06d}.mp4": b"y" * 10 for i in range(400)})
    files["LAV-DF/metadata.json"] = b"[]"
    files["../evil.mp4"] = b"z"                                # path traversal is neutralised
    stats = stream_tar_subset(_tar_bytes(files), tmp_path, {"train": 0.25, "test": 1.0})
    assert (tmp_path / "LAV-DF" / "metadata.json").exists()
    n_train = len(list((tmp_path / "LAV-DF" / "train").glob("*.mp4")))
    assert 60 < n_train < 140 and len(list((tmp_path / "LAV-DF" / "test").glob("*.mp4"))) == 400
    assert not (tmp_path.parent / "evil.mp4").exists()
    assert stats["kept"] == n_train + 400
    again = stream_tar_subset(_tar_bytes(files), tmp_path, {"train": 0.25, "test": 1.0})
    assert again["kept"] == stats["kept"] and again["bytes"] == 0      # a rerun skips finished files


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_extract_face_crops_writes_an_index(tmp_path):
    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25",
                    "-t", "2", "-pix_fmt", "yuv420p", str(v)], check=True)
    index = extract_face_crops([Clip(v, False, False, "g", "train", source="test")], tmp_path / "crops",
                               REPO / "models" / "face_yunet_2023mar.onnx", frames_per_clip=4,
                               workers=1, progress=False)
    assert index.read_text().startswith("crop,label,video")   # no face in a test pattern: header only


def test_install_trained_models_checks_hashes(tmp_path):
    from ml.kaggle import install_trained_models, sha256
    out = tmp_path / "input" / "nb01"
    out.mkdir(parents=True)
    (out / "spatial_effnet.onnx").write_bytes(b"weights")
    entry = {"spatial": {"file": "spatial_effnet.onnx", "sha256": sha256(out / "spatial_effnet.onnx"),
                         "version": "effnet-v1"}}
    (out / "spatial_manifest_entry.json").write_text(json.dumps(entry))
    models = tmp_path / "models"
    models.mkdir()
    (models / "manifest.json").write_text(json.dumps({"acoustic": {"file": "a.onnx"}}))
    assert install_trained_models(models, tmp_path / "input") == {"spatial": "effnet-v1"}
    manifest = json.loads((models / "manifest.json").read_text())
    assert set(manifest) == {"acoustic", "spatial"} and (models / "spatial_effnet.onnx").exists()
    (out / "spatial_effnet.onnx").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        install_trained_models(models, tmp_path / "input")
