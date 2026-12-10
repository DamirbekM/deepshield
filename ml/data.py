"""Dataset readers and data preparation shared by the Kaggle notebooks.

Every reader returns `Clip` records with a separate label for each modality,
because the datasets do not label the same thing:

* DFDC (Dolhansky et al., 2020) labels only the face. Some clips had their
  voice converted, but "these audio manipulations were not considered
  Deepfakes" (Sec. 3.2.1), so a clip with a real face and a converted voice is
  REAL in the metadata. DFDC is therefore used for the spatial branch only:
  `audio_fake` is None (unknown), never False.
* LAV-DF (Cai et al., 2022) says which modality was changed and when
  (`modify_video`, `modify_audio`, `fake_periods`). Only one or a few words are
  replaced, so most frames of a fake clip are genuine; the periods let us label
  frames and audio windows instead of whole clips. AV-Deepfake1M uses the same
  idea with `visual_fake_segments` / `audio_fake_segments` and is read too.
* FakeAVCeleb (Khalid et al., 2021) names the combination in the folder name
  (`RealVideo-FakeAudio`, ...), with no time stamps: the whole clip is fake.

The functions are plain Python + OpenCV so that they run the same way in a
Kaggle notebook, in Colab and in the unit tests.
"""
from __future__ import annotations

import csv
import hashlib
import json
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, Callable, Iterable

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
SPLITS = ("train", "dev", "test")


@dataclass
class Clip:
    path: Path
    video_fake: bool | None          # None: this dataset does not label the face
    audio_fake: bool | None          # None: this dataset does not label the voice
    group: str                       # source video or identity; never split across train/test
    split: str | None = None         # official split, if the dataset has one
    fake_periods: list[tuple[float, float]] = field(default_factory=list)  # seconds
    source: str = ""

    @property
    def label(self) -> int:
        """Clip-level label used by the fusion: fake if any labelled modality is fake."""
        return int(bool(self.video_fake) or bool(self.audio_fake))

    @property
    def category(self) -> str:
        v, a = bool(self.video_fake), bool(self.audio_fake)
        return {(False, False): "real", (True, False): "video_fake",
                (False, True): "audio_fake", (True, True): "both_fake"}[(v, a)]


# ------------------------------------------------------------------ readers
def dfdc_clips(root: str | Path) -> list[Clip]:
    """DFDC: every folder with a metadata.json (train parts, the Kaggle train sample)."""
    clips = []
    for meta in sorted(Path(root).rglob("metadata.json")):
        for name, m in json.loads(meta.read_text()).items():
            p = meta.parent / name
            if not p.exists():
                continue
            fake = m.get("label") == "FAKE"
            clips.append(Clip(p, video_fake=fake, audio_fake=None,
                              group=m.get("original") or name, split=m.get("split"),
                              source="dfdc"))
    return clips


def _periods(value) -> list[tuple[float, float]]:
    out = []
    for seg in value or []:
        if isinstance(seg, (list, tuple)) and len(seg) == 2:
            out.append((float(seg[0]), float(seg[1])))
    return out


def lavdf_clips(root: str | Path, metadata: str | Path | None = None,
                source: str = "lavdf") -> list[Clip]:
    """LAV-DF (and AV-Deepfake1M) from metadata.json; clips whose file is missing are skipped,
    so the same reader works on the full set and on a subset."""
    root = Path(root)
    meta_path = Path(metadata) if metadata else _find_metadata(root)
    base = meta_path.parent
    items = json.loads(meta_path.read_text())
    if isinstance(items, dict):              # {"file": {...}} variant
        items = [{"file": k, **v} for k, v in items.items()]
    clips = []
    for m in items:
        rel = m.get("file") or m.get("video_path")
        if not rel:
            continue
        p = next((c for c in (base / rel, root / rel, root / Path(rel).name) if c.exists()), None)
        if p is None:
            continue
        if "visual_fake_segments" in m or "audio_fake_segments" in m:   # AV-Deepfake1M
            vseg, aseg = _periods(m.get("visual_fake_segments")), _periods(m.get("audio_fake_segments"))
            video_fake, audio_fake = bool(vseg), bool(aseg)
            periods = _periods(m.get("fake_segments")) or sorted(vseg + aseg)
        else:                                                            # LAV-DF
            periods = _periods(m.get("fake_periods") or m.get("fake_segments"))
            n_fakes = m.get("n_fakes", len(periods))
            video_fake = m.get("modify_video")
            audio_fake = m.get("modify_audio")
            if video_fake is None and audio_fake is None:
                # no modality flags: the clip is fake in an unknown modality
                video_fake = audio_fake = bool(n_fakes)
            video_fake, audio_fake = bool(video_fake), bool(audio_fake)
        split = m.get("split") or next((s for s in PurePosixPath(rel).parts if s in SPLITS), None)
        original = m.get("original") or PurePosixPath(rel).stem
        clips.append(Clip(p, video_fake, audio_fake, group=str(PurePosixPath(original).stem),
                          split=split, fake_periods=periods, source=source))
    return clips


def _find_metadata(root: Path) -> Path:
    for name in ("metadata.json", "metadata.min.json"):
        hits = sorted(root.rglob(name), key=lambda p: len(p.parts))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no metadata.json under {root}")


def fakeavceleb_clips(root: str | Path) -> list[Clip]:
    """FakeAVCeleb: <root>/<RealVideo|FakeVideo>-<RealAudio|FakeAudio>/<race>/<gender>/<id>/<file>.mp4."""
    clips = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in VIDEO_EXTS:
            continue
        cat = next((q for q in p.parts if "Video-" in q and "Audio" in q), None)
        if cat is None:
            continue
        v, a = cat.split("-", 1)
        ids = [q for q in p.parts if q.startswith("id")]
        clips.append(Clip(p, video_fake=v.startswith("Fake"), audio_fake=a.startswith("Fake"),
                          group=ids[-1] if ids else p.stem, source="fakeavceleb"))
    return clips


def folder_clips(real_dirs: Iterable[str | Path], fake_dirs: Iterable[str | Path]) -> list[Clip]:
    """Any `real/` and `fake/` folders, modality unknown (both flags set for fakes)."""
    def vids(d):
        return sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    clips = [Clip(p, False, False, p.stem, source="folder") for d in real_dirs for p in vids(d)]
    clips += [Clip(p, True, True, p.stem, source="folder") for d in fake_dirs for p in vids(d)]
    return clips


# ------------------------------------------------------------------ splits
def keep(name: str, fraction: float, salt: str = "deepshield") -> bool:
    """Deterministic pseudo-random choice: the same file is kept on every run and machine."""
    if fraction >= 1:
        return True
    h = int.from_bytes(hashlib.sha1(f"{salt}:{name}".encode()).digest()[:8], "big")
    return h / 2 ** 64 < fraction


def split_by_group(clips: list[Clip], shares: dict[str, float], salt: str = "split") -> list[Clip]:
    """Give every clip without an official split one by its group, so that a fake and its
    original (or two clips of one person) always land in the same split."""
    names = list(shares)
    edges, acc = [], 0.0
    for n in names:
        acc += shares[n]
        edges.append(acc / sum(shares.values()))
    for c in clips:
        if c.split:
            continue
        h = int.from_bytes(hashlib.sha1(f"{salt}:{c.group}".encode()).digest()[:8], "big") / 2 ** 64
        c.split = names[next(i for i, e in enumerate(edges) if h < e or i == len(edges) - 1)]
    return clips


def in_periods(t: float, periods: list[tuple[float, float]]) -> bool:
    return any(a <= t <= b for a, b in periods)


# ------------------------------------------------- LAV-DF subset by streaming
def stream_tar_subset(fileobj: IO[bytes], out_dir: str | Path, fractions: dict[str, float],
                      default_fraction: float = 0.0, log: Callable[[str], None] = print) -> dict:
    """Read a tar archive as a stream and extract all JSON files plus a deterministic subset
    of the videos (a share per split), without storing the whole archive on disk.

    LAV-DF is one 25.6 GB tar; a Kaggle notebook keeps at most 20 GB of output, and the
    experiments need only a part of it, so we never write the full archive anywhere.
    """
    out_dir = Path(out_dir)
    stats = {"seen": 0, "kept": 0, "bytes": 0}
    with tarfile.open(fileobj=fileobj, mode="r|*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = [q for q in PurePosixPath(member.name).parts if q not in ("", ".", "..", "/")]
            if not parts:
                continue
            rel = PurePosixPath(*parts)
            suffix = rel.suffix.lower()
            if suffix == ".json":
                wanted = True
            elif suffix in VIDEO_EXTS:
                stats["seen"] += 1
                split = next((q for q in parts if q in SPLITS), None)
                wanted = keep(str(rel), fractions.get(split, default_fraction))
            else:
                wanted = False
            if not wanted:
                continue
            dest = out_dir / rel
            if dest.exists() and dest.stat().st_size == member.size:
                stats["kept"] += suffix != ".json"
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            with open(dest, "wb") as f:
                while chunk := src.read(1 << 20):
                    f.write(chunk)
            if suffix != ".json":
                stats["kept"] += 1
                stats["bytes"] += member.size
            if stats["seen"] and stats["seen"] % 10000 == 0:
                log(f"  {stats['seen']} videos read, {stats['kept']} kept")
    return stats


def download_tar_subset(url: str, out_dir: str | Path, fractions: dict[str, float],
                        token: str | None = None, attempts: int = 4, **kw) -> dict:
    """Stream a remote tar (e.g. the gated Hugging Face file of LAV-DF) through
    `stream_tar_subset`; on a dropped connection start again, skipping finished files."""
    import requests

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for attempt in range(1, attempts + 1):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
                if r.status_code in (401, 403):
                    raise PermissionError(
                        f"HTTP {r.status_code}: accept the dataset terms on Hugging Face with the same "
                        "account as the token, and check that the token has read access")
                r.raise_for_status()
                r.raw.decode_content = True
                return stream_tar_subset(r.raw, out_dir, fractions, **kw)
        except PermissionError:
            raise
        except Exception as exc:  # network errors: retry from the start, existing files are skipped
            if attempt == attempts:
                raise
            print(f"attempt {attempt} failed ({exc!r}); retrying")
            time.sleep(10 * attempt)
    return {}


def write_subset_metadata(clips: list[Clip], path: str | Path, root: str | Path) -> None:
    """A compact metadata file for the clips that were kept (relative paths)."""
    root = Path(root)
    rows = [{"file": str(c.path.relative_to(root)), "split": c.split, "original": c.group,
             "modify_video": c.video_fake, "modify_audio": c.audio_fake,
             "fake_periods": [list(p) for p in c.fake_periods]} for c in clips]
    Path(path).write_text(json.dumps(rows))


# ----------------------------------------------------------- face crops
def frame_times(clip: Clip, duration_s: float, n: int) -> list[tuple[float, int]]:
    """Times (s) to sample and the spatial label of each frame.

    Real faces: n frames spread over the clip. A video fake with time stamps: n frames
    inside the fake periods only, since frames outside them show the genuine face.
    A video fake without time stamps (DFDC, FakeAVCeleb): n frames over the whole clip.
    """
    if duration_s <= 0 or n <= 0:
        return []
    if clip.video_fake and clip.fake_periods:
        segs = [(max(0.0, a), min(duration_s, b)) for a, b in clip.fake_periods if b > a]
        total = sum(b - a for a, b in segs)
        if total <= 0:
            return []
        out = []
        for k in range(n):
            x = (k + 0.5) / n * total
            for a, b in segs:
                if x <= b - a:
                    out.append((a + x, 1))
                    break
                x -= b - a
        return out
    label = 1 if clip.video_fake else 0
    return [((k + 0.5) / n * duration_s, label) for k in range(n)]


def read_frames_at(path: str | Path, times: list[float]):
    """Decode a video once, front to back, and return the BGR frames nearest to `times`."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {}
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    targets = {}
    for t in times:
        targets.setdefault(int(round(t * fps)), t)
    last = max(targets) if targets else -1
    out, i = {}, 0
    while i <= last and cap.grab():
        if i in targets:
            ok, frame = cap.retrieve()
            if ok:
                out[targets[i]] = frame
        i += 1
    cap.release()
    return out


def video_duration(path: str | Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return float(n / fps) if n > 0 else 0.0


_DETECTOR = None


def spawn_pool(workers: int, initializer, initargs=(), max_tasks_per_child: int | None = None):
    """Worker processes started fresh ("spawn"), not forked: a fork of a process whose OpenCV
    or ONNX Runtime thread pools are already running can deadlock (it did in a notebook kernel)."""
    import multiprocessing as mp
    import sys
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_paths,
                               initargs=(list(sys.path), initializer, initargs),
                               max_tasks_per_child=max_tasks_per_child)


def _init_paths(paths, initializer, initargs):
    import sys

    sys.path[:] = paths
    initializer(*initargs)


def _init_worker(detector_path: str) -> None:
    global _DETECTOR
    import cv2

    cv2.setNumThreads(1)
    from deepshield.preprocess import FaceDetector
    _DETECTOR = FaceDetector(Path(detector_path))


def _crops_for_clip(args) -> list[dict]:
    clip, out_dir, n, size = args
    import cv2
    from deepshield.preprocess import crop_face

    plan = frame_times(clip, video_duration(clip.path), n)
    frames = read_frames_at(clip.path, [t for t, _ in plan])
    rows = []
    for j, (t, label) in enumerate(plan):
        frame = frames.get(t)
        face = _DETECTOR.detect(frame) if frame is not None else None
        if face is None:
            continue
        name = f"{clip.source}_{hashlib.sha1(str(clip.path).encode()).hexdigest()[:12]}_{j:02d}.jpg"
        dest = Path(out_dir) / clip.source / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        crop = crop_face(frame, face.box, size)
        cv2.imwrite(str(dest), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"crop": str(dest.relative_to(out_dir)), "label": label, "video": clip.path.name,
                     "group": clip.group, "split": clip.split, "source": clip.source,
                     "category": clip.category, "t": round(t, 3)})
    return rows


def extract_face_crops(clips: list[Clip], out_dir: str | Path, detector_path: str | Path,
                       frames_per_clip: int = 16, size: int = 256, workers: int = 4,
                       index_name: str = "index.csv", progress: bool = True) -> Path:
    """Face crops made with the service's own detector and crop function (YuNet, 30% margin),
    so that training sees exactly what the service will see. Appends to `index.csv`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = out_dir / index_name
    fields = ["crop", "label", "video", "group", "split", "source", "category", "t"]
    new = not index.exists()
    jobs = [(c, str(out_dir), frames_per_clip, size) for c in clips]
    with open(index, "a", newline="") as f, \
            spawn_pool(workers, _init_worker, (str(detector_path),)) as ex:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        it = ex.map(_crops_for_clip, jobs, chunksize=4)
        if progress:
            try:
                from tqdm.auto import tqdm
                it = tqdm(it, total=len(jobs), desc="crops")
            except ImportError:
                pass
        for rows in it:
            w.writerows(rows)
    return index


# ------------------------------------------------------------- audio windows
def audio_windows(clip: Clip, duration_s: float, window_s: float) -> list[tuple[float, int]]:
    """(start time, label) of the audio windows used to train the acoustic branch.

    A voice fake with time stamps gives one window centred on each fake period, so the
    replaced words are inside it; a real voice gives one window from the start; a voice
    fake without time stamps gives one window from the start labelled fake. Clips whose
    voice is not labelled (DFDC) give nothing.
    """
    if clip.audio_fake is None or duration_s <= 0:
        return []
    latest = max(0.0, duration_s - window_s)
    if clip.audio_fake and clip.fake_periods:
        return [(min(latest, max(0.0, (a + b) / 2 - window_s / 2)), 1) for a, b in clip.fake_periods]
    return [(0.0, int(bool(clip.audio_fake)))]
