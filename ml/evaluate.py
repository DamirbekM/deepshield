"""Batch evaluation of the service pipeline over labelled clips (notebook 03).

Each worker process holds its own Analyzer (the service code, unchanged) with
one ONNX Runtime thread, so N cores analyse N clips at a time.
"""
from __future__ import annotations

import os
from pathlib import Path

from ml.data import Clip, spawn_pool

POOLED = ("mean", "top25", "max")
_ANALYZER = None


def _init(models_dir: str) -> None:
    global _ANALYZER
    os.environ["DEEPSHIELD_ORT_THREADS"] = "1"
    import cv2

    cv2.setNumThreads(1)
    from deepshield.config import Settings
    from deepshield.pipeline import Analyzer

    _ANALYZER = Analyzer(Settings(models_dir=Path(models_dir)))


def drop_cache(path: str | Path) -> None:
    """Tell the kernel the file's pages will not be read again. A long run over many GB of video would
    otherwise fill the container's page cache, which the platform counts towards the memory limit."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def memory_report() -> str:
    """Container memory as the cgroup sees it (anon = processes, file = page cache), for the log."""
    try:
        stat = dict(l.split() for l in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())
        gb = lambda k: int(stat[k]) / 1e9
        return f"mem anon {gb('anon'):.1f} GB, file {gb('file'):.1f} GB"
    except Exception:
        return "mem n/a"


def analyze_clip(job: tuple[str, Clip]) -> dict:
    """One row per clip: labels, every pooling of the spatial and acoustic logits, sync features."""
    name, c = job
    rec = {"set": name, "file": c.path.name, "source": c.source, "category": c.category, "label": c.label,
           "video_fake": int(bool(c.video_fake)), "audio_fake": int(bool(c.audio_fake))}
    try:
        r = _ANALYZER.analyze(c.path)
    except Exception as exc:  # a broken file is reported, not fatal
        drop_cache(c.path)
        return {**rec, "error": repr(exc)}
    drop_cache(c.path)
    for b in ("spatial", "acoustic"):
        pooled = r.branches[b].details.get("pooled", {}) if r.branches[b].logit is not None else {}
        for mode in POOLED:
            rec[f"{b}_{mode}"] = pooled.get(mode)
    sync = r.branches["sync"]
    rec["sync_conf"] = sync.details.get("confidence") if sync.logit is not None else None
    rec["sync_off"] = sync.details.get("offset_s") if sync.logit is not None else None
    rec["ms"] = r.timings_ms["total"]
    return rec


def analyze_clips(jobs: list[tuple[str, Clip]], models_dir: str | Path, workers: int | None = None,
                  recycle_after: int = 150, report_every: int = 200) -> list[dict]:
    """Analyse all clips. Workers are replaced after `recycle_after` clips, so a slow memory leak in
    decoding or ONNX Runtime cannot accumulate over a multi-hour run; progress is printed as plain
    lines because a notebook run that is committed does not show progress bars."""
    import time

    workers = workers or os.cpu_count() or 2
    out: list[dict] = []
    t0 = time.time()
    with spawn_pool(workers, _init, (str(models_dir),), max_tasks_per_child=recycle_after) as ex:
        for rec in ex.map(analyze_clip, jobs, chunksize=1):
            out.append(rec)
            if len(out) % report_every == 0 or len(out) == len(jobs):
                print(f"{len(out)}/{len(jobs)} clips, {time.time() - t0:.0f} s, {memory_report()}", flush=True)
    return out
