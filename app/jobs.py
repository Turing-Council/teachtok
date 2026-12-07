"""Jobs as JSON files on disk, processed one at a time by a single worker thread."""

import json
import logging
import queue
import shutil
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import config, ingest, llm, pipeline, render

log = logging.getLogger(__name__)
_lock = threading.Lock()
_queue: "queue.Queue[str]" = queue.Queue()
PUBLIC = ("id", "title", "status", "step", "progress", "created_at", "error", "source", "videos")


def _path(job_id: str) -> Path:
    return config.JOBS_DIR / job_id / "job.json"


def load(job_id: str) -> dict | None:
    try:
        return json.loads(_path(job_id).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def save(job: dict) -> None:
    p = _path(job["id"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(job))
    tmp.replace(p)


def update(job_id: str, **fields) -> None:
    with _lock:
        job = load(job_id)
        if job:
            job.update(fields)
            save(job)


def public(job: dict) -> dict:
    out = {k: job.get(k) for k in PUBLIC}
    out["videos"] = [
        {
            "title": v["title"],
            "script": v["script"],
            "duration": v.get("duration"),
            "url": f"/media/{job['id']}/{v['file']}",
        }
        for v in job.get("videos") or []
    ]
    return out


def all_jobs() -> list[dict]:
    if not config.JOBS_DIR.exists():
        return []
    jobs = [j for d in config.JOBS_DIR.iterdir() if d.is_dir() and (j := load(d.name))]
    return sorted(jobs, key=lambda j: j["created_at"], reverse=True)


def create(source: dict, opts: dict, upload: bytes | None = None) -> dict:
    job_id = uuid.uuid4().hex[:12]
    d = config.JOBS_DIR / job_id
    d.mkdir(parents=True)
    (d / "input.json").write_text(json.dumps(source))
    if upload is not None:
        (d / "upload.bin").write_bytes(upload)
    job = {
        "id": job_id,
        "title": None,
        "status": "queued",
        "step": "Waiting in line",
        "progress": 0.0,
        "created_at": datetime.now(UTC).isoformat(),
        "error": None,
        "source": source["label"],
        "videos": [],
        "opts": opts,
    }
    save(job)
    _queue.put(job_id)
    return job


def delete(job_id: str) -> bool:
    d = config.JOBS_DIR / job_id
    if not (d / "job.json").exists():
        return False
    update(job_id, status="deleted")  # the worker skips it if still queued
    shutil.rmtree(d, ignore_errors=True)
    return True


def _source_text(source: dict, job_dir: Path) -> str:
    kind = source["kind"]
    if kind == "text":
        return ingest.clean(source["text"])
    if kind == "url":
        return ingest.from_url(source["url"])
    return ingest.from_file(source["filename"], (job_dir / "upload.bin").read_bytes())


def process(job_id: str) -> None:
    job = load(job_id)
    if not job or job["status"] != "queued":
        return
    d = config.JOBS_DIR / job_id
    update(job_id, status="running", step="Reading the material", progress=0.02)
    try:
        source = json.loads((d / "input.json").read_text())
        text = _source_text(source, d)
        pipeline.run(d, text, job["opts"], lambda **f: update(job_id, **f))
        update(job_id, status="done", step="Done", progress=1.0)
    except (ingest.InputError, llm.ProviderError, pipeline.PipelineError) as e:
        update(job_id, status="error", error=str(e), step="Failed")
    except render.RenderError as e:
        log.error("render failed for %s: %s", job_id, e)
        update(
            job_id, status="error", step="Failed", error="Rendering the video failed. Try another background."
        )
    except Exception:
        log.exception("job %s crashed", job_id)
        update(job_id, status="error", step="Failed", error="Something broke on our side. Try again.")
    finally:
        for w in d.glob("work*"):  # keep only the final videos
            shutil.rmtree(w, ignore_errors=True)
        (d / "upload.bin").unlink(missing_ok=True)


def _worker() -> None:
    while True:
        job_id = _queue.get()
        if (config.JOBS_DIR / job_id).exists():
            process(job_id)


def cleanup_old() -> None:
    cutoff = datetime.now(UTC) - timedelta(days=config.KEEP_DAYS)
    for job in all_jobs():
        if datetime.fromisoformat(job["created_at"]) < cutoff:
            shutil.rmtree(config.JOBS_DIR / job["id"], ignore_errors=True)


def start() -> None:
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    config.USER_BG_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_old()
    for job in all_jobs():  # jobs interrupted by a restart can't resume mid-render
        if job["status"] in ("queued", "running"):
            update(
                job["id"], status="error", step="Failed", error="Interrupted by a server restart. Try again."
            )
    threading.Thread(target=_worker, daemon=True).start()

    def janitor():
        while True:
            time.sleep(6 * 3600)
            cleanup_old()

    threading.Thread(target=janitor, daemon=True).start()
