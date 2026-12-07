import logging
import re
from contextlib import asynccontextmanager
from typing import Annotated
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from . import config, jobs, render
from .pipeline import LANGS, TARGET_WORDS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
JOB_ID = re.compile(r"^[0-9a-f]{12}$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    jobs.start()
    yield


app = FastAPI(title="TeachTok", lifespan=lifespan)


async def read_limited(f: UploadFile, max_mb: int) -> bytes:
    data = await f.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(413, f"That file is over {max_mb} MB.")
    return data


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/config")
def get_config():
    return {
        "voices": config.VOICES,
        "backgrounds": [{"id": b["id"], "name": b["name"]} for b in render.backgrounds()],
        "max_videos": config.MAX_VIDEOS,
        "max_upload_mb": config.MAX_UPLOAD_MB,
    }


@app.post("/api/jobs", status_code=201)
async def create_job(
    text: Annotated[str | None, Form()] = None,
    url: Annotated[str | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
    count: Annotated[int, Form()] = 1,
    length: Annotated[str, Form()] = "short",
    background: Annotated[str, Form()] = "random",
    voice: Annotated[str, Form()] = "default",
    language: Annotated[str, Form()] = "auto",
):
    if not 1 <= count <= config.MAX_VIDEOS:
        raise HTTPException(422, f"Pick between 1 and {config.MAX_VIDEOS} videos.")
    if length not in TARGET_WORDS:
        raise HTTPException(422, "Length must be short or medium.")
    if language not in LANGS:
        raise HTTPException(422, "Unsupported language.")
    text, url = (text or "").strip(), (url or "").strip()
    has_file = file is not None and bool(file.filename)
    if sum(map(bool, (text, url, has_file))) != 1:
        raise HTTPException(422, "Give exactly one source: pasted text, a file or a link.")
    upload = None
    if has_file:
        if not file.filename.lower().endswith((".pdf", ".txt", ".md", ".markdown", ".tex")):
            raise HTTPException(422, "Upload a .pdf, .txt or .md file.")
        upload = await read_limited(file, config.MAX_UPLOAD_MB)
        source = {"kind": "file", "filename": file.filename, "label": file.filename[:80]}
    elif url:
        if urlparse(url).scheme not in ("http", "https"):
            raise HTTPException(422, "Links must start with http:// or https://.")
        source = {"kind": "url", "url": url, "label": url[:80]}
    else:
        if len(text) < 80:
            raise HTTPException(
                422, "That's too little text to teach from. Give it at least a paragraph or two."
            )
        source = {
            "kind": "text",
            "text": text[: config.MAX_SOURCE_CHARS],
            "label": f"Pasted text · {len(text):,} characters",
        }
    opts = {"count": count, "length": length, "background": background, "voice": voice, "language": language}
    job = jobs.create(source, opts, upload)
    return {"id": job["id"]}


@app.get("/api/jobs")
def list_jobs():
    return [jobs.public(j) for j in jobs.all_jobs() if j["status"] != "deleted"]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.load(job_id) if JOB_ID.match(job_id) else None
    if not job:
        raise HTTPException(404, "Job not found.")
    return jobs.public(job)


@app.delete("/api/jobs/{job_id}", status_code=204)
def delete_job(job_id: str):
    if not JOB_ID.match(job_id) or not jobs.delete(job_id):
        raise HTTPException(404, "Job not found.")
    return Response(status_code=204)


@app.post("/api/backgrounds", status_code=201)
async def upload_background(file: Annotated[UploadFile, File()]):
    ext = "." + (file.filename or "").rsplit(".", 1)[-1].lower()
    if ext not in render.VIDEO_EXT:
        raise HTTPException(422, "Upload an .mp4, .mov, .webm or .mkv video.")
    data = await read_limited(file, config.MAX_BG_UPLOAD_MB)
    name = render.safe_name(file.filename)
    dest = config.USER_BG_DIR / f"{name}{ext}"
    i = 1
    while dest.exists():
        i += 1
        dest = config.USER_BG_DIR / f"{name}-{i}{ext}"
    dest.write_bytes(data)
    try:
        info = render.probe(dest)
        if not info["video"] or info["duration"] < 5:
            raise ValueError
    except Exception:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, "That doesn't look like a playable video of at least 5 seconds.") from None
    return {"id": f"user:{dest.name}", "name": dest.stem.replace("-", " ").title()}


@app.get("/media/{job_id}/{name}")
def media(job_id: str, name: str):
    path = config.JOBS_DIR / job_id / name
    if not JOB_ID.match(job_id) or not re.fullmatch(r"\d\.mp4", name) or not path.exists():
        raise HTTPException(404, "Not found.")
    return FileResponse(path, media_type="video/mp4")


app.mount("/", StaticFiles(directory=config.ROOT / "app" / "static", html=True), name="static")
