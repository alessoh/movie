"""FastAPI application: routes, progress stream, static serving.

Endpoints
  GET  /                      single light-mode page
  GET  /api/config            non-secret defaults for the UI (never keys)
  POST /api/upload            create session, save file, enforce quota
  POST /api/start/{token}     kick off the background build job (optional options body)
  GET  /api/status/{token}    current session status as JSON (polling fallback)
  GET  /api/stream/{token}    server-sent events stream of status updates
  GET  /api/movie/{token}     stream the finished MP4 (inline / download)

All keys live only on the server (config.py); none are ever sent to the client.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import STORAGE_DIR, WEB_DIR, settings
from pipeline.orchestrator import run_job
from pipeline.state import store


# --------------------------------------------------------------------------- #
# Lifespan: fail fast if required keys are missing, sweep stale storage, then
# start the background cleanup loop.
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    missing = settings.required_keys_present()
    if missing:
        raise RuntimeError(
            "Missing required environment keys for RUN_MODE=real: "
            + ", ".join(missing)
            + ". Set them in .env, or run with RUN_MODE=mock for a free test."
        )
    mode = "MOCK" if settings.is_mock else "REAL"
    print(f"[novel-to-movie] starting in {mode} mode")
    if not settings.is_mock:
        from config import KEY_NOTICES, key_hint

        print(
            "[novel-to-movie] keys in use: "
            f"LLM ({settings.llm_provider}) {key_hint(_llm_key())}, "
            f"fal {key_hint(settings.aggregator_api_key)}, "
            + (f"Google video {key_hint(settings.google_api_key)}, "
               if settings.video_provider == "google" else "")
            + 
            f"ElevenLabs {key_hint(settings.elevenlabs_api_key)}"
        )
        for note in KEY_NOTICES:
            print(f"[novel-to-movie] {note}")
    _purge_orphaned_storage()
    _start_cleanup_thread()
    yield


def _llm_key() -> str:
    return {
        "anthropic": settings.anthropic_api_key,
        "gemini": settings.gemini_api_key,
        "openai": settings.openai_api_key,
    }.get(settings.llm_provider, "")


app = FastAPI(title="novel-to-movie", lifespan=lifespan)


class StartOptions(BaseModel):
    """Optional per-job control settings the visitor may set before starting.
    All fields are optional; blanks fall back to the operator's defaults, and
    the orchestrator bounds the numeric ones. No secrets here -- keys never
    come from the client."""

    style_guidance: str | None = None
    video_model: str | None = None
    music_model: str | None = None
    tts_voice_id: str | None = None
    target_duration_seconds: int | None = None
    shot_count: int | None = None
    shot_length_seconds: int | None = None
    music_volume: float | None = None
    ending_mode: str | None = None  # "teaser" or "auto"
    source_mode: str | None = None  # "auto", "novel" or "screenplay"

ALLOWED_SUFFIXES = {".txt", ".md", ".pdf", ".docx", ".doc"}
MAX_UPLOAD_BYTES = settings.max_upload_mb * 1024 * 1024


# --------------------------------------------------------------------------- #
# Page + static assets
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# --------------------------------------------------------------------------- #
# Upload + quota
# --------------------------------------------------------------------------- #
@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="Please upload a plain text (.txt), Word (.docx), or PDF (.pdf) file.",
        )

    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File is too large. The limit is {settings.max_upload_mb} MB.",
        )

    session = store.create()
    work_dir = Path(session.work_dir)
    safe_name = "upload" + (suffix if suffix in ALLOWED_SUFFIXES else ".txt")
    upload_path = work_dir / safe_name
    upload_path.write_bytes(data)
    session.upload_path = str(upload_path)

    return JSONResponse({"token": session.token})


@app.get("/api/config")
async def get_config() -> JSONResponse:
    """Non-secret defaults so the UI can pre-fill the advanced settings.
    NEVER includes API keys."""
    return JSONResponse(
        {
            "video_model": settings.video_model,
            "music_model": settings.music_model,
            "tts_voice_id": settings.tts_voice_id,
            "target_duration_seconds": settings.shot_count * settings.shot_length_seconds,
            "shot_count": settings.shot_count,
            "shot_length_seconds": settings.shot_length_seconds,
            "music_volume": settings.music_volume,
            "ending_mode": settings.ending_mode,
            "source_mode": settings.source_mode,
        }
    )


@app.post("/api/start/{token}")
async def start(token: str, options: StartOptions | None = None) -> JSONResponse:
    session = store.get(token)
    if not session:
        raise HTTPException(status_code=404, detail="Unknown session.")
    if not session.upload_path or not Path(session.upload_path).exists():
        raise HTTPException(status_code=400, detail="No uploaded file for this session.")

    # Per-session quota: one movie per visit (plus guard against double-start).
    if session.movies_made >= settings.max_movies_per_session:
        raise HTTPException(
            status_code=429,
            detail="This session has already used its free movie.",
        )
    if session.status not in ("queued",):
        return JSONResponse({"token": token, "status": session.status})

    # Stash sanitized-on-use per-job options (the orchestrator bounds them).
    if options is not None:
        session.options = options.model_dump(exclude_none=True)

    # Run the build on a background thread (FastAPI process, in-memory job).
    store.set_phase(token, "reading", "Starting up", progress=2)
    thread = threading.Thread(target=run_job, args=(token,), daemon=True)
    thread.start()
    return JSONResponse({"token": token, "status": "started"})


# --------------------------------------------------------------------------- #
# Progress: polling + SSE
# --------------------------------------------------------------------------- #
@app.get("/api/status/{token}")
async def status(token: str) -> JSONResponse:
    session = store.get(token)
    if not session:
        raise HTTPException(status_code=404, detail="Unknown session.")
    return JSONResponse(session.public_dict())


@app.get("/api/stream/{token}")
async def stream(token: str) -> StreamingResponse:
    session = store.get(token)
    if not session:
        raise HTTPException(status_code=404, detail="Unknown session.")

    async def event_gen():
        last = None
        # Stream until the job reaches a terminal state, then close.
        while True:
            s = store.get(token)
            if not s:
                break
            payload = s.public_dict()
            snapshot = json.dumps(payload, sort_keys=True)
            if snapshot != last:
                last = snapshot
                yield f"data: {snapshot}\n\n"
            if s.status in ("ready", "error"):
                break
            await asyncio.sleep(1.0)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------- #
# Delivery
# --------------------------------------------------------------------------- #
@app.get("/api/movie/{token}")
async def movie(token: str) -> FileResponse:
    session = store.get(token)
    if not session or not session.movie_path:
        raise HTTPException(status_code=404, detail="Movie not ready.")
    path = Path(session.movie_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Movie file is gone (session expired).")
    return FileResponse(
        str(path),
        media_type="video/mp4",
        filename="your-movie.mp4",
    )


# --------------------------------------------------------------------------- #
# Startup purge: delete session folders left on disk from previous runs.
# The running sweep below only knows about in-memory sessions, so folders
# orphaned while the server was down would otherwise accumulate forever.
# --------------------------------------------------------------------------- #
def _purge_orphaned_storage() -> None:
    ttl = settings.session_ttl_minutes * 60
    now = time.time()
    swept = 0
    try:
        for child in STORAGE_DIR.iterdir():
            if not child.is_dir():
                continue
            try:
                if now - child.stat().st_mtime > ttl:
                    _rmtree(child)
                    swept += 1
            except OSError:
                continue
    except FileNotFoundError:
        return
    if swept:
        print(f"[novel-to-movie] swept {swept} stale session folder(s) on startup")


# --------------------------------------------------------------------------- #
# Cleanup sweep: delete session folders older than the TTL.
# --------------------------------------------------------------------------- #
def _start_cleanup_thread() -> None:
    def sweep_loop() -> None:
        ttl = settings.session_ttl_minutes * 60
        while True:
            try:
                now = time.time()
                for s in store.all():
                    if now - s.created_at > ttl:
                        work_dir = Path(s.work_dir)
                        _rmtree(work_dir)
                        store.delete(s.token)
            except Exception:
                pass
            time.sleep(60)

    threading.Thread(target=sweep_loop, daemon=True).start()


def _rmtree(path: Path) -> None:
    import shutil

    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=False)
