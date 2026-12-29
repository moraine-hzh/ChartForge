"""Same-origin HTTP API. No API keys, URLs or model credentials reach this service."""
from __future__ import annotations

import asyncio
import io
import logging
import os
import secrets
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import ROOT
from .arrange import (MAX_BYTES, SR, AudioProblem, Recipe, analyze_file, brief, create_chart)

TTL = int(os.getenv("CHARTFORGE_TTL", "600"))
WORKERS = max(1, min(int(os.getenv("CHARTFORGE_WORKERS", "1")), 8))
LIMIT = max(WORKERS, int(os.getenv("CHARTFORGE_QUEUE", "5")))
STAGES = {"loading", "queued", "decode", "analyze", "mapping", "check"}
log = logging.getLogger("uvicorn.error")


@dataclass
class Project:
    stage: str = "loading"
    accessed: float = 0
    track: object = None
    summary: dict | None = None
    result: dict | None = None
    preview: bytes | None = None
    error: str = ""
    closed: bool = False
    runs: int = 0

    def progress(self, s):
        if self.closed:
            raise AudioProblem("任务已取消。")
        self.stage = s

    def save_pcm(self, signal):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setparams((1, 2, SR, 0, "NONE", ""))
            f.writeframes((signal * 32767).astype("<i2").tobytes())
        self.preview = buf.getvalue()


jobs: dict[str, Project] = {}
tasks = set()


def expire():
    now = time.monotonic()
    for k, obj in list(jobs.items()):
        if obj.stage not in STAGES and now - obj.accessed > TTL:
            jobs.pop(k).closed = True


async def cleanup():
    while True:
        await asyncio.sleep(15)
        expire()


@asynccontextmanager
async def lifespan(app):
    app.state.pool = ThreadPoolExecutor(WORKERS, thread_name_prefix="chart")
    timer = asyncio.create_task(cleanup())
    try:
        yield
    finally:
        timer.cancel()
        with suppress(asyncio.CancelledError):
            await timer
        for obj in jobs.values():
            obj.closed = True
        if tasks:
            await asyncio.gather(*list(tasks), return_exceptions=True)
        app.state.pool.shutdown(wait=True)
        jobs.clear()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def protection(request, call_next):
    is_api = request.url.path.startswith("/api/")
    if is_api and request.headers.get("sec-fetch-site") == "cross-site":
        return JSONResponse({"detail":"仅允许同站点请求。"}, status_code=403)
    if request.method == "POST":
        try:
            size = int(request.headers.get("content-length", "0"))
        except ValueError:
            size = -1
        if size <= 0:
            return JSONResponse({"detail":"请选择非空文件或提供配置。"}, status_code=411)
        if size > (MAX_BYTES if request.url.path == "/api/analyze" else 32768):
            return JSONResponse({"detail":"请求太大，音频上限为 40 MB。"},status_code=413)
    response = await call_next(request)
    response.headers.update({
        "Cache-Control":"no-store" if is_api else "no-cache",
        "X-Content-Type-Options":"nosniff",
        "Referrer-Policy":"no-referrer",
        "Permissions-Policy":"camera=(), microphone=(), geolocation=()",
        "Content-Security-Policy": (
            "default-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
            "media-src 'self' blob:; object-src 'none'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'none'; "
            "connect-src 'self'")
    })
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request, error):
    return JSONResponse({"detail":"请检查难度、BPM 或 AI 编排格式。"}, status_code=422)


def get_job(token):
    expire()
    obj = jobs.get(token)
    if not obj:
        raise HTTPException(404, "任务已过期，请重新制作。")
    obj.accessed = time.monotonic()
    return obj


def check_capacity():
    expire()
    if len(tasks) + sum(o.stage == "loading" for o in jobs.values()) >= LIMIT:
        raise HTTPException(429, "制作队列已满，请稍后再试。")


async def work(obj, fn):
    try:
        await asyncio.get_running_loop().run_in_executor(app.state.pool, fn)
    except AudioProblem as e:
        obj.error = str(e)
        obj.stage = "failed"
    except Exception:
        log.exception("Chart processing failed")
        obj.error = "未能生成可用的双指谱面，请尝试其他难度或手动指定 BPM。"
        obj.stage = "failed"
    finally:
        obj.accessed = time.monotonic()


def submit(obj, fn):
    obj.stage = "queued"
    task = asyncio.create_task(work(obj, fn))
    tasks.add(task)
    task.add_done_callback(tasks.discard)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/analyze", status_code=202)
async def upload(request: Request, bpm: float | None = Query(default=None, ge=60, le=250),
                 preview: bool = False):
    check_capacity()
    if len(jobs) >= LIMIT + 12:
        raise HTTPException(429, "当前制作人数较多，请稍后再试。")
    if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
        raise HTTPException(415, "请上传二进制音频。")
    token = secrets.token_urlsafe(32)
    obj = Project(accessed=time.monotonic())
    folder = tempfile.TemporaryDirectory(prefix="chartforge-")
    path = Path(folder.name) / "source"
    jobs[token] = obj
    try:
        async with asyncio.timeout(90):
            with path.open("xb") as f:
                async for piece in request.stream():
                    if f.tell() + len(piece) > MAX_BYTES:
                        raise HTTPException(413, "音频超过 40 MB。")
                    f.write(piece)
    except BaseException as exc:
        jobs.pop(token, None)
        folder.cleanup()
        if isinstance(exc, TimeoutError):
            raise HTTPException(408, "上传超时，请检查网络。")
        raise

    def analyze():
        try:
            obj.track = analyze_file(path, bpm, obj.progress, obj.save_pcm if preview else None)
            obj.summary = brief(obj.track)
        finally:
            folder.cleanup()
        obj.stage = "ready"

    submit(obj, analyze)
    return {"id":token}


@app.get("/api/status")
async def status(x_project: str = Header()):
    obj = get_job(x_project)
    return {"stage":obj.stage, "error":obj.error, "summary":obj.summary,
            "result":obj.result if obj.stage == "done" else None}


@app.get("/api/preview")
async def preview(x_project: str = Header()):
    obj = get_job(x_project)
    if not obj.preview:
        raise HTTPException(404, "此任务使用本地原音频。")
    data, obj.preview = obj.preview, None
    return Response(content=data, media_type="audio/wav")


@app.post("/api/generate", status_code=202)
async def generate(recipe: Recipe, x_project: str = Header()):
    obj = get_job(x_project)
    if obj.stage not in ("ready","done","failed") or obj.track is None:
        raise HTTPException(409, "请等待音频分析完成。")
    if any(p.id >= len(obj.summary["sections"]) for p in recipe.sections):
        raise HTTPException(422, "模型返回的段落编号不正确。")
    check_capacity()
    if obj.runs >= 15:
        raise HTTPException(429, "本次上传的制作次数已用完，请重新上传。")
    obj.runs += 1
    obj.result, obj.error = None, ""

    def compose():
        obj.result = create_chart(obj.track, recipe, obj.progress)
        obj.stage = "done"

    submit(obj, compose)
    return {"accepted":True}


@app.delete("/api/project", status_code=204)
async def close(x_project: str = Header()):
    job = jobs.pop(x_project, None)
    if job:
        job.closed = True
    return Response(status_code=204)


app.mount("/", StaticFiles(directory=ROOT / "web" / "studio", html=True), name="studio")
