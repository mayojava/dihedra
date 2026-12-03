from __future__ import annotations

import asyncio
import io
import json
import os
import secrets
import shutil
import threading
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .attention import read_head, read_manifest
from .catalog import Catalog, ModelError
from .config import env
from .hub import HubDownloads
from .inference import TERMINAL, InferenceManager

STATIC = Path(__file__).parent / "static"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ImportRequest(StrictModel):
    path: str = Field(min_length=1, max_length=4096)


class Region(StrictModel):
    row: int = Field(default=0, ge=0)
    col: int = Field(default=0, ge=0)
    rows: int = Field(default=16, ge=1, le=128)
    cols: int = Field(default=24, ge=1, le=128)
    prefix: list[int] = Field(default_factory=list, max_length=16)


class Analysis(StrictModel):
    top_k: int = Field(default=10, ge=1, le=20)
    prefix: list[int] = Field(default_factory=list, max_length=16)


class RunRequest(StrictModel):
    model_id: str
    prompt: str = Field(min_length=1)
    max_new_tokens: int | None = Field(default=None, ge=1, strict=True)
    context_length: int | None = Field(default=None, ge=1, strict=True)
    attention_context_length: int | None = Field(default=None, ge=1, strict=True)
    attention_max_bytes: int | None = Field(default=None, ge=1, strict=True)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.95, gt=0, le=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    device: Literal["auto", "cpu", "metal", "mps", "cuda"] = "auto"
    chat: bool = True
    trace_layers: list[int] = Field(default_factory=list, max_length=8)
    capture_attention: bool = False


class Comparison(StrictModel):
    a: str
    b: str
    region: Region = Field(default_factory=Region)


class DownloadRequest(StrictModel):
    format: Literal["safetensors", "gguf"] = "safetensors"


class HubDownloadRequest(StrictModel):
    repo_id: str = Field(min_length=1, max_length=200)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    variant_id: str = Field(min_length=1, max_length=1024)


def create_app(data_dir=None):
    data = Path(
        data_dir or env("DIHEDRA_DATA_DIR", Path(__file__).parent.parent / ".dihedra")
    ).resolve()
    catalog = Catalog(data)
    manager = InferenceManager(catalog)
    hub = HubDownloads(catalog)
    token = secrets.token_urlsafe(32)
    download = {"status": "idle"}
    download_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        yield
        hub.close()
        manager.close()

    app = FastAPI(title="Dihedra", version="0.1.0", lifespan=lifespan)
    app.state.catalog = catalog
    app.state.manager = manager
    app.state.hub = hub
    app.state.token = token
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"],
    )

    @app.middleware("http")
    async def local_session(request, call_next):
        if request.url.path.startswith("/api/"):
            if not secrets.compare_digest(
                request.cookies.get("dihedra_session", ""), token
            ) and not secrets.compare_digest(
                request.headers.get("x-dihedra-token", ""), token
            ):
                return JSONResponse(
                    {
                        "detail": "Open the app in this browser to initialize a local session."
                    },
                    status_code=401,
                )
            origin = request.headers.get("origin")
            if (
                origin
                and origin != f"{request.url.scheme}://{request.headers.get('host')}"
            ):
                return JSONResponse(
                    {"detail": "Cross-origin API access is disabled."}, status_code=403
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = (
            "no-store" if request.url.path.startswith("/api/") else "no-cache"
        )
        return response

    @app.exception_handler(ModelError)
    async def model_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": str(exc.args[0])}, status_code=404)

    @app.get("/", response_class=HTMLResponse)
    def index():
        response = HTMLResponse((STATIC / "index.html").read_text())
        response.set_cookie("dihedra_session", token, httponly=True, samesite="strict")
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        )
        return response

    @app.get("/api/health")
    def health():
        return {
            "status": "ready",
            "active_run": manager.active,
            "data_directory": str(data),
            "project_root": str(Path(__file__).resolve().parent.parent),
            "server_pid": os.getpid(),
            "server_instance": env("DIHEDRA_SERVER_INSTANCE"),
        }

    @app.get("/api/models")
    def models():
        return catalog.models()

    @app.get("/api/hub/search")
    def hub_search(
        q: str = Query(default="", max_length=200),
        format: Literal["all", "gguf", "safetensors"] = "all",
        sort: Literal["downloads", "lastModified"] = "downloads",
        offset: int = Query(default=0, ge=0, le=10000),
    ):
        return hub.provider.search(q.strip(), format, sort, offset)

    @app.get("/api/hub/model")
    def hub_model(repo_id: str = Query(max_length=200), revision: str | None = None):
        return hub.provider.details(repo_id, revision)

    @app.get("/api/hub/downloads")
    def hub_downloads():
        return hub.list()

    @app.post("/api/hub/downloads")
    def hub_download_start(body: HubDownloadRequest):
        return hub.start(body.repo_id, body.revision, body.variant_id)

    @app.get("/api/hub/downloads/{job_id}")
    def hub_download(job_id: str):
        return hub.get(job_id)

    @app.post("/api/hub/downloads/{job_id}/cancel")
    def hub_download_cancel(job_id: str):
        return hub.cancel(job_id)

    @app.post("/api/hub/downloads/{job_id}/retry")
    def hub_download_retry(job_id: str):
        return hub.retry(job_id)

    @app.get("/api/runtime")
    @lru_cache(maxsize=1)
    def runtime():
        from .native_runtime import capabilities

        return {
            "gguf": capabilities(),
            "generation": dict(manager.defaults),
        }

    @app.post("/api/models")
    def register(body: ImportRequest):
        try:
            return catalog.register(body.path)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelError(str(exc)) from exc

    @app.post("/api/models/upload")
    async def upload(files: Annotated[list[UploadFile], File()]):
        folder = data / "imports" / uuid.uuid4().hex
        folder.mkdir(parents=True)
        try:
            if len(files) > 2048:
                raise ModelError("Too many files (limit 2048).")
            paths = []
            for file in files:
                relative = PurePosixPath((file.filename or "").replace("\\", "/"))
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or not relative.parts
                    or any(len(p) > 200 for p in relative.parts)
                ):
                    raise ModelError("Invalid upload filename.")
                if relative.suffix not in [
                    ".gguf",
                    ".json",
                    ".safetensors",
                    ".txt",
                    ".model",
                    ".jinja",
                    ".tiktoken",
                ]:
                    raise ModelError(
                        "Only model weights, JSON configuration and tokenizer files are accepted."
                    )
                target = folder.joinpath(*relative.parts)
                if target.exists():
                    raise ModelError("Duplicate upload filename.")
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as stream:
                    while chunk := await file.read(1024 * 1024):
                        stream.write(chunk)
                paths.append(target)
            ggufs = [p for p in paths if p.suffix.lower() == ".gguf"]
            if ggufs:
                if len(ggufs) != 1:
                    raise ModelError("Choose one GGUF file at a time.")
                return await asyncio.to_thread(catalog.register, str(ggufs[0]))
            directories = [p.parent for p in paths if p.suffix == ".safetensors"]
            if not directories or len(set(directories)) != 1:
                raise ModelError("Upload one model folder with weights in its root.")
            return await asyncio.to_thread(catalog.register, str(directories[0]))
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        finally:
            for file in files:
                await file.close()

    @app.get("/api/models/{model_id}")
    def model(model_id: str):
        return catalog.model(model_id)

    @app.get("/api/models/{model_id}/tensors")
    def tensors(
        model_id: str,
        contains: str = "",
        component: str = "",
        layer: int | None = None,
        minimum: int = 0,
        sort: Literal["name", "size"] = "name",
        offset: int = 0,
        limit: int = 100,
    ):
        if offset < 0 or limit < 1 or limit > 1000 or minimum < 0:
            raise HTTPException(422, "Invalid pagination or element bound.")
        return catalog.search(
            model_id, contains, component, layer, minimum, sort, offset, limit
        )

    @app.post("/api/tensors/{tensor_id}/tile")
    def tile(tensor_id: str, body: Region):
        return catalog.tile(tensor_id, **body.model_dump())

    @app.post("/api/tensors/{tensor_id}/scalar")
    def scalar(tensor_id: str, body: Region):
        return catalog.scalar(tensor_id, body.row, body.col, body.prefix)

    @app.post("/api/tensors/{tensor_id}/analyze")
    def analyze(tensor_id: str, body: Analysis):
        return catalog.analyze(tensor_id, **body.model_dump())

    @app.post("/api/comparisons")
    def compare(body: Comparison):
        a, b = catalog.tensor(body.a), catalog.tensor(body.b)
        if a["shape"] != b["shape"] or a["name"] != b["name"]:
            raise ModelError(
                "Comparison requires tensors with the same raw name and shape."
            )
        ma, mb = catalog.model(a["model_id"]), catalog.model(b["model_id"])
        keys = [
            "model_type",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
        ]
        if any(ma["config"].get(k) != mb["config"].get(k) for k in keys):
            raise ModelError(
                "Model architectures differ; automatic alignment is unavailable."
            )
        import numpy as np

        options = body.region.model_dump()
        da, db = catalog.read(a, **options), catalog.read(b, **options)
        diff = db.astype(np.float64) - da.astype(np.float64)
        valid = diff[np.isfinite(diff)]
        return {
            "a": catalog.tile(a["id"], **options),
            "b": catalog.tile(b["id"], **options),
            "delta": [
                [float(v) if np.isfinite(v) else None for v in row] for row in diff
            ],
            "mean_abs_delta": float(np.abs(valid).mean()) if valid.size else None,
            "max_abs_delta": float(np.abs(valid).max()) if valid.size else None,
            "count": int(valid.size),
            "provenance": "exact aligned file values; delta computed in float64",
        }

    @app.get("/api/runs")
    def runs():
        return manager.list()

    @app.post("/api/runs")
    def run(body: RunRequest):
        settings = body.model_dump(exclude={"model_id"})
        if any(i < 0 for i in body.trace_layers):
            raise HTTPException(422, "Trace block indices must be nonnegative.")
        if not body.prompt.strip():
            raise HTTPException(422, "Enter a nonempty prompt.")
        selected = catalog.model(body.model_id)
        if selected.get("format") == "gguf" and body.trace_layers:
            raise HTTPException(
                400,
                "GGUF supports native attention capture; activation summaries currently require Safetensors. Turn off block activation capture.",
            )
        try:
            return manager.submit(selected, settings)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/runs/{rid}")
    def get_run(rid: str):
        return manager.get(rid)

    @app.post("/api/runs/{rid}/cancel")
    def cancel(rid: str):
        return manager.cancel(rid)

    @app.get("/api/runs/{rid}/events")
    async def events(rid: str, request: Request, after: int = 0):
        manager.get(rid)
        try:
            cursor = max(after, int(request.headers.get("last-event-id", "0")))
        except ValueError as exc:
            raise HTTPException(422, "Invalid event cursor.") from exc

        async def stream():
            nonlocal cursor
            while True:
                if await request.is_disconnected():
                    return
                rows = await asyncio.to_thread(manager.event_rows, rid, cursor)
                for event in rows:
                    cursor = event["seq"]
                    yield f"id: {cursor}\ndata: {json.dumps(event, allow_nan=False)}\n\n"
                run = await asyncio.to_thread(manager.get, rid)
                if run["status"] in TERMINAL and not rows:
                    return
                if not rows:
                    yield ": keepalive\n\n"
                await asyncio.sleep(0.2)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.get("/api/runs/{rid}/export")
    def export(rid: str):
        record = manager.get(rid)
        events = []
        cursor = 0
        while chunk := manager.event_rows(rid, cursor):
            events.extend(chunk)
            cursor = chunk[-1]["seq"]
        return JSONResponse(
            {"run": record, "events": events},
            headers={
                "Content-Disposition": f'attachment; filename="dihedra-run-{rid[:8]}.json"'
            },
        )

    @app.get("/api/runs/{rid}/attention")
    def attention_manifest(rid: str):
        record = manager.get(rid)
        manifest = read_manifest(data / "runs" / rid / "attention")
        return manifest or {
            "frames": [],
            "tokens": [],
            "layers": [],
            "heads": 0,
            "reason": "Attention capture is starting."
            if record["settings"].get("capture_attention")
            and record["status"] not in TERMINAL
            else "This run has no captured attention. Enable attention capture and generate a new response.",
        }

    @app.get("/api/runs/{rid}/attention/download")
    def attention_download(rid: str):
        manager.get(rid)
        directory = data / "runs" / rid / "attention"
        manifest = read_manifest(directory)
        if manifest is None:
            raise HTTPException(404, "No attention artifacts exist for this run.")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            for frame in manifest["frames"]:
                archive.write(directory / frame["file"], frame["file"])
        return StreamingResponse(
            iter([buffer.getvalue()]),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="dihedra-attention-{rid[:8]}.zip"'
            },
        )

    @app.get("/api/runs/{rid}/attention/{step}")
    def attention_head(rid: str, step: int, layer: int = 0, head: int = 0):
        manager.get(rid)
        try:
            return read_head(data / "runs" / rid / "attention", step, layer, head)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/downloads/qwen")
    def download_status():
        with download_lock:
            return dict(download)

    @app.post("/api/downloads/qwen")
    def download_qwen(body: DownloadRequest | None = None):
        body = body or DownloadRequest()
        with download_lock:
            if download["status"] == "downloading":
                return dict(download)
            download.clear()
            download.update(
                status="downloading", started_at=time.time(), format=body.format
            )

        def fetch():
            try:
                from huggingface_hub import HfApi, hf_hub_download, snapshot_download

                repo = "Qwen/Qwen2.5-0.5B-Instruct" + (
                    "-GGUF" if body.format == "gguf" else ""
                )
                revision = HfApi().model_info(repo).sha
                folder = (
                    data
                    / "models"
                    / (
                        "Qwen2.5-0.5B-Instruct"
                        + ("-GGUF" if body.format == "gguf" else "")
                    )
                )
                if body.format == "gguf":
                    result = hf_hub_download(
                        repo,
                        "qwen2.5-0.5b-instruct-q4_k_m.gguf",
                        revision=revision,
                        local_dir=folder,
                        cache_dir=data / "hf-cache",
                    )
                else:
                    result = snapshot_download(
                        repo,
                        revision=revision,
                        local_dir=folder,
                        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
                        cache_dir=data / "hf-cache",
                    )
                record = catalog.register(str(result))
                with download_lock:
                    download.update(
                        status="completed", model_id=record["id"], revision=revision
                    )
            except Exception as exc:
                with download_lock:
                    download.update(status="failed", error=str(exc))

        threading.Thread(target=fetch, daemon=True).start()
        return dict(download)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
