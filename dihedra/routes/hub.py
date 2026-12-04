"""Hugging Face search, resumable downloads and the starter checkpoint."""

from __future__ import annotations

import threading
import time
from typing import Literal

from fastapi import Query

from ..schemas import DownloadRequest, HubDownloadRequest


def register(app, *, catalog, hub, data):
    download = {"status": "idle"}
    download_lock = threading.Lock()

    @app.get("/api/hub/search")
    def hub_search(
        q: str = Query(default="", max_length=200),
        format: Literal["all", "gguf", "safetensors"] = "all",
        sort: Literal["downloads", "lastModified"] = "downloads",
        offset: int = Query(default=0, ge=0, le=10000),
        task: str = Query(default="all", pattern=r"^[a-z0-9-]{1,64}$"),
    ):
        return hub.provider.search(q.strip(), format, sort, offset, task=task)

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
