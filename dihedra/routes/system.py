"""The app shell, server health and runtime capabilities."""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi.responses import HTMLResponse

from ..config import env


def register(app, *, manager, data, token, static, project_root):
    @app.get("/", response_class=HTMLResponse)
    def index():
        response = HTMLResponse((static / "index.html").read_text())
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
            "project_root": str(project_root),
            "server_pid": os.getpid(),
            "server_instance": env("DIHEDRA_SERVER_INSTANCE"),
        }

    @app.get("/api/runtime")
    @lru_cache(maxsize=1)
    def runtime():
        from ..native_runtime import capabilities

        return {
            "gguf": capabilities(),
            "generation": dict(manager.defaults),
        }
