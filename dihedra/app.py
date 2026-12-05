"""Application factory: services, the local-session guard and route wiring."""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .catalog import Catalog, ModelError
from .config import env
from .hub import HubDownloads
from .inference import InferenceManager
from .quantizer import Quantizer
from .routes import hub as hub_routes
from .routes import models, runs, system

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).parent / "static"


def create_app(data_dir=None):
    data = Path(
        data_dir or env("DIHEDRA_DATA_DIR", Path(__file__).parent.parent / ".dihedra")
    ).resolve()
    catalog = Catalog(data)
    manager = InferenceManager(catalog)
    hub = HubDownloads(catalog)
    quantizer = Quantizer(catalog)
    token = secrets.token_urlsafe(32)

    @asynccontextmanager
    async def lifespan(app):
        yield
        hub.close()
        quantizer.close()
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

    system.register(
        app,
        manager=manager,
        data=data,
        token=token,
        static=STATIC,
        project_root=PROJECT_ROOT,
    )
    models.register(app, catalog=catalog, data=data, quantizer=quantizer)
    hub_routes.register(app, catalog=catalog, hub=hub, data=data)
    runs.register(app, catalog=catalog, manager=manager, data=data)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
