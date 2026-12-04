"""Generation runs, their event streams, exports and captured attention."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..attention import read_head, read_manifest
from ..inference import TERMINAL
from ..schemas import RunRequest


def register(app, *, catalog, manager, data):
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
