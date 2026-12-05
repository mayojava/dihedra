"""Model import and upload, tensor reads, scans and comparisons."""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from pathlib import PurePosixPath
from typing import Annotated, Literal

from fastapi import File, HTTPException, UploadFile

from .. import quantization
from ..catalog import ModelError
from ..schemas import (
    Analysis,
    Comparison,
    ImportRequest,
    QuantizePreview,
    QuantizeRequest,
    Region,
)


def register(app, *, catalog, data, quantizer):
    @app.get("/api/models")
    def models():
        return catalog.models()

    @app.post("/api/models")
    def register(body: ImportRequest):
        try:
            return catalog.register(body.path)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelError(str(exc)) from exc

    @app.post("/api/models/upload")
    async def upload(files: Annotated[list[UploadFile], File()]):
        from ..gguf_reader import checkpoints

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
            ggufs = checkpoints(p for p in paths if p.suffix.lower() == ".gguf")
            if ggufs:
                if len(ggufs) != 1:
                    raise ModelError(
                        "Choose one GGUF checkpoint at a time. The parts of a split checkpoint can be uploaded together."
                    )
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

    @app.get("/api/quantization/formats")
    def quantization_formats():
        return quantization.formats()

    @app.post("/api/tensors/{tensor_id}/quantize")
    def quantize_tensor(tensor_id: str, body: QuantizePreview):
        return quantization.preview(
            catalog, tensor_id, **body.model_dump(exclude={"format"}), name=body.format
        )

    @app.get("/api/models/{model_id}/quantize")
    def quantize_options(model_id: str):
        return quantizer.options(model_id)

    @app.post("/api/models/{model_id}/quantize")
    def quantize_model(model_id: str, body: QuantizeRequest):
        return quantizer.start(model_id, body.target)

    @app.get("/api/quantize/jobs")
    def quantize_jobs():
        return quantizer.listing()

    @app.post("/api/quantize/jobs/{job_id}/cancel")
    def cancel_quantize(job_id: str):
        return quantizer.cancel(job_id)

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
