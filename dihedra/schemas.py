"""Request bodies accepted by the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


class QuantizePreview(StrictModel):
    format: str
    row: int = Field(default=0, ge=0)
    col: int = Field(default=0, ge=0)
    prefix: list[int] = Field(default_factory=list, max_length=16)
    # False returns only the selected block, without scanning the tensor again.
    summary: bool = True


class QuantizeRequest(StrictModel):
    target: str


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
    capture_lens: bool = False
    # A quantization lab format: read the response again with weights rounded to it.
    compare_quantized: str | None = None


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
