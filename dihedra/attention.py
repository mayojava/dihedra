"""Bounded, durable attention artifacts shared by native and Transformers runs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .config import generation_defaults


def capture_limits(max_tokens=None, max_bytes=None):
    defaults = generation_defaults()
    max_tokens = (
        defaults["attention_context_length"] if max_tokens is None else max_tokens
    )
    max_bytes = defaults["attention_max_bytes"] if max_bytes is None else max_bytes
    for name, value in [
        ("attention_context_length", max_tokens),
        ("attention_max_bytes", max_bytes),
    ]:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    return max_tokens, max_bytes


def attention_budget(
    prompt_tokens, generated_tokens, layers, heads, *, max_tokens=None, max_bytes=None
):
    max_tokens, max_bytes = capture_limits(max_tokens, max_bytes)
    if layers <= 0 or heads <= 0:
        raise ValueError(
            "Attention capture needs at least one capturable layer and head."
        )
    total = prompt_tokens + generated_tokens
    if total > max_tokens:
        raise ValueError(
            f"Attention capture supports at most {max_tokens} prompt + output tokens with the current settings. "
            "Raise the attention token limit, shorten the prompt/output, or turn off capture."
        )
    estimate = layers * heads * total**2 * 4
    if estimate > max_bytes:
        raise ValueError(
            f"Estimated all-layer attention needs {estimate / 1024**2:.2f} MiB, exceeding the {max_bytes / 1024**2:g} MiB capture budget. "
            "Raise the attention memory budget or reduce prompt/output tokens."
        )
    return estimate


def validate_attention(array, positions):
    if array.ndim != 3 or array.shape[1] != len(positions):
        raise ValueError("Attention tensor does not match the query positions.")
    if not np.isfinite(array).all() or array.min() < -1e-6 or array.max() > 1.00001:
        raise ValueError("Attention capture contains invalid probabilities.")
    if not np.allclose(array.sum(-1), 1, atol=2e-4, rtol=2e-4):
        raise ValueError(
            "Captured attention rows do not normalize over the visible keys."
        )
    for row, position in enumerate(positions):
        if np.any(np.abs(array[:, row, position + 1 :]) > 1e-6):
            raise ValueError("Captured causal attention includes future-token mass.")


class AttentionWriter:
    def __init__(
        self, directory, source, layers, heads, *, max_tokens=None, max_bytes=None
    ):
        self.max_tokens, self.max_bytes = capture_limits(max_tokens, max_bytes)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.layers, self.heads = list(layers), heads
        self.bytes = 0
        self.manifest = {
            "version": 1,
            "source": source,
            "layers": self.layers,
            "heads": heads,
            "frames": [],
            "tokens": [],
            "dtype": "float32",
            "capture_limits": {
                "context_length": self.max_tokens,
                "max_bytes": self.max_bytes,
            },
            "description": "Post-softmax probabilities from the actual forward pass; no head averaging.",
        }

    def record(
        self,
        step,
        arrays,
        token_ids,
        token_labels,
        query_positions,
        *,
        tensor_devices=None,
    ):
        if len(token_ids) > self.max_tokens:
            raise ValueError(
                f"Attention frame exceeds its {self.max_tokens}-token capture limit."
            )
        frame_bytes = (
            len(self.layers) * self.heads * len(query_positions) * len(token_ids) * 4
        )
        if self.bytes + frame_bytes > self.max_bytes:
            raise ValueError(
                f"The attention capture would exceed its {self.max_bytes / 1024**2:g} MiB array budget."
            )
        stored = {}
        for layer in self.layers:
            array = np.ascontiguousarray(arrays[layer], dtype=np.float32)
            if array.shape != (self.heads, len(query_positions), len(token_ids)):
                raise ValueError(
                    f"Unexpected attention dimensions at block {layer}: {array.shape}"
                )
            validate_attention(array, query_positions)
            stored[f"layer_{layer}"] = array
        filename = f"frame-{step:04d}.npz"
        temporary = self.directory / f".{filename}.tmp"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **stored)
        os.replace(temporary, self.directory / filename)
        self.bytes += frame_bytes
        frame = {
            "step": step,
            "file": filename,
            "phase": "prefill" if step == 0 else "decode",
            "query_positions": list(query_positions),
            "keys": len(token_ids),
            "heads": self.heads,
        }
        if tensor_devices is not None:
            frame["tensor_devices"] = tensor_devices
        self.manifest["frames"].append(frame)
        self.manifest["tokens"] = [
            {"position": i, "id": int(token), "text": label}
            for i, (token, label) in enumerate(
                zip(token_ids, token_labels, strict=True)
            )
        ]
        self.manifest["uncompressed_bytes"] = self.bytes
        pending = self.directory / ".manifest.tmp"
        pending.write_text(json.dumps(self.manifest, allow_nan=False))
        os.replace(pending, self.directory / "manifest.json")
        return frame


def read_manifest(directory):
    path = Path(directory) / "manifest.json"
    return json.loads(path.read_text()) if path.is_file() else None


def read_head(directory, step, layer, head):
    manifest = read_manifest(directory)
    if manifest is None:
        raise ValueError("No attention maps have been captured for this run.")
    frame = next((f for f in manifest["frames"] if f["step"] == step), None)
    if (
        frame is None
        or layer not in manifest["layers"]
        or not 0 <= head < manifest["heads"]
    ):
        raise ValueError("Choose a captured step, layer and query head.")
    with np.load(Path(directory) / frame["file"], allow_pickle=False) as archive:
        matrix = archive[f"layer_{layer}"][head]
    return {
        "step": step,
        "layer": layer,
        "head": head,
        "phase": frame["phase"],
        "source": manifest["source"],
        "query_positions": frame["query_positions"],
        "tokens": manifest["tokens"][: frame["keys"]],
        "values": matrix.tolist(),
        "rows": matrix.shape[0],
        "cols": matrix.shape[1],
        "provenance": manifest["description"],
        "execution_device": frame.get("tensor_devices", {}).get(str(layer)),
    }
