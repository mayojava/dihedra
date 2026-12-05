"""Persistent catalog and bounded reads from real Safetensors files."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import uuid
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .models import describe


class ModelError(ValueError):
    pass


def finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


class Catalog:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = data_dir / "catalog.sqlite"
        self.lock = threading.RLock()
        with self.connect() as db:
            db.executescript("""
              PRAGMA journal_mode=WAL;
              CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY, source TEXT UNIQUE, record TEXT);
              CREATE TABLE IF NOT EXISTS tensors(id TEXT PRIMARY KEY, model_id TEXT, name TEXT,
                component TEXT, layer INTEGER, numel INTEGER, record TEXT);
              CREATE INDEX IF NOT EXISTS tensors_model ON tensors(model_id);
              CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, status TEXT, record TEXT);
              CREATE TABLE IF NOT EXISTS events(run_id TEXT, seq INTEGER, payload TEXT,
                PRIMARY KEY(run_id,seq));
            """)

    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def models(self):
        with self.connect() as db:
            return [
                describe(json.loads(r["record"]))
                for r in db.execute("SELECT record FROM models ORDER BY rowid DESC")
            ]

    def model(self, model_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT record FROM models WHERE id=?", (model_id,)
            ).fetchone()
        if not row:
            raise KeyError("Model not found")
        return describe(json.loads(row["record"]))

    def tensor(self, tensor_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT record FROM tensors WHERE id=?", (tensor_id,)
            ).fetchone()
        if not row:
            raise KeyError("Tensor not found")
        return json.loads(row["record"])

    def register(self, raw_path: str, *, provenance=None):
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            raise ModelError("Path does not exist on the computer running Dihedra.")
        if path.is_file() and path.suffix.lower() == ".gguf":
            return self.register_gguf(path, provenance=provenance)
        if path.is_dir() and not list(path.glob("*.safetensors")):
            from .gguf_reader import checkpoints

            # The parts of one split checkpoint count as a single choice.
            ggufs = checkpoints(file.resolve() for file in path.glob("*.gguf"))
            if len(ggufs) == 1:
                return self.register_gguf(ggufs[0], provenance=provenance)
            if len(ggufs) > 1:
                raise ModelError(
                    "This folder contains several GGUF checkpoints. Choose the specific quantization file to open."
                )
        root = path if path.is_dir() else path.parent
        if path.is_file() and path.suffix != ".safetensors":
            raise ModelError(
                "Choose a GGUF file, Safetensors file or Hugging Face model folder."
            )
        config_path = root / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        if not isinstance(config, dict):
            raise ModelError("config.json must contain an object.")
        index_path = root / "model.safetensors.index.json"
        index = None
        if path.is_file():
            files = [path]
        elif index_path.is_file():
            index = json.loads(index_path.read_text())
            names = set(index.get("weight_map", {}).values())
            if not names:
                raise ModelError("The shard index has no weight_map.")
            files = []
            for name in sorted(names):
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ModelError("Invalid shard path in model index.")
                file = root / name
                if not file.is_file() or file.suffix != ".safetensors":
                    raise ModelError(f"Missing Safetensors shard: {name}")
                files.append(file)
        else:
            files = sorted(root.glob("*.safetensors"))
        if not files:
            raise ModelError("No Safetensors files found in this folder.")
        if len(files) > 1024:
            raise ModelError("Too many model shards (limit 1024).")
        source = str(path)
        with self.lock, self.connect() as db:
            existing = db.execute(
                "SELECT id, record FROM models WHERE source=?", (source,)
            ).fetchone()
            model_id = existing["id"] if existing else uuid.uuid4().hex
            tensors, fingerprints, seen = [], [], set()
            for file in files:
                stat = file.stat()
                fingerprints.append(
                    {
                        "path": str(file),
                        "size": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                    }
                )
                try:
                    with safe_open(file, framework="pt", device="cpu") as handle:
                        for name in handle.keys():
                            if name in seen:
                                raise ModelError(
                                    f"Duplicate tensor across shards: {name}"
                                )
                            seen.add(name)
                            view = handle.get_slice(name)
                            shape = view.get_shape()
                            numel = math.prod(shape)
                            if numel > 2**63 - 1:
                                raise ModelError(
                                    "Tensor element count exceeds the supported range."
                                )
                            layer_match = re.search(
                                r"(?:layers|blocks|h)\.(\d+)\.", name
                            )
                            component = (
                                "attention"
                                if any(s in name for s in ["attn", "attention"])
                                else "mlp"
                                if any(s in name for s in ["mlp", "ffn"])
                                else "normalization"
                                if any(s in name.lower() for s in ["norm", "ln_"])
                                else "embedding"
                                if any(s in name for s in ["embed", "wte", "wpe"])
                                else "other"
                            )
                            tid = hashlib.sha256(
                                f"{model_id}:{name}".encode()
                            ).hexdigest()[:24]
                            tensors.append(
                                {
                                    "id": tid,
                                    "model_id": model_id,
                                    "name": name,
                                    "shape": shape,
                                    "dtype": view.get_dtype(),
                                    "numel": numel,
                                    "layer": int(layer_match[1])
                                    if layer_match
                                    else None,
                                    "component": component,
                                    "file": str(file),
                                    "source_size": stat.st_size,
                                    "source_mtime_ns": stat.st_mtime_ns,
                                    "rows": shape[-2]
                                    if len(shape) >= 2
                                    else shape[0]
                                    if shape
                                    else 1,
                                    "cols": shape[-1] if len(shape) >= 2 else 1,
                                }
                            )
                except ModelError:
                    raise
                except Exception as exc:
                    raise ModelError(f"Cannot read {file.name}: {exc}") from exc
            if index:
                mapping = index["weight_map"]
                if set(mapping) != seen:
                    raise ModelError(
                        "The shard index and stored tensor names do not match."
                    )
                for tensor in tensors:
                    if (root / mapping[tensor["name"]]).resolve() != Path(
                        tensor["file"]
                    ).resolve():
                        raise ModelError(
                            "The shard index maps a tensor to the wrong file."
                        )
            family = config.get("model_type", "unknown")
            reasons = []
            record = {
                "format": "safetensors",
                "id": model_id,
                "name": root.name if path.is_dir() else path.stem,
                "source": source,
                "directory": str(root),
                "family": family,
                "config": config,
                "tensor_count": len(tensors),
                "parameters": sum(t["numel"] for t in tensors),
                "storage_bytes": sum(p["size"] for p in fingerprints),
                "dtypes": sorted(set(t["dtype"] for t in tensors)),
                "layers": sorted(
                    set(t["layer"] for t in tensors if t["layer"] is not None)
                ),
                "files": fingerprints,
                "inference_ready": not reasons,
                "inference_reasons": reasons,
                "config_hash": hashlib.sha256(config_path.read_bytes()).hexdigest()
                if config
                else None,
                "source_fingerprint": hashlib.sha256(
                    json.dumps(fingerprints, sort_keys=True).encode()
                ).hexdigest(),
                "fingerprint_kind": "file sizes and mtimes, not full content hashes",
            }
            previous = json.loads(existing["record"]) if existing else {}
            inherited = (
                previous.get("provenance")
                if all(
                    previous.get(key) == record.get(key)
                    for key in ("source_fingerprint", "config_hash")
                )
                else None
            )
            if provenance is not None or inherited:
                record["provenance"] = (
                    provenance if provenance is not None else inherited
                )
            record = describe(record)
            db.execute(
                "INSERT OR REPLACE INTO models VALUES(?,?,?)",
                (model_id, source, json.dumps(record)),
            )
            db.execute("DELETE FROM tensors WHERE model_id=?", (model_id,))
            db.executemany(
                "INSERT INTO tensors VALUES(?,?,?,?,?,?,?)",
                [
                    (
                        t["id"],
                        model_id,
                        t["name"],
                        t["component"],
                        t["layer"],
                        t["numel"],
                        json.dumps(t),
                    )
                    for t in tensors
                ],
            )
        return record

    def register_gguf(self, path, *, provenance=None):
        """Open a GGUF checkpoint from any of its parts; llama.cpp loads it from the first."""
        from .gguf_reader import checkpoint_name, inspect_gguf, split_parts

        def stats():
            return [
                (s.st_ino, s.st_size, s.st_mtime_ns)
                for s in (part.stat() for part in split_parts(path) if part.exists())
            ]

        path = split_parts(path)[0]
        with self.lock, self.connect() as db:
            existing = db.execute(
                "SELECT id, record FROM models WHERE source=?", (str(path),)
            ).fetchone()
            model_id = existing["id"] if existing else uuid.uuid4().hex
            try:
                before = stats()
                config, tensors, metadata, config_hash, parts = inspect_gguf(
                    path, model_id
                )
                if before != stats():
                    raise ValueError(
                        "The GGUF changed while it was being indexed. Reopen it after writing has finished."
                    )
            except Exception as exc:
                raise ModelError(f"Cannot read GGUF: {exc}") from exc
            files = [
                {
                    "path": str(part),
                    "size": part.stat().st_size,
                    "mtime_ns": part.stat().st_mtime_ns,
                }
                for part in parts
            ]
            reasons = []
            if not metadata["tokenizer"]:
                reasons.append("This GGUF has no embedded tokenizer.")
            if metadata["tokenizer"] == "gpt2" and not metadata["has_token_merges"]:
                reasons.append("This GGUF is missing its tokenizer merge table.")
            record = {
                "id": model_id,
                "name": checkpoint_name(path),
                "source": str(path),
                "directory": str(path.parent),
                "format": "gguf",
                "gguf_file": str(path),
                "family": config["model_type"],
                "config": config,
                "tensor_count": len(tensors),
                "parameters": sum(t["numel"] for t in tensors),
                "storage_bytes": sum(file["size"] for file in files),
                "dtypes": sorted({t["dtype"] for t in tensors}),
                "layers": sorted(
                    {t["layer"] for t in tensors if t["layer"] is not None}
                ),
                "files": files,
                "inference_ready": not reasons,
                "inference_reasons": reasons,
                "config_hash": config_hash,
                "source_fingerprint": hashlib.sha256(
                    json.dumps(files, sort_keys=True).encode()
                ).hexdigest(),
                "fingerprint_kind": "file size and mtime, not a full content hash",
                "quantization": metadata["quantization"],
                "gguf_metadata": metadata,
                "has_chat_template": metadata["has_chat_template"],
                "inference_backend": "llama.cpp",
                "attention_backend": "native post-softmax callback",
            }
            previous = json.loads(existing["record"]) if existing else {}
            inherited = (
                previous.get("provenance")
                if all(
                    previous.get(key) == record.get(key)
                    for key in ("source_fingerprint", "config_hash")
                )
                else None
            )
            if provenance is not None or inherited:
                record["provenance"] = (
                    provenance if provenance is not None else inherited
                )
            record = describe(record)
            db.execute(
                "INSERT OR REPLACE INTO models VALUES(?,?,?)",
                (model_id, str(path), json.dumps(record)),
            )
            db.execute("DELETE FROM tensors WHERE model_id=?", (model_id,))
            db.executemany(
                "INSERT INTO tensors VALUES(?,?,?,?,?,?,?)",
                [
                    (
                        t["id"],
                        model_id,
                        t["name"],
                        t["component"],
                        t["layer"],
                        t["numel"],
                        json.dumps(t),
                    )
                    for t in tensors
                ],
            )
        return record

    def search(
        self,
        model_id,
        contains="",
        component="",
        layer=None,
        minimum=0,
        sort="name",
        offset=0,
        limit=100,
    ):
        self.model(model_id)
        where, values = (
            ["model_id=?", "instr(lower(name), lower(?))>0", "numel>=?"],
            [model_id, contains, minimum],
        )
        if component:
            where.append("component=?")
            values.append(component)
        if layer is not None:
            where.append("layer=?")
            values.append(layer)
        clause = " AND ".join(where)
        order = "numel DESC, name" if sort == "size" else "name"
        with self.connect() as db:
            totals = db.execute(
                f"SELECT count(*) AS n, coalesce(sum(numel),0) AS elements FROM tensors WHERE {clause}",
                values,
            ).fetchone()
            rows = db.execute(
                f"SELECT record FROM tensors WHERE {clause} ORDER BY {order} LIMIT ? OFFSET ?",
                [*values, limit, offset],
            )
            items = [json.loads(r["record"]) for r in rows]
        return {
            "total": totals["n"],
            "elements": totals["elements"],
            "items": items,
            "offset": offset,
            "limit": limit,
        }

    def check_source(self, tensor):
        path = Path(tensor["file"])
        if not path.is_file():
            raise ModelError("The source file has moved. Reopen the model.")
        stat = path.stat()
        if (
            stat.st_size != tensor["source_size"]
            or stat.st_mtime_ns != tensor["source_mtime_ns"]
        ):
            raise ModelError(
                "The source file changed. Reopen the model before reading it."
            )

    def read(self, tensor, row, col, rows, cols, prefix=None):
        self.check_source(tensor)
        prefix = prefix or []
        shape = tensor["shape"]
        if len(prefix) != max(0, len(shape) - 2) or any(
            i < 0 or i >= n for i, n in zip(prefix, shape[:-2], strict=True)
        ):
            raise ModelError(
                "Specify one valid prefix index for every axis before the final two axes."
            )
        if row < 0 or col < 0 or row >= tensor["rows"] or col >= tensor["cols"]:
            raise ModelError("Coordinates are outside this tensor.")
        end_r, end_c = min(tensor["rows"], row + rows), min(tensor["cols"], col + cols)
        if tensor.get("format") == "gguf":
            from .gguf_reader import read_region

            try:
                return read_region(tensor, row, col, end_r, end_c, prefix)
            except (ValueError, TypeError) as exc:
                raise ModelError(str(exc)) from exc
        with safe_open(tensor["file"], framework="pt", device="cpu") as handle:
            view = handle.get_slice(tensor["name"])
            if not shape:
                data = handle.get_tensor(tensor["name"]).reshape(1, 1)
            elif len(shape) == 1:
                data = view[row:end_r].reshape(-1, 1)
            else:
                data = view[tuple(prefix + [slice(row, end_r), slice(col, end_c)])]
            return data.double().numpy().copy()

    def tile(self, tensor_id, row=0, col=0, rows=16, cols=24, prefix=None):
        t = self.tensor(tensor_id)
        data = self.read(t, row, col, rows, cols, prefix)
        valid = data[np.isfinite(data)].astype(np.float64)
        scale = max(float(np.max(np.abs(valid))), 1e-12) if valid.size else 1
        bins, _ = np.histogram(valid, bins=17, range=(-scale, scale))
        return {
            "tensor_id": tensor_id,
            "row": row,
            "col": col,
            "prefix": prefix or [],
            "rows": data.shape[0],
            "cols": data.shape[1],
            "source_dtype": t["dtype"],
            "values": [[finite(v) for v in r] for r in data],
            "scale": scale,
            "histogram": bins.tolist(),
            "provenance": f"Dequantized {t['dtype']} blocks; original floating-point weights are not recoverable"
            if t.get("quantized")
            else "Exact file values converted to float64 for display",
            "stats": {
                "count": int(data.size),
                "finite": int(valid.size),
                "nonfinite": int(data.size - valid.size),
                "mean": finite(valid.mean()) if valid.size else None,
                "std": finite(valid.std()) if valid.size else None,
                "min": finite(valid.min()) if valid.size else None,
                "max": finite(valid.max()) if valid.size else None,
            },
        }

    def scalar(self, tensor_id, row=0, col=0, prefix=None):
        t = self.tensor(tensor_id)
        value = float(self.read(t, row, col, 1, 1, prefix)[0, 0])
        shape = t["shape"]
        indices = (
            (prefix or []) + [row, col] if len(shape) >= 2 else [row] if shape else []
        )
        flat = int(np.ravel_multi_index(tuple(indices), tuple(shape))) if shape else 0
        if t.get("format") == "gguf":
            from .gguf_reader import scalar_storage

            storage = scalar_storage(t, flat)
            return {
                "value": finite(value),
                "display": str(value),
                "dtype": t["dtype"],
                "indices": indices,
                "stored_bytes_little_endian": storage["block_bytes_hex"]
                if not t["quantized"]
                else None,
                "quantization_block": storage,
                "provenance": f"Dequantized from {t['dtype']} block {storage['block_index']}"
                if t["quantized"]
                else "Exact GGUF scalar",
            }
        import struct

        with open(t["file"], "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            if header_len > 100_000_000:
                raise ModelError("Header too large.")
            header = json.loads(f.read(header_len))
            info = header[t["name"]]
            widths = {
                "F64": 8,
                "F32": 4,
                "BF16": 2,
                "F16": 2,
                "I64": 8,
                "I32": 4,
                "I16": 2,
                "I8": 1,
                "U8": 1,
                "BOOL": 1,
            }
            size = widths.get(t["dtype"])
            raw = None
            if size:
                f.seek(8 + header_len + info["data_offsets"][0] + flat * size)
                encoded = f.read(size)
                raw = encoded.hex()
                formats = {
                    "F64": "d",
                    "F32": "f",
                    "F16": "e",
                    "I64": "q",
                    "I32": "i",
                    "I16": "h",
                    "I8": "b",
                    "U8": "B",
                    "BOOL": "?",
                }
                if t["dtype"] == "BF16":
                    value = struct.unpack("<f", b"\x00\x00" + encoded)[0]
                else:
                    value = struct.unpack("<" + formats[t["dtype"]], encoded)[0]
        return {
            "value": finite(value),
            "display": str(value),
            "dtype": t["dtype"],
            "indices": indices,
            "stored_bytes_little_endian": raw,
            "provenance": "exact coordinate in source file",
        }

    def analyze(self, tensor_id, top_k=10, prefix=None):
        t = self.tensor(tensor_id)
        total = t["rows"] * t["cols"]
        if total > 20_000_000:
            raise ModelError(
                "This slice exceeds the 20M-element scan limit. Inspect a tile or choose a smaller tensor."
            )
        count, nonfinite, sum_, square, abs_sum = 0, 0, 0.0, 0.0, 0.0
        low, high, candidates = math.inf, -math.inf, []
        stride = max(1, 262144 // max(t["cols"], 1))
        for row in range(0, t["rows"], stride):
            data = self.read(
                t, row, 0, min(stride, t["rows"] - row), t["cols"], prefix
            ).astype(np.float64)
            flat = data.ravel()
            mask = np.isfinite(flat)
            valid = flat[mask]
            nonfinite += int(flat.size - valid.size)
            if not valid.size:
                continue
            count += int(valid.size)
            sum_ += float(valid.sum())
            square += float(np.dot(valid, valid))
            abs_sum += float(np.abs(valid).sum())
            low = min(low, float(valid.min()))
            high = max(high, float(valid.max()))
            indices = np.flatnonzero(mask)
            local_k = min(top_k, valid.size)
            chosen = np.argpartition(np.abs(valid), -local_k)[-local_k:]
            for index in chosen:
                pos = int(indices[index])
                candidates.append(
                    {
                        "row": row + pos // t["cols"],
                        "col": pos % t["cols"],
                        "value": float(valid[index]),
                    }
                )
            candidates = sorted(
                candidates, key=lambda x: abs(x["value"]), reverse=True
            )[:top_k]
        mean = sum_ / count if count else None
        return {
            "scope": "entire tensor"
            if len(t["shape"]) <= 2
            else "selected final-two-axis slice",
            "provenance": "exact scan of dequantized stored values"
            if t.get("quantized")
            else "exact scan",
            "elements": total,
            "finite": count,
            "nonfinite": nonfinite,
            "mean": mean,
            "std": math.sqrt(max(0, square / count - mean**2)) if count else None,
            "mean_abs": abs_sum / count if count else None,
            "min": low if count else None,
            "max": high if count else None,
            "top_abs": candidates,
            "prefix": prefix or [],
        }
