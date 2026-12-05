"""One isolated, reusable local model worker; durable sequenced generation events."""

from __future__ import annotations

import json
import multiprocessing as mp
import queue
import threading
import time
import uuid

from .config import generation_defaults
from .quantization import FORMATS

TERMINAL = {"completed", "cancelled", "failed", "interrupted"}


def gguf_identity(request):
    """Everything that must match for the warm GGUF context to serve the next run."""
    return (
        request["model_id"],
        request["fingerprint"],
        request["capture_attention"],
        request["device"],
        request["context_length"],
        request["attention_context_length"] if request["capture_attention"] else None,
        request["attention_max_bytes"] if request["capture_attention"] else None,
    )


def worker_loop(commands, events, cancelled):
    """Serve runs one at a time, keeping at most one model warm between them."""
    import gc
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)

    import torch

    from .transformers_model import TransformersModel, model_identity, resolve_device

    torch.set_num_threads(min(8, max(1, __import__("os").cpu_count() or 1)))
    torch_model = None
    native = None
    native_identity = None
    while True:
        request = commands.get()
        if request is None:
            if native is not None:
                native.close()
            return
        rid = request["id"]

        def emit(kind, run_id=rid, **fields):
            events.put({"run_id": run_id, "type": kind, **fields})

        started = time.perf_counter()
        try:
            if request.get("format") == "gguf":
                from .native_gguf import NativeModel

                identity = gguf_identity(request)
                emit(
                    "status",
                    status="loading",
                    message=f"Loading quantized GGUF · {request['device']} device selection…",
                )
                torch_model = None
                gc.collect()
                if native is None or native_identity != identity:
                    if native is not None:
                        native.close()
                        native = None
                        native_identity = None
                    native = NativeModel(request)
                    native_identity = identity
                if cancelled.is_set():
                    emit("cancelled", message="Stopped after loading.")
                    continue
                native.run(request, emit, cancelled, started_at=started)
                continue
            if native is not None:
                native.close()
                native = None
                native_identity = None
                gc.collect()
            device = resolve_device(request["device"])
            identity = model_identity(request, device)
            emit(
                "status",
                status="loading",
                message=f"Loading local weights on {device}…",
            )
            if torch_model is None or torch_model.identity != identity:
                # Release the previous model before loading the next one.
                torch_model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                torch_model = TransformersModel(request, device)
            if cancelled.is_set():
                emit("cancelled", message="Stopped after loading.")
                continue
            torch_model.run(request, emit, cancelled, started_at=started)
        except Exception as exc:
            emit("failed", status="failed", message=f"{type(exc).__name__}: {exc}")
            torch_model = None
            if native is not None:
                native.close()
                native = None
                native_identity = None
            gc.collect()


class InferenceManager:
    def __init__(self, catalog):
        self.catalog = catalog
        self.defaults = generation_defaults()
        self.lock = threading.RLock()
        self.active = None
        self.closed = False
        self.ctx = mp.get_context("spawn")
        self.process = None
        with catalog.connect() as db:
            for row in db.execute(
                "SELECT id,record FROM runs WHERE status NOT IN ('completed','cancelled','failed','interrupted')"
            ):
                record = json.loads(row["record"])
                record["status"] = "interrupted"
                record["error"] = "The app restarted before this run finished."
                db.execute(
                    "UPDATE runs SET status=?,record=? WHERE id=?",
                    ("interrupted", json.dumps(record), row["id"]),
                )

    def start_worker(self):
        self.commands = self.ctx.Queue()
        self.events = self.ctx.Queue()
        self.cancelled = self.ctx.Event()
        self.process = self.ctx.Process(
            target=worker_loop,
            args=(self.commands, self.events, self.cancelled),
            daemon=True,
        )
        self.process.start()
        self.listener = threading.Thread(
            target=self.listen, args=(self.process, self.events), daemon=True
        )
        self.listener.start()

    def get(self, rid):
        with self.catalog.connect() as db:
            row = db.execute("SELECT record FROM runs WHERE id=?", (rid,)).fetchone()
        if not row:
            raise KeyError("Run not found")
        return json.loads(row["record"])

    def list(self):
        with self.catalog.connect() as db:
            return [
                json.loads(r["record"])
                for r in db.execute(
                    "SELECT record FROM runs ORDER BY rowid DESC LIMIT 50"
                )
            ]

    def append(self, event):
        rid = event["run_id"]
        with self.lock, self.catalog.connect() as db:
            row = db.execute("SELECT record FROM runs WHERE id=?", (rid,)).fetchone()
            if not row:
                return
            run = json.loads(row["record"])
            seq = db.execute(
                "SELECT coalesce(max(seq),0)+1 FROM events WHERE run_id=?", (rid,)
            ).fetchone()[0]
            event["seq"] = seq
            if event["type"] == "status":
                run["status"] = event["status"]
            elif event["type"] == "started":
                run["status"] = "running"
                run["manifest"] = event["manifest"]
            elif event["type"] == "token":
                run["response"] = event["response"]
            elif event["type"] in TERMINAL:
                run["status"] = event["type"]
                run["finished_at"] = time.time()
                for key in ["response", "metrics", "output_token_ids", "finish_reason"]:
                    if key in event:
                        run[key] = event[key]
                if event.get("message"):
                    run["error"] = event["message"]
                if self.active == rid:
                    self.active = None
            db.execute(
                "INSERT INTO events VALUES(?,?,?)",
                (rid, seq, json.dumps(event, allow_nan=False)),
            )
            db.execute(
                "UPDATE runs SET status=?,record=? WHERE id=?",
                (run["status"], json.dumps(run), rid),
            )

    def listen(self, process, events):
        while not self.closed:
            try:
                self.append(events.get(timeout=0.3))
            except queue.Empty:
                if not process.is_alive():
                    with self.lock:
                        if self.process is process and self.active:
                            self.append(
                                {
                                    "run_id": self.active,
                                    "type": "failed",
                                    "message": "Inference worker exited. The next run will start a new worker.",
                                }
                            )
                    return

    def submit(self, model, settings):
        import hashlib
        from pathlib import Path

        if not model["inference_ready"]:
            raise ValueError(" ".join(model["inference_reasons"]))
        settings = dict(settings)
        for name, default in self.defaults.items():
            if settings.get(name) is None:
                settings[name] = default
            value = settings[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        capabilities = model["capabilities"]
        if settings["capture_attention"] and not capabilities["attention"]:
            raise ValueError(capabilities["attention_reason"])
        if settings["trace_layers"] and not capabilities["activations"]:
            raise ValueError(capabilities["activations_reason"])
        if settings.get("capture_lens") and not capabilities["lens"]:
            raise ValueError(capabilities["lens_reason"])
        if settings.get("compare_quantized"):
            if settings["compare_quantized"] not in FORMATS:
                raise ValueError("Choose one of the listed quantization formats.")
            if model.get("format") == "gguf":
                raise ValueError(
                    "Comparing with a quantized copy rounds a Safetensors model's "
                    "weights in memory. Open the Safetensors original to use it."
                )

        if model.get("format") != "gguf" and (
            hashlib.sha256(
                (Path(model["directory"]) / "config.json").read_bytes()
            ).hexdigest()
            != model["config_hash"]
        ):
            raise ValueError(
                "The model configuration changed. Reopen this model before running inference."
            )
        for file in model["files"]:
            stat = Path(file["path"]).stat()
            if stat.st_size != file["size"] or stat.st_mtime_ns != file["mtime_ns"]:
                raise ValueError(
                    "Model files changed. Reopen this model before running inference."
                )
        with self.lock:
            if self.active:
                raise RuntimeError(
                    "A run is already active. Stop it or wait for completion."
                )
            if not self.process or not self.process.is_alive():
                self.start_worker()
            rid = uuid.uuid4().hex
            run = {
                "id": rid,
                "model_id": model["id"],
                "model_name": model["name"],
                "status": "queued",
                "created_at": time.time(),
                "response": "",
                "settings": settings,
                "prompt": settings["prompt"],
            }
            hashes = {}
            directory = Path(model["directory"])
            tokenizer_files = {
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "special_tokens_map.json",
                "spiece.model",
                "merges.txt",
                "vocab.json",
                "vocab.txt",
            }
            tokenizer_files.update(
                p.name
                for pattern in ("tokenizer*.model", "*.tiktoken")
                for p in directory.glob(pattern)
            )
            for name in sorted(tokenizer_files):
                p = Path(model["directory"]) / name
                if p.is_file():
                    hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
            with self.catalog.connect() as db:
                db.execute(
                    "INSERT INTO runs VALUES(?,?,?)", (rid, "queued", json.dumps(run))
                )
            self.active = rid
            self.cancelled.clear()
            self.commands.put(
                {
                    "format": model.get("format", "safetensors"),
                    "gguf_file": model.get("gguf_file"),
                    "quantization": model.get("quantization", "floating point"),
                    "model_config": model["config"],
                    "attention_directory": str(
                        self.catalog.data_dir / "runs" / rid / "attention"
                    ),
                    "id": rid,
                    "model_id": model["id"],
                    "directory": model["directory"],
                    "fingerprint": model["source_fingerprint"],
                    "config_hash": model["config_hash"],
                    "tokenizer_hashes": hashes,
                    **settings,
                }
            )
            return run

    def cancel(self, rid):
        with self.lock:
            run = self.get(rid)
            if run["status"] in TERMINAL:
                return run
            if self.active != rid:
                raise ValueError("This run is not active.")
            self.cancelled.set()
            self.append(
                {
                    "run_id": rid,
                    "type": "status",
                    "status": "cancelling",
                    "message": "Stopping after the current load or forward pass.",
                }
            )
            return self.get(rid)

    def event_rows(self, rid, after=0):
        with self.catalog.connect() as db:
            return [
                json.loads(r["payload"])
                for r in db.execute(
                    "SELECT payload FROM events WHERE run_id=? AND seq>? ORDER BY seq LIMIT 512",
                    (rid, after),
                )
            ]

    def close(self):
        if self.process:
            self.cancelled.set()
            self.commands.put(None)
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
        self.closed = True
