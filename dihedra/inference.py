"""One isolated, reusable local model worker; durable sequenced generation events."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import queue
import threading
import time
import uuid

from .config import context_window, generation_defaults

TERMINAL = {"completed", "cancelled", "failed", "interrupted"}


def worker_loop(commands, events, cancelled):
    import gc
    import platform
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .models import normalized_config, transformer_blocks

    torch.set_num_threads(min(8, max(1, __import__("os").cpu_count() or 1)))
    model = tokenizer = None
    loaded = None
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

        hooks = []
        started = time.perf_counter()
        try:
            if request.get("format") == "gguf":
                from .native_gguf import NativeModel

                identity = (
                    request["model_id"],
                    request["fingerprint"],
                    request["capture_attention"],
                    request["device"],
                    request["context_length"],
                    request["attention_context_length"]
                    if request["capture_attention"]
                    else None,
                    request["attention_max_bytes"]
                    if request["capture_attention"]
                    else None,
                )
                emit(
                    "status",
                    status="loading",
                    message=f"Loading quantized GGUF · {request['device']} device selection…",
                )
                model = None
                tokenizer = None
                loaded = None
                layers = []
                result = past = input_ids = mask = logits = None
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
            device = request["device"]
            if device == "metal":
                raise ValueError(
                    "Apple Metal is for GGUF. Choose Apple MPS for Safetensors."
                )
            if device == "auto":
                device = (
                    "cuda"
                    if torch.cuda.is_available()
                    else "mps"
                    if torch.backends.mps.is_available()
                    else "cpu"
                )
            if device == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA is not available in this Python runtime.")
            if device == "mps" and not torch.backends.mps.is_available():
                raise ValueError(
                    "Apple MPS is not available in this Python runtime. Choose CPU."
                )
            identity = (
                request["model_id"],
                request["fingerprint"],
                device,
                json.dumps(request["tokenizer_hashes"], sort_keys=True),
                request["capture_attention"],
            )
            emit(
                "status",
                status="loading",
                message=f"Loading local weights on {device}…",
            )
            if loaded != identity:
                model = None
                tokenizer = None
                loaded = None
                layers = []
                result = past = input_ids = mask = logits = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                tokenizer = AutoTokenizer.from_pretrained(
                    request["directory"], local_files_only=True, trust_remote_code=False
                )
                dtype = torch.float16 if device == "cuda" else torch.float32
                model = AutoModelForCausalLM.from_pretrained(
                    request["directory"],
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    dtype=dtype,
                    **(
                        {"attn_implementation": "eager"}
                        if request["capture_attention"]
                        else {}
                    ),
                )
                model.to(device).eval()
                loaded = identity
            if cancelled.is_set():
                emit("cancelled", message="Stopped after loading.")
                continue
            if request["chat"]:
                if not tokenizer.chat_template:
                    raise ValueError(
                        "The tokenizer has no chat template. Turn off Chat template to run a raw prompt."
                    )
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": request["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                rendered = request["prompt"]
            encoded = tokenizer(rendered, return_tensors="pt")
            input_ids = encoded["input_ids"].to(device)
            mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)
            token_types = encoded.get("token_type_ids")
            if token_types is not None:
                token_types = token_types.to(device)
            prompt_ids = input_ids[0].tolist()
            limit = context_window(model.config.to_dict(), request["context_length"])
            if request["capture_attention"]:
                limit = min(limit, request["attention_context_length"])
            if len(prompt_ids) + request["max_new_tokens"] > limit:
                raise ValueError(
                    f"Prompt plus generation exceeds the {limit}-token context budget."
                )
            layers = transformer_blocks(model)
            config = normalized_config(model.config.to_dict())
            attention_writer = None
            estimated_attention_bytes = None
            if request["capture_attention"]:
                from .attention import AttentionWriter, attention_budget

                estimated_attention_bytes = attention_budget(
                    len(prompt_ids),
                    request["max_new_tokens"],
                    len(layers),
                    config["num_attention_heads"],
                    max_tokens=request["attention_context_length"],
                    max_bytes=request["attention_max_bytes"],
                )
                attention_writer = AttentionWriter(
                    request["attention_directory"],
                    "Transformers eager attention · actual floating-point execution",
                    range(len(layers)),
                    config["num_attention_heads"],
                    max_tokens=request["attention_context_length"],
                    max_bytes=request["attention_max_bytes"],
                )
            captured = {}
            for layer in request["trace_layers"]:
                if layer >= len(layers):
                    raise ValueError(f"Block {layer} does not exist in this model.")

                def hook(module, args, output, index=layer, capture=captured):
                    tensor = (
                        (output[0] if isinstance(output, tuple) else output)[0, -1]
                        .detach()
                        .float()
                    )

                    def number(value):
                        value = float(value.item())
                        return value if math.isfinite(value) else None

                    capture[index] = {
                        "layer": index,
                        "rms": number(tensor.square().mean().sqrt()),
                        "mean": number(tensor.mean()),
                        "min": number(tensor.min()),
                        "max": number(tensor.max()),
                        "width": tensor.numel(),
                        "capture": "block output, last context position",
                    }

                hooks.append(layers[layer].register_forward_hook(hook))
            emit(
                "started",
                status="running",
                prompt_tokens=len(prompt_ids),
                prompt_token_ids=prompt_ids,
                rendered_prompt=rendered,
                manifest={
                    "model_id": request["model_id"],
                    "source_fingerprint": request["fingerprint"],
                    "config_hash": request["config_hash"],
                    "device": device,
                    "dtype": str(next(model.parameters()).dtype),
                    "context_length": limit,
                    "requested_context_length": request["context_length"],
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "python": platform.python_version(),
                    "backend": "transformers",
                    "attention_backend": str(model.config._attn_implementation),
                    "seed": request["seed"],
                    "chat_template": request["chat"],
                    "tokenizer_hashes": request["tokenizer_hashes"],
                    "generation": {
                        k: request[k]
                        for k in ["temperature", "top_p", "max_new_tokens"]
                    },
                    "trace_layers": request["trace_layers"],
                    "attention_capture": bool(attention_writer),
                    "attention_context_length": request["attention_context_length"],
                    "attention_max_bytes": request["attention_max_bytes"],
                    "attention_estimated_bytes": estimated_attention_bytes,
                },
            )
            generator = torch.Generator(device="cpu").manual_seed(request["seed"])
            generated = []
            past = None
            ttft = None
            reason = "length"
            generation_start = time.perf_counter()
            eos = model.generation_config.eos_token_id
            if eos is None:
                eos = tokenizer.eos_token_id
            eos_ids = set(eos if isinstance(eos, list) else [eos])
            with torch.inference_mode():
                for step in range(request["max_new_tokens"]):
                    if cancelled.is_set():
                        reason = "cancelled"
                        break
                    captured.clear()
                    forward = {
                        "input_ids": input_ids,
                        "attention_mask": mask,
                        "use_cache": True,
                        "return_dict": True,
                    }
                    if token_types is not None:
                        forward["token_type_ids"] = token_types[
                            :, -input_ids.shape[1] :
                        ]
                    if past is not None:
                        forward["past_key_values"] = past
                    if attention_writer:
                        forward["output_attentions"] = True
                    result = model(**forward)
                    past = getattr(result, "past_key_values", None)
                    if attention_writer:
                        context = prompt_ids + generated
                        if result.attentions is None or any(
                            a is None for a in result.attentions
                        ):
                            raise ValueError(
                                "The selected attention backend did not return real attention probabilities."
                            )
                        frame = attention_writer.record(
                            step,
                            {
                                i: a[0].detach().float().cpu().numpy()
                                for i, a in enumerate(result.attentions)
                            },
                            context,
                            [
                                tokenizer.decode([i], skip_special_tokens=False)
                                for i in context
                            ],
                            list(
                                range(
                                    len(context) - result.attentions[0].shape[-2],
                                    len(context),
                                )
                            ),
                        )
                        emit("attention", step=step, frame=frame)
                    logits = result.logits[0, -1].float()
                    if not torch.isfinite(logits).all():
                        raise ValueError(
                            "The model produced nonfinite logits. Try CPU / float32."
                        )
                    probabilities = torch.softmax(logits, dim=-1)
                    values, ids = torch.topk(
                        probabilities, min(5, probabilities.shape[-1])
                    )
                    candidates = [
                        {
                            "id": int(i),
                            "text": tokenizer.decode([i], skip_special_tokens=False),
                            "probability": float(v),
                        }
                        for i, v in zip(ids.tolist(), values.tolist(), strict=True)
                    ]
                    if request["temperature"] == 0:
                        next_id = int(torch.argmax(logits).item())
                    else:
                        sampling = torch.softmax(
                            logits / request["temperature"], dim=-1
                        ).cpu()
                        if request["top_p"] < 1:
                            sorted_p, order = torch.sort(sampling, descending=True)
                            remove = sorted_p.cumsum(-1) - sorted_p >= request["top_p"]
                            sorted_p[remove] = 0
                            sorted_p /= sorted_p.sum()
                            next_id = int(
                                order[
                                    torch.multinomial(sorted_p, 1, generator=generator)
                                ].item()
                            )
                        else:
                            next_id = int(
                                torch.multinomial(
                                    sampling, 1, generator=generator
                                ).item()
                            )
                    if ttft is None:
                        ttft = time.perf_counter() - generation_start
                    generated.append(next_id)
                    emit(
                        "token",
                        position=step,
                        token_id=next_id,
                        token=tokenizer.decode([next_id], skip_special_tokens=False),
                        response=tokenizer.decode(generated, skip_special_tokens=True),
                        phase="prefill" if step == 0 else "decode",
                        context_position=len(prompt_ids) + step - 1,
                        candidates=candidates,
                        other_probability=max(
                            0.0, 1 - sum(v["probability"] for v in candidates)
                        ),
                        probability_kind="raw model softmax, before temperature and top-p",
                        activations=list(captured.values()),
                        elapsed_seconds=time.perf_counter() - generation_start,
                    )
                    if next_id in eos_ids:
                        reason = "eos"
                        break
                    input_ids = torch.tensor(
                        [[next_id]] if past is not None else [prompt_ids + generated],
                        dtype=torch.long,
                        device=device,
                    )
                    if token_types is not None:
                        token_types = torch.cat(
                            [token_types, token_types[:, -1:]], dim=1
                        )
                    mask = torch.cat(
                        [mask, torch.ones((1, 1), device=device, dtype=mask.dtype)],
                        dim=1,
                    )
            elapsed = time.perf_counter() - generation_start
            emit(
                "cancelled" if reason == "cancelled" else "completed",
                status="cancelled" if reason == "cancelled" else "completed",
                response=tokenizer.decode(generated, skip_special_tokens=True),
                output_token_ids=generated,
                finish_reason=reason,
                metrics={
                    "prompt_tokens": len(prompt_ids),
                    "output_tokens": len(generated),
                    "generation_seconds": elapsed,
                    "first_token_seconds": ttft,
                    "tokens_per_second": len(generated) / elapsed if elapsed else 0,
                    "total_seconds_including_load": time.perf_counter() - started,
                },
            )
        except Exception as exc:
            emit("failed", status="failed", message=f"{type(exc).__name__}: {exc}")
            model = None
            tokenizer = None
            loaded = None
            if native is not None:
                native.close()
                native = None
                native_identity = None
            gc.collect()
        finally:
            for hook in hooks:
                hook.remove()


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
