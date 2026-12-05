"""Pinned llama.cpp adapter with native CPU/Metal post-softmax attention capture.

The Python binding doesn't expose device-list / eval-callback constructor arguments.
Only its parameter factories are scoped during construction in the isolated worker.
The tensor ABI prefix is verified against llama-cpp-python 0.3.38's ggml.h.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import math
import os
import re
import time
from contextlib import contextmanager

import numpy as np

from .attention import AttentionWriter, attention_budget, capture_limits
from .config import context_window, generation_defaults
from .native_runtime import backend_library, device_info, metal_device


class TensorPrefix(C.Structure):
    _fields_ = [
        ("type", C.c_int),
        ("buffer", C.c_void_p),
        ("ne", C.c_int64 * 4),
        ("nb", C.c_size_t * 4),
    ]


class NativeAttention:
    def __init__(self, layers, heads, *, max_tokens=None, max_bytes=None):
        import llama_cpp

        if llama_cpp.__version__ != "0.3.38":
            raise ValueError(
                "Native attention requires the pinned llama-cpp-python 0.3.38 ABI."
            )
        self.max_tokens, self.max_bytes = capture_limits(max_tokens, max_bytes)
        self.max_context = self.max_tokens
        self.frame_bytes = 0
        self.library = backend_library()
        self.layers = set(layers)
        self.heads = heads
        self.arrays = {}
        self.tensor_devices = {}
        self.error = None
        self.keys = 0
        self.queries = 0
        self.callback = llama_cpp.ggml_backend_sched_eval_callback(self.evaluate)

    def begin(self, keys, queries):
        if not 0 < queries <= keys <= self.max_tokens:
            raise ValueError(
                "Native attention exceeds its configured capture token budget."
            )
        self.frame_bytes = 0
        self.keys = keys
        self.queries = queries
        self.arrays = {}
        self.tensor_devices = {}
        self.error = None

    def evaluate(self, pointer, ask, userdata):
        try:
            name = self.library.ggml_get_name(pointer).decode()
            match = re.fullmatch(r"kq_soft_max-(\d+)", name)
            selected = (
                match is not None and int(match[1]) in self.layers and self.keys > 0
            )
            if ask:
                return selected
            if not selected:
                return True
            tensor = C.cast(pointer, C.POINTER(TensorPrefix)).contents
            shape = tuple(tensor.ne)
            stride = tuple(tensor.nb)
            size = self.library.ggml_nbytes(pointer)
            if (
                tensor.type != 0
                or shape[3] != 1
                or shape[2] != self.heads
                or shape[1] != self.queries
                or not self.keys <= shape[0] <= self.max_context
            ):
                raise ValueError(f"Unsupported native attention layout {shape}.")
            if (
                stride[:3] != (4, shape[0] * 4, shape[0] * shape[1] * 4)
                or size != np.prod(shape) * 4
            ):
                raise ValueError(
                    "Native attention is not a bounded contiguous float32 tensor."
                )
            if size > self.max_bytes:
                raise ValueError(
                    f"Native attention buffer needs {size / 1024**2:.2f} MiB, exceeding the {self.max_bytes / 1024**2:g} MiB capture budget."
                )
            retained_bytes = self.heads * self.queries * self.keys * 4
            if self.frame_bytes + retained_bytes > self.max_bytes:
                raise ValueError(
                    "Native attention tensors exceed the configured capture array budget."
                )
            buffer = np.empty(size // 4, dtype=np.float32)
            self.library.ggml_backend_tensor_get(
                pointer, C.c_void_p(buffer.ctypes.data), 0, size
            )
            self.arrays[int(match[1])] = buffer.reshape(shape[::-1])[
                0, :, :, : self.keys
            ].copy()
            self.frame_bytes += retained_bytes
            buft = self.library.ggml_backend_buffer_get_type(tensor.buffer)
            device = self.library.ggml_backend_buft_get_device(buft)
            buffer_name = self.library.ggml_backend_buft_name(buft).decode()
            self.tensor_devices[str(int(match[1]))] = {
                **(
                    device_info(device)
                    if device
                    else {"name": buffer_name, "backend": buffer_name}
                ),
                "buffer": buffer_name,
            }
            return True
        except Exception as exc:
            self.error = str(exc)
            return False  # Never propagate a Python exception across the C callback.


@contextmanager
def native_parameters(callback, device=None):
    from llama_cpp import llama_cpp as api

    original_model = api.llama_model_default_params
    original_context = api.llama_context_default_params
    # CPU needs an explicit empty device list; n_gpu_layers=0 isn't sufficient.
    devices = (C.c_void_p * 2)(device, None) if device else (C.c_void_p * 1)(None)

    def model_parameters():
        params = original_model()
        params.devices = C.cast(devices, C.c_void_p)
        return params

    def context_parameters():
        params = original_context()
        if callback is not None:
            params.cb_eval = callback
        return params

    api.llama_model_default_params = model_parameters
    api.llama_context_default_params = context_parameters
    try:
        yield devices
    finally:
        api.llama_model_default_params = original_model
        api.llama_context_default_params = original_context


def unloadable(exc, family):
    """llama.cpp only reports that loading failed; say what that most often means."""
    if "Failed to load model" not in str(exc):
        return exc
    return ValueError(
        f"llama.cpp could not load this file. Its architecture ('{family}') or file "
        "layout is most likely newer than the llama.cpp bundled with Dihedra "
        "(llama-cpp-python 0.3.38). Its weights can still be explored."
    )


class NativeModel:
    def __init__(self, request):
        import llama_cpp
        from llama_cpp import Llama

        if llama_cpp.__version__ != "0.3.38":
            raise ValueError(
                "GGUF inference requires the pinned llama-cpp-python 0.3.38 adapter."
            )
        requested = request["device"]
        if requested not in ("auto", "cpu", "metal"):
            raise ValueError(
                "GGUF supports Automatic, Apple Metal or CPU. MPS/CUDA require Safetensors."
            )
        self.fallback_reason = None
        pointer = None
        if requested != "cpu":
            try:
                pointer = metal_device()
            except (OSError, ValueError, AttributeError) as exc:
                self.fallback_reason = f"Metal initialization failed: {exc}"
            if not pointer:
                self.fallback_reason = self.fallback_reason or (
                    "No usable Metal device in this llama.cpp runtime."
                )
                if requested == "metal":
                    raise ValueError(self.fallback_reason + " Choose CPU or Automatic.")
        config = request["model_config"]
        self.context_length = context_window(
            config,
            request.get("context_length") or generation_defaults()["context_length"],
        )
        self.max_context = self.context_length
        self.attention_tokens, self.attention_bytes = capture_limits(
            request.get("attention_context_length"), request.get("attention_max_bytes")
        )
        self.capture_context = min(self.max_context, self.attention_tokens)
        self.layers = list(range(int(config.get("num_hidden_layers") or 0)))
        self.heads = int(config.get("num_attention_heads") or 0)
        self.capture = (
            NativeAttention(
                self.layers,
                self.heads,
                max_tokens=self.capture_context,
                max_bytes=self.attention_bytes,
            )
            if request["capture_attention"]
            else None
        )

        capture_batch = max(
            1,
            min(
                self.capture_context,
                math.isqrt(
                    self.attention_bytes // max(1, len(self.layers) * self.heads * 4)
                ),
            ),
        )

        def load(device):
            with native_parameters(
                self.capture.callback if self.capture else None, device
            ) as devices:
                self.devices = devices
                return Llama(
                    request["gguf_file"],
                    n_ctx=self.capture_context if self.capture else self.max_context,
                    n_batch=capture_batch if self.capture else 128,
                    n_ubatch=capture_batch if self.capture else 128,
                    n_threads=min(8, os.cpu_count() or 1),
                    n_threads_batch=min(8, os.cpu_count() or 1),
                    n_gpu_layers=-1 if device else 0,
                    offload_kqv=bool(device),
                    op_offload=bool(device),
                    # Keep post-softmax tensors observable on both backends.
                    flash_attn=False,
                    verbose=False,
                )

        family = config.get("model_type")
        try:
            self.model = load(pointer)
        except (ValueError, RuntimeError) as exc:
            if requested != "auto" or not pointer:
                raise unloadable(exc, family) from exc
            self.fallback_reason = (
                f"Metal model/context loading failed: {exc}. Using CPU."
            )
            pointer = None
            try:
                self.model = load(None)
            except ValueError as failed:
                raise unloadable(failed, family) from failed
        if self.capture:
            self.capture.max_context = self.model.n_ctx()
        self.device = "metal" if pointer else "cpu"
        self.hardware = (
            device_info(pointer) if pointer else {"name": "CPU", "backend": "CPU"}
        )
        self.version = llama_cpp.__version__

    def close(self):
        self.model.close()

    def label(self, token):
        return self.model.detokenize([token], special=True).decode(
            "utf-8", errors="replace"
        )

    def run(self, request, emit, cancelled, started_at=None):
        from llama_cpp import llama_cpp as api
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        model = self.model
        model.reset()
        rendered = request["prompt"]
        template = model.metadata.get("tokenizer.chat_template")
        if request["chat"]:
            if not template:
                raise ValueError(
                    "This GGUF has no chat template. Turn off Chat template to use a raw prompt."
                )
            rendered = Jinja2ChatFormatter(
                template,
                eos_token=self.label(model.token_eos()),
                bos_token=self.label(model.token_bos())
                if model.token_bos() >= 0
                else "",
            )(messages=[{"role": "user", "content": request["prompt"]}]).prompt
        prompt_ids = model.tokenize(rendered.encode(), add_bos=False, special=True)
        if not prompt_ids:
            raise ValueError("The prompt produced no tokens.")
        if len(prompt_ids) + request["max_new_tokens"] > self.max_context:
            raise ValueError(
                f"Prompt plus generation exceeds the {self.max_context}-token model context budget."
            )
        writer = None
        estimated_attention_bytes = None
        if self.capture:
            estimated_attention_bytes = attention_budget(
                len(prompt_ids),
                request["max_new_tokens"],
                len(self.layers),
                self.heads,
                max_tokens=self.attention_tokens,
                max_bytes=self.attention_bytes,
            )
            writer = AttentionWriter(
                request["attention_directory"],
                f"llama.cpp native quantized execution · {self.hardware.get('description', self.hardware['name'])} · {self.device.upper()} · post-softmax callback",
                self.layers,
                self.heads,
                max_tokens=self.attention_tokens,
                max_bytes=self.attention_bytes,
            )
        manifest = {
            "model_id": request["model_id"],
            "backend": "llama.cpp",
            "llama_cpp_python": self.version,
            "numpy": np.__version__,
            "sampling_backend": "NumPy PCG64",
            "source_fingerprint": request["fingerprint"],
            "config_hash": request["config_hash"],
            "device": self.device,
            "requested_device": request["device"],
            "hardware": self.hardware,
            "fallback_reason": self.fallback_reason,
            "gpu_layers_requested": "all" if self.device == "metal" else 0,
            "offload_kqv": self.device == "metal",
            "op_offload": self.device == "metal",
            "flash_attention": False,
            "dtype": request["quantization"],
            "context_length": self.capture_context
            if self.capture
            else self.max_context,
            "requested_context_length": request["context_length"],
            "attention_backend": "native unfused softmax",
            "attention_capture": bool(writer),
            "attention_context_length": self.attention_tokens,
            "attention_max_bytes": self.attention_bytes,
            "attention_estimated_bytes": estimated_attention_bytes,
            "activation_capture": False,
            "seed": request["seed"],
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest()
            if template
            else None,
            "generation": {
                k: request[k] for k in ["temperature", "top_p", "max_new_tokens"]
            },
            "kv_cache": "llama.cpp F16 default",
            "capture_layers": self.layers if writer else [],
        }
        emit(
            "started",
            status="running",
            prompt_tokens=len(prompt_ids),
            prompt_token_ids=prompt_ids,
            rendered_prompt=rendered,
            manifest=manifest,
        )
        start = time.perf_counter()
        ttft = None
        generated = []
        reason = "length"
        rng = np.random.default_rng(request["seed"])
        for step in range(request["max_new_tokens"]):
            if cancelled.is_set():
                reason = "cancelled"
                break
            context = prompt_ids + generated
            batch = prompt_ids if step == 0 else [generated[-1]]
            if self.capture:
                self.capture.begin(len(context), len(batch))
            model.eval(batch)
            if self.capture:
                if self.capture.error:
                    raise ValueError(self.capture.error)
                if set(self.capture.arrays) != set(self.layers):
                    raise ValueError(
                        "Native attention callback did not capture every requested block."
                    )
                frame = writer.record(
                    step,
                    self.capture.arrays,
                    context,
                    [self.label(i) for i in context],
                    list(range(len(context))) if step == 0 else [len(context) - 1],
                    tensor_devices=self.capture.tensor_devices,
                )
                # Arrays are durable now; keep the warm model without retaining
                # a potentially large CPU capture until the next decode/run.
                self.capture.arrays.clear()
                emit("attention", step=step, frame=frame)
            logits = (
                np.ctypeslib.as_array(model._ctx.get_logits(), shape=(model.n_vocab(),))
                .astype(np.float64)
                .copy()
            )
            if not np.isfinite(logits).all():
                raise ValueError("The GGUF runtime produced nonfinite logits.")
            probabilities = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
            top = np.argsort(probabilities)[-5:][::-1]
            candidates = [
                {
                    "id": int(i),
                    "text": self.label(int(i)),
                    "probability": float(probabilities[i]),
                }
                for i in top
            ]
            if request["temperature"] == 0:
                next_id = int(logits.argmax())
            else:
                sampling = np.exp((logits - logits.max()) / request["temperature"])
                sampling /= sampling.sum()
                order = np.argsort(sampling)[::-1]
                sorted_p = sampling[order]
                sorted_p[np.cumsum(sorted_p) - sorted_p >= request["top_p"]] = 0
                sorted_p /= sorted_p.sum()
                next_id = int(rng.choice(order, p=sorted_p))
            if ttft is None:
                ttft = time.perf_counter() - start
            generated.append(next_id)
            special = bool(api.llama_vocab_is_eog(model._model.vocab, next_id))
            visible = [
                i
                for i in generated
                if not api.llama_vocab_is_eog(model._model.vocab, i)
            ]
            response = model.detokenize(visible).decode("utf-8", errors="replace")
            emit(
                "token",
                position=step,
                token_id=next_id,
                token=self.label(next_id),
                response=response,
                phase="prefill" if step == 0 else "decode",
                context_position=len(context) - 1,
                candidates=candidates,
                other_probability=max(
                    0.0, 1 - sum(c["probability"] for c in candidates)
                ),
                probability_kind="raw model softmax, before temperature and top-p",
                activations=[],
                elapsed_seconds=time.perf_counter() - start,
            )
            if special:
                reason = "eos"
                break
        elapsed = time.perf_counter() - start
        visible = [
            i for i in generated if not api.llama_vocab_is_eog(model._model.vocab, i)
        ]
        emit(
            "cancelled" if reason == "cancelled" else "completed",
            status="cancelled" if reason == "cancelled" else "completed",
            response=model.detokenize(visible).decode("utf-8", errors="replace"),
            output_token_ids=generated,
            finish_reason=reason,
            metrics={
                "prompt_tokens": len(prompt_ids),
                "output_tokens": len(generated),
                "generation_seconds": elapsed,
                "first_token_seconds": ttft,
                "tokens_per_second": len(generated) / elapsed if elapsed else 0,
                "total_seconds_including_load": time.perf_counter() - started_at
                if started_at is not None
                else elapsed,
            },
        )


# Compatibility for callers using the original Qwen adapter name.
NativeQwen = NativeModel
