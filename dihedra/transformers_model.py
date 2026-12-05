"""Transformers adapter: load a local Safetensors checkpoint and run traced generation."""

from __future__ import annotations

import json
import math
import platform
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .attention import AttentionWriter, attention_budget
from .config import context_window
from .drift import compare
from .lens import METHOD as LENS_METHOD
from .lens import LensCapture
from .models import normalized_config, transformer_blocks


def resolve_device(requested):
    """Map the requested device to one this PyTorch runtime can actually use."""
    device = requested
    if device == "metal":
        raise ValueError("Apple Metal is for GGUF. Choose Apple MPS for Safetensors.")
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
    return device


def model_identity(request, device):
    """Everything that must match for the warm model to serve the next run."""
    return (
        request["model_id"],
        request["fingerprint"],
        device,
        json.dumps(request["tokenizer_hashes"], sort_keys=True),
        request["capture_attention"],
    )


def render_prompt(tokenizer, request):
    """Apply the tokenizer's chat template, or pass a raw prompt through unchanged."""
    if request["chat"]:
        if not tokenizer.chat_template:
            raise ValueError(
                "The tokenizer has no chat template. Turn off Chat template to run a raw prompt."
            )
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": request["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return request["prompt"]


def activation_hook(index, capture):
    """Forward hook that summarizes a block's output at the last context position."""

    def hook(module, args, output):
        tensor = (
            (output[0] if isinstance(output, (tuple, list)) else output)[0, -1]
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

    return hook


# Layer kinds that keep a running state instead of attending over earlier tokens,
# and so return no attention map.
NO_ATTENTION_MAP = {"linear_attention", "conv", "moe", "mlp"}


def attention_blocks(model, count):
    """Indices of the blocks that return an attention map.

    Hybrid architectures (Qwen 3.5, Qwen 4) mix in blocks that have none. The model's
    configuration lists each block's kind; record_attention checks the result against
    what the forward pass returns.
    """
    kinds = getattr(model.config.get_text_config(decoder=True), "layer_types", None)
    if not kinds or len(kinds) != count:
        return list(range(count))
    return [index for index, kind in enumerate(kinds) if kind not in NO_ATTENTION_MAP]


def open_attention_writer(request, prompt_tokens, layers, heads):
    """Reject an over-budget capture before any forward pass, then open the writer."""
    if not layers:
        raise ValueError(
            "None of this model's blocks returns attention. Turn off Capture attention."
        )
    estimated = attention_budget(
        prompt_tokens,
        request["max_new_tokens"],
        len(layers),
        heads,
        max_tokens=request["attention_context_length"],
        max_bytes=request["attention_max_bytes"],
    )
    writer = AttentionWriter(
        request["attention_directory"],
        "Transformers eager attention · actual floating-point execution",
        layers,
        heads,
        max_tokens=request["attention_context_length"],
        max_bytes=request["attention_max_bytes"],
    )
    return writer, estimated


def record_attention(writer, result, step, context, tokenizer):
    """Persist this forward pass's per-head attention and return its frame record."""
    if result.attentions is None or any(a is None for a in result.attentions):
        raise ValueError(
            "The selected attention backend did not return real attention probabilities."
        )
    if len(result.attentions) != len(writer.layers):
        raise ValueError(
            f"This model returned attention for {len(result.attentions)} blocks where "
            f"{len(writer.layers)} were expected, so the maps cannot be matched to their "
            "blocks. Turn off Capture attention."
        )
    return writer.record(
        step,
        {
            layer: a[0].detach().float().cpu().numpy()
            for layer, a in zip(writer.layers, result.attentions, strict=True)
        },
        context,
        [tokenizer.decode([i], skip_special_tokens=False) for i in context],
        list(
            range(
                len(context) - result.attentions[0].shape[-2],
                len(context),
            )
        ),
    )


def top_candidates(logits, tokenizer):
    """The five most likely next tokens under the raw model distribution."""
    probabilities = torch.softmax(logits, dim=-1)
    values, ids = torch.topk(probabilities, min(5, probabilities.shape[-1]))
    return [
        {
            "id": int(i),
            "text": tokenizer.decode([i], skip_special_tokens=False),
            "probability": float(v),
        }
        for i, v in zip(ids.tolist(), values.tolist(), strict=True)
    ]


def sample(logits, temperature, top_p, generator):
    """Greedy at temperature 0; otherwise temperature sampling with nucleus top-p."""
    if temperature == 0:
        return int(torch.argmax(logits).item())
    sampling = torch.softmax(logits / temperature, dim=-1).cpu()
    if top_p >= 1:
        return int(torch.multinomial(sampling, 1, generator=generator).item())
    sorted_p, order = torch.sort(sampling, descending=True)
    remove = sorted_p.cumsum(-1) - sorted_p >= top_p
    sorted_p[remove] = 0
    sorted_p /= sorted_p.sum()
    return int(order[torch.multinomial(sorted_p, 1, generator=generator)].item())


class TransformersModel:
    """A loaded checkpoint that stays warm between runs. Mirrors NativeModel's shape."""

    def __init__(self, request, device):
        self.device = device
        self.identity = model_identity(request, device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            request["directory"], local_files_only=True, trust_remote_code=False
        )
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            request["directory"],
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            # Transformers 5 otherwise fetches compiled kernels from the Hub while loading.
            # Nothing is downloaded or run here beyond what the download manager verified.
            use_kernels=False,
            dtype=dtype,
            **(
                {"attn_implementation": "eager"} if request["capture_attention"] else {}
            ),
        )
        self.model.to(device).eval()

    def manifest(
        self, request, limit, attention_writer, estimated_attention_bytes, lens
    ):
        """Execution record saved with the run: versions, device, budgets and settings."""
        return {
            "model_id": request["model_id"],
            "source_fingerprint": request["fingerprint"],
            "config_hash": request["config_hash"],
            "device": self.device,
            "dtype": str(next(self.model.parameters()).dtype),
            "context_length": limit,
            "requested_context_length": request["context_length"],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "backend": "transformers",
            "attention_backend": str(self.model.config._attn_implementation),
            "seed": request["seed"],
            "chat_template": request["chat"],
            "tokenizer_hashes": request["tokenizer_hashes"],
            "generation": {
                k: request[k] for k in ["temperature", "top_p", "max_new_tokens"]
            },
            "trace_layers": request["trace_layers"],
            "attention_capture": bool(attention_writer),
            "attention_context_length": request["attention_context_length"],
            "attention_max_bytes": request["attention_max_bytes"],
            "attention_estimated_bytes": estimated_attention_bytes,
            "lens_capture": bool(lens),
            "lens_method": LENS_METHOD if lens else None,
        }

    def run(self, request, emit, cancelled, started_at):
        """Generate token by token, emitting started, attention, token and final events."""
        model, tokenizer, device = self.model, self.tokenizer, self.device
        hooks = []
        lens = None
        try:
            rendered = render_prompt(tokenizer, request)
            encoded = tokenizer(rendered, return_tensors="pt")
            input_ids = encoded["input_ids"].to(device)
            mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)
            token_types = encoded.get("token_type_ids")
            if token_types is not None:
                token_types = token_types.to(device)
            prompt_ids = input_ids[0].tolist()
            config = normalized_config(model.config.to_dict())
            limit = context_window(config, request["context_length"])
            if request["capture_attention"]:
                limit = min(limit, request["attention_context_length"])
            if len(prompt_ids) + request["max_new_tokens"] > limit:
                raise ValueError(
                    f"Prompt plus generation exceeds the {limit}-token context budget."
                )
            layers = transformer_blocks(model)
            attention_writer = None
            estimated_attention_bytes = None
            if request["capture_attention"]:
                attention_writer, estimated_attention_bytes = open_attention_writer(
                    request,
                    len(prompt_ids),
                    attention_blocks(model, len(layers)),
                    config["num_attention_heads"],
                )
            captured = {}
            for layer in request["trace_layers"]:
                if layer >= len(layers):
                    raise ValueError(f"Block {layer} does not exist in this model.")
                hooks.append(
                    layers[layer].register_forward_hook(
                        activation_hook(layer, captured)
                    )
                )
            if request.get("capture_lens"):
                lens = LensCapture(model, layers)
            emit(
                "started",
                status="running",
                prompt_tokens=len(prompt_ids),
                prompt_token_ids=prompt_ids,
                rendered_prompt=rendered,
                manifest=self.manifest(
                    request, limit, attention_writer, estimated_attention_bytes, lens
                ),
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
                    extra = (
                        {} if token_types is None else {"token_type_ids": token_types}
                    )
                    if past is None:
                        # The prompt, or everything so far for a model that keeps no cache.
                        forward = {
                            "input_ids": input_ids,
                            "attention_mask": mask,
                            "use_cache": True,
                            **extra,
                        }
                    else:
                        # What goes with a cache differs by architecture (Mamba takes no
                        # mask), so the library prepares these steps as generate() does.
                        forward = model.prepare_inputs_for_generation(
                            input_ids,
                            next_sequence_length=1,
                            cache=past,
                            attention_mask=mask,
                            use_cache=True,
                            **extra,
                        )
                    if attention_writer:
                        forward["output_attentions"] = True
                    result = model(**forward, return_dict=True)
                    past = getattr(result, "cache", None)
                    if attention_writer:
                        frame = record_attention(
                            attention_writer,
                            result,
                            step,
                            prompt_ids + generated,
                            tokenizer,
                        )
                        emit("attention", step=step, frame=frame)
                    logits = result.logits[0, -1].float()
                    if not torch.isfinite(logits).all():
                        raise ValueError(
                            "The model produced nonfinite logits. Try CPU / float32."
                        )
                    candidates = top_candidates(logits, tokenizer)
                    next_id = sample(
                        logits, request["temperature"], request["top_p"], generator
                    )
                    if ttft is None:
                        ttft = time.perf_counter() - generation_start
                    generated.append(next_id)
                    layer_readings = (
                        {"lens": lens.read(logits, next_id, tokenizer)} if lens else {}
                    )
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
                        **layer_readings,
                    )
                    if next_id in eos_ids:
                        reason = "eos"
                        break
                    input_ids = torch.tensor(
                        [prompt_ids + generated], dtype=torch.long, device=device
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
            rounding = request.get("compare_quantized")
            if rounding and generated and reason != "cancelled":
                emit(
                    "status",
                    status="running",
                    message=f"Reading the response again with {rounding} weights…",
                )
                # The weights are rounded in place, so this copy cannot serve another
                # run; the next one loads the checkpoint again.
                self.identity = None
                emit(
                    "drift",
                    **compare(
                        model,
                        tokenizer,
                        layers,
                        prompt_ids,
                        generated,
                        rounding,
                        device,
                        {} if token_types is None else {"token_type_ids": token_types},
                    ),
                )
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
                    "total_seconds_including_load": time.perf_counter() - started_at,
                },
            )
        finally:
            for hook in hooks:
                hook.remove()
            if lens:
                lens.close()
