"""One response read twice: by the model, and by the same model with quantized weights.

Both readings see exactly the tokens the model produced, so they can be compared
position by position: how far the next-token probabilities moved, and at which block
the two started to part. The weights are rounded in memory with the gguf library's
reference code; no file is written.
"""

import math

import gguf
import torch

from .lens import LensCapture
from .quantization import CHUNK, FORMATS, round_trip


def quantize_in_place(model, name):
    """Round every weight matrix that fits the format's blocks. Returns what was done."""
    kind = FORMATS[name][0]
    block, size = gguf.GGML_QUANT_SIZES[kind]
    rounded = kept = weights = total = 0
    with torch.no_grad():
        for label, parameter in model.named_parameters():
            total += parameter.numel()
            # As in a GGUF file: matrices are quantized, vectors and biases are not.
            fits = parameter.dim() == 2 and parameter.shape[-1] % block == 0
            if not fits or not label.endswith("weight"):
                kept += 1
                continue
            step = max(1, CHUNK // parameter.shape[-1])
            for start in range(0, parameter.shape[0], step):
                rows = parameter[start : start + step]
                values = rows.detach().float().cpu().numpy()
                rows.copy_(torch.from_numpy(round_trip(values, kind)).to(rows))
            rounded += 1
            weights += parameter.numel()
    stored = next(model.parameters()).element_size() * 8
    return {
        "format": name,
        "tensors_quantized": rounded,
        "tensors_kept": kept,
        "weights_quantized": weights,
        "weights": total,
        "bits_per_weight": (weights * size * 8 / block + (total - weights) * stored)
        / total,
        "stored_bits_per_weight": stored,
    }


def read_through(model, blocks, ids, first, extra):
    """One pass over the tokens. Each block's output and the logits, from position first."""
    kept = {}

    def keep(index):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            kept[index] = hidden[0, first:].detach()

        return hook

    hooks = [block.register_forward_hook(keep(i)) for i, block in enumerate(blocks)]
    try:
        result = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            return_dict=True,
            **extra,
        )
    finally:
        for hook in hooks:
            hook.remove()
    hidden = torch.stack([kept[i] for i in range(len(blocks))])
    return hidden, result.logits[0, first:].detach().float()


def lens_tops(reader, hidden, logits, generated, tokenizer):
    """Each block's best guess at each position, or why the lens cannot be used."""
    if reader is None:
        return (
            None,
            "The logit lens could not find this model's blocks and output head.",
        )
    rows = []
    try:
        for position, token in enumerate(generated):
            reader.states = dict(enumerate(hidden[:, position]))
            rows.append(
                [
                    row["top"][0]
                    for row in reader.read(logits[position], token, tokenizer)
                ]
            )
    except ValueError as exc:
        return None, str(exc).split(" Turn off")[0]
    return rows, None


def compare(model, tokenizer, blocks, prompt_ids, generated, name, device, extra):
    """Read the produced tokens with the original weights, then with rounded ones."""
    ids = torch.tensor([prompt_ids + generated[:-1]], dtype=torch.long, device=device)
    first = len(prompt_ids) - 1
    extra = {key: value[:, : ids.shape[1]] for key, value in extra.items()}
    try:
        reader = LensCapture(model, blocks, listen=False)
    except ValueError:
        reader = None

    def decode(token):
        return tokenizer.decode([token], skip_special_tokens=False)

    with torch.inference_mode():
        hidden, logits = read_through(model, blocks, ids, first, extra)
        original_lens, lens_reason = lens_tops(
            reader, hidden, logits, generated, tokenizer
        )
        original = torch.log_softmax(logits, dim=-1).cpu()
        hidden = hidden.float().cpu()
    done = quantize_in_place(model, name)
    with torch.inference_mode():
        rounded_hidden, logits = read_through(model, blocks, ids, first, extra)
        rounded_lens = None
        if original_lens is not None:
            rounded_lens, lens_reason = lens_tops(
                reader, rounded_hidden, logits, generated, tokenizer
            )
        rounded = torch.log_softmax(logits, dim=-1).cpu()
        rounded_hidden = rounded_hidden.float().cpu()

    # How far each block's output moved, as a share of its own size.
    drift = (rounded_hidden - hidden).norm(dim=-1) / hidden.norm(dim=-1).clamp_min(
        1e-12
    )
    # Bits of surprise added by reading the original's predictions with the copy.
    divergence = (original.exp() * (original - rounded)).sum(dim=-1) / math.log(2)
    tokens = []
    for position, token in enumerate(generated):
        best, copy_best = (
            int(original[position].argmax()),
            int(rounded[position].argmax()),
        )
        entry = {
            "position": position,
            "id": token,
            "text": decode(token),
            "original": {
                "top": {"id": best, "text": decode(best)},
                "top_probability": float(original[position, best].exp()),
                "probability": float(original[position, token].exp()),
            },
            "quantized": {
                "top": {"id": copy_best, "text": decode(copy_best)},
                "top_probability": float(rounded[position, copy_best].exp()),
                "probability": float(rounded[position, token].exp()),
            },
            "agrees": best == copy_best,
            "divergence_bits": max(0.0, float(divergence[position])),
            "drift": drift[:, position].tolist(),
            "lens": None,
        }
        if rounded_lens is not None:
            entry["lens"] = [
                {
                    "layer": layer,
                    "original": {"id": a["id"], "text": a["text"]},
                    "quantized": {"id": b["id"], "text": b["text"]},
                    "same": a["id"] == b["id"],
                }
                for layer, (a, b) in enumerate(
                    zip(original_lens[position], rounded_lens[position], strict=True)
                )
            ]
        tokens.append(entry)
    count = len(tokens)
    return {
        "quantization": done,
        "blocks": len(blocks),
        "tokens": tokens,
        "agreement": sum(entry["agrees"] for entry in tokens) / count,
        "mean_divergence_bits": sum(entry["divergence_bits"] for entry in tokens)
        / count,
        "max_divergence_bits": max(entry["divergence_bits"] for entry in tokens),
        "drift_by_block": drift.mean(dim=1).tolist(),
        "lens_available": rounded_lens is not None,
        "lens_reason": None if rounded_lens is not None else lens_reason,
        "method": "Both readings use the produced tokens as input (teacher forcing). "
        f"Weights rounded in memory with the GGUF {name} reference code.",
    }
