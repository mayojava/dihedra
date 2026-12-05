"""Model discovery and optional inspection adapters, independent of generation."""

import json
from functools import lru_cache
from pathlib import Path

from .profile import loaded_profile

# Architectures whose capture is tested here against an independent forward pass, so it
# is on by default. Any other text model Transformers loads can opt in: every capture is
# checked at run time, and a run stops rather than save values that are wrong.
HF_CAPTURE_FAMILIES = {
    "qwen2",
    "qwen3",
    "llama",
    "mistral",
    "gemma",
    "gemma2",
    "gemma3_text",
    "phi",
    "phi3",
    "gpt2",
    "gpt_neox",
    "gptj",
    "opt",
    "bloom",
    "falcon",
    "stablelm",
    "granite",
}
GGUF_CAPTURE_FAMILIES = {"qwen2", "qwen3", "llama"}
BLOCK_PATHS = (
    "model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
    "transformer.blocks",
    "transformer.layers",
    "backbone.layers",
    # Image-and-text classes keep their language model one level down.
    "model.language_model.layers",
)


@lru_cache(maxsize=1)
def causal_model_types():
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    return frozenset(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)


def normalized_config(raw):
    config = dict(raw)
    # A checkpoint that also takes images or audio keeps its language model's settings
    # in a nested section. Text generation runs on that part, so read them from there.
    nested = config.get("text_config")
    if isinstance(nested, dict):
        for name, value in nested.items():
            if config.get(name) is None:
                config[name] = value
    aliases = {
        "hidden_size": ("n_embd", "d_model"),
        "num_hidden_layers": ("n_layer", "n_layers", "num_layers"),
        "num_attention_heads": ("n_head", "n_heads", "num_heads"),
        "max_position_embeddings": ("n_positions", "max_sequence_length", "seq_length"),
    }
    for name, alternatives in aliases.items():
        if config.get(name) is None:
            for other in alternatives:
                if config.get(other) is not None:
                    config[name] = config[other]
                    break
    return config


def block_path(model):
    """Dotted path of the module list holding the transformer blocks, if one is known."""
    for path in BLOCK_PATHS:
        try:
            blocks = model.get_submodule(path)
        except AttributeError:
            continue
        if hasattr(blocks, "__len__") and hasattr(blocks, "__getitem__"):
            return path
    return None


def transformer_blocks(model):
    path = block_path(model)
    return model.get_submodule(path) if path else []


def describe(record):
    """Refresh capabilities for new and existing catalog records without rewriting history."""
    record = dict(record)
    config = normalized_config(record.get("config", {}))
    record["config"] = config
    family = record.get("family", config.get("model_type", "unknown"))
    directory = Path(record["directory"])
    gguf = record.get("format") == "gguf"
    reasons = []
    if gguf:
        # Older catalog entries already contain tokenizer validation results.
        reasons = [
            reason
            for reason in record.get("inference_reasons", [])
            if "Qwen" not in reason
        ]
        metadata = record.get("gguf_metadata")
        if metadata is not None:
            reasons = []
            if not metadata["tokenizer"]:
                reasons.append("This GGUF has no embedded tokenizer.")
            if metadata["tokenizer"] == "gpt2" and not metadata["has_token_merges"]:
                reasons.append("This GGUF is missing its tokenizer merge table.")
        attention = verified = family in GGUF_CAPTURE_FAMILIES
        attention_reason = (
            f"Native attention capture covers {', '.join(sorted(GGUF_CAPTURE_FAMILIES))} "
            f"GGUF files so far, not '{family}'. Generation is independent of capture."
        )
        activations = False
        activations_reason = (
            "Block activation capture reads Safetensors models, not GGUF."
        )
        lens = False
        lens_reason = (
            "The logit lens reads Safetensors models. "
            "GGUF block outputs are not captured yet."
        )
        chat = bool(record.get("has_chat_template"))
    else:
        if Path(record["source"]).suffix == ".safetensors":
            reasons.append("Open the complete model folder to enable inference.")
        loads = family in causal_model_types()
        if not loads:
            reasons.append(
                f"The installed Transformers runtime has no built-in text-generation model for '{family}'."
            )
        if not (directory / "config.json").is_file():
            reasons.append("config.json is missing.")
        tokenizer_files = (
            "tokenizer.json",
            "tokenizer.model",
            "spiece.model",
            "vocab.json",
            "vocab.txt",
        )
        if not any(
            (directory / name).is_file() for name in tokenizer_files
        ) and not list(directory.glob("*.tiktoken")):
            reasons.append("Local tokenizer files are missing.")
        if (
            not (directory / "model.safetensors").is_file()
            and not (directory / "model.safetensors.index.json").is_file()
        ):
            reasons.append(
                "A standard model.safetensors or shard index is required for inference."
            )
        if config.get("quantization_config"):
            reasons.append(
                "Quantized Safetensors inference is not enabled. Use floating-point weights or a compatible GGUF."
            )
        verified = family in HF_CAPTURE_FAMILIES
        unloadable = f"Capture needs a model the Transformers runtime can load, and it has none for '{family}'."
        attention = loads and bool(config.get("num_attention_heads"))
        attention_reason = (
            f"'{family}' declares no attention heads to capture."
            if loads
            else unloadable
        )
        activations = lens = loads
        activations_reason = lens_reason = unloadable
        try:
            tokenizer_config = json.loads(
                (directory / "tokenizer_config.json").read_text()
            )
            chat = bool(tokenizer_config.get("chat_template"))
        except (OSError, ValueError, AttributeError):
            chat = False
        chat = chat or (directory / "chat_template.jinja").is_file()
    record["inference_ready"] = not reasons
    record["inference_reasons"] = reasons
    record["has_chat_template"] = chat
    record["capabilities"] = {
        "attention": attention,
        "activations": activations,
        "lens": lens,
        # Tested for this architecture, so capture is on by default.
        "verified": verified,
        "attention_reason": "" if attention else attention_reason,
        "activations_reason": "" if activations else activations_reason,
        "lens_reason": "" if lens else lens_reason,
    }
    record["profile"] = loaded_profile(record)
    return record
