"""GGUF metadata and bounded block-aware decoding through the official gguf library."""

from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache

import gguf
import numpy as np

# llama.cpp names the parts of a split checkpoint <name>-00001-of-0000N.gguf and
# finds the rest beside the first one.
SPLIT_NAME = re.compile(
    r"(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf", re.I
)

ROLE_NAMES = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def canonical_name(name):
    match = re.fullmatch(r"blk\.(\d+)\.([^.]+)\.(weight|bias)", name)
    if match and match[2] in ROLE_NAMES:
        return f"model.layers.{match[1]}.{ROLE_NAMES[match[2]]}.{match[3]}"
    return {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }.get(name, name)


def split_parts(path):
    """Every part of the checkpoint this file belongs to, first part first."""
    match = SPLIT_NAME.fullmatch(path.name)
    if not match:
        return [path]
    return [
        path.with_name(f"{match['stem']}-{index:05d}-of-{match['count']}.gguf")
        for index in range(1, int(match["count"]) + 1)
    ]


def checkpoints(paths):
    """The distinct checkpoints among some GGUF files, each as its first part."""
    return sorted({split_parts(path)[0] for path in paths})


def checkpoint_name(path):
    match = SPLIT_NAME.fullmatch(path.name)
    return match["stem"] if match else path.stem


def profile_fields(reader):
    family_field = reader.get_field("general.architecture")
    family = family_field.contents() if family_field is not None else "unknown"
    result = {}
    for key in (
        "general.architecture",
        f"{family}.expert_count",
        f"{family}.expert_used_count",
        f"{family}.expert_shared_count",
        "tokenizer.chat_template",
    ):
        item = reader.get_field(key)
        if item is not None:
            value = item.contents()
            if isinstance(value, str) and len(value.encode()) > 256 * 1024:
                continue
            if isinstance(value, (str, int, float, bool)):
                result[key] = value
    return result


@lru_cache(maxsize=16)
def _cached_profile_fields(path, size, mtime_ns):
    try:
        return profile_fields(gguf.GGUFReader(path))
    except Exception:
        return {}


def read_profile_fields(path):
    try:
        stat = path.stat()
        return dict(_cached_profile_fields(str(path), stat.st_size, stat.st_mtime_ns))
    except OSError:
        return {}


def tensor_record(source, path, stat, model_id):
    shape = [int(i) for i in source.shape[::-1]]
    numel = math.prod(shape)
    if numel > 2**63 - 1 or source.data_offset + source.n_bytes > stat.st_size:
        raise ValueError("GGUF tensor dimensions or data range are invalid.")
    name = source.name
    layer = re.search(r"^blk\.(\d+)\.", name)
    component = (
        "normalization"
        if "norm" in name
        else "attention"
        if "attn" in name
        else "mlp"
        if "ffn" in name
        else "embedding"
        if "embd" in name
        else "other"
    )
    qtype = gguf.GGMLQuantizationType(source.tensor_type)
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    return {
        "id": hashlib.sha256(f"{model_id}:{name}".encode()).hexdigest()[:24],
        "model_id": model_id,
        "name": name,
        "canonical_name": canonical_name(name),
        "shape": shape,
        "dtype": qtype.name,
        "numel": numel,
        "layer": int(layer[1]) if layer else None,
        "component": component,
        "file": str(path),
        "format": "gguf",
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "rows": shape[-2] if len(shape) >= 2 else shape[0] if shape else 1,
        "cols": shape[-1] if len(shape) >= 2 else 1,
        "quantization_type": int(qtype),
        "block_elements": block,
        "block_bytes": size,
        "data_offset": int(source.data_offset),
        "storage_bytes": int(source.n_bytes),
        "quantized": block > 1,
    }


def inspect_gguf(path, model_id):
    """Index a checkpoint from any of its parts: metadata from the first, tensors from all."""
    parts = split_parts(path)
    missing = [part.name for part in parts if not part.is_file()]
    if missing:
        raise ValueError(
            f"This checkpoint has {len(parts)} parts and {len(missing)} are not in "
            f"this folder: {', '.join(missing)}. Keep every part side by side."
        )
    readers = [gguf.GGUFReader(part) for part in parts]
    reader = readers[0]
    if any(r.byte_order != "I" for r in readers) or not np.little_endian:
        raise ValueError("This release supports little-endian GGUF files.")

    def field(name, default=None):
        item = reader.get_field(name)
        return item.contents() if item is not None else default

    if field("split.count", 1) != len(parts):
        raise ValueError(
            f"This file's metadata describes {field('split.count', 1)} parts, which its "
            "name does not match. llama.cpp finds the other parts of a checkpoint by "
            "the -00001-of-0000N.gguf naming."
        )
    architecture = field("general.architecture", "unknown")
    config = {
        "model_type": architecture,
        "hidden_size": field(f"{architecture}.embedding_length"),
        "intermediate_size": field(f"{architecture}.feed_forward_length"),
        "num_hidden_layers": field(f"{architecture}.block_count"),
        "num_attention_heads": field(f"{architecture}.attention.head_count"),
        "num_key_value_heads": field(f"{architecture}.attention.head_count_kv"),
        "max_position_embeddings": field(f"{architecture}.context_length"),
    }
    tensors = []
    seen = set()
    for part, part_reader in zip(parts, readers, strict=True):
        stat = part.stat()
        for source in part_reader.tensors:
            if source.name in seen:
                raise ValueError(f"Tensor {source.name} appears in more than one part.")
            seen.add(source.name)
            tensors.append(tensor_record(source, part, stat, model_id))
    file_type = field("general.file_type")
    try:
        label = gguf.LlamaFileType(file_type).name.removeprefix("MOSTLY_")
    except (ValueError, TypeError):
        label = "mixed"
    metadata = {
        "architecture": architecture,
        "profile_fields": profile_fields(reader),
        "name": field("general.name", checkpoint_name(path)),
        "quantization": label,
        "tokenizer": field("tokenizer.ggml.model"),
        "has_chat_template": bool(field("tokenizer.chat_template")),
        "has_token_merges": reader.get_field("tokenizer.ggml.merges") is not None,
    }
    return (
        config,
        tensors,
        metadata,
        hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        parts,
    )


def decode_blocks(tensor, start, count):
    block, size = tensor["block_elements"], tensor["block_bytes"]
    first, end = start // block, (start + count + block - 1) // block
    with open(tensor["file"], "rb") as stream:
        stream.seek(tensor["data_offset"] + first * size)
        raw = np.frombuffer(stream.read((end - first) * size), dtype=np.uint8)
    if raw.size != (end - first) * size:
        raise ValueError("The GGUF data range is incomplete.")
    try:
        values = gguf.quants.dequantize(
            raw, gguf.GGMLQuantizationType(tensor["quantization_type"])
        ).reshape(-1)
    except NotImplementedError as exc:
        raise ValueError(
            f"Value decoding is unavailable for {tensor['dtype']}; metadata remains available."
        ) from exc
    offset = start - first * block
    return values[offset : offset + count].astype(np.float64)


def read_region(tensor, row, col, end_r, end_c, prefix):
    width = tensor["cols"]
    offset = (
        int(np.ravel_multi_index(tuple(prefix), tuple(tensor["shape"][:-2])))
        if prefix
        else 0
    )
    base = offset * tensor["rows"] * width
    nr, nc = end_r - row, end_c - col
    if col == 0 and end_c == width:
        return decode_blocks(tensor, base + row * width, nr * width).reshape(nr, nc)
    return np.vstack(
        [decode_blocks(tensor, base + r * width + col, nc) for r in range(row, end_r)]
    )


def scalar_storage(tensor, flat):
    block, size = tensor["block_elements"], tensor["block_bytes"]
    block_index = flat // block
    with open(tensor["file"], "rb") as stream:
        stream.seek(tensor["data_offset"] + block_index * size)
        raw = stream.read(size).hex()
    return {
        "block_index": block_index,
        "index_in_block": flat % block,
        "elements_per_block": block,
        "block_bytes_hex": raw,
        "encoding": tensor["dtype"],
    }
