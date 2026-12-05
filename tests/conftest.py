import json

import pytest
import torch
from safetensors.torch import save_file


@pytest.fixture
def weights(tmp_path):
    folder = tmp_path / "weights"
    folder.mkdir()
    tensors = {
        "model.layers.0.mlp.up_proj.weight": torch.tensor(
            [[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]], dtype=torch.bfloat16
        ),
        "vector": torch.tensor([1.0, 2.0, 3.0]),
        "scalar": torch.tensor(1.2345678901234567, dtype=torch.float64),
        "cube": torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),
        "nonfinite": torch.tensor([[float("nan"), float("inf"), -2.0, 3.0]]),
    }
    save_file(tensors, folder / "model.safetensors")
    (folder / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "hidden_size": 3, "num_hidden_layers": 1})
    )
    return folder, tensors


@pytest.fixture
def tiny_qwen(tmp_path):
    from tokenizers import AddedToken
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Tokenizer

    folder = tmp_path / "tiny-qwen"
    folder.mkdir()
    torch.manual_seed(7)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=128,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            tie_word_embeddings=True,
        )
    )
    model.save_pretrained(folder)
    vocabulary = {
        "[PAD]": 0,
        "[BOS]": 1,
        "[EOS]": 2,
        "[UNK]": 3,
        "Hello": 4,
        "world": 5,
        "Paris": 6,
        "the": 7,
        "capital": 8,
        "France": 9,
        "is": 10,
        "a": 11,
        "test": 12,
        "one": 13,
        "two": 14,
        "three": 15,
    }
    # Transformers builds a Qwen2 tokenizer as byte-level BPE whatever tokenizer.json
    # holds, so the words are added tokens: each one stays a single token.
    tokenizer = Qwen2Tokenizer(
        vocab=vocabulary,
        merges=[],
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    tokenizer.add_tokens(
        [
            AddedToken(word, lstrip=True, normalized=False)
            for word, index in vocabulary.items()
            if index > 3
        ]
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    )
    tokenizer.save_pretrained(folder)
    return folder, model.eval(), tokenizer


def write_gguf(
    path, model, architecture="qwen2", split_max_tensors=0, full_precision=False
):
    """Write a quantized GGUF; with split_max_tensors, as numbered parts beside `path`."""
    import copy
    import re

    import gguf

    from dihedra.gguf_reader import ROLE_NAMES

    writer = gguf.GGUFWriter(path, architecture, split_max_tensors=split_max_tensors)
    config = model.config
    writer.add_name("tiny-qwen-q4")
    writer.add_context_length(config.max_position_embeddings)
    writer.add_embedding_length(config.hidden_size)
    writer.add_feed_forward_length(config.intermediate_size)
    writer.add_block_count(config.num_hidden_layers)
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv(config.num_key_value_heads)
    writer.add_rope_dimension_count(config.hidden_size // config.num_attention_heads)
    writer.add_rope_freq_base(config.rope_parameters["rope_theta"])
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)
    writer.add_file_type(
        gguf.LlamaFileType.ALL_F32 if full_precision else gguf.LlamaFileType.MOSTLY_Q4_0
    )
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen2")
    tokens = [
        "[PAD]",
        "[BOS]",
        "[EOS]",
        "[UNK]",
        "H",
        "e",
        "l",
        "o",
        "Ġ",
        "w",
        "r",
        "d",
        "a",
        "b",
        "c",
        "ab",
    ]
    writer.add_token_list(tokens)
    writer.add_token_merges(["a b"])
    writer.add_token_types([3, 3, 3, 2] + [1] * 12)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(3)
    writer.add_pad_token_id(0)
    writer.add_add_bos_token(False)
    reversed_roles = {v: k for k, v in ROLE_NAMES.items()}
    reconstructed = {}
    for name, value in model.state_dict().items():
        gguf_name = {
            "model.embed_tokens.weight": "token_embd.weight",
            "lm_head.weight": "output.weight",
            "model.norm.weight": "output_norm.weight",
        }.get(name)
        if gguf_name is None:
            match = re.fullmatch(r"model.layers.(\d+)\.(.*)\.(weight|bias)", name)
            gguf_name = f"blk.{match[1]}.{reversed_roles[match[2]]}.{match[3]}"
        raw = value.detach().numpy().copy()
        rotary_heads = None
        if architecture == "llama" and name.endswith(
            ("q_proj.weight", "k_proj.weight")
        ):
            rotary_heads = (
                config.num_attention_heads
                if name.endswith("q_proj.weight")
                else config.num_key_value_heads
            )
            raw = (
                raw.reshape(
                    rotary_heads, 2, raw.shape[0] // rotary_heads // 2, raw.shape[1]
                )
                .swapaxes(1, 2)
                .reshape(raw.shape)
            )
        qtype = (
            gguf.GGMLQuantizationType.Q4_0
            if raw.ndim == 2 and not full_precision
            else gguf.GGMLQuantizationType.F32
        )
        encoded = gguf.quants.quantize(raw, qtype)
        writer.add_tensor(gguf_name, encoded, raw_dtype=qtype)
        decoded = gguf.quants.dequantize(encoded, qtype).copy()
        if rotary_heads is not None:
            decoded = (
                decoded.reshape(
                    rotary_heads,
                    decoded.shape[0] // rotary_heads // 2,
                    2,
                    decoded.shape[1],
                )
                .swapaxes(1, 2)
                .reshape(decoded.shape)
                .copy()
            )
        reconstructed[name] = torch.from_numpy(decoded)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reference = copy.deepcopy(model)
    reference.load_state_dict(reconstructed)
    reference.set_attn_implementation("eager")
    return path, reference.eval()


@pytest.fixture
def tiny_gguf(tmp_path, tiny_qwen):
    return write_gguf(tmp_path / "tiny-qwen-q4.gguf", tiny_qwen[1])
