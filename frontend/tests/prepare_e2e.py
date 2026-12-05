"""Small real Safetensors fixtures for browser upload, query and comparison tests."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    GPT2Config,
    GPTNeoConfig,
    LlamaConfig,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3MoeConfig,
)

root = Path(__file__).resolve().parents[1] / ".test-data/fixtures"
for label, change in [("a", 0), ("b", 2)]:
    folder = root / f"fixture-{label}"
    folder.mkdir(parents=True, exist_ok=True)
    matrix = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    matrix[0, 0] += change
    save_file(
        {
            "model.layers.0.mlp.up_proj.weight": matrix,
            "cube.weight": torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),
            "nonfinite.weight": torch.tensor(
                [float("nan"), float("inf"), float("-inf"), 0.0]
            ),
            "scalar.weight": torch.tensor(0.5),
        },
        folder / "model.safetensors",
    )
    (folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 4,
                "intermediate_size": 3,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
            }
        )
    )
# A 32-bit GGUF with rows of 256, wide enough for llama.cpp's K formats.
# The writer lives with the unit-test fixtures and reads Dihedra's tensor names.
repository = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(repository), str(repository / "tests")]
from conftest import write_gguf  # noqa: E402

torch.manual_seed(0)
write_gguf(
    root / "fixture-wide-f32.gguf",
    Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=16,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval(),
    full_precision=True,
)
print("Prepared numerical browser fixtures.")


# Small real causal models exercise model-neutral loading and capture capabilities.

raw = Tokenizer(
    WordLevel(
        {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "Hello": 3, "world": 4}, unk_token="[UNK]"
    )
)
raw.pre_tokenizer = Whitespace()
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=raw, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
)
for family, config in [
    (
        "roomy",
        LlamaConfig(
            vocab_size=5,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=8192,
            eos_token_id=1,
        ),
    ),
    (
        "gpt2",
        GPT2Config(
            vocab_size=5,
            n_embd=32,
            n_layer=2,
            n_head=2,
            n_positions=128,
            eos_token_id=1,
        ),
    ),
    (
        "gpt-neo",
        GPTNeoConfig(
            vocab_size=5,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
            intermediate_size=64,
            max_position_embeddings=128,
            attention_types=[[["global"], 2]],
            eos_token_id=1,
        ),
    ),
]:
    torch.manual_seed(7)
    folder = root / f"fixture-{family}"
    model = AutoModelForCausalLM.from_config(config)
    if family == "roomy":
        with torch.no_grad():
            model.lm_head.weight.zero_()
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)

# Real, small MoE weights make profile checks independent of model-name guesses.

profile_folder = root / "fixture-profile-moe"
AutoModelForCausalLM.from_config(
    Qwen3MoeConfig(
        vocab_size=5,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
    )
).save_pretrained(profile_folder)
tokenizer.save_pretrained(profile_folder)
(profile_folder / "chat_template.jinja").write_text(
    "{% if enable_thinking is defined and enable_thinking %}<think>{% endif %}"
    "{% for message in messages %}{{ message['content'] }}{% endfor %}"
)
unknown_folder = root / "fixture-profile-unknown"
unknown_folder.mkdir(parents=True, exist_ok=True)
save_file({"weight": torch.zeros(2, 3)}, unknown_folder / "model.safetensors")
(unknown_folder / "config.json").write_text(
    json.dumps(
        {"model_type": "custom_unclassified", "architectures": ["AmazingReasoningMoE"]}
    )
)
(unknown_folder / "chat_template.jinja").write_text("<think></think>")
