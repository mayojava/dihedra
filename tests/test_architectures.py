"""Architectures that are not a plain stack of attention blocks, end to end through the app.

Mamba keeps a running state and takes no mask once it has a cache. Qwen 3.5 and Qwen 4
mix blocks that attend with blocks that do not, and Qwen 4 widens the stream between
blocks. Image-and-text checkpoints nest the language model's settings and weights.
"""

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from test_api import wait

from dihedra.app import create_app

TEXT = dict(
    vocab_size=16,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=4,
    num_attention_heads=2,
    num_key_value_heads=1,
    max_position_embeddings=128,
    bos_token_id=1,
    eos_token_id=2,
    pad_token_id=0,
)
VISION = dict(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=1,
    num_attention_heads=2,
    depth=1,
    embed_dim=32,
    num_heads=2,
    out_hidden_size=32,
    patch_size=14,
)
# family -> (saved with a vision tower, blocks that return attention, lens reads it)
CASES = {
    "mamba": (False, None, False),
    "qwen3_5_text": (False, [3], True),
    "qwen4_moe": (True, [3], True),
    "gemma3": (True, [0, 1, 2, 3], True),
}


def save(family, folder, tokenizer):
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
    )

    torch.manual_seed(7)
    if family == "mamba":
        settings = {k: v for k, v in TEXT.items() if k.endswith("_id")}
        config = AutoConfig.for_model(
            family, vocab_size=16, hidden_size=32, num_hidden_layers=2, **settings
        )
        model = AutoModelForCausalLM.from_config(config)
    elif CASES[family][0]:
        config = AutoConfig.for_model(family, text_config=TEXT, vision_config=VISION)
        model = AutoModelForImageTextToText.from_config(config)
    else:
        model = AutoModelForCausalLM.from_config(AutoConfig.for_model(family, **TEXT))
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)


def greedy(reference, ids, count):
    """Greedy tokens and their probabilities from full passes with no cache."""
    produced, confidence = [], []
    with torch.inference_mode():
        for _ in range(count):
            logits = reference(input_ids=ids, use_cache=False).logits[0, -1]
            produced.append(int(logits.argmax()))
            confidence.append(float(torch.softmax(logits.float(), dim=-1).max()))
            if produced[-1] == TEXT["eos_token_id"]:
                break
            ids = torch.cat([ids, torch.tensor([[produced[-1]]])], dim=1)
    return produced, confidence


@pytest.mark.parametrize("family", sorted(CASES))
def test_generation_and_capture_follow_the_architecture(tmp_path, tiny_qwen, family):
    from transformers import AutoModelForCausalLM

    composite, attention_blocks, lens = CASES[family]
    folder = tmp_path / family
    save(family, folder, tiny_qwen[2])
    reference = AutoModelForCausalLM.from_pretrained(
        folder, **({"attn_implementation": "eager"} if attention_blocks else {})
    ).eval()
    ids = tiny_qwen[2]("Hello world", return_tensors="pt")["input_ids"]
    expected, confidence = greedy(reference, ids, 5)
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        model = client.post("/api/models", json={"path": str(folder)}).json()
        assert model["inference_ready"], model["inference_reasons"]
        capabilities = model["capabilities"]
        assert not capabilities["verified"]
        assert capabilities["attention"] == bool(attention_blocks)
        if composite:
            # The language model's settings are read from the nested section.
            assert "text_config" in model["config"]
            assert model["config"]["num_hidden_layers"] == 4
            assert model["config"]["max_position_embeddings"] == 128
        settings = dict(
            model_id=model["id"],
            prompt="Hello world",
            chat=False,
            device="cpu",
            temperature=0,
            max_new_tokens=5,
        )
        plain = wait(client, client.post("/api/runs", json=settings).json()["id"])
        # Every token after the first is produced from the cache, and has to carry
        # the probability a full pass over the same tokens gives it.
        assert plain["status"] == "completed", plain
        assert plain["output_token_ids"] == expected
        events = client.get(f"/api/runs/{plain['id']}/export").json()["events"]
        np.testing.assert_allclose(
            [e["candidates"][0]["probability"] for e in events if e["type"] == "token"],
            confidence,
            atol=1e-5,
        )
        if not lens:
            return
        capture = dict(
            settings, capture_attention=True, capture_lens=True, trace_layers=[0]
        )
        run = wait(client, client.post("/api/runs", json=capture).json()["id"])
        assert run["status"] == "completed", run
        assert run["output_token_ids"] == expected
        events = client.get(f"/api/runs/{run['id']}/export").json()["events"]
        token = next(e for e in events if e["type"] == "token")
        # One reading per block, checked against the model's own output inside the run.
        assert [row["layer"] for row in token["lens"]] == [0, 1, 2, 3]
        assert token["lens"][-1]["top"][0]["id"] == expected[0]
        manifest = client.get(f"/api/runs/{run['id']}/attention").json()
        assert manifest["layers"] == attention_blocks
        with torch.inference_mode():
            maps = reference(input_ids=ids, output_attentions=True).attentions
        assert len(maps) == len(attention_blocks)
        block = attention_blocks[-1]
        head = client.get(
            f"/api/runs/{run['id']}/attention/0?layer={block}&head=1"
        ).json()
        np.testing.assert_allclose(head["values"], maps[-1][0, 1].numpy(), atol=1e-6)


def test_loading_a_model_fetches_no_code_from_the_hub(tiny_qwen, monkeypatch):
    import dihedra.transformers_model as runtime

    asked = {}
    load = runtime.AutoModelForCausalLM.from_pretrained

    def recorded(directory, **options):
        asked.update(options)
        return load(directory, **options)

    monkeypatch.setattr(runtime.AutoModelForCausalLM, "from_pretrained", recorded)
    request = dict(
        directory=str(tiny_qwen[0]),
        model_id="m",
        fingerprint="f",
        tokenizer_hashes={},
        capture_attention=False,
    )
    loaded = runtime.TransformersModel(request, "cpu")
    # Local files only, no repository Python, and no compiled kernels from the Hub.
    assert asked["local_files_only"] and asked["trust_remote_code"] is False
    assert asked["use_kernels"] is False and not loaded.model.use_kernels
