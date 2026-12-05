"""Real non-Qwen forwards and capability isolation across local model families."""

import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from test_api import wait

from dihedra.app import create_app
from dihedra.catalog import Catalog


@pytest.fixture(params=["llama", "gpt2", "gemma2", "gpt_neo"])
def local_model(request, tmp_path, tiny_qwen):
    from transformers import (
        Gemma2Config,
        Gemma2ForCausalLM,
        GPT2Config,
        GPT2LMHeadModel,
        GPTNeoConfig,
        GPTNeoForCausalLM,
        LlamaConfig,
        LlamaForCausalLM,
    )

    family = request.param
    shared = dict(vocab_size=16, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    torch.manual_seed(7)
    if family == "gpt2":
        model = GPT2LMHeadModel(
            GPT2Config(n_embd=32, n_layer=2, n_head=2, n_positions=128, **shared)
        )
    elif family == "gpt_neo":
        model = GPTNeoForCausalLM(
            GPTNeoConfig(
                hidden_size=32,
                num_layers=2,
                num_heads=2,
                intermediate_size=64,
                max_position_embeddings=128,
                attention_types=[[["global"], 2]],
                **shared,
            )
        )
    else:
        config, constructor = (
            (LlamaConfig, LlamaForCausalLM)
            if family == "llama"
            else (Gemma2Config, Gemma2ForCausalLM)
        )
        model = constructor(
            config(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                max_position_embeddings=128,
                **shared,
            )
        )
    folder = tmp_path / family
    model.save_pretrained(folder)
    tokenizer = tiny_qwen[2]
    tokenizer.save_pretrained(folder)
    # Base models with no chat template should remain usable through raw prompts.
    config_path = folder / "tokenizer_config.json"
    value = json.loads(config_path.read_text())
    value.pop("chat_template", None)
    config_path.write_text(json.dumps(value))
    (folder / "chat_template.jinja").unlink(missing_ok=True)
    return family, folder, model.eval(), tokenizer


def test_non_qwen_inference_capture_and_reference_parity(tmp_path, local_model):
    family, folder, reference, tokenizer = local_model
    reference.set_attn_implementation("eager")
    inputs = tokenizer("Hello world", return_tensors="pt")
    with torch.inference_mode():
        expected = reference(**inputs, output_attentions=True)
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        model = client.post("/api/models", json={"path": str(folder)}).json()
        assert model["family"] == family and model["inference_ready"], model
        assert not model["has_chat_template"]
        assert model["config"]["hidden_size"] == 32
        # GPT-Neo is outside the tested list: capture is offered, and off by default.
        capture = True
        assert model["capabilities"]["attention"] and model["capabilities"]["lens"]
        assert model["capabilities"]["verified"] == (family != "gpt_neo")
        settings = dict(
            model_id=model["id"],
            prompt="Hello world",
            chat=False,
            device="cpu",
            temperature=0,
            max_new_tokens=3,
            capture_attention=capture,
            trace_layers=[0] if capture else [],
        )
        response = client.post("/api/runs", json=settings)
        assert response.status_code == 200, response.text
        run = wait(client, response.json()["id"])
        assert run["status"] == "completed", run
        assert run["output_token_ids"][0] == expected.logits[0, -1].argmax().item()
        if capture:
            head = client.get(
                f"/api/runs/{run['id']}/attention/0?layer=1&head=1"
            ).json()
            np.testing.assert_allclose(
                head["values"], expected.attentions[1][0, 1].numpy(), atol=1e-6
            )
            events = client.get(f"/api/runs/{run['id']}/export").json()["events"]
            assert (
                next(e for e in events if e["type"] == "token")["activations"][0][
                    "width"
                ]
                == 32
            )
        else:
            denied = client.post(
                "/api/runs", json={**settings, "capture_attention": True}
            )
            assert denied.status_code == 400 and "adapter" in denied.json()["detail"]


def test_unknown_model_can_be_inspected_without_being_advertised_as_runnable(
    tmp_path, weights
):
    folder, _ = weights
    (folder / "config.json").write_text(
        json.dumps({"model_type": "unsupported_custom_architecture"})
    )
    catalog = Catalog(tmp_path / "catalog")
    model = catalog.register(str(folder))
    assert model["tensor_count"] == 5
    assert not model["inference_ready"]
    assert any(
        "installed Transformers runtime" in reason
        for reason in model["inference_reasons"]
    )


def test_sentencepiece_folder_generates_without_tokenizer_json(tmp_path):
    import shutil

    import sentencepiece as spm
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Hello world. This is a local model. Paris is a capital.\n" * 50)
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tmp_path / "tokens"),
        vocab_size=32,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    # The folder holds the SentencePiece model and nothing else for its tokenizer.
    folder = tmp_path / "sentencepiece-llama"
    folder.mkdir()
    shutil.copy(tmp_path / "tokens.model", folder / "tokenizer.model")
    settings = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
    )
    LlamaConfig(**settings).save_pretrained(folder)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    assert len(tokenizer("Hello world")["input_ids"]) > 1
    reference = LlamaForCausalLM(
        LlamaConfig(vocab_size=len(tokenizer), **settings)
    ).eval()
    reference.save_pretrained(folder)
    assert not (folder / "tokenizer.json").exists()
    with torch.inference_mode():
        expected = (
            reference(**tokenizer("Hello world", return_tensors="pt"))
            .logits[0, -1]
            .argmax()
            .item()
        )
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        model = client.post("/api/models", json={"path": str(folder)}).json()
        assert model["inference_ready"], model
        response = client.post(
            "/api/runs",
            json=dict(
                model_id=model["id"],
                prompt="Hello world",
                chat=False,
                device="cpu",
                temperature=0,
                max_new_tokens=2,
            ),
        )
        run = wait(client, response.json()["id"])
        assert run["status"] == "completed", run
        assert run["output_token_ids"][0] == expected


def test_old_family_gate_is_recomputed_without_changing_model_or_run_ids(
    tmp_path, local_model
):
    _, folder, _, _ = local_model
    catalog = Catalog(tmp_path / "catalog")
    model = catalog.register(str(folder))
    with catalog.connect() as db:
        model["inference_ready"] = False
        model["inference_reasons"] = [
            "Inference currently supports dense Qwen2 / Qwen2.5 and Qwen3 folders."
        ]
        model.pop("capabilities")
        db.execute(
            "UPDATE models SET record=? WHERE id=?", (json.dumps(model), model["id"])
        )
    restored = catalog.model(model["id"])
    assert restored["inference_ready"] and restored["id"] == model["id"]


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_llama_gguf_attention_is_from_native_non_qwen_execution(tmp_path, device):
    import os

    from conftest import write_gguf
    from transformers import LlamaConfig, LlamaForCausalLM

    if device == "metal" and os.environ.get("DIHEDRA_TEST_METAL") != "1":
        pytest.skip("Enable DIHEDRA_TEST_METAL=1 on Apple Silicon")
    torch.manual_seed(9)
    original = LlamaForCausalLM(
        LlamaConfig(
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
        )
    )
    path, reference = write_gguf(tmp_path / "tiny-llama.gguf", original.eval(), "llama")
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        model = client.post("/api/models", json={"path": str(path)}).json()
        assert model["family"] == "llama" and model["inference_ready"]
        response = client.post(
            "/api/runs",
            json=dict(
                model_id=model["id"],
                prompt="Hello",
                chat=False,
                device=device,
                temperature=0,
                max_new_tokens=3,
                capture_attention=True,
            ),
        )
        assert response.status_code == 200, response.text
        run = wait(client, response.json()["id"])
        assert run["status"] == "completed", run
        events = client.get(f"/api/runs/{run['id']}/export").json()["events"]
        prompt = next(e["prompt_token_ids"] for e in events if e["type"] == "started")
        with torch.inference_mode():
            expected = reference(
                input_ids=torch.tensor([prompt]), output_attentions=True
            )
        for layer in [0, 1]:
            for head in [0, 1]:
                values = client.get(
                    f"/api/runs/{run['id']}/attention/0?layer={layer}&head={head}"
                ).json()
                np.testing.assert_allclose(
                    values["values"],
                    expected.attentions[layer][0, head].numpy(),
                    atol=2e-3,
                    rtol=2e-3,
                )
                assert values["execution_device"]["backend"] == (
                    "Metal" if device == "metal" else "CPU"
                )


def test_gguf_that_llama_cpp_cannot_load_says_what_that_means(tmp_path, tiny_qwen):
    from conftest import write_gguf

    path, _ = write_gguf(tmp_path / "future.gguf", tiny_qwen[1], "futurearch")
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        model = client.post("/api/models", json={"path": str(path)}).json()
        # Nothing about the file says it cannot run, so it is offered and explorable.
        assert model["family"] == "futurearch" and model["inference_ready"]
        assert model["tensor_count"] > 0
        run = wait(
            client,
            client.post(
                "/api/runs",
                json={
                    "model_id": model["id"],
                    "prompt": "Hello",
                    "chat": False,
                    "device": "cpu",
                    "max_new_tokens": 2,
                },
            ).json()["id"],
        )
        assert run["status"] == "failed"
        assert "llama.cpp could not load this file" in run["error"]
        assert "'futurearch'" in run["error"] and "newer than" in run["error"]
