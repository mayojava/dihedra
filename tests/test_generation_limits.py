"""Exercise configurable budgets with actual long contexts and generation."""

import json

import pytest
import torch
from fastapi.testclient import TestClient
from test_api import wait

from dihedra.app import create_app
from dihedra.config import context_window, generation_defaults


@pytest.fixture
def roomy_model(tmp_path, tiny_qwen):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(7)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=8192,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    # A deterministic non-EOS token lets the test exercise the complete output
    # budget through real forwards rather than stopping at an early EOS.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.model.embed_tokens.weight.fill_(1)
        model.model.norm.weight.fill_(1)
        model.lm_head.weight[4].fill_(1)
    folder = tmp_path / "roomy-llama"
    model.save_pretrained(folder)
    tiny_qwen[2].save_pretrained(folder)
    return folder, model


@pytest.mark.parametrize("format", ["safetensors", "gguf"])
def test_context_over_4096_output_over_256_and_cache_resizing(
    tmp_path, roomy_model, format
):
    from conftest import write_gguf

    folder, model = roomy_model
    path = (
        folder
        if format == "safetensors"
        else write_gguf(tmp_path / "roomy.gguf", model, "llama")[0]
    )
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        mid = client.post("/api/models", json={"path": str(path)}).json()["id"]
        base = dict(
            model_id=mid,
            prompt="Hello",
            chat=False,
            device="cpu",
            temperature=0,
            capture_attention=False,
        )

        def generate(**changes):
            response = client.post("/api/runs", json={**base, **changes})
            assert response.status_code == 200, response.text
            return wait(client, response.json()["id"])

        small = generate(context_length=512, max_new_tokens=2)
        assert small["status"] == "completed", small
        assert small["manifest"]["context_length"] == 512
        long_prompt = "Hello " * 4200 if format == "safetensors" else "H" * 4200
        long = generate(prompt=long_prompt, context_length=16384, max_new_tokens=2)
        assert long["status"] == "completed", long
        assert long["metrics"]["prompt_tokens"] > 4096
        assert long["manifest"]["context_length"] == 8192
        assert long["manifest"]["requested_context_length"] == 16384
        output = generate(context_length=1024, max_new_tokens=300)
        assert output["status"] == "completed", output
        assert len(output["output_token_ids"]) == 300
        assert output["metrics"]["output_tokens"] == 300
        assert output["settings"]["context_length"] == 1024
        assert output["manifest"]["context_length"] == 1024
        rejected = generate(context_length=128, max_new_tokens=300)
        assert rejected["status"] == "failed" and "128-token" in rejected["error"]
        captured = generate(
            context_length=8192, max_new_tokens=300, capture_attention=True
        )
        assert captured["status"] == "failed" and "128" in captured["error"]
        events = client.get(f"/api/runs/{captured['id']}/export").json()["events"]
        assert not any(event["type"] == "token" for event in events)


@pytest.mark.parametrize("format", ["safetensors", "gguf"])
def test_parameter_metadata_and_obsolete_caps_do_not_restrict_inference(
    tmp_path, tiny_qwen, tiny_gguf, monkeypatch, format
):
    monkeypatch.setenv("DIHEDRA_MAX_INFERENCE_PARAMETERS", "1")
    monkeypatch.setenv("DIHEDRA_MAX_GGUF_PARAMETERS", "1")
    path = tiny_qwen[0] if format == "safetensors" else tiny_gguf[0]
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        model = client.post("/api/models", json={"path": str(path)}).json()
        # This checks policy acceptance without allocating a massive test model.
        model["parameters"] = 100_000_000_000
        with client.app.state.catalog.connect() as db:
            db.execute(
                "UPDATE models SET record=? WHERE id=?",
                (json.dumps(model), model["id"]),
            )
        response = client.post(
            "/api/runs",
            json=dict(
                model_id=model["id"],
                prompt="Hello",
                chat=False,
                device="cpu",
                max_new_tokens=2,
            ),
        )
        assert response.status_code == 200, response.text
        run = wait(client, response.json()["id"])
        assert run["status"] == "completed", run


def test_defaults_are_exposed_and_used_when_request_omits_budgets(
    tmp_path, roomy_model, monkeypatch
):
    from dihedra import native_runtime

    monkeypatch.setenv("DIHEDRA_CONTEXT_LENGTH", "8192")
    monkeypatch.setenv("DIHEDRA_MAX_NEW_TOKENS", "300")
    monkeypatch.setattr(native_runtime, "capabilities", lambda: {})
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        defaults = client.get("/api/runtime").json()["generation"]
        assert defaults == dict(
            context_length=8192,
            max_new_tokens=300,
            attention_context_length=128,
            attention_max_bytes=64 * 1024**2,
        )
        mid = client.post("/api/models", json={"path": str(roomy_model[0])}).json()[
            "id"
        ]
        response = client.post(
            "/api/runs",
            json=dict(
                model_id=mid, prompt="Hello", chat=False, device="cpu", temperature=0
            ),
        )
        run = wait(client, response.json()["id"])
        assert run["status"] == "completed", run
        assert run["settings"]["context_length"] == 8192
        assert run["settings"]["max_new_tokens"] == 300
        assert len(run["output_token_ids"]) == 300


@pytest.mark.parametrize("field", ["context_length", "max_new_tokens"])
@pytest.mark.parametrize("invalid", [0, -1, 1.5, True])
def test_budgets_must_be_positive_integers(tmp_path, field, invalid):
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        response = client.post(
            "/api/runs", json={"model_id": "none", "prompt": "Hello", field: invalid}
        )
        assert response.status_code == 422


def test_configuration_rejects_bad_defaults_and_honors_legacy_names(monkeypatch):
    monkeypatch.delenv("DIHEDRA_CONTEXT_LENGTH", raising=False)
    monkeypatch.setenv("LATTICE_CONTEXT_LENGTH", "8192")
    assert generation_defaults()["context_length"] == 8192
    monkeypatch.setenv("DIHEDRA_CONTEXT_LENGTH", "32768")
    assert generation_defaults()["context_length"] == 32768
    for bad in ["0", "-3", "invalid", "1.5"]:
        monkeypatch.setenv("DIHEDRA_CONTEXT_LENGTH", bad)
        with pytest.raises(ValueError, match="DIHEDRA_CONTEXT_LENGTH"):
            generation_defaults()
    assert context_window({}, 32768) == 32768
    assert context_window({"n_positions": 8192}, 32768) == 8192
