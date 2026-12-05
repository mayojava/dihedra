"""Logit lens: every block's reading is real, and the last one must match the model."""

import pytest
import torch
from fastapi.testclient import TestClient
from test_api import wait

from dihedra.app import create_app
from dihedra.lens import TOP, LensCapture, final_norm
from dihedra.models import HF_CAPTURE_FAMILIES, transformer_blocks

SHARED = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=3,
    num_attention_heads=2,
    num_key_value_heads=1,
    max_position_embeddings=64,
    pad_token_id=0,
)
GPT = dict(vocab_size=64, n_embd=32, n_layer=3, n_head=2, n_positions=64)
OVERRIDES = {
    "gpt2": GPT,
    "gptj": dict(**GPT, rotary_dim=8),
    "opt": dict(
        vocab_size=64,
        hidden_size=32,
        ffn_dim=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        max_position_embeddings=64,
        word_embed_proj_dim=32,
    ),
    "bloom": dict(vocab_size=64, hidden_size=32, n_layer=3, n_head=2),
    "falcon": dict(
        vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=2
    ),
    "gemma": dict(**SHARED, head_dim=16),
    "gemma2": dict(**SHARED, head_dim=16),
    "gemma3_text": dict(**SHARED, head_dim=16),
    "qwen3": dict(**SHARED, head_dim=16),
}
PROMPT = torch.tensor([[5, 9, 11, 7, 3]])


class Labels:
    def decode(self, ids, **_):
        return f"<{ids[0]}>"


def tiny(family):
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(3)
    model = AutoModelForCausalLM.from_config(
        AutoConfig.for_model(family, **OVERRIDES.get(family, SHARED))
    ).eval()
    # Untrained weights predict almost uniformly. Sharpen the output so a reading
    # through the wrong final layers would visibly disagree with the model.
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(40)
    return model


@pytest.mark.parametrize("family", sorted(HF_CAPTURE_FAMILIES))
def test_every_capture_family_reproduces_its_own_output(family):
    model = tiny(family)
    blocks = transformer_blocks(model)
    lens = LensCapture(model, blocks)
    with torch.inference_mode():
        result = model(input_ids=PROMPT, output_hidden_states=True)
        logits = result.logits[0, -1].float()
        actual = logits.softmax(-1)
        produced = int(actual.argmax())
        rows = lens.read(logits, produced, Labels())
        # Transformers returns each block's input; entry i + 1 is block i's output.
        # The last entry is skipped because some families normalize it first.
        states = torch.stack([h[0, -1] for h in result.hidden_states[1:-1]])
        projected = model.get_output_embeddings()(final_norm(model)(states)).float()
        cap = getattr(model.config, "final_logit_softcapping", None)
        if cap:
            projected = torch.tanh(projected / cap) * cap
        earlier = projected.softmax(-1)
    lens.close()
    # Closed, the lens keeps nothing from later forward passes. (Transformers leaves
    # hooks of its own on the blocks, so counting hooks would not show this.)
    with torch.inference_mode():
        model(input_ids=PROMPT)
    assert lens.hooks == [] and lens.states == {}
    assert [row["layer"] for row in rows] == list(range(len(blocks)))

    last = rows[-1]
    values, ids = actual.topk(TOP)
    assert [guess["id"] for guess in last["top"]] == ids.tolist()
    assert [guess["probability"] for guess in last["top"]] == pytest.approx(
        values.tolist(), abs=1e-5
    )
    assert last["rank"] == 1
    assert last["probability"] == pytest.approx(float(actual[produced]), abs=1e-5)

    for row, expected in zip(rows[:-1], earlier, strict=True):
        assert row["top"][0]["id"] == int(expected.argmax())
        assert row["top"][0]["text"] == f"<{int(expected.argmax())}>"
        assert row["probability"] == pytest.approx(float(expected[produced]), abs=1e-5)
        assert row["rank"] == int((expected > expected[produced]).sum()) + 1


def test_reading_that_disagrees_with_the_model_is_refused():
    model = tiny("gemma2")
    lens = LensCapture(model, transformer_blocks(model))
    assert lens.softcap == 30
    lens.softcap = None  # Read the blocks without Gemma 2's logit squashing.
    with torch.inference_mode():
        logits = model(input_ids=PROMPT).logits[0, -1].float()
        with pytest.raises(ValueError, match="does not reproduce"):
            lens.read(logits, int(logits.argmax()), Labels())
    lens.close()


def test_final_norm_under_an_unknown_name_fails_the_check_instead_of_misreading(
    monkeypatch,
):
    monkeypatch.setattr("dihedra.lens.FINAL_NORMS", ())
    model = tiny("llama")
    lens = LensCapture(model, transformer_blocks(model))
    assert isinstance(lens.norm, torch.nn.Identity)
    with torch.inference_mode():
        logits = model(input_ids=PROMPT).logits[0, -1].float()
        with pytest.raises(ValueError, match="does not reproduce"):
            lens.read(logits, int(logits.argmax()), Labels())
    lens.close()
    with pytest.raises(ValueError, match="blocks and output head"):
        LensCapture(model, [])


def test_model_without_a_final_norm_is_read_through_its_head():
    from transformers import OpenAIGPTConfig, OpenAIGPTLMHeadModel

    torch.manual_seed(3)
    model = OpenAIGPTLMHeadModel(
        OpenAIGPTConfig(vocab_size=64, n_embd=32, n_layer=3, n_head=2, n_positions=64)
    ).eval()
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(40)
    lens = LensCapture(model, transformer_blocks(model))
    assert isinstance(lens.norm, torch.nn.Identity)
    with torch.inference_mode():
        logits = model(input_ids=PROMPT).logits[0, -1].float()
        rows = lens.read(logits, int(logits.argmax()), Labels())
    lens.close()
    assert rows[-1]["rank"] == 1
    assert rows[-1]["probability"] == pytest.approx(float(logits.softmax(-1).max()))


def tokens(client, rid):
    events = client.get(f"/api/runs/{rid}/export").json()["events"]
    return [event for event in events if event["type"] == "token"]


def test_run_streams_a_reading_per_block_for_each_token(tmp_path, tiny_qwen):
    folder, _, _ = tiny_qwen
    with TestClient(create_app(tmp_path / "data")) as client:
        client.get("/")
        model = client.post("/api/models", json={"path": str(folder)}).json()
        assert model["capabilities"]["lens"]
        assert model["capabilities"]["lens_reason"] == ""
        settings = {
            "model_id": model["id"],
            "prompt": "the capital of France is",
            "chat": False,
            "max_new_tokens": 4,
            "temperature": 0,
            "device": "cpu",
            "capture_lens": True,
        }
        run = wait(client, client.post("/api/runs", json=settings).json()["id"])
        assert run["status"] == "completed", run
        assert run["manifest"]["lens_capture"] is True
        assert "Logit lens" in run["manifest"]["lens_method"]
        events = tokens(client, run["id"])
        assert len(events) == len(run["output_token_ids"])
        for event in events:
            rows = event["lens"]
            assert [row["layer"] for row in rows] == [0, 1]
            best = event["candidates"][0]
            assert rows[-1]["top"][0]["id"] == best["id"] == event["token_id"]
            assert rows[-1]["top"][0]["text"] == best["text"]
            assert rows[-1]["probability"] == pytest.approx(best["probability"])
            assert rows[-1]["rank"] == 1
            for row in rows:
                assert len(row["top"]) == TOP
                assert 0 <= row["probability"] <= 1 and row["rank"] >= 1

        # Sampling can produce a token that is not the model's first choice.
        sampled = wait(
            client,
            client.post(
                "/api/runs", json={**settings, "temperature": 1.5, "seed": 5}
            ).json()["id"],
        )
        assert sampled["status"] == "completed", sampled
        for event in tokens(client, sampled["id"]):
            last = event["lens"][-1]
            ranked = [c["id"] for c in event["candidates"]]
            if event["token_id"] in ranked:
                assert last["rank"] == ranked.index(event["token_id"]) + 1
            else:
                assert last["rank"] > len(ranked)

        plain = wait(
            client,
            client.post("/api/runs", json={**settings, "capture_lens": False}).json()[
                "id"
            ],
        )
        assert plain["manifest"]["lens_capture"] is False
        assert plain["manifest"]["lens_method"] is None
        assert all("lens" not in event for event in tokens(client, plain["id"]))
        assert plain["output_token_ids"] == run["output_token_ids"]


def test_gguf_declines_the_lens_and_any_loadable_architecture_can_opt_in(
    tmp_path, tiny_qwen, tiny_gguf
):
    from transformers import CohereConfig, CohereForCausalLM, GPTNeoConfig
    from transformers import GPTNeoForCausalLM as Neo

    shared = dict(vocab_size=16, hidden_size=32, max_position_embeddings=128)
    builds = {
        # Outside the tested list, and the reading reproduces the model: it works.
        "gpt_neo": Neo(
            GPTNeoConfig(
                **shared,
                num_layers=2,
                num_heads=2,
                intermediate_size=64,
                attention_types=[[["global"], 2]],
            )
        ),
        # Cohere scales its logits after the head, so the reading is refused.
        "cohere": CohereForCausalLM(
            CohereConfig(
                **shared,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
            )
        ),
    }
    path, _ = tiny_gguf
    with TestClient(create_app(tmp_path / "data")) as client:
        client.get("/")
        native = client.post("/api/models", json={"path": str(path)}).json()
        assert native["capabilities"]["lens"] is False
        assert "GGUF" in native["capabilities"]["lens_reason"]
        denied = client.post(
            "/api/runs",
            json={
                "model_id": native["id"],
                "prompt": "Hello",
                "chat": False,
                "capture_lens": True,
            },
        )
        assert denied.status_code == 400 and "GGUF" in denied.json()["detail"]

        outcomes = {}
        for family, built in builds.items():
            folder = tmp_path / family
            built.save_pretrained(folder)
            tiny_qwen[2].save_pretrained(folder)
            model = client.post("/api/models", json={"path": str(folder)}).json()
            assert model["family"] == family and model["inference_ready"], model
            capabilities = model["capabilities"]
            assert capabilities["lens"] and capabilities["attention"]
            assert capabilities["verified"] is False
            settings = {
                "model_id": model["id"],
                "prompt": "Hello world",
                "chat": False,
                "max_new_tokens": 2,
                "temperature": 0,
                "device": "cpu",
            }
            run = wait(
                client,
                client.post(
                    "/api/runs", json={**settings, "capture_lens": True}
                ).json()["id"],
            )
            outcomes[family] = run
            plain = wait(client, client.post("/api/runs", json=settings).json()["id"])
            assert plain["status"] == "completed", plain
        assert outcomes["gpt_neo"]["status"] == "completed", outcomes["gpt_neo"]
        assert all(
            len(event["lens"]) == 2
            for event in tokens(client, outcomes["gpt_neo"]["id"])
        )
        assert outcomes["cohere"]["status"] == "failed"
        assert (
            "does not reproduce this model's own output" in outcomes["cohere"]["error"]
        )
        assert "Turn off Capture logit lens" in outcomes["cohere"]["error"]
