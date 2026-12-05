"""A response read again by a quantized copy of the model, checked against a second
implementation of the same comparison."""

import copy
import math

import gguf
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from test_api import wait

from dihedra.app import create_app


def rounded_copy(model, kind):
    """The model with every weight matrix rounded, by the gguf library directly."""
    copy_ = copy.deepcopy(model)
    with torch.no_grad():
        for name, parameter in copy_.named_parameters():
            if parameter.dim() == 2 and name.endswith("weight"):
                packed = gguf.quants.quantize(parameter.numpy(), kind)
                parameter.copy_(torch.from_numpy(gguf.quants.dequantize(packed, kind)))
    return copy_


def generate(client, model, **options):
    settings = dict(
        model_id=model["id"],
        prompt="Hello world",
        chat=False,
        device="cpu",
        temperature=0,
        max_new_tokens=4,
        **options,
    )
    response = client.post("/api/runs", json=settings)
    assert response.status_code == 200, response.text
    run = wait(client, response.json()["id"])
    assert run["status"] == "completed", run
    events = client.get(f"/api/runs/{run['id']}/export").json()["events"]
    return run, events


def test_quantized_copy_is_compared_on_the_tokens_the_model_produced(
    tmp_path, tiny_qwen
):
    folder, reference, tokenizer = tiny_qwen
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        model = client.post("/api/models", json={"path": str(folder)}).json()
        before, plain_events = generate(client, model)
        run, events = generate(
            client, model, compare_quantized="Q4_0", capture_lens=True
        )
        kinds = [event["type"] for event in events]
        assert kinds.count("drift") == 1
        assert kinds.index("drift") == len(kinds) - 2 and kinds[-1] == "completed"
        drift = next(event for event in events if event["type"] == "drift")
        produced = run["output_token_ids"]
        assert produced == before["output_token_ids"]

        # The same comparison, done here with plain forward passes.
        prompt = tokenizer("Hello world", return_tensors="pt")["input_ids"]
        ids = torch.cat(
            [prompt, torch.tensor([produced[:-1]], dtype=torch.long)], dim=1
        )
        first = prompt.shape[1] - 1
        copy_ = rounded_copy(reference, gguf.GGMLQuantizationType.Q4_0)
        last = {}
        for label, network in (("a", reference), ("b", copy_)):
            network.model.layers[-1].register_forward_hook(
                lambda module, args, output, label=label: last.update({label: output})
            )
        with torch.inference_mode():
            a = reference(input_ids=ids, output_hidden_states=True)
            b = copy_(input_ids=ids, output_hidden_states=True)
        # Transformers reports the last block after the final norm; the comparison is
        # on what the block itself passed on.
        states = [
            list(result.hidden_states[1:-1]) + [last[label]]
            for label, result in (("a", a), ("b", b))
        ]
        original = torch.log_softmax(a.logits[0, first:], dim=-1)
        rounded = torch.log_softmax(b.logits[0, first:], dim=-1)
        bits = (original.exp() * (original - rounded)).sum(dim=-1) / math.log(2)
        blocks = len(a.hidden_states) - 1

        matrices = [
            p
            for name, p in reference.named_parameters()
            if p.dim() == 2 and name.endswith("weight")
        ]
        done = drift["quantization"]
        assert done["format"] == "Q4_0" and done["stored_bits_per_weight"] == 32
        assert done["tensors_quantized"] == len(matrices)
        assert done["weights_quantized"] == sum(p.numel() for p in matrices)
        assert 4.5 < done["bits_per_weight"] < 6

        assert drift["blocks"] == blocks and len(drift["tokens"]) == len(produced)
        for position, entry in enumerate(drift["tokens"]):
            token = produced[position]
            assert entry["id"] == token
            assert entry["original"]["probability"] == pytest.approx(
                float(original[position, token].exp()), abs=1e-5
            )
            assert entry["quantized"]["probability"] == pytest.approx(
                float(rounded[position, token].exp()), abs=1e-5
            )
            assert entry["original"]["top"]["id"] == int(original[position].argmax())
            assert entry["quantized"]["top"]["id"] == int(rounded[position].argmax())
            assert entry["agrees"] == (
                entry["original"]["top"]["id"] == entry["quantized"]["top"]["id"]
            )
            assert entry["divergence_bits"] == pytest.approx(
                float(bits[position]), abs=1e-5
            )
            for block in range(blocks):
                mine = states[0][block][0, first + position]
                theirs = states[1][block][0, first + position]
                assert entry["drift"][block] == pytest.approx(
                    float((theirs - mine).norm() / mine.norm()), rel=1e-3
                )
            # The lens reads both copies; its last block is each one's real top token.
            assert [row["layer"] for row in entry["lens"]] == list(range(blocks))
            assert entry["lens"][-1]["original"]["id"] == entry["original"]["top"]["id"]
            assert (
                entry["lens"][-1]["quantized"]["id"] == entry["quantized"]["top"]["id"]
            )
        assert drift["lens_available"] and drift["lens_reason"] is None
        assert drift["mean_divergence_bits"] == pytest.approx(
            float(bits.mean()), abs=1e-5
        )
        np.testing.assert_allclose(
            drift["drift_by_block"],
            np.mean([entry["drift"] for entry in drift["tokens"]], axis=0),
            rtol=1e-6,
        )
        # What the original predicted is what the run itself reported while generating.
        tokens = [event for event in events if event["type"] == "token"]
        assert drift["tokens"][0]["original"]["probability"] == pytest.approx(
            tokens[0]["candidates"][0]["probability"], abs=1e-5
        )

        # The rounded weights never serve another run: the next one matches the first.
        after, after_events = generate(client, model)
        assert after["output_token_ids"] == before["output_token_ids"]

        def confidence(recorded):
            return [
                event["candidates"][0]["probability"]
                for event in recorded
                if event["type"] == "token"
            ]

        assert confidence(after_events) == confidence(plain_events)

        # More bits, less drift.
        finer = next(
            event
            for event in generate(client, model, compare_quantized="Q8_0")[1]
            if event["type"] == "drift"
        )
        assert finer["mean_divergence_bits"] < drift["mean_divergence_bits"]
        assert max(finer["drift_by_block"]) < min(drift["drift_by_block"])
        assert finer["lens_available"]


def test_comparison_is_refused_where_it_cannot_run(tmp_path, tiny_qwen, tiny_gguf):
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        weights = client.post("/api/models", json={"path": str(tiny_qwen[0])}).json()
        packed = client.post("/api/models", json={"path": str(tiny_gguf[0])}).json()
        base = dict(prompt="Hello world", chat=False, device="cpu", max_new_tokens=2)
        unknown = client.post(
            "/api/runs",
            json=dict(base, model_id=weights["id"], compare_quantized="Q4_K_M"),
        )
        assert unknown.status_code == 400
        assert "listed quantization formats" in unknown.json()["detail"]
        gguf_run = client.post(
            "/api/runs",
            json=dict(base, model_id=packed["id"], compare_quantized="Q4_0"),
        )
        assert gguf_run.status_code == 400
        assert "Safetensors original" in gguf_run.json()["detail"]
