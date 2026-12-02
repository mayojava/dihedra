import io
import zipfile

import gguf
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from test_api import wait

from dihedra.app import create_app
from dihedra.attention import attention_budget
from dihedra.catalog import Catalog


def test_gguf_metadata_block_decoding_and_upload(tmp_path, tiny_gguf):
    path, _ = tiny_gguf
    catalog = Catalog(tmp_path / "catalog")
    model = catalog.register(str(path))
    assert model["format"] == "gguf" and model["inference_ready"]
    assert model["quantization"] == "Q4_0"
    record = catalog.search(model["id"], contains="blk.0.ffn_up.weight")["items"][0]
    reader = gguf.GGUFReader(path)
    source = next(t for t in reader.tensors if t.name == record["name"])
    expected = gguf.quants.dequantize(source.data, source.tensor_type)
    np.testing.assert_array_equal(
        catalog.tile(record["id"], row=5, col=7, rows=3, cols=10)["values"],
        expected[5:8, 7:17],
    )
    # Independent Q4_0 block decode: float16 scale, then low/high 4-bit lanes.
    raw = source.data.reshape(-1)[:18].copy()
    scale = np.frombuffer(raw[:2].tobytes(), dtype="<f2")[0]
    codes = np.concatenate([raw[2:] & 15, raw[2:] >> 4]).astype(np.int16) - 8
    np.testing.assert_array_equal(
        catalog.tile(record["id"], rows=1, cols=32)["values"][0], codes * float(scale)
    )
    scalar = catalog.scalar(record["id"], 5, 7)
    assert scalar["value"] == float(expected[5, 7])
    assert scalar["stored_bytes_little_endian"] is None
    assert len(scalar["quantization_block"]["block_bytes_hex"]) == 36
    scan = catalog.analyze(record["id"])
    assert scan["mean"] == pytest.approx(float(expected.astype(np.float64).mean()))
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        result = client.post(
            "/api/models/upload", files=[("files", ("model.gguf", path.read_bytes()))]
        )
        assert result.status_code == 200, result.text
        assert result.json()["format"] == "gguf"


def test_transformers_attention_matches_independent_forward(tmp_path, tiny_qwen):
    folder, model, tokenizer = tiny_qwen
    model.set_attn_implementation("eager")
    inputs = tokenizer("Hello world", return_tensors="pt")
    with torch.inference_mode():
        reference = model(**inputs, output_attentions=True)
    with TestClient(create_app(tmp_path / "data")) as client:
        client.get("/")
        model_id = client.post("/api/models", json={"path": str(folder)}).json()["id"]
        rid = client.post(
            "/api/runs",
            json={
                "model_id": model_id,
                "prompt": "Hello world",
                "chat": False,
                "max_new_tokens": 2,
                "temperature": 0,
                "device": "cpu",
                "capture_attention": True,
            },
        ).json()["id"]
        run = wait(client, rid)
        assert run["status"] == "completed", run
        manifest = client.get(f"/api/runs/{rid}/attention").json()
        assert manifest["layers"] == [0, 1] and manifest["heads"] == 2
        for layer in [0, 1]:
            for head in [0, 1]:
                result = client.get(
                    f"/api/runs/{rid}/attention/0?layer={layer}&head={head}"
                ).json()
                np.testing.assert_allclose(
                    result["values"],
                    reference.attentions[layer][0, head].numpy(),
                    atol=1e-6,
                )
        invalid = client.get(f"/api/runs/{rid}/attention/0?layer=99&head=0")
        assert invalid.status_code == 400
        archive = client.get(f"/api/runs/{rid}/attention/download")
        with zipfile.ZipFile(io.BytesIO(archive.content)) as files:
            assert "manifest.json" in files.namelist()
            with np.load(
                io.BytesIO(files.read("frame-0000.npz")), allow_pickle=False
            ) as arrays:
                assert arrays["layer_0"].shape == (2, 2, 2)


def test_native_quantized_attention_matches_reconstructed_reference(
    tmp_path, tiny_gguf
):
    path, reference = tiny_gguf
    with TestClient(create_app(tmp_path / "data")) as client:
        client.get("/")
        model_id = client.post("/api/models", json={"path": str(path)}).json()["id"]
        settings = {
            "model_id": model_id,
            "prompt": "Hello",
            "chat": False,
            "max_new_tokens": 3,
            "temperature": 0,
            "device": "cpu",
            "capture_attention": True,
        }
        response = client.post("/api/runs", json=settings)
        assert response.status_code == 200, response.text
        rid = response.json()["id"]
        run = wait(client, rid)
        assert run["status"] == "completed", run
        events = client.get(f"/api/runs/{rid}/export").json()["events"]
        ids = next(e["prompt_token_ids"] for e in events if e["type"] == "started")
        with torch.inference_mode():
            expected = reference(input_ids=torch.tensor([ids]), output_attentions=True)
        for layer in [0, 1]:
            for head in [0, 1]:
                data = client.get(
                    f"/api/runs/{rid}/attention/0?layer={layer}&head={head}"
                ).json()
                assert data["source"].startswith("llama.cpp native")
                np.testing.assert_allclose(
                    data["values"],
                    expected.attentions[layer][0, head].numpy(),
                    atol=1e-3,
                    rtol=1e-3,
                )
                np.testing.assert_allclose(
                    np.asarray(data["values"]).sum(-1), 1, atol=2e-6
                )
                assert np.triu(np.asarray(data["values"]), 1).max() == 0
        manifest = client.get(f"/api/runs/{rid}/attention").json()
        if len(manifest["frames"]) > 1:
            decode = client.get(f"/api/runs/{rid}/attention/1?layer=1&head=1").json()
            assert decode["rows"] == 1 and decode["cols"] == len(ids) + 1
            assert decode["query_positions"] == [len(ids)]
        # Observing native softmax must preserve the sampled greedy execution.
        settings["capture_attention"] = False
        second = client.post("/api/runs", json=settings).json()["id"]
        assert wait(client, second)["output_token_ids"] == run["output_token_ids"]
        settings["max_new_tokens"] = 128
        oversized = client.post("/api/runs", json=settings).json()["id"]
        rejected = wait(client, oversized)
        assert rejected["status"] == "failed"
        assert "128-token model context" in rejected["error"]
        rejected_events = client.get(f"/api/runs/{oversized}/export").json()["events"]
        assert not any(event["type"] == "token" for event in rejected_events)


def test_attention_budget_rejected_before_forward():
    with pytest.raises(ValueError, match="128"):
        attention_budget(100, 29, 24, 14)
    with pytest.raises(ValueError, match="64 MiB"):
        attention_budget(96, 32, 80, 64)
