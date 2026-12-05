"""Making a smaller GGUF from one in the library with the bundled llama.cpp."""

import subprocess
import sys
import time

import pytest
import torch
from conftest import write_gguf
from fastapi.testclient import TestClient
from test_api import wait

import dihedra.quantizer as quantizer
from dihedra.app import create_app


@pytest.fixture
def wide_gguf(tmp_path):
    """A 32-bit GGUF with rows of 256, so the K formats apply to it."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(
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
    path = tmp_path / "wide-f32.gguf"
    write_gguf(path, Qwen2ForCausalLM(config).eval(), full_precision=True)
    return path


def opened(client, path):
    client.get("/")
    return client.post("/api/models", json={"path": str(path)}).json()


def finished(client):
    deadline = time.time() + 60
    while time.time() < deadline:
        job = client.get("/api/quantize/jobs").json()[0]
        if job["status"] not in ("running", "cancelling"):
            return job
        time.sleep(0.05)
    raise AssertionError("The quantization did not finish.")


def test_quantizes_a_gguf_into_a_smaller_one_that_runs(tmp_path, wide_gguf):
    with TestClient(create_app(tmp_path / "app")) as client:
        source = opened(client, wide_gguf)
        options = client.get(f"/api/models/{source['id']}/quantize").json()
        assert options["available"] and options["note"] is None
        assert options["source"] == {
            "quantization": "ALL_F32",
            "bytes": source["storage_bytes"],
            "full_precision": True,
        }
        targets = {target["id"]: target for target in options["targets"]}
        assert targets["Q4_K_M"]["bits_per_weight"] == 4.5
        assert targets["Q8_0"]["estimated_bytes"] > targets["Q4_K_M"]["estimated_bytes"]
        assert targets["Q4_K_M"]["fit"]["verdict"] and targets["Q4_K_M"]["needs"]

        started = client.post(
            f"/api/models/{source['id']}/quantize", json={"target": "Q4_K_M"}
        ).json()
        assert started["status"] == "running" and started["target"] == "Q4_K_M"
        job = finished(client)
        assert job["status"] == "completed", job
        models = {model["id"]: model for model in client.get("/api/models").json()}
        made = models[job["result_model_id"]]
        assert made["name"] == "wide.Q4_K_M" and made["quantization"] == "Q4_K_M"
        # llama.cpp chose the types: most weights at 4 bits, the sensitive ones at 6.
        assert {"Q4_K", "Q6_K"} <= set(made["dtypes"])
        assert made["storage_bytes"] < source["storage_bytes"] / 5
        assert job["written_bytes"] == made["storage_bytes"]
        # The estimate shown beforehand is close to what was written.
        assert made["storage_bytes"] == pytest.approx(
            targets["Q4_K_M"]["estimated_bytes"], rel=0.15
        )
        assert made["provenance"]["quantized"] == {
            "source_model_id": source["id"],
            "source_name": "wide-f32",
            "source_quantization": "ALL_F32",
            "target": "Q4_K_M",
            "tool": options["tool"],
        }
        folder = tmp_path / "app" / "quantized"
        assert [path.name for path in folder.iterdir()] == ["wide.Q4_K_M.gguf"]

        run = client.post(
            "/api/runs",
            json=dict(
                model_id=made["id"],
                prompt="Hello world",
                chat=False,
                device="cpu",
                temperature=0,
                max_new_tokens=3,
            ),
        ).json()
        assert wait(client, run["id"])["status"] == "completed"

        # The same target again gets its own file instead of replacing the first.
        client.post(f"/api/models/{source['id']}/quantize", json={"target": "Q4_K_M"})
        assert finished(client)["status"] == "completed"
        assert sorted(path.name for path in folder.iterdir()) == [
            "wide.Q4_K_M-2.gguf",
            "wide.Q4_K_M.gguf",
        ]


def test_quantizing_says_what_it_starts_from(tmp_path, tiny_gguf, tiny_qwen):
    with TestClient(create_app(tmp_path / "app")) as client:
        already = opened(client, tiny_gguf[0])
        options = client.get(f"/api/models/{already['id']}/quantize").json()
        assert not options["source"]["full_precision"]
        assert "already quantized (Q4_0)" in options["note"]
        assert [t["id"] for t in options["targets"] if t["same"]] == ["Q4_0"]
        # Allowed all the same: it is the user's file and their choice.
        client.post(f"/api/models/{already['id']}/quantize", json={"target": "Q8_0"})
        job = finished(client)
        assert job["status"] == "completed", job

        unknown = client.post(
            f"/api/models/{already['id']}/quantize", json={"target": "Q9_X"}
        )
        assert unknown.status_code == 400

        weights = opened(client, tiny_qwen[0])
        options = client.get(f"/api/models/{weights['id']}/quantize").json()
        assert not options["available"] and "GGUF" in options["reason"]
        refused = client.post(
            f"/api/models/{weights['id']}/quantize", json={"target": "Q4_K_M"}
        )
        assert refused.status_code == 400 and "GGUF" in refused.json()["detail"]


def test_a_running_quantization_can_be_stopped_and_reports_failure(
    tmp_path, tiny_gguf, monkeypatch
):
    launch = subprocess.Popen
    script = {"code": "import time; time.sleep(60)"}
    monkeypatch.setattr(
        quantizer.subprocess,
        "Popen",
        lambda command, **options: launch(
            [sys.executable, "-c", script["code"]], **options
        ),
    )
    with TestClient(create_app(tmp_path / "app")) as client:
        source = opened(client, tiny_gguf[0])
        url = f"/api/models/{source['id']}/quantize"
        job = client.post(url, json={"target": "Q4_K_M"}).json()
        busy = client.post(url, json={"target": "Q8_0"})
        assert (
            busy.status_code == 400 and "Another quantization" in busy.json()["detail"]
        )
        stopping = client.post(f"/api/quantize/jobs/{job['id']}/cancel").json()
        assert stopping["status"] == "cancelling"
        assert finished(client)["status"] == "cancelled"
        assert client.post("/api/quantize/jobs/none/cancel").status_code == 404

        script["code"] = (
            "print('llama_model_quantize: failed to open the file'); raise SystemExit(1)"
        )
        client.post(url, json={"target": "Q4_K_M"})
        failed = finished(client)
        assert failed["status"] == "failed"
        assert "failed to open the file" in failed["error"]
        # Nothing half-written is left behind, and nothing was added to the library.
        assert list((tmp_path / "app" / "quantized").iterdir()) == []
        assert len(client.get("/api/models").json()) == 1


def test_quantizing_needs_room_on_this_disk(tmp_path, tiny_gguf, monkeypatch):
    machine = quantizer.hardware.machine

    def full_disk(data_dir):
        return {**machine(data_dir), "disk_free_bytes": 1000}

    monkeypatch.setattr(quantizer.hardware, "machine", full_disk)
    with TestClient(create_app(tmp_path / "app")) as client:
        source = opened(client, tiny_gguf[0])
        refused = client.post(
            f"/api/models/{source['id']}/quantize", json={"target": "Q4_K_M"}
        )
        assert refused.status_code == 400 and "of disk" in refused.json()["detail"]
