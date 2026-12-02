import time

import pytest
import torch
from fastapi.testclient import TestClient

from lattice.app import create_app


def test_import_upload_auth_queries_and_compare(tmp_path, weights):
    folder, _ = weights
    with TestClient(create_app(tmp_path / "data")) as client:
        assert client.get("/api/models").status_code == 401
        assert client.get("/").status_code == 200
        assert (
            client.post(
                "/api/models",
                json={"path": str(folder)},
                headers={"origin": "https://example.com"},
            ).status_code
            == 403
        )
        response = client.post("/api/models", json={"path": str(folder)})
        assert response.status_code == 200, response.text
        model = response.json()
        tid = client.get(f"/api/models/{model['id']}/tensors?contains=up_proj").json()[
            "items"
        ][0]["id"]
        assert (
            client.post(f"/api/tensors/{tid}/tile", json={"rows": 129}).status_code
            == 422
        )
        assert (
            client.post(f"/api/tensors/{tid}/tile", json={"row": 999}).status_code
            == 400
        )
        assert (
            client.post(
                "/api/runs", json={"model_id": model["id"], "prompt": "Hello"}
            ).status_code
            == 400
        )
        compare = client.post("/api/comparisons", json={"a": tid, "b": tid}).json()
        assert compare["max_abs_delta"] == 0
        assert (
            client.post(
                "/api/models/upload", files=[("files", ("../bad.safetensors", b"bad"))]
            ).status_code
            == 400
        )
        response = client.post(
            "/api/models/upload",
            files=[
                (
                    "files",
                    (
                        "copy/model.safetensors",
                        (folder / "model.safetensors").read_bytes(),
                    ),
                )
            ],
        )
        assert response.status_code == 200, response.text
        assert response.json()["tensor_count"] == 5
        copy = response.json()
        other = client.get(f"/api/models/{copy['id']}/tensors?contains=up_proj").json()[
            "items"
        ][0]["id"]
        compare = client.post("/api/comparisons", json={"a": tid, "b": other})
        assert compare.status_code == 400  # Missing config prevents implicit alignment.
        assert "architectures differ" in compare.json()["detail"]


def test_comparison_uses_changed_weights(tmp_path, weights):
    from safetensors.torch import save_file

    folder, tensors = weights
    other = tmp_path / "edited"
    other.mkdir()
    modified = {name: value.clone() for name, value in tensors.items()}
    modified["model.layers.0.mlp.up_proj.weight"][0, 0] = 2
    save_file(modified, other / "model.safetensors")
    (other / "config.json").write_text((folder / "config.json").read_text())
    with TestClient(create_app(tmp_path / "data")) as client:
        client.get("/")
        models = [
            client.post("/api/models", json={"path": str(p)}).json()
            for p in [folder, other]
        ]
        ids = [
            client.get(f"/api/models/{m['id']}/tensors?contains=up_proj").json()[
                "items"
            ][0]["id"]
            for m in models
        ]
        result = client.post("/api/comparisons", json={"a": ids[0], "b": ids[1]}).json()
        assert result["delta"] == [[1, 0, 0], [0, 0, 0]]
        assert result["mean_abs_delta"] == pytest.approx(1 / 6)


def wait(client, rid):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        run = client.get(f"/api/runs/{rid}").json()
        if run["status"] in ["completed", "cancelled", "failed"]:
            return run
        time.sleep(0.05)
    pytest.fail("Inference did not finish in time")


def test_qwen_real_forward_parity_stream_and_cancel(tmp_path, tiny_qwen):
    folder, model, tokenizer = tiny_qwen
    with torch.inference_mode():
        baseline = model(**tokenizer("Hello", return_tensors="pt"))
        expected = int(baseline.logits[0, -1].argmax().item())
        probabilities = baseline.logits[0, -1].float().softmax(-1)
    with TestClient(create_app(tmp_path / "data")) as client:
        client.get("/")
        m = client.post("/api/models", json={"path": str(folder)}).json()
        assert m["inference_ready"]
        settings = {
            "model_id": m["id"],
            "prompt": "Hello",
            "chat": False,
            "max_new_tokens": 3,
            "temperature": 0,
            "device": "cpu",
            "trace_layers": [0],
        }
        response = client.post("/api/runs", json=settings)
        assert response.status_code == 200, response.text
        rid = response.json()["id"]
        run = wait(client, rid)
        assert run["status"] == "completed", run
        assert run["output_token_ids"][0] == expected
        export = client.get(f"/api/runs/{rid}/export").json()
        tokens = [e for e in export["events"] if e["type"] == "token"]
        assert tokens[0]["token_id"] == expected
        assert tokens[0]["phase"] == "prefill"
        assert tokens[0]["activations"][0]["width"] == 32
        assert sum(c["probability"] for c in tokens[0]["candidates"]) + tokens[0][
            "other_probability"
        ] == pytest.approx(1)
        for candidate in tokens[0]["candidates"]:
            assert candidate["probability"] == pytest.approx(
                float(probabilities[candidate["id"]]), rel=1e-5
            )
        events = client.get(f"/api/runs/{rid}/events").text
        assert '"type": "completed"' in events
        assert "id: 1" in events
        last = export["events"][-1]["seq"]
        assert "data:" not in client.get(f"/api/runs/{rid}/events?after={last}").text
        settings["max_new_tokens"] = 100
        rid = client.post("/api/runs", json=settings).json()["id"]
        assert client.post(f"/api/runs/{rid}/cancel").status_code == 200
        assert wait(client, rid)["status"] == "cancelled"
