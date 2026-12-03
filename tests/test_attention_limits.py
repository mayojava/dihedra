"""Capture beyond old token/buffer limits using actual CPU and Metal execution."""

import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_api import wait
from test_generation_limits import roomy_model as roomy_model

from dihedra.app import create_app
from dihedra.attention import AttentionWriter, attention_budget
from dihedra.config import generation_defaults


@pytest.mark.parametrize("backend", ["transformers", "gguf-cpu", "gguf-metal"])
def test_large_attention_capture_and_budget_changes(tmp_path, roomy_model, backend):
    from conftest import write_gguf

    if backend == "gguf-metal" and os.environ.get("DIHEDRA_TEST_METAL") != "1":
        pytest.skip("Enable DIHEDRA_TEST_METAL=1 on Apple Silicon")
    folder, model = roomy_model
    native = backend.startswith("gguf")
    path = write_gguf(tmp_path / "roomy.gguf", model, "llama")[0] if native else folder
    data = tmp_path / "app"
    prompt = "H" * 4200 if native else "Hello " * 4200
    with TestClient(create_app(data)) as client:
        client.get("/")
        mid = client.post("/api/models", json={"path": str(path)}).json()["id"]
        base = dict(
            model_id=mid,
            prompt=prompt,
            chat=False,
            device="metal" if backend == "gguf-metal" else "cpu",
            context_length=8192,
            max_new_tokens=2,
            temperature=0,
            capture_attention=True,
        )

        def generate(**changes):
            response = client.post("/api/runs", json={**base, **changes})
            assert response.status_code == 200, response.text
            return wait(client, response.json()["id"])

        bounded = generate()
        assert bounded["status"] == "failed" and "128" in bounded["error"]
        low_memory = generate(
            attention_context_length=8192, attention_max_bytes=64 * 1024**2
        )
        assert (
            low_memory["status"] == "failed"
            and "64 MiB capture budget" in low_memory["error"]
        )
        assert not (data / "runs" / low_memory["id"] / "attention").exists()
        # A successful small capture followed by a larger token budget must
        # rebuild the cached native context, even with unchanged generation context.
        small = generate(
            prompt="Hello",
            attention_context_length=512,
            attention_max_bytes=256 * 1024**2,
        )
        assert small["status"] == "completed", small
        run = generate(attention_context_length=8192, attention_max_bytes=256 * 1024**2)
        assert run["status"] == "completed", run
        assert run["manifest"]["attention_context_length"] == 8192
        assert run["manifest"]["attention_max_bytes"] == 256 * 1024**2
        assert run["manifest"]["attention_estimated_bytes"] > 64 * 1024**2
        manifest = client.get(f"/api/runs/{run['id']}/attention").json()
        assert manifest["uncompressed_bytes"] > 64 * 1024**2
        assert manifest["capture_limits"] == dict(
            context_length=8192, max_bytes=256 * 1024**2
        )
        prefill = manifest["frames"][0]
        assert prefill["keys"] == 4200 and len(prefill["query_positions"]) == 4200
        with np.load(
            data / "runs" / run["id"] / "attention" / prefill["file"]
        ) as arrays:
            values = arrays["layer_0"]
            assert values.nbytes > 16 * 1024**2
            np.testing.assert_array_equal(values[0, 0, :4], [1, 0, 0, 0])
            np.testing.assert_allclose(values[0, -1, :], 1 / 4200, atol=2e-6)
        decode = client.get(f"/api/runs/{run['id']}/attention/1?layer=0&head=1").json()
        assert decode["rows"] == 1 and decode["cols"] == 4201
        assert abs(sum(decode["values"][0]) - 1) < 2e-4
        if native:
            assert decode["execution_device"]["backend"] == (
                "Metal" if backend == "gguf-metal" else "CPU"
            )
        # A completed large capture must not keep its larger byte allowance
        # when only the per-run memory budget changes.
        tightened = generate(
            attention_context_length=8192, attention_max_bytes=64 * 1024**2
        )
        assert (
            tightened["status"] == "failed"
            and "64 MiB capture budget" in tightened["error"]
        )
        lowered = generate(
            attention_context_length=512, attention_max_bytes=256 * 1024**2
        )
        assert lowered["status"] == "failed" and "512" in lowered["error"]


def test_writer_enforces_cumulative_bytes_before_publishing_a_frame(tmp_path):
    writer = AttentionWriter(tmp_path, "test", [0], 1, max_tokens=4, max_bytes=28)
    writer.record(
        0,
        {0: np.array([[[1, 0], [0.5, 0.5]]], dtype=np.float32)},
        [1, 2],
        ["a", "b"],
        [0, 1],
    )
    writer.record(
        1,
        {0: np.full((1, 1, 3), 1 / 3, dtype=np.float32)},
        [1, 2, 3],
        ["a", "b", "c"],
        [2],
    )
    before = json.loads((tmp_path / "manifest.json").read_text())
    assert before["uncompressed_bytes"] == 28
    with pytest.raises(ValueError, match="array budget"):
        writer.record(
            2,
            {0: np.full((1, 1, 4), 0.25, dtype=np.float32)},
            [1, 2, 3, 4],
            ["a", "b", "c", "d"],
            [3],
        )
    assert not (tmp_path / "frame-0002.npz").exists()
    assert json.loads((tmp_path / "manifest.json").read_text()) == before


def test_capture_defaults_are_exposed_and_used(tmp_path, roomy_model, monkeypatch):
    from dihedra import native_runtime

    monkeypatch.setenv("DIHEDRA_ATTENTION_CONTEXT_LENGTH", "512")
    monkeypatch.setenv("DIHEDRA_ATTENTION_MEMORY_MIB", "128")
    monkeypatch.setattr(native_runtime, "capabilities", lambda: {})
    assert generation_defaults()["attention_context_length"] == 512
    assert generation_defaults()["attention_max_bytes"] == 128 * 1024**2
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        defaults = client.get("/api/runtime").json()["generation"]
        assert defaults["attention_context_length"] == 512
        assert defaults["attention_max_bytes"] == 128 * 1024**2
        mid = client.post("/api/models", json={"path": str(roomy_model[0])}).json()[
            "id"
        ]
        response = client.post(
            "/api/runs",
            json=dict(
                model_id=mid,
                prompt="Hello " * 200,
                chat=False,
                device="cpu",
                max_new_tokens=2,
                capture_attention=True,
            ),
        )
        run = wait(client, response.json()["id"])
        assert run["status"] == "completed", run
        assert run["settings"]["attention_context_length"] == 512
        assert run["settings"]["attention_max_bytes"] == 128 * 1024**2


@pytest.mark.parametrize("field", ["attention_context_length", "attention_max_bytes"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_capture_budgets_are_positive_integers(tmp_path, field, value):
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        result = client.post(
            "/api/runs", json={"model_id": "none", "prompt": "Hello", field: value}
        )
        assert result.status_code == 422


def test_capture_estimate_and_configuration_are_validated(monkeypatch):
    assert attention_budget(500, 2, 1, 2, max_tokens=512, max_bytes=4 * 1024**2) > 0
    with pytest.raises(ValueError, match="512"):
        attention_budget(500, 13, 1, 2, max_tokens=512, max_bytes=4 * 1024**2)
    for variable in [
        "DIHEDRA_ATTENTION_CONTEXT_LENGTH",
        "DIHEDRA_ATTENTION_MEMORY_MIB",
    ]:
        for value in ["0", "-1", "invalid", "1.5"]:
            with monkeypatch.context() as scoped:
                scoped.setenv(variable, value)
                with pytest.raises(ValueError, match=variable):
                    generation_defaults()
    monkeypatch.delenv("DIHEDRA_ATTENTION_CONTEXT_LENGTH", raising=False)
    monkeypatch.setenv("LATTICE_ATTENTION_CONTEXT_LENGTH", "1024")
    assert generation_defaults()["attention_context_length"] == 1024
    monkeypatch.setenv("DIHEDRA_ATTENTION_CONTEXT_LENGTH", "2048")
    assert generation_defaults()["attention_context_length"] == 2048
