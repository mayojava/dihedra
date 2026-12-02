"""CPU fallback coverage plus opt-in numerical tests on a real Metal device."""

import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_api import wait

from dihedra import native_gguf
from dihedra.app import create_app


def native_request(tiny_gguf, device):
    path, reference = tiny_gguf
    return {
        "gguf_file": str(path),
        "model_config": reference.config.to_dict(),
        "device": device,
        "capture_attention": True,
    }


def test_missing_metal_falls_back_only_for_automatic(monkeypatch, tiny_gguf):
    monkeypatch.setattr(native_gguf, "metal_device", lambda: None)
    model = native_gguf.NativeQwen(native_request(tiny_gguf, "auto"))
    try:
        assert model.device == "cpu"
        assert "No usable Metal" in model.fallback_reason
        assert not model.model.context_params.offload_kqv
        assert model.model.model_params.n_gpu_layers == 0
    finally:
        model.close()
    with pytest.raises(ValueError, match="No usable Metal"):
        native_gguf.NativeQwen(native_request(tiny_gguf, "metal"))


def test_context_failure_falls_back_without_claiming_gpu(monkeypatch, tiny_gguf):
    import llama_cpp

    constructor = llama_cpp.Llama

    def fail_gpu(*args, **kwargs):
        if kwargs["n_gpu_layers"] == -1:
            raise ValueError("Metal context allocation failed")
        return constructor(*args, **kwargs)

    monkeypatch.setattr(native_gguf, "metal_device", lambda: 123)
    monkeypatch.setattr(llama_cpp, "Llama", fail_gpu)
    model = native_gguf.NativeQwen(native_request(tiny_gguf, "auto"))
    try:
        assert model.device == "cpu"
        assert model.hardware["backend"] == "CPU"
        assert "context allocation failed" in model.fallback_reason
    finally:
        model.close()
    with pytest.raises(ValueError, match="context allocation failed"):
        native_gguf.NativeQwen(native_request(tiny_gguf, "metal"))


@pytest.mark.skipif(
    os.environ.get("DIHEDRA_TEST_METAL") != "1",
    reason="Set DIHEDRA_TEST_METAL=1 on an Apple Silicon Mac with GPU access.",
)
def test_real_metal_attention_device_switching_and_capture_parity(tmp_path, tiny_gguf):
    path, _ = tiny_gguf
    with TestClient(create_app(tmp_path / "app")) as client:
        client.get("/")
        capabilities = client.get("/api/runtime").json()["gguf"]
        assert capabilities["metal"]["available"], capabilities
        mid = client.post("/api/models", json={"path": str(path)}).json()["id"]
        settings = {
            "model_id": mid,
            "prompt": "Hello",
            "chat": False,
            "temperature": 0,
            "max_new_tokens": 3,
            "capture_attention": True,
        }

        def generate(device, capture=True):
            response = client.post(
                "/api/runs",
                json={**settings, "device": device, "capture_attention": capture},
            )
            assert response.status_code == 200, response.text
            run = wait(client, response.json()["id"])
            assert run["status"] == "completed", run
            assert run["manifest"]["device"] == (
                "metal" if device == "auto" else device
            )
            return run

        cpu = generate("cpu")
        gpu = generate("metal")  # The worker must not reuse the CPU context.
        assert gpu["manifest"]["offload_kqv"]
        assert gpu["manifest"]["gpu_layers_requested"] == "all"
        assert gpu["manifest"]["fallback_reason"] is None
        assert cpu["output_token_ids"] == gpu["output_token_ids"]
        cpu_maps = client.get(f"/api/runs/{cpu['id']}/attention").json()
        gpu_maps = client.get(f"/api/runs/{gpu['id']}/attention").json()
        assert len(cpu_maps["frames"]) == len(gpu_maps["frames"]) >= 2
        for frame in gpu_maps["frames"]:
            for layer in [0, 1]:
                assert frame["tensor_devices"][str(layer)]["backend"] == "Metal"
                for head in [0, 1]:
                    suffix = f"/attention/{frame['step']}?layer={layer}&head={head}"
                    a = client.get(f"/api/runs/{cpu['id']}{suffix}").json()
                    b = client.get(f"/api/runs/{gpu['id']}{suffix}").json()
                    assert b["execution_device"]["backend"] == "Metal"
                    assert a["execution_device"]["backend"] == "CPU"
                    np.testing.assert_allclose(
                        a["values"], b["values"], atol=2e-3, rtol=2e-3
                    )
                    np.testing.assert_allclose(
                        np.asarray(b["values"]).sum(-1), 1, atol=2e-5
                    )
                    for row, position in enumerate(b["query_positions"]):
                        assert not np.asarray(b["values"])[row, position + 1 :].any()
        assert generate("metal", False)["output_token_ids"] == gpu["output_token_ids"]
        assert generate("auto")["output_token_ids"] == gpu["output_token_ids"]
        assert generate("cpu")["output_token_ids"] == cpu["output_token_ids"]
