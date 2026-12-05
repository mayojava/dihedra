"""The quantization lab: one tensor rounded in memory, measured against the original."""

import numpy as np
from fastapi.testclient import TestClient
from safetensors import safe_open

from dihedra.app import create_app


def q4_0(row):
    """Q4_0 written out from its definition, independently of the gguf library."""
    restored = np.empty_like(row)
    for start in range(0, row.size, 32):
        block = row[start : start + 32]
        # The weight furthest from zero, sign kept, is stored as step -8.
        scale = np.float32(np.float16(block[np.abs(block).argmax()] / -8))
        steps = np.clip(np.trunc(block / scale + 8.5), 0, 15) - 8 if scale else 0
        restored[start : start + 32] = steps * scale
    return restored


def opened(client, folder):
    client.get("/")
    model = client.post("/api/models", json={"path": str(folder)}).json()
    listing = client.get(f"/api/models/{model['id']}/tensors?limit=200").json()
    return listing["items"]


def quantize(client, tensor, **body):
    return client.post(f"/api/tensors/{tensor['id']}/quantize", json=body)


def test_lab_rounds_a_tensor_the_way_a_gguf_file_would(tmp_path, tiny_qwen):
    with TestClient(create_app(tmp_path / "app")) as client:
        tensors = opened(client, tiny_qwen[0])
        tensor = next(t for t in tensors if t["shape"] == [64, 32])
        with safe_open(tiny_qwen[0] / "model.safetensors", framework="np") as handle:
            original = handle.get_tensor(tensor["name"]).astype(np.float32)
        expected = np.stack([q4_0(row) for row in original])
        error = (expected - original).astype(np.float64)

        result = quantize(client, tensor, format="Q4_0", row=5, col=9).json()
        assert result["applies"] and result["scope"] == "entire tensor"
        assert result["format"]["bits_per_weight"] == 4.5
        assert result["stored_bits_per_weight"] == 32
        # 64 rows of one 18-byte block each: a 16-bit scale and 32 four-bit steps.
        assert result["bytes"] == 64 * 18
        measured = result["error"]
        np.testing.assert_allclose(
            measured["rms"], np.sqrt((error**2).mean()), rtol=1e-6
        )
        np.testing.assert_allclose(measured["max_abs"], np.abs(error).max(), rtol=1e-6)
        np.testing.assert_allclose(
            measured["relative"],
            np.sqrt((error**2).sum() / (original.astype(np.float64) ** 2).sum()),
            rtol=1e-6,
        )
        assert measured["changed"] == np.count_nonzero(error)
        assert sum(result["histogram"]["counts"]) == original.size
        assert result["histogram"]["limit"] >= measured["max_abs"]
        worst = result["worst_block"]
        assert (worst["row"], worst["col"]) == ((error**2).sum(axis=1).argmax(), 0)

        block = result["block"]
        assert (block["row"], block["start"], block["length"]) == (5, 0, 32)
        assert block["selected"] == 9
        np.testing.assert_allclose(block["values"], original[5], rtol=1e-6)
        np.testing.assert_allclose(block["restored"], expected[5], atol=1e-7)
        # Sixteen allowed values, and every stored weight is one of them.
        assert len(block["grid"]) == 16 and block["grid"] == sorted(block["grid"])
        assert min(block["codes"]) >= -8 and max(block["codes"]) <= 7
        gaps = np.abs(np.subtract.outer(block["restored"], block["grid"])).min(axis=1)
        assert gaps.max() < 1e-7

        # Moving the selection asks for its block alone, without another scan.
        moved = quantize(
            client, tensor, format="Q4_0", row=6, col=0, summary=False
        ).json()
        assert "error" not in moved and "histogram" not in moved
        np.testing.assert_allclose(moved["block"]["restored"], expected[6], atol=1e-7)


def test_lab_explains_formats_and_tensors_it_does_not_fit(tmp_path, tiny_qwen):
    with TestClient(create_app(tmp_path / "app")) as client:
        tensors = opened(client, tiny_qwen[0])
        matrix = next(t for t in tensors if t["shape"] == [64, 32])
        vector = next(t for t in tensors if t["shape"] == [32])
        listed = client.get("/api/quantization/formats").json()
        assert [item["id"] for item in listed][:2] == ["F16", "Q8_0"]
        assert {item["id"]: item["bits_per_weight"] for item in listed}["Q8_0"] == 8.5

        # Fewer bits, more error; an offset per block helps weights far from zero.
        errors = {
            name: quantize(client, matrix, format=name).json()["error"]["relative"]
            for name in ("F16", "Q8_0", "Q5_0", "Q4_0")
        }
        assert errors["F16"] < errors["Q8_0"] < errors["Q5_0"] < errors["Q4_0"]

        rounded = quantize(client, vector, format="Q4_0", row=3).json()
        assert rounded["applies"] and "one-dimensional" in rounded["note"]
        assert rounded["block"]["selected"] == 3 and rounded["block"]["length"] == 32

        # Rows of 32 cannot be cut into blocks of 256.
        skipped = quantize(client, matrix, format="TQ2_0").json()
        assert not skipped["applies"] and "blocks of 256" in skipped["reason"]
        assert "error" not in skipped and "block" not in skipped

        assert quantize(client, matrix, format="Q4_K_M").status_code == 400
        assert quantize(client, matrix, format="Q4_0", row=64).status_code == 400


def test_lab_says_when_a_tensor_was_already_quantized(tmp_path, tiny_gguf):
    with TestClient(create_app(tmp_path / "app")) as client:
        tensors = opened(client, tiny_gguf[0])
        tensor = next(t for t in tensors if t.get("quantized") and t["cols"] % 32 == 0)
        result = quantize(client, tensor, format="Q4_0").json()
        assert result["requantized"] and "already quantized" in result["note"]
        assert result["stored_bits_per_weight"] == 4.5
        # Rounding to the grid it is already on moves nothing.
        assert result["error"]["max_abs"] < 1e-6
