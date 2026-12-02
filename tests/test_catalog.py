import numpy as np
import pytest

from dihedra.catalog import Catalog, ModelError


def test_real_values_shapes_raw_bytes_and_queries(tmp_path, weights):
    folder, tensors = weights
    c = Catalog(tmp_path / "data")
    m = c.register(str(folder))
    assert m["tensor_count"] == 5
    assert m["parameters"] == sum(t.numel() for t in tensors.values())
    result = c.search(m["id"], contains="up_proj", component="mlp", layer=0)
    assert result["total"] == 1
    t = result["items"][0]
    tile = c.tile(t["id"], row=1, col=1, rows=20, cols=20)
    np.testing.assert_array_equal(tile["values"], [[5.0, -6.0]])
    scalar = c.scalar(t["id"], 1, 2)
    assert scalar["value"] == -6.0
    assert scalar["stored_bytes_little_endian"] == "c0c0"
    scan = c.analyze(t["id"])
    assert scan["mean"] == pytest.approx(5 / 6)
    assert scan["top_abs"][0] == {"row": 1, "col": 2, "value": -6.0}
    assert c.search(m["id"], contains="' OR 1=1 --")["total"] == 0


def test_vectors_scalars_prefixes_and_nonfinite(tmp_path, weights):
    folder, _ = weights
    c = Catalog(tmp_path / "data")
    m = c.register(str(folder))
    records = {t["name"]: t for t in c.search(m["id"])["items"]}
    assert c.tile(records["vector"]["id"])["values"] == [[1.0], [2.0], [3.0]]
    assert c.scalar(records["scalar"]["id"])["value"] == 1.2345678901234567
    assert (
        c.tile(records["cube"]["id"], prefix=[1])["values"]
        == np.arange(12, 24).reshape(3, 4).tolist()
    )
    with pytest.raises(ModelError):
        c.tile(records["cube"]["id"])
    tile = c.tile(records["nonfinite"]["id"])
    assert tile["values"][0][:2] == [None, None]
    assert tile["stats"]["nonfinite"] == 2
    scan = c.analyze(records["nonfinite"]["id"])
    assert scan["finite"] == 2 and scan["nonfinite"] == 2


def test_changed_sources_shards_and_persistence(tmp_path, weights):
    folder, _ = weights
    directory = tmp_path / "data"
    c = Catalog(directory)
    m = c.register(str(folder))
    assert Catalog(directory).model(m["id"])["id"] == m["id"]
    t = c.search(m["id"])["items"][0]
    path = folder / "model.safetensors"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ModelError, match="changed"):
        c.tile(t["id"])
    (folder / "model.safetensors.index.json").write_text(
        '{"weight_map":{"x":"../escape.safetensors"}}'
    )
    with pytest.raises(ModelError, match="shard path"):
        c.register(str(folder))
