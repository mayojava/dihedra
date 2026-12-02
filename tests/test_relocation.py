import json
import shutil

import pytest

from dihedra.catalog import Catalog
from dihedra.relocate import relocate_catalog


def test_relocation_keeps_ids_history_and_values(tmp_path, weights):
    folder, _ = weights
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    shutil.copytree(folder, old / "models" / "qwen")
    catalog = Catalog(old / ".dihedra")
    model = catalog.register(str(old / "models" / "qwen"))
    tensor = catalog.search(model["id"], contains="up_proj")["items"][0]
    expected = catalog.tile(tensor["id"])["values"]
    with catalog.connect() as db:
        db.execute(
            "INSERT INTO runs VALUES(?,?,?)",
            ("saved", "completed", '{"source_fingerprint":"original"}'),
        )
        db.execute(
            "INSERT INTO events VALUES(?,?,?)", ("saved", 1, '{"type":"completed"}')
        )
    with catalog.connect() as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copytree(old, new)
    shutil.rmtree(old)
    result = relocate_catalog(new / ".dihedra", old, new)
    assert result["models"] == 1 and result["tensors"] == 5
    moved = Catalog(new / ".dihedra")
    assert moved.model(model["id"])["directory"] == str(new / "models" / "qwen")
    assert moved.model(model["id"])["source_fingerprint"] != model["source_fingerprint"]
    assert moved.tile(tensor["id"])["values"] == expected
    with moved.connect() as db:
        assert json.loads(db.execute("SELECT record FROM runs").fetchone()[0]) == {
            "source_fingerprint": "original"
        }
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 1
    assert relocate_catalog(new / ".dihedra", old, new)["models"] == 0


def test_relocation_refuses_changed_weights_before_updating(tmp_path, weights):
    folder, _ = weights
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    shutil.copytree(folder, old / "models")
    catalog = Catalog(old / ".dihedra")
    model = catalog.register(str(old / "models"))
    shutil.copytree(old, new)
    (new / "models/model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        relocate_catalog(new / ".dihedra", old, new)
    assert Catalog(new / ".dihedra").model(model["id"])["source"] == model["source"]
