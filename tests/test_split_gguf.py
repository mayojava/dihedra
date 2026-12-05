"""A GGUF checkpoint split into parts opens, reads and generates like a single file."""

import shutil

import numpy as np
import pytest
from conftest import write_gguf
from fastapi.testclient import TestClient
from test_api import wait

from dihedra.app import create_app
from dihedra.catalog import Catalog, ModelError
from dihedra.gguf_reader import checkpoints, split_parts


@pytest.fixture
def split_gguf(tmp_path, tiny_qwen):
    """The same weights as one file and as three parts."""
    folder = tmp_path / "split"
    for directory in (tmp_path / "whole", folder):
        directory.mkdir()
    whole, _ = write_gguf(tmp_path / "whole" / "tiny-qwen-q4.gguf", tiny_qwen[1])
    write_gguf(folder / "tiny-qwen-q4.gguf", tiny_qwen[1], split_max_tensors=9)
    parts = sorted(folder.iterdir())
    assert [part.name for part in parts] == [
        f"tiny-qwen-q4-0000{i}-of-00003.gguf" for i in (1, 2, 3)
    ]
    return whole, parts


def test_part_names_resolve_to_one_checkpoint(tmp_path):
    second = tmp_path / "Model-Q4_K_M-00002-of-00003.gguf"
    assert [part.name for part in split_parts(second)] == [
        f"Model-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)
    ]
    single = tmp_path / "Model-Q4_K_M.gguf"
    assert split_parts(single) == [single]
    assert checkpoints([second, split_parts(second)[2], single]) == [
        split_parts(second)[0],
        single,
    ]


def test_any_part_or_the_folder_opens_the_whole_checkpoint(tmp_path, split_gguf):
    whole, parts = split_gguf
    catalog = Catalog(tmp_path / "catalog")
    single = catalog.register(str(whole))
    model = catalog.register(str(parts[1]))
    assert model["id"] == catalog.register(str(parts[0]))["id"]
    assert model["id"] == catalog.register(str(parts[0].parent))["id"]
    assert model["name"] == "tiny-qwen-q4" and model["inference_ready"]
    assert model["gguf_file"] == str(parts[0])
    assert [file["path"] for file in model["files"]] == [str(part) for part in parts]
    assert model["storage_bytes"] == sum(part.stat().st_size for part in parts)
    assert model["tensor_count"] == single["tensor_count"]
    assert model["parameters"] == single["parameters"]
    assert model["config"] == single["config"]

    # Every tensor reads the same values whichever part holds it.
    names = [t["name"] for t in catalog.search(single["id"], limit=100)["items"]]
    homes = set()
    for name in names:
        ours = catalog.search(model["id"], contains=name)["items"][0]
        theirs = catalog.search(single["id"], contains=name)["items"][0]
        homes.add(ours["file"])
        np.testing.assert_array_equal(
            catalog.tile(ours["id"], rows=4, cols=4)["values"],
            catalog.tile(theirs["id"], rows=4, cols=4)["values"],
        )
    assert homes == {str(part) for part in parts}


def test_incomplete_and_renamed_parts_explain_themselves(tmp_path, split_gguf):
    _, parts = split_gguf
    catalog = Catalog(tmp_path / "catalog")
    renamed = tmp_path / "renamed.gguf"
    shutil.copy(parts[0], renamed)
    with pytest.raises(ModelError, match="describes 3 parts"):
        catalog.register(str(renamed))
    parts[2].unlink()
    with pytest.raises(ModelError, match="3 parts and 1 are not in this folder"):
        catalog.register(str(parts[0]))


def test_split_checkpoint_uploads_and_generates_like_the_single_file(
    tmp_path, split_gguf
):
    whole, parts = split_gguf
    with TestClient(create_app(tmp_path / "data")) as client:
        client.get("/")
        uploaded = client.post(
            "/api/models/upload",
            files=[("files", (part.name, part.read_bytes())) for part in parts],
        )
        assert uploaded.status_code == 200, uploaded.text
        assert len(uploaded.json()["files"]) == 3
        two = client.post(
            "/api/models/upload",
            files=[
                ("files", (parts[0].name, parts[0].read_bytes())),
                ("files", ("other.gguf", whole.read_bytes())),
            ],
        )
        assert two.status_code == 400 and "one GGUF checkpoint" in two.text

        outputs = []
        for source in (whole, parts[0]):
            model = client.post("/api/models", json={"path": str(source)}).json()
            run = wait(
                client,
                client.post(
                    "/api/runs",
                    json={
                        "model_id": model["id"],
                        "prompt": "Hello world",
                        "chat": False,
                        "max_new_tokens": 3,
                        "temperature": 0,
                        "device": "cpu",
                        "capture_attention": True,
                    },
                ).json()["id"],
            )
            assert run["status"] == "completed", run
            assert run["manifest"]["attention_capture"] is True
            outputs.append(run["output_token_ids"])
        assert outputs[0] == outputs[1] and len(outputs[0]) == 3
