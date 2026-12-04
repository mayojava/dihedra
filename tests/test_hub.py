"""Hub layout selection, authenticated API boundaries, and real streamed file transfers."""

import hashlib
import json
import re
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from huggingface_hub import ModelCardData, ModelInfo

from dihedra.app import create_app
from dihedra.catalog import Catalog
from dihedra.hub import (
    UNREACHABLE,
    HubDownloads,
    HubError,
    HubProvider,
    file_record,
    safe_file,
)

SHA = "a" * 40


def info_for(contents, **overrides):
    return ModelInfo(
        id="example/tiny-model",
        sha=SHA,
        pipeline_tag="text-generation",
        tags=["safetensors"],
        cardData=ModelCardData(license="apache-2.0").to_dict(),
        siblings=[
            {
                "rfilename": name,
                "size": len(data),
                "blobId": hashlib.sha1(
                    f"blob {len(data)}\0".encode() + data
                ).hexdigest(),
            }
            for name, data in contents.items()
        ],
        **overrides,
    )


def provider_for(tmp_path, contents, **overrides):
    provider = HubProvider(tmp_path)
    info = info_for(contents, **overrides)
    provider.api = SimpleNamespace(model_info=lambda *args, **kwargs: info)
    provider.metadata_json = lambda repo, revision, files, name, maximum=None: (
        json.loads(contents[name])
    )
    provider.metadata_text = lambda repo, revision, files, name, maximum=None: contents[
        name
    ].decode()
    return provider


def contents_for(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def test_compatible_bundle_pins_revision_and_excludes_code(tmp_path, tiny_qwen):
    contents = contents_for(tiny_qwen[0])
    contents.update(
        {
            "evil.py": b"raise Exception()",
            "pytorch_model.bin": b"pickle",
            "unused.safetensors": b"unused",
        }
    )
    provider = provider_for(tmp_path, contents)
    detail = provider.details("example/tiny-model")
    variant = detail["variants"][0]
    assert detail["revision"] == SHA
    assert variant["compatible"] and variant["attention"]
    assert variant["family"] == "qwen2"
    names = {f["name"] for f in variant["files"]}
    assert {"config.json", "model.safetensors", "tokenizer.json"} <= names
    assert not {"evil.py", "pytorch_model.bin", "unused.safetensors"} & names
    assert variant["size"] == sum(len(contents[n]) for n in names)
    search = provider.search("example/tiny-model")
    assert search["items"][0]["license"] == "apache-2.0"


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"model_type": "custom"}, "built-in"),
        ({"quantization_config": {"quant_method": "gptq"}}, "Quantized"),
    ],
)
def test_unsupported_layouts_do_not_offer_inference(
    tmp_path, tiny_qwen, change, reason
):
    contents = contents_for(tiny_qwen[0])
    config = json.loads(contents["config.json"])
    contents["config.json"] = json.dumps({**config, **change}).encode()
    variant = provider_for(tmp_path, contents).details("example/tiny-model")[
        "variants"
    ][0]
    assert not variant["compatible"]
    assert reason in " ".join(variant["reasons"])


def test_sharded_bundle_and_missing_shard(tmp_path, tiny_qwen):
    contents = contents_for(tiny_qwen[0])
    weights = contents.pop("model.safetensors")
    contents["model-00001-of-00002.safetensors"] = weights
    contents["model-00002-of-00002.safetensors"] = weights
    contents["model.safetensors.index.json"] = json.dumps(
        {
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            }
        }
    ).encode()
    variant = provider_for(tmp_path, contents).details("example/tiny-model")[
        "variants"
    ][0]
    assert variant["compatible"]
    assert len([f for f in variant["files"] if f["name"].endswith(".safetensors")]) == 2
    del contents["model-00002-of-00002.safetensors"]
    variant = provider_for(tmp_path, contents).details("example/tiny-model")[
        "variants"
    ][0]
    assert not variant["compatible"] and "missing" in " ".join(variant["reasons"])


def test_gguf_variants_reject_splits_projectors_and_unsafe_paths(tmp_path):
    contents = {
        name: b"data"
        for name in [
            "model-Q4_K_M.gguf",
            "model-Q8_0.gguf",
            "model-00001-of-00002.gguf",
            "mmproj-f16.gguf",
        ]
    }
    variants = provider_for(tmp_path, contents).details("example/tiny-model")[
        "variants"
    ]
    assert len(variants) == 4
    assert sum(v["compatible"] for v in variants) == 2
    assert all(v["attention"] is None and v["check"] == "runtime" for v in variants)
    for name in ["../escape.gguf", "/absolute.gguf", "foo\\bar.gguf", "a/../b.gguf"]:
        with pytest.raises(HubError):
            safe_file(name)
    with pytest.raises(HubError):
        provider_for(tmp_path, {"../escape.gguf": b"bad"}).details("example/tiny-model")
    with pytest.raises(HubError):
        provider_for(tmp_path, contents).details("../bad")
    with pytest.raises(HubError):
        provider_for(tmp_path, contents).details("example/tiny-model", "main")


@contextmanager
def file_server(contents, ignore_range=False, corrupt=False):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            name = self.path.lstrip("/")
            data = contents[name]
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            start, end = map(int, match.groups()) if match else (0, len(data) - 1)
            requests.append((name, start, self.headers.get("Authorization")))
            if ignore_range:
                start, end = 0, len(data) - 1
            self.send_response(200 if ignore_range else 206)
            if not ignore_range:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            payload = data[start : end + 1]
            if corrupt:
                payload = b"x" * len(payload)
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def local_metadata(monkeypatch, provider, base, contents):
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub,
        "get_hf_file_metadata",
        lambda url, **kwargs: SimpleNamespace(
            size=len(contents[url.rsplit("/", 1)[-1]]),
            commit_hash=SHA,
            location=base + "/" + url.rsplit("/", 1)[-1],
        ),
    )


def wait_job(manager, job_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        if job["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            manager.thread.join(timeout=1)
            return job
        time.sleep(0.01)
    pytest.fail("Download did not finish")


def test_real_http_resume_verified_import_and_durable_history(
    tmp_path, tiny_qwen, monkeypatch
):
    contents = contents_for(tiny_qwen[0])
    provider = provider_for(tmp_path, contents)
    provider.api.model_info().tags.append("reasoning")
    catalog = Catalog(tmp_path / "data")
    with file_server(contents) as (base, requests):
        local_metadata(monkeypatch, provider, base, contents)
        manager = HubDownloads(catalog, provider)
        folder_id = hashlib.sha256(f"example/tiny-model@{SHA}".encode()).hexdigest()[
            :20
        ]
        folder = catalog.data_dir / "models" / "hub" / folder_id
        folder.mkdir(parents=True)
        partial = folder / "model.safetensors.incomplete"
        partial.write_bytes(contents["model.safetensors"][:173])
        job = manager.start("example/tiny-model", SHA, "safetensors")
        done = wait_job(manager, job["id"])
        assert done["status"] == "completed", done
        assert done["downloaded_bytes"] == done["total_bytes"]
        assert done["files_done"] == done["files_total"]
        assert any(
            name == "model.safetensors" and start == 173 for name, start, _ in requests
        )
        assert all(auth is None for _, _, auth in requests)
        assert (folder / "model.safetensors").read_bytes() == contents[
            "model.safetensors"
        ]
        assert not partial.exists()
        model = catalog.model(done["model_id"])
        assert model["inference_ready"] and model["family"] == "qwen2"
        assert model["profile"]["reasoning"]["basis"] == "publisher"
        assert (
            Catalog(catalog.data_dir).model(model["id"])["profile"]["reasoning"][
                "value"
            ]
            == "declared"
        )
        assert "files" not in done
        manager.close()
        restored = HubDownloads(catalog, provider)
        assert restored.get(job["id"])["model_id"] == model["id"]
        assert (
            restored.start("example/tiny-model", SHA, "safetensors")["id"] == job["id"]
        )
        assert len(catalog.models()) == 1
        restored.close()


@pytest.mark.parametrize("ignore_range", [False, True])
def test_transfer_cancel_resume_and_ignored_range(tmp_path, monkeypatch, ignore_range):
    content = b"01234567" * 100000
    contents = {"model.gguf": content}
    provider = provider_for(tmp_path, contents)
    item = file_record(provider.api.model_info().siblings[0])
    partial = tmp_path / "model.incomplete"
    cancelled = threading.Event()

    def report(_):
        if partial.exists() and partial.stat().st_size > 0:
            cancelled.set()

    from dihedra.hub import DownloadCancelled, verify

    with file_server(contents, ignore_range=ignore_range) as (base, _):
        local_metadata(monkeypatch, provider, base, contents)
        with pytest.raises(DownloadCancelled):
            provider.transfer(
                "example/tiny-model", SHA, item, partial, report, cancelled
            )
        assert 0 < partial.stat().st_size < len(content)
        cancelled.clear()
        provider.transfer(
            "example/tiny-model", SHA, item, partial, lambda _: None, cancelled
        )
        assert verify(partial, item, cancelled)


def test_checksum_failure_is_not_registered_and_can_retry(
    tmp_path, tiny_qwen, monkeypatch
):
    contents = contents_for(tiny_qwen[0])
    provider = provider_for(tmp_path, contents)
    manager = HubDownloads(Catalog(tmp_path / "data"), provider)
    with file_server(contents, corrupt=True) as (base, _):
        local_metadata(monkeypatch, provider, base, contents)
        job = manager.start("example/tiny-model", SHA, "safetensors")
        failed = wait_job(manager, job["id"])
        assert failed["status"] == "failed" and "checksum" in failed["error"]
        assert manager.catalog.models() == []
    with file_server(contents) as (base, _):
        local_metadata(monkeypatch, provider, base, contents)
        manager.retry(job["id"])
        assert wait_job(manager, job["id"])["status"] == "completed"
    manager.close()


def test_download_api_auth_validation_and_interrupted_job(tmp_path, tiny_qwen):
    data = tmp_path / "data"
    app = create_app(data)
    provider = provider_for(tmp_path, contents_for(tiny_qwen[0]))
    app.state.hub.provider = provider
    entered, release = threading.Event(), threading.Event()

    def transfer(*args):
        entered.set()
        release.wait(5)
        raise HubError("stopped")

    provider.transfer = transfer
    with TestClient(app) as client:
        assert client.get("/api/hub/search").status_code == 401
        client.get("/")
        assert (
            client.get(
                "/api/hub/model", params={"repo_id": "example/tiny-model"}
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/hub/downloads",
                json={"repo_id": "x", "revision": "main", "variant_id": "a"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/hub/downloads",
                json={
                    "repo_id": "example/tiny-model",
                    "revision": SHA,
                    "variant_id": "../file",
                },
            ).status_code
            == 400
        )
        job = client.post(
            "/api/hub/downloads",
            json={
                "repo_id": "example/tiny-model",
                "revision": SHA,
                "variant_id": "safetensors",
            },
        ).json()
        assert entered.wait(5)
        assert (
            client.post(f"/api/hub/downloads/{job['id']}/retry", json={}).status_code
            == 400
        )
        assert (
            client.post(f"/api/hub/downloads/{job['id']}/cancel", json={}).json()[
                "status"
            ]
            == "cancelling"
        )
        release.set()
        assert wait_job(app.state.hub, job["id"])["status"] == "cancelled"
        assert client.get("/api/hub/downloads").json()[0]["id"] == job["id"]
    path = data / "downloads" / f"{job['id']}.json"
    persisted = json.loads(path.read_text())
    persisted["status"] = "downloading"
    path.write_text(json.dumps(persisted))
    restored = HubDownloads(app.state.catalog, provider)
    assert restored.get(job["id"])["status"] == "interrupted"
    assert not app.state.catalog.models()
    restored.close()


def test_large_file_range_path_and_gguf_registration(tmp_path, tiny_gguf, monkeypatch):
    # Exercise bounded ranges without allocating a 50 GB fixture.
    import dihedra.hub as hub

    monkeypatch.setattr(hub, "HTTP_LARGE_FILE_BYTES", 100)
    monkeypatch.setattr(hub, "HTTP_RANGE_BYTES", 4096)
    path = tiny_gguf[0]
    contents = {"quant/" + path.name: path.read_bytes()}
    provider = provider_for(tmp_path, contents)
    manager = HubDownloads(Catalog(tmp_path / "data"), provider)
    with file_server(contents) as (base, requests):
        import huggingface_hub

        monkeypatch.setattr(
            huggingface_hub,
            "get_hf_file_metadata",
            lambda *args, **kwargs: SimpleNamespace(
                size=path.stat().st_size,
                commit_hash=SHA,
                location=base + "/quant/" + path.name,
            ),
        )
        started = manager.start("example/tiny-model", SHA, "quant/" + path.name)
        done = wait_job(manager, started["id"])
        assert done["status"] == "completed", done
        assert len(requests) > 1 and requests[1][1] == 4096
        model = manager.catalog.model(done["model_id"])
        assert model["format"] == "gguf" and model["capabilities"]["attention"]
        assert Path(model["source"]).name == path.name
        assert (
            manager.start("example/tiny-model", SHA, "quant/" + path.name)["id"]
            == done["id"]
        )
    manager.close()


def test_downloaded_checkpoint_generates_with_real_attention(
    tmp_path, tiny_qwen, monkeypatch
):
    from test_api import wait

    contents = contents_for(tiny_qwen[0])
    provider = provider_for(tmp_path, contents)
    app = create_app(tmp_path / "data")
    app.state.hub.provider = provider
    with file_server(contents) as (base, _), TestClient(app) as client:
        local_metadata(monkeypatch, provider, base, contents)
        client.get("/")
        response = client.post(
            "/api/hub/downloads",
            json={
                "repo_id": "example/tiny-model",
                "revision": SHA,
                "variant_id": "safetensors",
            },
        )
        assert response.status_code == 200, response.text
        job = wait_job(app.state.hub, response.json()["id"])
        assert job["status"] == "completed", job
        response = client.post(
            "/api/runs",
            json={
                "model_id": job["model_id"],
                "prompt": "Hello world",
                "chat": False,
                "device": "cpu",
                "max_new_tokens": 2,
                "temperature": 0,
                "capture_attention": True,
            },
        )
        assert response.status_code == 200, response.text
        run = wait(client, response.json()["id"])
        assert run["status"] == "completed", run
        response = client.get(f"/api/runs/{run['id']}/attention/0?layer=1&head=1")
        assert response.status_code == 200
        assert len(response.json()["values"]) == 2
        assert response.json()["values"][0] == [1.0, 0.0]


@contextmanager
def unreliable_server(contents, plan):
    """Serve byte ranges, letting plan(attempt, payload) misbehave.

    plan returns an HTTP error status, or the pieces to send before the connection
    closes. Fewer bytes than the declared length is a dropped connection.
    """
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            data = contents[self.path.lstrip("/")]
            start, end = map(
                int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups()
            )
            requests.append(start)
            payload = data[start : end + 1]
            action = plan(len(requests), payload)
            if isinstance(action, int):
                self.send_error(action)
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                for piece in action:
                    self.wfile.write(piece)
                    self.wfile.flush()
            except OSError:
                pass  # The client gave up on this connection.

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def gguf_download(tmp_path, tiny_gguf, monkeypatch, waits):
    import dihedra.hub as hub

    monkeypatch.setattr(hub, "RETRY_WAITS", waits)
    path = tiny_gguf[0]
    contents = {path.name: path.read_bytes()}
    provider = provider_for(tmp_path, contents)
    return contents, provider, HubDownloads(Catalog(tmp_path / "data"), provider)


def test_dropped_connections_resume_without_the_user(tmp_path, tiny_gguf, monkeypatch):
    contents, provider, manager = gguf_download(
        tmp_path, tiny_gguf, monkeypatch, waits=(0.01,)
    )
    (name, data), fifth = *contents.items(), len(next(iter(contents.values()))) // 5

    # Every connection delivers a fifth of the file and drops. Each attempt adds bytes,
    # so the single pause in the budget is never used up.
    def plan(attempt, payload):
        return [payload[:fifth]] if attempt < 5 else [payload]

    with unreliable_server(contents, plan) as (base, requests):
        local_metadata(monkeypatch, provider, base, contents)
        job = manager.start("example/tiny-model", SHA, name)
        done = wait_job(manager, job["id"])
    assert done["status"] == "completed", done
    assert requests == [0, fifth, 2 * fifth, 3 * fifth, 4 * fifth]
    assert done["retries"] == 4 and done["downloaded_bytes"] == len(data)
    assert Path(done["path"]).read_bytes() == data
    manager.close()


def test_download_fails_once_the_connection_stays_down_and_resumes_on_retry(
    tmp_path, tiny_gguf, monkeypatch
):
    contents, provider, manager = gguf_download(
        tmp_path, tiny_gguf, monkeypatch, waits=(0.01, 0.01)
    )
    name = next(iter(contents))

    def plan(attempt, payload):
        return [payload[:1000]] if attempt == 1 else []

    with unreliable_server(contents, plan) as (base, requests):
        local_metadata(monkeypatch, provider, base, contents)
        job = manager.start("example/tiny-model", SHA, name)
        failed = wait_job(manager, job["id"])
        assert failed["status"] == "failed" and failed["error"] == UNREACHABLE
        # The first attempt added bytes; then one more attempt after each pause.
        assert requests == [0, 1000, 1000]
    partial = manager._folder(manager.jobs[job["id"]]) / (name + ".incomplete")
    assert partial.stat().st_size == 1000
    with file_server(contents) as (base, requests):
        local_metadata(monkeypatch, provider, base, contents)
        manager.retry(job["id"])
        done = wait_job(manager, job["id"])
        assert done["status"] == "completed" and done["retries"] == 0
        assert [start for _, start, _ in requests] == [1000]
    manager.close()


def test_access_errors_are_not_retried(tmp_path, tiny_gguf, monkeypatch):
    contents, provider, manager = gguf_download(
        tmp_path, tiny_gguf, monkeypatch, waits=(0.01, 0.01)
    )
    with unreliable_server(contents, lambda attempt, payload: 403) as (base, requests):
        local_metadata(monkeypatch, provider, base, contents)
        job = manager.start("example/tiny-model", SHA, next(iter(contents)))
        failed = wait_job(manager, job["id"])
    assert failed["status"] == "failed" and "access denied" in failed["error"]
    assert requests == [0] and failed["retries"] == 0
    manager.close()


def test_trickling_connection_is_dropped_so_the_transfer_can_resume(
    tmp_path, monkeypatch
):
    import dihedra.hub as hub
    from dihedra.hub import TransferInterrupted, verify

    monkeypatch.setattr(hub, "STALL_SECONDS", 0.3)
    monkeypatch.setattr(hub, "STALL_BYTES", 100_000)
    contents = {"model.gguf": b"01234567" * 100000}
    provider = provider_for(tmp_path, contents)
    item = file_record(provider.api.model_info().siblings[0])
    partial = tmp_path / "model.incomplete"
    cancelled = threading.Event()

    def trickle(payload):
        for index in range(200):
            yield payload[index * 64 : (index + 1) * 64]
            time.sleep(0.05)

    def plan(attempt, payload):
        return trickle(payload) if attempt == 1 else [payload]

    with unreliable_server(contents, plan) as (base, requests):
        local_metadata(monkeypatch, provider, base, contents)
        started = time.monotonic()
        with pytest.raises(TransferInterrupted, match="stalled"):
            provider.transfer(
                "example/tiny-model", SHA, item, partial, lambda _: None, cancelled
            )
        # Given up after the stall window, not after the 10 seconds the trickle lasts.
        assert time.monotonic() - started < 3
        received = partial.stat().st_size
        assert 0 < received < 100_000
        provider.transfer(
            "example/tiny-model", SHA, item, partial, lambda _: None, cancelled
        )
        assert requests == [0, received] and verify(partial, item, cancelled)


SIXTEEN_GIB_LAPTOP = {
    "system": "test",
    "arch": "test",
    "processor": "test",
    "memory_bytes": 16 * 1024**3,
    "accelerator": None,
    "disk_free_bytes": 100 * 1024**3,
}


def on_machine(monkeypatch, **changes):
    import dihedra.hub as hub

    machine = {**SIXTEEN_GIB_LAPTOP, **changes}
    monkeypatch.setattr(hub.hardware, "machine", lambda data_dir: machine)
    return machine


def test_search_shows_every_kind_of_model_with_a_fit_for_this_machine(
    tmp_path, monkeypatch
):
    machine = on_machine(monkeypatch)

    def listing():
        return [
            ModelInfo(
                id="org/vision-chat",
                pipeline_tag="image-text-to-text",
                library_name="transformers",
                tags=["safetensors"],
            ),
            ModelInfo(
                id="org/chat-GGUF", pipeline_tag="text-generation", tags=["gguf"]
            ),
            ModelInfo(
                id="org/huge", pipeline_tag="text-generation", tags=["safetensors"]
            ),
            ModelInfo(id="org/unsized", pipeline_tag="text-to-image", tags=[]),
        ]

    counted = [
        ModelInfo(
            id="org/vision-chat",
            safetensors={"parameters": {"BF16": 4_000_000_000}, "total": 4_000_000_000},
        ),
        ModelInfo(id="org/chat-GGUF", gguf={"total": 1_000_000_000}),
        ModelInfo(
            id="org/huge",
            safetensors={"parameters": {"BF16": 50_000_000_000}, "total": 1},
        ),
    ]
    calls = []

    def list_models(**kwargs):
        calls.append(kwargs)
        return counted if "expand" in kwargs else listing()

    provider = HubProvider(tmp_path)
    provider.api = SimpleNamespace(list_models=list_models)
    found = provider.search("chat")
    # Nothing is filtered unless asked for, and sizes come from a second listing.
    assert calls[0]["pipeline_tag"] is None and calls[0]["filter"] is None
    assert calls[1]["expand"] == ["safetensors", "gguf"]
    assert found["machine"] == machine and found["next_offset"] is None
    vision, chat, huge, unsized = found["items"]
    assert (vision["task"], vision["library"]) == ("image-text-to-text", "transformers")
    assert vision["parameters"] == 4_000_000_000
    # 8 GB of 16-bit weights, kept at that precision because Dihedra would not load it.
    assert vision["needs"]["memory_bytes"] == int(8e9 * 1.15) + 2**29
    assert vision["needs"]["recommended_memory_bytes"] == 16 * 1024**3
    assert vision["fit"] == {
        "verdict": "fits",
        "memory_bytes": int(8e9 * 1.15) + 2**29,
        "device": "cpu",
        "precision": "stored",
    }
    assert chat["needs"]["basis"] == "estimate" and chat["fit"]["verdict"] == "fits"
    # A text model in Safetensors is sized the way Dihedra loads it here: 32-bit.
    assert (huge["fit"]["verdict"], huge["fit"]["precision"]) == (
        "too_large",
        "float32",
    )
    assert huge["needs"]["recommended_memory_bytes"] == 384 * 1024**3
    assert huge["needs"]["gpu_memory_bytes"] == int(100e9 * 1.15) + 2**29
    assert vision["needs"]["gpu_memory_bytes"] is None
    assert unsized["parameters"] is None and unsized["fit"] is None

    provider.search("chat", format="gguf", task="text-to-image")
    assert (calls[2]["pipeline_tag"], calls[2]["filter"]) == ("text-to-image", "gguf")

    def no_counts(**kwargs):
        if "expand" in kwargs:
            raise RuntimeError("counts unavailable")
        return listing()

    provider.api = SimpleNamespace(list_models=no_counts)
    plain = provider.search("chat")["items"]
    assert [item["repo_id"] for item in plain] == [m.id for m in listing()]
    assert all(item["fit"] is None for item in plain)


def test_details_size_each_checkpoint_for_this_machine(
    tmp_path, tiny_qwen, tiny_gguf, monkeypatch
):
    from huggingface_hub.hf_api import SafeTensorsInfo

    contents = contents_for(tiny_qwen[0])
    contents[tiny_gguf[0].name] = tiny_gguf[0].read_bytes()
    weights = len(contents["model.safetensors"])
    machine = on_machine(monkeypatch)
    provider = provider_for(tmp_path, contents)
    detail = provider.details("example/tiny-model")
    assert detail["machine"] == machine
    local, native = detail["variants"]
    assert local["format"] == "safetensors" and native["format"] == "gguf"
    # The download counts every file; memory counts the weights, as 32-bit floats here.
    assert local["needs"]["download_bytes"] == local["size"] > weights
    assert local["needs"]["memory_bytes"] == int(weights * 1.15) + 2**29
    assert (local["fit"]["verdict"], local["fit"]["precision"]) == ("fits", "float32")
    assert native["needs"]["download_bytes"] == native["size"]
    assert (native["fit"]["verdict"], native["fit"]["precision"]) == ("fits", "stored")

    # The Hub's counts are used when it has them; here, a 16-bit 6B-parameter model.
    info = provider.api.model_info()
    info.safetensors = SafeTensorsInfo(parameters={"BF16": 6_000_000_000}, total=1)
    converted = provider.details("example/tiny-model")["variants"][0]["fit"]
    assert converted["memory_bytes"] == int(24e9 * 1.15) + 2**29
    assert converted["verdict"] == "too_large"
    on_machine(
        monkeypatch,
        accelerator={
            "kind": "cuda",
            "name": "GPU",
            "memory_bytes": 48 * 1024**3,
            "shared": False,
        },
    )
    on_gpu = provider.details("example/tiny-model")["variants"]
    assert (on_gpu[0]["fit"]["device"], on_gpu[0]["fit"]["precision"]) == (
        "cuda",
        "float16",
    )
    assert on_gpu[1]["fit"]["device"] == "cpu"

    # Other kinds of model are listed and sized, and Dihedra says it cannot run them.
    info.pipeline_tag = "image-text-to-text"
    on_machine(monkeypatch, disk_free_bytes=1)
    other = provider.details("example/tiny-model")
    assert other["task"] == "image-text-to-text"
    assert all(not v["compatible"] and v["reasons"] for v in other["variants"])
    assert all(v["fit"]["verdict"] == "no_space" for v in other["variants"])
    assert (
        other["variants"][0]["needs"]["memory_bytes"] == local["needs"]["memory_bytes"]
    )


def test_search_api_accepts_a_task_and_rejects_malformed_ones(tmp_path):
    app = create_app(tmp_path / "data")
    seen = []

    def search(query, format, sort, offset, task="all"):
        seen.append((query, format, task))
        return {"items": [], "next_offset": None, "machine": SIXTEEN_GIB_LAPTOP}

    app.state.hub.provider = SimpleNamespace(search=search)
    with TestClient(app) as client:
        client.get("/")
        assert (
            client.get("/api/hub/search?q=ergo").json()["machine"] == SIXTEEN_GIB_LAPTOP
        )
        client.get("/api/hub/search?q=ergo&task=image-text-to-text&format=safetensors")
        assert client.get("/api/hub/search?task=Not%20A%20Task").status_code == 422
    assert seen == [
        ("ergo", "all", "all"),
        ("ergo", "safetensors", "image-text-to-text"),
    ]
