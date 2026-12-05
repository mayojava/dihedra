"""The compatibility sweep, end to end on tiny generated models behind a fake Hub."""

import json
from types import SimpleNamespace

import pytest
import requests
import torch
from safetensors.torch import save_file
from test_hub import contents_for, info_for

from dihedra.hub import UNREACHABLE, HubError, HubProvider
from dihedra.sweep import (
    FAIL,
    NA,
    PASS,
    SKIP,
    STAGES,
    Sweep,
    environment,
    load_models,
    main,
    markdown,
    pick_variant,
    read_back_attention,
    read_back_lens,
)


def fake_provider(tmp_path, repos):
    """Serve several repositories from memory, including the file transfer."""
    provider = HubProvider(tmp_path)

    def model_info(repo, **kwargs):
        if repo not in repos:
            raise HubError("Model unavailable or access required.")
        return info_for(repos[repo])

    def transfer(repo, revision, item, partial, report, cancelled):
        provider.transfers.append(repo)
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(repos[repo][item["name"]])
        report(item["size"])

    provider.api = SimpleNamespace(model_info=model_info)
    provider.metadata_json = lambda repo, revision, files, name, maximum=None: (
        json.loads(repos[repo][name])
    )
    provider.metadata_text = lambda repo, revision, files, name, maximum=None: repos[
        repo
    ][name].decode()
    provider.transfer = transfer
    provider.transfers = []
    return provider


def weight_files(data):
    return [
        path.name
        for path in (data / "models").glob("**/*")
        if path.suffix in (".gguf", ".safetensors")
    ]


@pytest.fixture
def repos(tiny_qwen, tiny_gguf):
    return {
        "example/tiny-qwen": contents_for(tiny_qwen[0]),
        "example/tiny-qwen-GGUF": {tiny_gguf[0].name: tiny_gguf[0].read_bytes()},
    }


def test_sweep_checks_both_runtimes_and_reports_unavailable_models(tmp_path, repos):
    provider = fake_provider(tmp_path, repos)
    sweep = Sweep(
        tmp_path / "data",
        provider=provider,
        prompt="Hello",
        new_tokens=3,
        report=lambda message: None,
    )
    try:
        local = sweep.check({"repo": "example/tiny-qwen", "format": "safetensors"})
        native = sweep.check({"repo": "example/tiny-qwen-GGUF", "format": "gguf"})
        missing = sweep.check({"repo": "example/missing", "format": "gguf"})
        # A passing model is removed, so checking it again downloads it again.
        again = sweep.check({"repo": "example/tiny-qwen-GGUF", "format": "gguf"})
    finally:
        sweep.close()
    assert provider.transfers.count("example/tiny-qwen-GGUF") == 2
    assert not weight_files(tmp_path / "data")
    for row in (local, native, again):
        assert row["files"] == "removed"
        # The logit lens reads Safetensors only; every other stage runs for both.
        lens = NA if row["format"] == "gguf" else PASS
        assert {name: row[name]["status"] for name in STAGES} == {
            **dict.fromkeys(STAGES, PASS),
            "lens": lens,
        }, row
        assert row["family"] == "qwen2" and row["device"] == "cpu"
        assert row["tokens_per_second"] > 0
        assert "2 layers x 2 heads" in row["attention"]["detail"]
    assert "2 blocks x 4 tokens" in local["lens"]["detail"]
    assert "first leads at block" in local["lens"]["detail"]
    assert "GGUF" in native["lens"]["detail"]
    assert native["quantization"] == "Q4_0"
    # One tensor per stored dtype is decoded: quantized matrices and float vectors.
    assert (
        "F32" in native["weights"]["detail"] and "Q4_0" in native["weights"]["detail"]
    )
    assert missing["download"]["status"] == SKIP
    assert "Unavailable" in missing["download"]["detail"]
    assert all(missing[name]["status"] == SKIP for name in STAGES)
    table = markdown([local, native, missing], environment())
    assert "| example/tiny-qwen | Safetensors | qwen2 |" in table
    assert "| example/tiny-qwen-GGUF | GGUF Q4_0 | qwen2 |" in table
    assert "example/missing (gguf), download: skipped. Unavailable" in table


def test_size_limit_and_plan_skip_before_downloading(tmp_path, repos):
    provider = fake_provider(tmp_path, repos)
    provider.transfer = None  # Any download attempt would fail loudly.
    spec = {"repo": "example/tiny-qwen", "format": "safetensors"}
    limited = Sweep(tmp_path / "limited", provider=provider, max_bytes=10)
    planned = Sweep(tmp_path / "planned", provider=provider, plan_only=True)
    try:
        over = limited.check(spec)
        plan = planned.check(spec)
    finally:
        limited.close()
        planned.close()
    assert over["download"]["status"] == SKIP and "limit" in over["download"]["detail"]
    assert plan["download"]["detail"].startswith("Planned")
    assert plan["size_bytes"] > 10 and plan["family"] == "qwen2"
    assert not list((tmp_path / "planned" / "models").glob("**/*.safetensors"))


def test_failures_are_reported_per_stage_and_the_sweep_continues(tmp_path, repos):
    repos["example/broken"] = {"broken.gguf": b"not a gguf file"}
    sweep = Sweep(
        tmp_path / "data",
        provider=fake_provider(tmp_path, repos),
        prompt="Hello",
        new_tokens=2,
        report=lambda message: None,
    )
    try:
        broken = sweep.check({"repo": "example/broken", "format": "gguf"})
        healthy = sweep.check({"repo": "example/tiny-qwen", "format": "safetensors"})
    finally:
        sweep.close()
    assert broken["download"]["status"] == FAIL and broken["download"]["detail"]
    assert broken["generate"]["status"] == SKIP and broken["files"] == "kept"
    assert healthy["generate"]["status"] == PASS


def test_failing_models_and_keep_models_leave_downloads_in_place(tmp_path, repos):
    spec = {"repo": "example/tiny-qwen", "format": "safetensors"}
    provider = fake_provider(tmp_path, repos)
    options = {"provider": provider, "prompt": "Hello", "report": lambda message: None}
    # More output than the tiny model's 128-token context allows: generation fails.
    failing = Sweep(tmp_path / "failing", new_tokens=500, **options)
    keeping = Sweep(tmp_path / "keeping", new_tokens=2, keep_models=True, **options)
    try:
        failed = failing.check(spec)
        first = keeping.check(spec)
        transfers = len(provider.transfers)
        second = keeping.check(spec)
    finally:
        failing.close()
        keeping.close()
    assert (
        failed["generate"]["status"] == FAIL
        and "128-token" in failed["generate"]["detail"]
    )
    assert failed["attention"]["status"] == SKIP and failed["files"] == "kept"
    assert failed["lens"]["status"] == SKIP
    assert weight_files(tmp_path / "failing") == ["model.safetensors"]
    assert first["files"] == second["files"] == "kept"
    assert second["attention"]["status"] == PASS
    # The kept download is verified and reused instead of being fetched again.
    assert len(provider.transfers) == transfers
    assert weight_files(tmp_path / "keeping") == ["model.safetensors"]


def test_variant_choice_prefers_common_quantizations():
    def variant(name, size, downloadable=True):
        return {
            "id": name,
            "format": "gguf",
            "size": size,
            "downloadable": downloadable,
        }

    details = {
        "variants": [
            variant("model-F16.gguf", 900),
            variant("model-Q8_0.gguf", 500),
            variant("model.Q4_K_M.gguf", 300),
            variant("model-Q2_K-00001-of-00002.gguf", 100, downloadable=False),
        ]
    }
    spec = {"repo": "example/model", "format": "gguf"}
    assert pick_variant(details, spec)["id"] == "model.Q4_K_M.gguf"
    assert pick_variant(details, {**spec, "prefer": ["f16"]})["id"] == "model-F16.gguf"
    details["variants"] = details["variants"][:1] + details["variants"][3:]
    # No preferred quantization: the smallest one the app can open.
    assert pick_variant(details, spec)["id"] == "model-F16.gguf"
    with pytest.raises(HubError, match="no safetensors"):
        pick_variant(details, {"repo": "example/model", "format": "safetensors"})


def test_lens_read_back_needs_block_readings_that_end_at_the_prediction():
    def token(read, predicted):
        guess = {"id": read, "text": f"<{read}>", "probability": 0.5}
        return {
            "type": "token",
            "position": 0,
            "token": f"<{predicted}>",
            "candidates": [{"id": predicted, "text": f"<{predicted}>"}],
            "lens": [
                {"layer": 0, "top": [guess], "probability": 0.1, "rank": 4},
                {"layer": 1, "top": [guess], "probability": 0.5, "rank": 1},
            ],
        }

    assert read_back_lens([{"type": "started"}])["status"] == FAIL
    assert read_back_lens([{**token(7, 7), "lens": []}])["status"] == FAIL
    disagrees = read_back_lens([token(7, 9)])
    assert disagrees["status"] == FAIL and "reads '<7>'" in disagrees["detail"]
    agrees = read_back_lens([{"type": "started"}, token(7, 7)])
    assert agrees["status"] == PASS
    assert agrees["detail"] == "2 blocks x 1 tokens; '<7>' first leads at block 1"


def test_read_back_fails_without_frames_and_model_lists_are_validated(tmp_path):
    assert read_back_attention(tmp_path)["status"] == FAIL
    assert all(
        entry["format"] in ("gguf", "safetensors") for entry in load_models(None)
    )
    custom = tmp_path / "models.json"
    custom.write_text(json.dumps([{"repo": "example/model", "format": "onnx"}]))
    with pytest.raises(ValueError, match="format"):
        load_models(custom)
    with pytest.raises(SystemExit):
        main(["--models", str(custom)])


def test_command_line_writes_the_table_and_exits_nonzero_on_failure(
    tmp_path, repos, monkeypatch, capsys
):
    import dihedra.sweep as module

    repos["example/broken"] = {"broken.gguf": b"not a gguf file"}
    provider = fake_provider(tmp_path, repos)
    monkeypatch.setattr(
        module,
        "Sweep",
        lambda *args, **kwargs: Sweep(*args, provider=provider, **kwargs),
    )
    models = tmp_path / "models.json"
    models.write_text(
        json.dumps(
            [
                {"repo": "example/tiny-qwen", "format": "safetensors"},
                {"repo": "example/broken", "format": "gguf"},
            ]
        )
    )
    common = ["--models", str(models), "--prompt", "Hello"]
    data = tmp_path / "plan"
    assert main([*common, "--data-dir", str(data), "--plan"]) == 0
    assert "Total download for this plan" in capsys.readouterr().out
    assert not (data / "sweep-results.json").exists()
    assert main([*common, "--data-dir", str(data), "--plan", "--format", "gguf"]) == 0
    planned = capsys.readouterr().out
    assert "example/broken" in planned and "example/tiny-qwen" not in planned
    assert main([*common, "--data-dir", str(data), "--only", "tiny"]) == 0
    saved = json.loads((data / "sweep-results.json").read_text())
    assert [row["repo"] for row in saved["results"]] == ["example/tiny-qwen"]
    assert saved["results"][0]["attention"]["status"] == PASS
    assert main([*common, "--data-dir", str(data)]) == 1
    output = capsys.readouterr().out
    assert "| example/broken | GGUF |" in output and "download: FAIL" in output
    assert "Models removed after passing: 1. Kept: 1" in output
    assert weight_files(data) == ["broken.gguf"]
    assert (data / "sweep-results.md").read_text() in output


def test_weights_are_read_from_higher_rank_boolean_and_integer_tensors(tmp_path):
    # GPT-NeoX checkpoints store a 4-D boolean causal mask beside their float weights.
    folder = tmp_path / "masks"
    folder.mkdir()
    save_file(
        {
            "layers.0.attention.bias": torch.ones(1, 1, 6, 6, dtype=torch.bool).tril(),
            "layers.0.attention.masked_bias": torch.tensor(-1e9),
            "layers.0.attention.query.weight": torch.eye(4),
            "position_ids": torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4),
            "unused": torch.zeros(0, 4, dtype=torch.float16),
        },
        folder / "model.safetensors",
    )
    sweep = Sweep(tmp_path / "data")
    try:
        result = sweep.read_weights(sweep.catalog.register(str(folder)))
    finally:
        sweep.close()
    assert result["status"] == PASS, result
    assert result["detail"] == "5 tensors; read BOOL, F32, U8"


def test_dropped_transfers_and_an_unreachable_hub_are_retried(
    tmp_path, repos, monkeypatch
):
    import dihedra.hub as hub

    monkeypatch.setattr(hub, "RETRY_WAITS", (0, 0, 0))
    provider = fake_provider(tmp_path, repos)
    complete, lookup = provider.transfer, provider.api.model_info
    failures = {"lookup": 1, "transfer": 2}

    def flaky_lookup(repo, **kwargs):
        if failures["lookup"]:
            failures["lookup"] -= 1
            raise requests.ConnectionError("connection reset")
        return lookup(repo, **kwargs)

    def flaky_transfer(repo, revision, item, partial, report, cancelled):
        if item["name"].endswith(".safetensors") and failures["transfer"]:
            failures["transfer"] -= 1
            partial.write_bytes(repos[repo][item["name"]][:100])
            report(100)
            raise requests.ConnectionError("connection reset")
        complete(repo, revision, item, partial, report, cancelled)

    provider.api = SimpleNamespace(model_info=flaky_lookup)
    provider.transfer = flaky_transfer
    spec = {"repo": "example/tiny-qwen", "format": "safetensors"}
    messages = []
    options = {
        "provider": provider,
        "prompt": "Hello",
        "new_tokens": 2,
        "lookup_waits": (0, 0),
        "report": messages.append,
    }
    patient = Sweep(tmp_path / "patient", **options)
    try:
        recovered = patient.check(spec)
    finally:
        patient.close()
    # The lookup is retried by the sweep; the transfer is resumed by the app's downloader.
    assert sum("Hub unreachable" in message for message in messages) == 1
    assert recovered["download"] == {
        "status": PASS,
        "detail": "Connection dropped and resumed: 2.",
    }
    assert recovered["attention"]["status"] == PASS

    failures["transfer"] = 50
    stuck = Sweep(tmp_path / "stuck", **options)
    try:
        dropped = stuck.check(spec)
    finally:
        stuck.close()
    assert dropped["download"] == {"status": FAIL, "detail": UNREACHABLE}
    assert dropped["files"] == "kept"
    # Four attempts: the first added bytes, then one more after each pause.
    assert failures["transfer"] == 46
