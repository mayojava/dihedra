"""Profiles distinguish metadata facts, publisher claims, inference, and unknowns."""

import json

import pytest
from fastapi.testclient import TestClient
from test_hub import SHA, contents_for, provider_for

from dihedra.app import create_app
from dihedra.catalog import Catalog
from dihedra.profile import (
    MAX_TEMPLATE,
    build_profile,
    loaded_profile,
    template_control,
)


def test_known_family_is_attributed_and_reasoning_is_not_guessed():
    p = build_profile({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]})
    assert p["architecture"]["value"] == "transformer"
    assert p["architecture"]["basis"] == "inferred"
    assert p["architecture"]["evidence"][0]["field"] == "model_type"
    assert p["structure"]["value"] == "dense"
    assert p["reasoning"]["value"] is None
    assert p["reasoning"]["basis"] == "unknown"


@pytest.mark.parametrize(
    "config,network,structure",
    [
        ({"model_type": "mamba"}, "state-space", "dense"),
        ({"model_type": "jamba"}, "hybrid transformer / state-space", "moe"),
        (
            {"model_type": "unknown_custom", "architectures": ["AmazingReasoningMoE"]},
            None,
            None,
        ),
        ({}, None, None),
    ],
)
def test_network_and_experts_are_independent(config, network, structure):
    p = build_profile(config)
    assert p["architecture"]["value"] == network
    assert p["structure"]["value"] == structure
    assert p["reasoning"]["value"] is None


@pytest.mark.parametrize(
    "family,total_key",
    [
        ("mixtral", "num_local_experts"),
        ("qwen3_moe", "num_experts"),
        ("deepseek_v3", "n_routed_experts"),
    ],
)
def test_moe_counts_have_exact_config_evidence(family, total_key):
    p = build_profile({"model_type": family, total_key: 128, "num_experts_per_tok": 8})
    f = p["structure"]
    assert f["value"] == "moe" and f["basis"] == "checkpoint"
    assert "128" in f["summary"] and "8" in f["summary"]
    assert any(e["field"] == total_key and e["value"] == "128" for e in f["evidence"])
    assert build_profile({"model_type": family})["structure"]["basis"] == "inferred"
    assert "unknown" in build_profile({"model_type": family})["structure"]["summary"]


@pytest.mark.parametrize(
    "fields",
    [
        {"num_experts": 8, "num_local_experts": 128},
        {"num_experts": 8, "num_experts_per_tok": 16},
        {"model_type": "qwen3_moe", "num_experts": 0},
    ],
)
def test_conflicting_expert_counts_remain_unknown(fields):
    f = build_profile(fields)["structure"]
    assert f["value"] is None and f["basis"] == "conflict"


def test_invalid_counts_and_absent_metadata_do_not_mean_dense():
    for value in [True, -3, 0.5, "128", [8, 16]]:
        f = build_profile({"num_experts": value})["structure"]
        assert f["value"] is None


def test_templates_are_parsed_without_execution_and_delimiters_are_not_proof():
    switch = "{% if enable_thinking is defined and enable_thinking %}<think>{% else %}{{ raise_exception('must not execute') }}{% endif %}"
    p = build_profile({"model_type": "qwen3"}, template=switch)
    assert p["reasoning"]["value"] == "template_control"
    assert p["reasoning"]["basis"] == "checkpoint"
    for template in [
        "<think></think>",
        "{% set note = 'enable_thinking' %}",
        "{# {% if enable_thinking %} #}",
        "{% invalid %}",
        "{{ messages }}",
        "{% if enable_thinking %}" + "x" * MAX_TEMPLATE + "{% endif %}",
    ]:
        assert build_profile(template=template)["reasoning"]["value"] is None
    assert template_control("{% if enable_thinking %}yes{% endif %}")
    assert template_control("{% if not enable_thinking %}no{% endif %}")


def test_publisher_claims_conflicts_and_source_links():
    provenance = {
        "repo_id": "example/model",
        "revision": SHA,
        "card": {"tags": ["reasoning"]},
    }
    f = build_profile(provenance=provenance)["reasoning"]
    assert f["value"] == "declared" and f["basis"] == "publisher"
    assert (
        f["evidence"][0]["url"]
        == f"https://huggingface.co/example/model/blob/{SHA}/README.md"
    )
    f = build_profile({"reasoning": False}, provenance=provenance)["reasoning"]
    assert f["value"] is None and f["basis"] == "conflict"
    f = build_profile({"reasoning": False})["reasoning"]
    assert f["value"] == "declared_non_reasoning"
    f = build_profile(
        provenance={**provenance, "repo_id": "https://evil.invalid", "revision": "main"}
    )["reasoning"]
    assert "url" not in f["evidence"][0]


def test_gguf_header_overrides_family_dense_default_with_experts():
    p = build_profile(
        gguf={
            "general.architecture": "llama",
            "llama.expert_count": 8,
            "llama.expert_used_count": 2,
        }
    )
    assert p["structure"]["value"] == "moe"
    assert p["structure"]["evidence"][0]["source"] == "GGUF header"
    assert p["architecture"]["evidence"][0]["field"] == "general.architecture"


def test_real_gguf_profile_and_legacy_record_refresh_without_catalog_mutation(
    tmp_path, tiny_gguf
):
    catalog = Catalog(tmp_path / "data")
    model = catalog.register(str(tiny_gguf[0]))
    assert model["profile"]["architecture"]["value"] == "transformer"
    assert model["profile"]["structure"]["value"] == "dense"
    with catalog.connect() as db:
        row = json.loads(
            db.execute(
                "SELECT record FROM models WHERE id=?", (model["id"],)
            ).fetchone()[0]
        )
        row.pop("profile", None)
        row["gguf_metadata"].pop("profile_fields")
        db.execute(
            "UPDATE models SET record=? WHERE id=?", (json.dumps(row), model["id"])
        )
    before = catalog.db_path.read_bytes()
    profile = catalog.model(model["id"])["profile"]
    assert profile["architecture"]["evidence"][0]["field"] == "general.architecture"
    assert before == catalog.db_path.read_bytes()


def test_local_templates_refresh_and_provenance_survives_reopen(tmp_path, tiny_qwen):
    folder = tiny_qwen[0]
    path = folder / "chat_template.jinja"
    path.write_text("{% if enable_thinking %}<think>{% endif %}")
    catalog = Catalog(tmp_path / "data")
    provenance = {
        "repo_id": "example/model",
        "revision": SHA,
        "card": {"tags": ["reasoning"]},
    }
    m = catalog.register(str(folder), provenance=provenance)
    assert m["profile"]["reasoning"]["value"] == "declared"
    assert len(m["profile"]["reasoning"]["evidence"]) == 2
    reopened = catalog.register(str(folder))
    assert reopened["id"] == m["id"] and reopened["provenance"] == provenance
    path.write_text("<think></think>")
    profile = loaded_profile({**m, "provenance": {}})
    assert profile["reasoning"]["value"] is None
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "model_type": "custom"}))
    assert "provenance" not in catalog.register(str(folder))


def test_hub_previews_and_profile_errors_do_not_block_browsing(tmp_path, tiny_qwen):
    contents = contents_for(tiny_qwen[0])
    contents["model-Q4_K_M.gguf"] = b"gguf placeholder"
    contents["chat_template.jinja"] = b"{% if enable_thinking %}<think>{% endif %}"
    provider = provider_for(tmp_path, contents)
    detail = provider.details("example/tiny-model")
    sf, gguf = detail["variants"]
    assert sf["profile"]["reasoning"]["basis"] == "checkpoint"
    assert gguf["profile"]["reasoning"]["basis"] == "publisher"
    assert gguf["profile"]["notes"]
    assert detail["provenance"]["revision"] == SHA
    del contents["config.json"]
    del contents["chat_template.jinja"]
    del contents["tokenizer_config.json"]
    provider = provider_for(tmp_path, contents)
    variant = next(
        v
        for v in provider.details("example/tiny-model")["variants"]
        if v["format"] == "gguf"
    )
    assert variant["profile"]["architecture"]["basis"] == "unknown"
    assert variant["downloadable"]


def test_profiles_are_exposed_for_loaded_models_and_hub_api(tmp_path, tiny_qwen):
    app = create_app(tmp_path / "app")
    app.state.hub.provider = provider_for(tmp_path, contents_for(tiny_qwen[0]))
    with TestClient(app) as client:
        client.get("/")
        m = client.post("/api/models", json={"path": str(tiny_qwen[0])}).json()
        assert m["profile"]["structure"]["label"] == "Dense"
        assert client.get("/api/models").json()[0]["profile"] == m["profile"]
        detail = client.get(
            "/api/hub/model", params={"repo_id": "example/tiny-model"}
        ).json()
        assert (
            detail["variants"][0]["profile"]["architecture"]["value"] == "transformer"
        )
