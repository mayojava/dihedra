"""Conservative, evidence-bearing model descriptions. Templates are parsed, never run.

A family rule describes architecture, not runtime compatibility or reasoning quality.
Absent expert/reasoning fields are not negative evidence. Hub claims stay attributed.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, nodes

MAX_METADATA = 2 * 1024**2
MAX_TEMPLATE = 256 * 1024
DENSE_TRANSFORMERS = {
    "qwen2",
    "qwen3",
    "llama",
    "mistral",
    "gemma",
    "gemma2",
    "gemma3_text",
    "phi",
    "phi3",
    "gpt2",
    "gpt_neox",
    "gptj",
    "opt",
    "bloom",
    "falcon",
    "stablelm",
    "granite",
    "starcoder2",
    "olmo",
    "olmo2",
}
MOE_TRANSFORMERS = {
    "mixtral",
    "qwen2_moe",
    "qwen3_moe",
    "deepseek_v2",
    "deepseek_v3",
    "dbrx",
    "phimoe",
    "granitemoe",
}
STATE_SPACE = {"mamba", "mamba2"}
HYBRID = {"jamba", "bamba", "zamba", "zamba2"}
ALIASES = {
    "qwen2moe": "qwen2_moe",
    "qwen3moe": "qwen3_moe",
    "gptneox": "gpt_neox",
    "deepseek2": "deepseek_v2",
}
TOTAL_KEYS = ("num_local_experts", "num_experts", "n_routed_experts")
SELECTED_KEYS = ("num_experts_per_tok", "num_experts_per_token", "num_selected_experts")
SHARED_KEYS = ("n_shared_experts", "num_shared_experts")
CONFIG_KEYS = (
    "model_type",
    "architectures",
    "is_reasoning_model",
    "reasoning",
    *TOTAL_KEYS,
    *SELECTED_KEYS,
    *SHARED_KEYS,
)


def compact_config(raw):
    result = {}
    for key in CONFIG_KEYS:
        value = raw.get(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            if key in raw:
                result[key] = value[:600] if isinstance(value, str) else value
        elif (
            isinstance(value, list)
            and len(value) <= 64
            and all(isinstance(item, (str, int, float, bool)) for item in value)
        ):
            result[key] = [
                item[:200] if isinstance(item, str) else item for item in value
            ]
    return result


def evidence(source, field, value, kind="checkpoint", url=None):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    item = {"source": source, "field": field, "value": text[:600], "kind": kind}
    if url:
        item["url"] = url
    return item


def fact(value, label, summary, items=(), basis=None):
    return {
        "value": value,
        "label": label,
        "summary": summary,
        "basis": basis or (items[0]["kind"] if items else "unknown"),
        "evidence": list(items),
    }


def source_url(provenance, filename):
    import re

    repo, revision = provenance.get("repo_id", ""), provenance.get("revision", "")
    if not isinstance(repo, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        return None
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        return None
    return f"https://huggingface.co/{repo}/blob/{revision}/{filename}"


def default_template(value):
    if isinstance(value, str):
        return value if len(value.encode("utf-8", "replace")) <= MAX_TEMPLATE else None
    if isinstance(value, list):
        value = {
            v["name"]: v.get("template")
            for v in value
            if isinstance(v, dict) and isinstance(v.get("name"), str)
        }
    if isinstance(value, dict):
        chosen = value.get("default")
        if chosen is None and len(value) == 1:
            chosen = next(iter(value.values()))
        return default_template(chosen) if isinstance(chosen, str) else None
    return None


def template_control(template):
    if not template:
        return False
    try:
        tree = Environment().parse(template)
        return any(
            name.name == "enable_thinking"
            for branch in tree.find_all(nodes.If)
            for name in branch.test.find_all(nodes.Name)
        ) or any(
            isinstance(branch.test, nodes.Name)
            and branch.test.name == "enable_thinking"
            for branch in tree.find_all(nodes.If)
        )
    except Exception:
        return False


def build_profile(
    config=None,
    *,
    source="config.json",
    kind="checkpoint",
    template=None,
    template_source="tokenizer_config.json",
    gguf=None,
    provenance=None,
    notes=(),
):
    config, gguf, provenance = config or {}, gguf or {}, provenance or {}
    config = config if isinstance(config, dict) else {}
    family = gguf.get("general.architecture") or config.get("model_type")
    family = family if isinstance(family, str) and len(family) < 200 else None
    canonical = ALIASES.get(family, family)
    gguf_source = "GGUF header"
    config_url = source_url(provenance, "config.json")
    family_ev = []
    if family:
        family_ev.append(
            evidence(
                gguf_source if gguf else source,
                "general.architecture" if gguf else "model_type",
                family,
                "checkpoint" if gguf else kind,
                None if gguf else config_url,
            )
        )
    network = (
        "Transformer"
        if canonical in DENSE_TRANSFORMERS | MOE_TRANSFORMERS
        else "State-space"
        if canonical in STATE_SPACE
        else "Hybrid Transformer / state-space"
        if canonical in HYBRID
        else None
    )
    if network:
        architecture = fact(
            network.lower(),
            network,
            f"Declared family: {family}. Architecture class comes from Dihedra’s family registry.",
            [
                *family_ev,
                evidence("Dihedra family registry", family, network, "inferred"),
            ],
            "inferred",
        )
    else:
        classes = config.get("architectures")
        if isinstance(classes, list):
            family_ev.append(
                evidence(source, "architectures", classes[:8], kind, config_url)
            )
        architecture = fact(
            None,
            "Unknown",
            f"Declared family: {family or 'unknown'}. No architecture classification rule is available.",
            family_ev,
            "unknown",
        )

    def count(keys, gguf_key):
        items, values = [], []
        raw_items = [
            (key, config[key], source, kind, config_url)
            for key in keys
            if key in config
        ]
        saved_config = provenance.get("config", {})
        if isinstance(saved_config, dict):
            raw_items.extend(
                (
                    key,
                    saved_config[key],
                    "Saved Hub config.json",
                    "publisher",
                    config_url,
                )
                for key in keys
                if key not in config and key in saved_config
            )
        if gguf_key in gguf:
            raw_items = [(gguf_key, gguf[gguf_key], gguf_source, "checkpoint", None)]
        for key, raw, origin, basis, url in raw_items:
            items.append(evidence(origin, key, raw, basis, url))
            if type(raw) is int and raw >= 0:
                values.append(raw)
        unique = set(values)
        return next(iter(unique)) if len(unique) == 1 else None, items, len(unique) > 1

    prefix = family or "unknown"
    total, total_ev, total_conflict = count(TOTAL_KEYS, f"{prefix}.expert_count")
    selected, selected_ev, selected_conflict = count(
        SELECTED_KEYS, f"{prefix}.expert_used_count"
    )
    shared, shared_ev, _ = count(SHARED_KEYS, f"{prefix}.expert_shared_count")
    counts = total_ev + selected_ev + shared_ev
    # An explicit routing declaration is stronger than a dense-family default;
    # GGUF's llama family can represent both dense and expert checkpoints.
    positive_experts = (total is not None and total > 1) or (
        selected is not None and selected > 0
    )
    known_moe = canonical in MOE_TRANSFORMERS or canonical == "jamba"
    contradiction = (
        total_conflict
        or selected_conflict
        or (total is not None and selected is not None and selected > total)
        or (known_moe and total == 0)
    )
    if contradiction:
        structure = fact(
            None,
            "Unknown · conflicting metadata",
            "Expert declarations disagree or routing exceeds the expert count. Resolve the conflicting fields before classifying this checkpoint.",
            [*family_ev, *counts],
            "conflict",
        )
    elif (total_ev and total is None) or (selected_ev and selected is None):
        structure = fact(
            None,
            "Unknown",
            "Expert fields contain unsupported values. They cannot establish a dense or MoE structure.",
            [*family_ev, *counts],
            "unknown",
        )
    elif positive_experts or known_moe:
        inferred = not positive_experts
        summary = f"Expert count: {total if total is not None else 'unknown'} · Selected per token: {selected if selected is not None else 'unknown'}."
        if shared is not None:
            summary += f" Shared experts: {shared}."
        summary += (
            " These are architecture declarations, not captured routing activity."
        )
        structure = fact(
            "moe",
            "Mixture of experts",
            summary,
            counts
            or [
                *family_ev,
                evidence("Dihedra family registry", family, "MoE family", "inferred"),
            ],
            "inferred" if inferred else counts[0]["kind"],
        )
    elif canonical in DENSE_TRANSFORMERS | STATE_SPACE | (HYBRID - {"jamba"}):
        structure = fact(
            "dense",
            "Dense",
            "Inferred from the declared model family; absence of expert fields alone is not used as proof.",
            [
                *family_ev,
                *counts,
                evidence("Dihedra family registry", family, "Dense family", "inferred"),
            ],
            "inferred",
        )
    else:
        structure = fact(
            None,
            "Unknown",
            "No unambiguous expert metadata or supported family rule was found. Missing expert fields do not establish a dense model.",
            [*family_ev, *counts],
            "unknown",
        )

    declarations = []
    for key in ("reasoning", "is_reasoning_model"):
        if type(config.get(key)) is bool:
            declarations.append(
                (config[key], evidence(source, key, config[key], kind, config_url))
            )
    saved_config = provenance.get("config", {})
    if isinstance(saved_config, dict):
        for key in ("reasoning", "is_reasoning_model"):
            if key not in config and type(saved_config.get(key)) is bool:
                declarations.append(
                    (
                        saved_config[key],
                        evidence(
                            "Saved Hub config.json",
                            key,
                            saved_config[key],
                            "publisher",
                            config_url,
                        ),
                    )
                )
    card = provenance.get("card", {})
    if not isinstance(card, dict):
        card = {}
    for key in ("reasoning", "is_reasoning_model"):
        if type(card.get(key)) is bool:
            declarations.append(
                (
                    card[key],
                    evidence(
                        "Hugging Face model card",
                        key,
                        card[key],
                        "publisher",
                        source_url(provenance, "README.md"),
                    ),
                )
            )
    tags = card.get("tags", [])
    if isinstance(tags, list):
        for tag in ("reasoning", "reasoning-model", "non-reasoning"):
            if tag in tags:
                declarations.append(
                    (
                        tag != "non-reasoning",
                        evidence(
                            "Hugging Face model card",
                            "tags",
                            tag,
                            "publisher",
                            source_url(provenance, "README.md"),
                        ),
                    )
                )
    hub_tags = provenance.get("hub_tags", [])
    if isinstance(hub_tags, list):
        for tag in ("reasoning", "reasoning-model", "non-reasoning"):
            if tag in hub_tags:
                url = source_url(provenance, "README.md")
                declarations.append(
                    (
                        tag != "non-reasoning",
                        evidence(
                            "Hub repository metadata",
                            "tags",
                            tag,
                            "publisher",
                            url.split("/blob/")[0] if url else None,
                        ),
                    )
                )
    template = default_template(template)
    control = template_control(template)
    control_ev = (
        [
            evidence(
                template_source,
                "chat_template",
                "Conditional references enable_thinking; template parsed without execution.",
                kind,
                None
                if template_source.startswith("GGUF")
                else source_url(
                    provenance,
                    "chat_template.jinja"
                    if template_source.endswith(".jinja")
                    else "tokenizer_config.json",
                ),
            )
        ]
        if control
        else []
    )
    reasoning_ev = [ev for _, ev in declarations] + control_ev
    values = {value for value, _ in declarations}
    if len(values) > 1:
        reasoning = fact(
            None,
            "Unknown · conflicting declarations",
            "Sources disagree about reasoning support. No capability is assumed.",
            reasoning_ev,
            "conflict",
        )
    elif values:
        value = next(iter(values))
        reasoning = fact(
            "declared" if value else "declared_non_reasoning",
            "Reasoning declared" if value else "Declared non-reasoning",
            "Explicit metadata declaration; reasoning quality has not been evaluated."
            + (
                " A template thinking control was also detected; runtime control is unverified."
                if control
                else " No template thinking switch was verified."
            ),
            reasoning_ev,
            reasoning_ev[0]["kind"],
        )
    elif control:
        reasoning = fact(
            "template_control",
            "Thinking control detected",
            "The template has an enable_thinking conditional. This is evidence of a formatting control, not a reasoning-quality test or a verified Dihedra runtime switch.",
            control_ev,
        )
    else:
        if template and ("<think>" in template or "</think>" in template):
            reasoning_ev.append(
                evidence(
                    template_source,
                    "chat_template",
                    "Reasoning delimiters found; delimiters alone do not establish reasoning support.",
                    kind,
                )
            )
        reasoning = fact(
            None,
            "Unknown",
            "No explicit reasoning declaration or template thinking switch was found. Model names, chat templates, and reasoning tokens alone do not establish capability.",
            reasoning_ev,
            "unknown",
        )
    return {
        "version": 1,
        "architecture": architecture,
        "structure": structure,
        "reasoning": reasoning,
        "notes": list(notes),
        "provenance": {
            k: provenance[k]
            for k in ("repo_id", "revision")
            if isinstance(provenance.get(k), str)
        },
    }


@lru_cache(maxsize=64)
def _read_metadata(path, size, mtime_ns, maximum):
    if size > maximum:
        return None
    try:
        return Path(path).read_text()
    except (OSError, UnicodeError):
        return None


def read_metadata(path, maximum=MAX_METADATA):
    try:
        stat = path.stat()
        return _read_metadata(str(path), stat.st_size, stat.st_mtime_ns, maximum)
    except OSError:
        return None


def local_template(directory):
    text = read_metadata(directory / "chat_template.jinja", MAX_TEMPLATE)
    if text is not None:
        return text, "chat_template.jinja"
    raw = read_metadata(directory / "tokenizer_config.json")
    try:
        config = json.loads(raw) if raw else {}
        return default_template(config.get("chat_template")), "tokenizer_config.json"
    except (ValueError, AttributeError):
        return None, "tokenizer_config.json"


def loaded_profile(record):
    directory = Path(record["directory"])
    provenance = record.get("provenance") or {}
    if record.get("format") == "gguf":
        from .gguf_reader import read_profile_fields

        fields = (record.get("gguf_metadata") or {}).get("profile_fields")
        if not isinstance(fields, dict):
            fields = read_profile_fields(
                Path(record.get("gguf_file") or record["source"])
            )
        template = fields.get("tokenizer.chat_template")
        config = record.get("config", {})
        if not fields:
            # Older records retain their architecture even if a source is offline.
            fields = {"general.architecture": record.get("family", "unknown")}
        return build_profile(
            config,
            gguf=fields,
            template=template,
            template_source="GGUF tokenizer.chat_template",
            provenance=provenance,
        )
    template, source = local_template(directory)
    return build_profile(
        record.get("config", {}),
        template=template,
        template_source=source,
        provenance=provenance,
    )
