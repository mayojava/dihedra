"""Hub discovery and durable, revision-pinned model downloads.

Any checkpoint whose files can be identified can be downloaded and explored. What the
installed runtimes cannot generate with is reported as a note, never as a refusal.
Only data files used by the local loaders are selected. No repository code is run.
Downloads go directly to app storage (not a second full Hugging Face weight cache).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import threading
import time
import uuid
from importlib.metadata import version
from itertools import islice
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)
from huggingface_hub.utils import build_hf_headers, get_session, validate_repo_id
from urllib3.exceptions import HTTPError as TransportError

from . import hardware
from .catalog import ModelError
from .gguf_reader import SPLIT_NAME
from .models import GGUF_CAPTURE_FAMILIES, HF_CAPTURE_FAMILIES, causal_model_types
from .profile import MAX_TEMPLATE, build_profile, compact_config, default_template

ACTIVE = {"queued", "downloading", "verifying", "indexing", "cancelling"}
ASSETS = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "spiece.model",
    "chat_template.jinja",
}
TOKENIZERS = {
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "vocab.json",
    "vocab.txt",
}
REVISION = re.compile(r"^[0-9a-f]{40}$")
HTTP_LARGE_FILE_BYTES = 48 * 1024**3
HTTP_RANGE_BYTES = 64 * 1024**2
READ_BYTES = 256 * 1024
# A connection delivering less than STALL_BYTES per STALL_SECONDS is dropped and resumed.
STALL_SECONDS = 60
STALL_BYTES = 64 * 1024
# Pauses between resume attempts that add no bytes. The budget resets whenever bytes arrive,
# so a download keeps going over a poor connection and only fails when it stays down.
RETRY_WAITS = (2, 5, 15, 30, 60)
# GGUF files that belong to a checkpoint without being a language model themselves.
ACCESSORIES = (
    (re.compile(r"mmproj|projector", re.I), "vision projector"),
    (re.compile(r"imatrix", re.I), "importance matrix"),
    (re.compile(r"^mtp[-_.]", re.I), "multi-token prediction head"),
)


UNREACHABLE = "Could not reach Hugging Face or its download server. Check your connection and retry."


class HubError(ModelError):
    pass


class DownloadCancelled(Exception):
    pass


class TransferInterrupted(HubError):
    """The connection dropped, stalled or returned the wrong bytes; resuming may work."""


def transient(exc):
    """Whether resuming the same transfer could succeed without the user doing anything."""
    if isinstance(exc, TransferInterrupted):
        return True
    if isinstance(exc, HfHubHTTPError):
        code = exc.response.status_code if exc.response is not None else None
        return code is None or code >= 500 or code in (408, 429)
    return isinstance(exc, requests.RequestException)


def hub_error(exc):
    """Keep credentials and signed CDN URLs out of durable jobs/API errors."""
    if isinstance(exc, ModelError):
        return str(exc)
    if isinstance(exc, (GatedRepoError, RepositoryNotFoundError)):
        return (
            "Model unavailable or access required. Open its Hugging Face page, accept "
            "any license/access terms, then run `.venv/bin/hf auth login` on this computer "
            "(or restart Dihedra with HF_TOKEN). Retry after access is granted."
        )
    if isinstance(exc, HfHubHTTPError):
        code = exc.response.status_code if exc.response is not None else None
        if code in (401, 403):
            return "Hugging Face access denied. Accept the model's terms and use `hf auth login` or HF_TOKEN, then retry."
        if code == 429:
            return "Hugging Face rate limit reached. Wait a little, then retry."
    if isinstance(exc, requests.RequestException):
        return UNREACHABLE
    if isinstance(exc, OSError):
        return "Could not write model files. Check free disk space and data-directory permissions, then retry."
    return "The Hub request or model validation failed. Check this checkpoint's format and try another variant."


def repo_name(value):
    try:
        validate_repo_id(value)
    except ValueError as exc:
        raise HubError(
            "Use a Hugging Face model ID such as Qwen/Qwen2.5-0.5B-Instruct."
        ) from exc
    return value


def safe_file(value):
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or any(part in ("", ".") or len(part) > 200 for part in value.split("/"))
    ):
        raise HubError("The repository contains an unsafe filename.")
    return value


def file_record(sibling):
    name = safe_file(sibling.rfilename)
    lfs = sibling.lfs
    checksum = getattr(lfs, "sha256", None) if lfs else None
    if sibling.size is None or sibling.size < 0:
        raise HubError(
            "The Hub has not provided file sizes. Try this repository again later."
        )
    digest = checksum or sibling.blob_id
    if not isinstance(digest, str) or not re.fullmatch(
        r"[0-9a-f]{40}|[0-9a-f]{64}", digest
    ):
        raise HubError(
            "The Hub has not provided file checksums. Try this repository again later."
        )
    return {"name": name, "size": sibling.size, "digest": digest}


def accessory(name):
    """What a GGUF file is when it is not a language model on its own."""
    base = PurePosixPath(name).name
    return next((kind for pattern, kind in ACCESSORIES if pattern.search(base)), None)


def converts(info):
    """Whether Dihedra would load this repository's Safetensors through Transformers."""
    return info.pipeline_tag in (None, "text-generation")


def sizing(info, machine):
    """Requirement and fit from the Hub's parameter counts, before files are inspected."""
    tensors = getattr(info, "safetensors", None)
    gguf = getattr(info, "gguf", None) or {}
    if tensors and tensors.parameters:
        parameters = dict(tensors.parameters)
        weights = hardware.stored_bytes(parameters)
        loaded = parameters if converts(info) else None
        return {
            "parameters": sum(parameters.values()),
            "needs": hardware.needs(weights, basis="parameters", parameters=loaded),
            "fit": hardware.fit(machine, weights, parameters=loaded),
        }
    if isinstance(gguf.get("total"), int):
        weights = int(gguf["total"] * hardware.GGUF_4BIT_BYTES_PER_PARAMETER)
        return {
            "parameters": gguf["total"],
            "needs": hardware.needs(weights, basis="estimate"),
            "fit": hardware.fit(machine, weights, cuda=False),
        }
    return {"parameters": None, "needs": None, "fit": None}


def stored_parameters(info, config, weights_bytes):
    """Parameter counts per dtype: the Hub's, or inferred from the declared precision."""
    tensors = getattr(info, "safetensors", None)
    if tensors and tensors.parameters:
        return dict(tensors.parameters)
    declared = str(config.get("torch_dtype") or config.get("dtype") or "float32")
    dtype = {"bfloat16": "BF16", "float16": "F16", "float64": "F64"}.get(
        declared, "F32"
    )
    return {dtype: weights_bytes // hardware.DTYPE_BYTES[dtype]}


def card_summary(info, machine):
    card = info.card_data.to_dict() if info.card_data else {}
    tags = info.tags or []
    license = card.get("license")
    if not isinstance(license, str) and not (
        isinstance(license, list) and all(isinstance(item, str) for item in license)
    ):
        license = None
    return {
        "repo_id": info.id,
        "downloads": info.downloads or 0,
        "likes": info.likes or 0,
        "gated": bool(info.gated),
        "task": info.pipeline_tag,
        "library": info.library_name,
        "license": license,
        "formats": [fmt for fmt in ("gguf", "safetensors") if fmt in tags],
        **sizing(info, machine),
    }


class HubProvider:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.cache = self.data_dir / "hf-cache"
        self.api = HfApi()

    def search(
        self, query="", format="all", sort="downloads", offset=0, limit=12, task="all"
    ):
        """Every kind of model on the Hub; format and task only narrow on request."""
        machine = hardware.machine(self.data_dir)
        try:
            # Exact IDs also find gated/private repositories available to this login.
            if "/" in query and offset == 0:
                info = self.api.model_info(repo_name(query.strip()), timeout=20)
                return {
                    "items": [card_summary(info, machine)],
                    "next_offset": None,
                    "machine": machine,
                }
            matching = {
                "search": query or None,
                "pipeline_tag": None if task == "all" else task,
                "filter": None if format == "all" else format,
                "sort": sort,
                "direction": -1,
                "limit": offset + limit + 1,
            }
            results = self.api.list_models(**matching, full=True, cardData=True)
            items = list(islice(results, offset, offset + limit + 1))
            counted = self.parameter_counts(matching)
            for item in items:
                if item.id in counted:
                    item.safetensors = counted[item.id].safetensors
                    item.gguf = counted[item.id].gguf
            return {
                "items": [card_summary(m, machine) for m in items[:limit]],
                "next_offset": offset + limit if len(items) > limit else None,
                "machine": machine,
            }
        except Exception as exc:
            raise HubError(hub_error(exc)) from exc

    def parameter_counts(self, matching):
        """Parameter counts for the same search, which the Hub only lists on request.

        Result cards are complete without them, so a failure here costs the size
        hints and nothing else.
        """
        try:
            listed = self.api.list_models(**matching, expand=["safetensors", "gguf"])
            return {model.id: model for model in listed}
        except Exception:
            return {}

    def metadata_json(self, repo, revision, files, name, maximum=16 * 1024**2):
        item = file_record(files[name])
        if item["size"] > maximum:
            raise HubError(f"{name} is too large to inspect safely.")
        path = hf_hub_download(repo, name, revision=revision, cache_dir=self.cache)
        content = json.loads(Path(path).read_text())
        if not isinstance(content, dict):
            raise HubError(f"{name} must contain a JSON object.")
        return content

    def metadata_text(self, repo, revision, files, name, maximum=MAX_TEMPLATE):
        item = file_record(files[name])
        if item["size"] > maximum:
            return None
        path = hf_hub_download(repo, name, revision=revision, cache_dir=self.cache)
        return Path(path).read_text()

    def weight_files(self, repo, revision, files):
        """The Safetensors files of a checkpoint, from its shard index if it has one."""
        if "model.safetensors.index.json" not in files:
            return {"model.safetensors"}
        index = self.metadata_json(
            repo, revision, files, "model.safetensors.index.json", 128 * 1024**2
        )
        shards = set(index.get("weight_map", {}).values())
        if not shards or len(shards) > 1024:
            raise HubError("Missing or unsupported Safetensors shard index.")
        for shard in shards:
            safe_file(shard)
            if shard not in files or not shard.endswith(".safetensors") or "/" in shard:
                raise HubError(
                    "The shard index references a missing or unsupported weight file."
                )
        return {"model.safetensors.index.json", *shards}

    def details(self, repo, revision=None):
        repo_name(repo)
        if revision is not None and not REVISION.fullmatch(revision):
            raise HubError("Choose a complete Hub commit revision.")
        try:
            info = self.api.model_info(
                repo, revision=revision, files_metadata=True, timeout=20
            )
            machine = hardware.machine(self.data_dir)
            if not info.sha or not REVISION.fullmatch(info.sha):
                raise HubError("Could not pin this model to a Hub revision.")
            files = {s.rfilename: s for s in info.siblings or []}
            card = info.card_data.to_dict() if info.card_data else {}
            card_tags = (
                [
                    tag
                    for tag in card.get("tags", [])
                    if tag in ("reasoning", "reasoning-model", "non-reasoning")
                ]
                if isinstance(card.get("tags"), list)
                else []
            )
            provenance = {
                "repo_id": repo,
                "revision": info.sha,
                "hub_tags": [
                    tag
                    for tag in (info.tags or [])
                    if tag in ("reasoning", "reasoning-model", "non-reasoning")
                    and tag not in card_tags
                ],
                "card": {
                    "tags": card_tags,
                    **{
                        key: card[key]
                        for key in ("reasoning", "is_reasoning_model")
                        if type(card.get(key)) is bool
                    },
                },
            }
            config, config_error, template, template_source, profile_notes = (
                {},
                None,
                None,
                "tokenizer_config.json",
                [],
            )
            if "config.json" in files:
                try:
                    config = self.metadata_json(repo, info.sha, files, "config.json")
                except Exception as exc:
                    config_error = exc
                    profile_notes.append(
                        "config.json could not be inspected; classification may be incomplete."
                    )
            provenance["config"] = compact_config(config)
            try:
                if "chat_template.jinja" in files:
                    template_source = "chat_template.jinja"
                    template = self.metadata_text(
                        repo, info.sha, files, template_source
                    )
                elif "tokenizer_config.json" in files:
                    tokenizer = self.metadata_json(
                        repo, info.sha, files, "tokenizer_config.json", 2 * 1024**2
                    )
                    template = default_template(tokenizer.get("chat_template"))
            except Exception:
                profile_notes.append(
                    "Chat template could not be inspected; thinking controls are unknown."
                )

            def preview_profile(format):
                return build_profile(
                    config,
                    source="Hugging Face config.json",
                    kind="publisher" if format == "gguf" else "checkpoint",
                    template=template,
                    template_source=template_source,
                    provenance=provenance,
                    notes=[
                        *profile_notes,
                        *(
                            [
                                "GGUF preview uses repository declarations. Embedded architecture and expert metadata are checked after download."
                            ]
                            if format == "gguf"
                            else []
                        ),
                    ],
                )

            variants, accessories = [], []
            declared = (getattr(info, "gguf", None) or {}).get("architecture")
            declared = declared if isinstance(declared, str) else None
            checkpoints = {}
            for name in sorted(files):
                if not name.lower().endswith(".gguf"):
                    continue
                kind = accessory(name)
                if kind:
                    accessories.append(
                        {
                            "name": name,
                            "size": file_record(files[name])["size"],
                            "kind": kind,
                        }
                    )
                    continue
                # The parts of a split checkpoint are one choice, downloaded together.
                split = SPLIT_NAME.fullmatch(name)
                key = (split["stem"], int(split["count"])) if split else (name, 0)
                checkpoints.setdefault(key, []).append(name)
            for (stem, count), names in checkpoints.items():
                problems = (
                    [
                        f"The repository lists {len(names)} of this checkpoint's {count} parts."
                    ]
                    if count and len(names) != count
                    else []
                )
                items = [file_record(files[name]) for name in names]
                size = sum(item["size"] for item in items)
                variants.append(
                    {
                        "id": names[0],
                        "label": f"{stem} · {count} parts" if count else names[0],
                        "format": "gguf",
                        "size": size,
                        "files": items,
                        "downloadable": not problems,
                        "problems": problems,
                        # llama.cpp decides when it loads the file.
                        "can_generate": None,
                        "notes": [],
                        "family": declared,
                        "attention": declared in GGUF_CAPTURE_FAMILIES
                        if declared
                        else None,
                        "check": "runtime",
                        "profile": preview_profile("gguf"),
                        "needs": hardware.needs(
                            size, download_bytes=size, basis="files"
                        ),
                        "fit": hardware.fit(
                            machine, size, download_bytes=size, cuda=False
                        ),
                    }
                )
            if "model.safetensors" in files or "model.safetensors.index.json" in files:
                names = {
                    name
                    for name in files
                    if name in ASSETS
                    or ("/" not in name and name.endswith(".tiktoken"))
                    or (name.startswith("chat_templates/") and name.endswith(".jinja"))
                }
                problems, notes = [], []
                try:
                    names |= self.weight_files(repo, info.sha, files)
                except Exception as exc:
                    problems.append(hub_error(exc))
                family = config.get("model_type")
                loads = family in causal_model_types()
                if "config.json" not in files:
                    notes.append(
                        "config.json is missing, so the architecture is unknown."
                    )
                elif config_error:
                    notes.append(
                        f"config.json could not be read: {hub_error(config_error)}"
                    )
                elif not loads:
                    notes.append(
                        f"Transformers {version('transformers')} has no text-generation "
                        f"loader for '{family}'. Custom model code is not executed."
                    )
                if config.get("quantization_config"):
                    notes.append(
                        "These weights are quantized, which the Transformers loader here "
                        "does not read. Floating-point weights or a GGUF build can generate."
                    )
                if not (
                    TOKENIZERS & names or any(n.endswith(".tiktoken") for n in names)
                ):
                    notes.append("No tokenizer files were found that Dihedra can load.")
                selected = [
                    file_record(files[name]) for name in sorted(names) if name in files
                ]
                size = sum(f["size"] for f in selected)
                weights = sum(
                    f["size"] for f in selected if f["name"].endswith(".safetensors")
                )
                # Transformers loads these as float32 (float16 on NVIDIA); anything it
                # cannot load is sized as stored.
                loaded = stored_parameters(info, config, weights) if loads else None
                variants.insert(
                    0,
                    {
                        "id": "safetensors",
                        "label": "Complete Safetensors checkpoint",
                        "format": "safetensors",
                        "size": size,
                        "files": selected,
                        "downloadable": not problems,
                        "problems": problems,
                        "can_generate": not problems and not notes,
                        "notes": notes,
                        "family": family,
                        "attention": family in HF_CAPTURE_FAMILIES,
                        "check": "config",
                        "profile": preview_profile("safetensors"),
                        "needs": hardware.needs(
                            weights,
                            download_bytes=size,
                            basis="files",
                            parameters=loaded,
                        ),
                        "fit": hardware.fit(
                            machine, weights, download_bytes=size, parameters=loaded
                        ),
                    },
                )
            # Any other Safetensors file can still be downloaded and explored by itself.
            covered = {item["name"] for v in variants for item in v["files"]}
            for name in sorted(files):
                if not name.endswith(".safetensors") or name in covered:
                    continue
                item = file_record(files[name])
                variants.append(
                    {
                        "id": name,
                        "label": f"{name} · weights only",
                        "format": "safetensors",
                        "size": item["size"],
                        "files": [item],
                        "downloadable": True,
                        "problems": [],
                        "can_generate": False,
                        "notes": [
                            "A weights file on its own has no model configuration or "
                            "tokenizer to generate text with."
                        ],
                        "family": None,
                        "attention": False,
                        "check": "config",
                        "profile": preview_profile("safetensors"),
                        "needs": hardware.needs(
                            item["size"], download_bytes=item["size"], basis="files"
                        ),
                        "fit": hardware.fit(
                            machine, item["size"], download_bytes=item["size"]
                        ),
                    }
                )
            return {
                **card_summary(info, machine),
                "machine": machine,
                "revision": info.sha,
                "variants": variants,
                "accessories": accessories,
                "url": f"https://huggingface.co/{repo}",
                "provenance": provenance,
                "profile": preview_profile(
                    "safetensors"
                    if any(v["format"] == "safetensors" for v in variants)
                    else "gguf"
                ),
            }
        except Exception as exc:
            raise HubError(hub_error(exc)) from exc

    def transfer(self, repo, revision, item, partial, report, cancelled):
        """Resume verified-revision bytes; bounded ranges also support >50GB LFS files."""
        from huggingface_hub import get_hf_file_metadata

        url = hf_hub_url(repo, item["name"], revision=revision)
        metadata = get_hf_file_metadata(url, timeout=20)
        if metadata.size != item["size"] or metadata.commit_hash != revision:
            raise HubError(
                "Remote file metadata changed. Inspect the repository again before downloading."
            )
        headers = build_hf_headers()
        headers["Accept-Encoding"] = "identity"
        # Never forward a Hub credential to a signed CDN host.
        if urlparse(metadata.location).netloc != urlparse(url).netloc:
            headers.pop("authorization", None)
        total = item["size"]
        partial.parent.mkdir(parents=True, exist_ok=True)
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= total:
            partial.unlink(
                missing_ok=True
            )  # A full but invalid partial must be fetched again.
            offset = 0
        report(offset)
        # Large LFS objects require bounded Range requests at the storage bridge.
        range_size = HTTP_RANGE_BYTES if total > HTTP_LARGE_FILE_BYTES else total
        with partial.open("ab") as stream:
            while offset < total:
                if cancelled.is_set():
                    raise DownloadCancelled()
                end = min(total, offset + range_size) - 1
                request_headers = {**headers, "Range": f"bytes={offset}-{end}"}
                with get_session().get(
                    metadata.location,
                    headers=request_headers,
                    stream=True,
                    timeout=(15, 20),
                ) as response:
                    from huggingface_hub.utils import hf_raise_for_status

                    hf_raise_for_status(response)
                    if response.status_code == 206:
                        match = re.fullmatch(
                            r"bytes (\d+)-(\d+)/(\d+)",
                            response.headers.get("Content-Range", ""),
                        )
                        if not match or tuple(map(int, match.groups())) != (
                            offset,
                            end,
                            total,
                        ):
                            raise TransferInterrupted(
                                "Download server returned an unexpected byte range. Retry this download."
                            )
                    elif response.status_code == 200 and end == total - 1:
                        stream.seek(0)
                        stream.truncate()
                        offset = 0
                        report(0)
                    else:
                        raise HubError(
                            "Download server did not support the requested byte range."
                        )
                    before = offset
                    window_start, window_bytes = time.monotonic(), 0
                    while True:
                        if cancelled.is_set():
                            raise DownloadCancelled()
                        # read1 returns whatever has arrived, so a trickling connection
                        # is seen here instead of blocking until a full chunk exists.
                        try:
                            chunk = response.raw.read1(READ_BYTES, decode_content=True)
                        except TransportError as exc:
                            raise requests.ConnectionError(str(exc)) from exc
                        if not chunk:
                            break
                        if offset + len(chunk) > end + 1:
                            raise HubError("Download exceeded the expected file size.")
                        stream.write(chunk)
                        offset += len(chunk)
                        report(offset)
                        window_bytes += len(chunk)
                        if time.monotonic() - window_start >= STALL_SECONDS:
                            if window_bytes < STALL_BYTES:
                                raise TransferInterrupted(
                                    "The download stalled. Retry to resume the partial file."
                                )
                            window_start, window_bytes = time.monotonic(), 0
                    if offset <= before or offset != end + 1:
                        raise TransferInterrupted(
                            "Download ended early. Retry to resume the partial file."
                        )


def verify(path, item, cancelled):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    digest = item["digest"]
    hasher = hashlib.sha256() if len(digest) == 64 else hashlib.sha1()
    if len(digest) == 40:
        hasher.update(f"blob {item['size']}\0".encode())
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024**2):
            if cancelled.is_set():
                raise DownloadCancelled()
            hasher.update(chunk)
    return hasher.hexdigest() == digest


class HubDownloads:
    def __init__(self, catalog, provider=None):
        self.catalog = catalog
        self.provider = provider or HubProvider(catalog.data_dir)
        self.directory = catalog.data_dir / "downloads"
        self.directory.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.jobs = {}
        self.thread = None
        self.cancelled = threading.Event()
        self.closing = False
        self.last_saved = 0.0
        for path in self.directory.glob("*.json"):
            try:
                job = json.loads(path.read_text())
                if job["status"] in ACTIVE:
                    job.update(
                        status="interrupted",
                        error="Server stopped. Resume to continue this pinned revision.",
                    )
                self.jobs[job["id"]] = job
            except (OSError, ValueError, KeyError):
                continue

    def _save(self, job):
        path = self.directory / f"{job['id']}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job))
        temporary.replace(path)

    def _update(self, job, persist=True, **values):
        with self.lock:
            job.update(values, updated_at=time.time())
            if persist:
                self._save(job)

    def list(self):
        with self.lock:
            return [
                self.public(job)
                for job in sorted(
                    self.jobs.values(), key=lambda j: j["created_at"], reverse=True
                )
            ]

    def public(self, job):
        return copy.deepcopy({k: v for k, v in job.items() if k != "files"})

    def get(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError("Download not found")
            return self.public(self.jobs[job_id])

    def _ensure_idle(self):
        if self.closing:
            raise HubError("The server is stopping.")
        if self.thread and self.thread.is_alive():
            raise HubError(
                "A model download is already running. Wait for it or cancel it first."
            )

    def start(self, repo, revision, variant_id):
        # Resolve/check before creating a job; never accept filenames/URLs from the client.
        details = self.provider.details(repo, revision)
        variant = next((v for v in details["variants"] if v["id"] == variant_id), None)
        if not variant:
            raise HubError("Choose a checkpoint from the model details.")
        if not variant["downloadable"]:
            raise HubError(" ".join(variant["problems"]))
        with self.lock:
            self._ensure_idle()
            for old in self.jobs.values():
                if (old["repo_id"], old["revision"], old["variant_id"]) == (
                    repo,
                    details["revision"],
                    variant_id,
                ):
                    if old["status"] == "completed":
                        try:
                            self.catalog.model(old["model_id"])
                            folder = self._folder(old)
                            # A removed shard must not leave a completed but unusable job.
                            if all(
                                (folder / item["name"]).is_file()
                                and (folder / item["name"]).stat().st_size
                                == item["size"]
                                for item in old["files"]
                            ):
                                return self.public(old)
                        except KeyError:
                            pass
                    job = old
                    break
            else:
                job = {
                    "id": uuid.uuid4().hex,
                    "repo_id": repo,
                    "revision": details["revision"],
                    "variant_id": variant_id,
                    "format": variant["format"],
                    "created_at": time.time(),
                    "files": variant["files"],
                    "provenance": details.get("provenance"),
                    "model_id": None,
                }
                self.jobs[job["id"]] = job
            job["provenance"] = details.get("provenance")
            self._launch(job)
            return self.public(job)

    def _launch(self, job):
        self.cancelled = threading.Event()
        self._update(
            job,
            status="queued",
            error=None,
            downloaded_bytes=0,
            total_bytes=sum(f["size"] for f in job["files"]),
            files_done=0,
            files_total=len(job["files"]),
            current_file=None,
            retries=0,
        )
        self.thread = threading.Thread(
            target=self._run, args=(job, self.cancelled), daemon=True
        )
        self.thread.start()

    def retry(self, job_id):
        with self.lock:
            self.get(job_id)
            self._ensure_idle()
            job = self.jobs[job_id]
            self._launch(job)
            return self.public(job)

    def cancel(self, job_id):
        with self.lock:
            self.get(job_id)
            job = self.jobs[job_id]
            if job["status"] in ACTIVE:
                self.cancelled.set()
                self._update(job, status="cancelling")
            return self.public(job)

    def _folder(self, job):
        identity = hashlib.sha256(
            f"{job['repo_id']}@{job['revision']}".encode()
        ).hexdigest()[:20]
        return self.catalog.data_dir / "models" / "hub" / identity

    def _transfer(self, job, item, partial, report, cancelled):
        """Fetch one file, resuming by itself when the connection drops or stalls."""
        waits = iter(RETRY_WAITS)
        while True:
            before = partial.stat().st_size if partial.exists() else 0
            try:
                return self.provider.transfer(
                    job["repo_id"], job["revision"], item, partial, report, cancelled
                )
            except Exception as exc:
                if cancelled.is_set() or not transient(exc):
                    raise
                if (partial.stat().st_size if partial.exists() else 0) > before:
                    waits = iter(RETRY_WAITS)
                delay = next(waits, None)
                if delay is None:
                    raise
                self._update(job, retries=job.get("retries", 0) + 1)
                if cancelled.wait(delay):
                    raise DownloadCancelled() from exc

    def _run(self, job, cancelled):
        completed_bytes = 0
        try:
            folder = self._folder(job)
            remaining = sum(item["size"] for item in job["files"])
            folder.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(folder).free < remaining:
                # Existing complete/partial files consume part of the planned size already.
                needed = sum(
                    max(
                        0,
                        item["size"]
                        - min(
                            item["size"],
                            max(
                                (folder / item["name"]).stat().st_size
                                if (folder / item["name"]).exists()
                                else 0,
                                (folder / (item["name"] + ".incomplete")).stat().st_size
                                if (folder / (item["name"] + ".incomplete")).exists()
                                else 0,
                            ),
                        ),
                    )
                    for item in job["files"]
                )
                if shutil.disk_usage(folder).free < needed:
                    raise HubError(
                        "Not enough free disk space for this checkpoint. Free space and resume, or choose a smaller variant."
                    )
            for index, item in enumerate(job["files"]):
                if cancelled.is_set():
                    raise DownloadCancelled()
                name = safe_file(item["name"])
                target = folder / name
                partial = folder / (name + ".incomplete")
                self._update(
                    job, status="verifying", current_file=name, files_done=index
                )
                if not verify(target, item, cancelled):
                    if not verify(partial, item, cancelled):
                        self._update(job, status="downloading")

                        def report(amount, base=completed_bytes, size=item["size"]):
                            now = time.monotonic()
                            save = now - self.last_saved >= 0.5
                            self._update(
                                job,
                                persist=save,
                                downloaded_bytes=base + min(amount, size),
                            )
                            if save:
                                self.last_saved = now

                        self._transfer(job, item, partial, report, cancelled)
                        self._update(job, status="verifying")
                        if not verify(partial, item, cancelled):
                            partial.unlink(missing_ok=True)
                            raise HubError(
                                "File checksum did not match the pinned Hub revision. Retry to download it again."
                            )
                    partial.replace(target)
                completed_bytes += item["size"]
                self._update(
                    job, downloaded_bytes=completed_bytes, files_done=index + 1
                )
            if cancelled.is_set():
                raise DownloadCancelled()
            self._update(job, status="indexing", current_file=None)
            # The complete checkpoint opens as its folder; anything else is one file.
            source = (
                folder
                if job["variant_id"] == "safetensors"
                else folder / job["variant_id"]
            )
            model = self.catalog.register(str(source), provenance=job.get("provenance"))
            self._update(
                job, status="completed", model_id=model["id"], path=str(source)
            )
        except Exception as exc:
            status = (
                "interrupted"
                if self.closing
                else "cancelled"
                if cancelled.is_set()
                else "failed"
            )
            self._update(
                job,
                status=status,
                error=None if status == "cancelled" else hub_error(exc),
            )

    def close(self):
        with self.lock:
            self.closing = True
            self.cancelled.set()
        if self.thread:
            self.thread.join(timeout=2)
