"""Compatibility sweep: run real checkpoints through every inspection path.

From the project root:

    .venv/bin/python -m dihedra.sweep --plan     # show what would be downloaded
    .venv/bin/python -m dihedra.sweep            # download and check each model

For each model this picks a variant with the Hub browser's own code, downloads it,
reads its weights, generates text, validates captured attention, and checks the logit
lens against the model's own output. It uses its own data directory, so it never
touches the library or runs of a server you have open.
A model that passes is removed afterwards; one that fails is kept for re-testing.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path

from .attention import read_head, read_manifest
from .catalog import Catalog
from .hub import UNREACHABLE, HubDownloads, HubError
from .inference import TERMINAL, InferenceManager
from .schemas import RunRequest

DEFAULT_DATA = Path(__file__).resolve().parent.parent / ".dihedra" / "sweep"
PROMPT = "The capital of France is"
GGUF_PREFERENCE = ("q4_k_m", "q4_0", "q8_0")
DOWNLOAD_DONE = {"completed", "failed", "cancelled", "interrupted"}
STAGES = ("download", "weights", "generate", "attention", "lens")
PASS, FAIL, SKIP, NA = "pass", "FAIL", "skipped", "n/a"

# Small public checkpoints, smallest first within each runtime. Entries larger than
# --max-size-gb are reported as skipped, so the bigger ones are opt-in.
DEFAULT_MODELS = [
    {"repo": "HuggingFaceTB/SmolLM2-135M-Instruct", "format": "safetensors"},
    {"repo": "EleutherAI/pythia-70m-deduped", "format": "safetensors"},
    {"repo": "openai-community/gpt2", "format": "safetensors"},
    {"repo": "unsloth/gemma-3-270m-it", "format": "safetensors"},
    {"repo": "Qwen/Qwen2.5-0.5B-Instruct", "format": "safetensors"},
    {"repo": "Qwen/Qwen3-0.6B", "format": "safetensors"},
    {"repo": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "format": "safetensors"},
    {"repo": "microsoft/phi-1_5", "format": "safetensors"},
    {"repo": "DevQuasar/HuggingFaceTB.SmolLM2-135M-Instruct-GGUF", "format": "gguf"},
    {"repo": "unsloth/gemma-3-270m-it-GGUF", "format": "gguf"},
    {"repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "format": "gguf"},
    {"repo": "ggml-org/Qwen3-0.6B-GGUF", "format": "gguf"},
    {"repo": "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF", "format": "gguf"},
    {"repo": "bartowski/Llama-3.2-1B-Instruct-GGUF", "format": "gguf"},
    {"repo": "microsoft/Phi-3-mini-4k-instruct-gguf", "format": "gguf"},
    {"repo": "TheBloke/Mistral-7B-Instruct-v0.2-GGUF", "format": "gguf"},
]


def stage(status, detail=""):
    return {"status": status, "detail": detail}


def describe(exc):
    return f"{type(exc).__name__}: {exc}"


def size_label(size):
    if size is None:
        return ""
    return f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def pick_variant(details, spec):
    """Choose the checkpoint the sweep downloads, as a user would in the Hub browser."""
    variants = [v for v in details["variants"] if v["format"] == spec["format"]]
    if not variants:
        raise HubError(f"This repository has no {spec['format']} checkpoint.")
    if spec["format"] == "safetensors":
        return variants[0]
    usable = [v for v in variants if v["downloadable"]]
    for wanted in spec.get("prefer", GGUF_PREFERENCE):
        for variant in usable:
            if wanted.lower() in variant["id"].lower():
                return variant
    return min(usable or variants, key=lambda v: v["size"])


def read_back_attention(directory):
    """Confirm a capture saved frames that read back with the expected shape.

    The writer already rejects frames that are not causal probability rows, so a
    completed run has passed those checks; this covers the saved files and readers.
    """
    manifest = read_manifest(directory)
    if not manifest or not manifest["frames"]:
        return stage(FAIL, "The run completed but saved no attention frames.")
    layers, heads, frames = manifest["layers"], manifest["heads"], manifest["frames"]
    for frame in (frames[0], frames[-1]):
        data = read_head(directory, frame["step"], layers[-1], heads - 1)
        shape = (data["rows"], data["cols"])
        expected = (len(frame["query_positions"]), frame["keys"])
        if shape != expected:
            return stage(
                FAIL, f"Step {frame['step']} read back as {shape}, expected {expected}."
            )
    return stage(PASS, f"{len(layers)} layers x {heads} heads, {len(frames)} frames")


def read_back_lens(events):
    """Confirm every token carries one reading per block, ending at the real prediction.

    The worker already stops a run whose last block does not reproduce the model's
    logits; this covers what was saved with each token.
    """
    tokens = [event for event in events if event["type"] == "token"]
    if not tokens or any(not event.get("lens") for event in tokens):
        return stage(FAIL, "The run completed but saved no block readings.")
    for event in tokens:
        read, predicted = event["lens"][-1]["top"][0], event["candidates"][0]
        if read["id"] != predicted["id"]:
            return stage(
                FAIL,
                f"Output position {event['position']}: the last block reads "
                f"{read['text']!r} but the model predicted {predicted['text']!r}.",
            )
    first = tokens[0]
    leads = next((row["layer"] for row in first["lens"] if row["rank"] == 1), None)
    return stage(
        PASS,
        f"{len(first['lens'])} blocks x {len(tokens)} tokens; "
        f"{first['token']!r} first leads at block {leads}",
    )


class Sweep:
    """The app's own catalog, downloader and inference worker on a private data directory."""

    def __init__(
        self,
        data_dir=DEFAULT_DATA,
        *,
        device="auto",
        max_bytes=None,
        prompt=PROMPT,
        new_tokens=16,
        run_timeout=900,
        plan_only=False,
        keep_models=False,
        lookup_waits=(10, 30, 60),
        provider=None,
        report=print,
    ):
        self.data = Path(data_dir).resolve()
        self.device = device
        self.max_bytes = max_bytes
        self.prompt = prompt
        self.new_tokens = new_tokens
        self.run_timeout = run_timeout
        self.plan_only = plan_only
        self.keep_models = keep_models
        self.lookup_waits = tuple(lookup_waits)
        self.report = report
        self.catalog = Catalog(self.data)
        self.manager = InferenceManager(self.catalog)
        self.hub = HubDownloads(self.catalog, provider)

    def close(self):
        self.hub.close()
        self.manager.close()

    def check(self, spec):
        """Run every stage for one model and return its result row."""
        row = {"repo": spec["repo"], "format": spec["format"]}
        row.update({name: stage(SKIP) for name in STAGES})
        try:
            details = self.resolve(spec["repo"])
            variant = pick_variant(details, spec)
        except HubError as exc:
            row["download"] = stage(SKIP, f"Unavailable: {exc}")
            return row
        row.update(
            variant=variant["id"], size_bytes=variant["size"], family=variant["family"]
        )
        if not variant["downloadable"]:
            problems = " ".join(variant["problems"])
            row["download"] = stage(SKIP, f"It cannot be downloaded: {problems}")
            return row
        if variant["can_generate"] is False:
            notes = " ".join(variant["notes"])
            row["download"] = stage(
                SKIP, f"The installed runtime cannot generate with it: {notes}"
            )
            return row
        if self.max_bytes and variant["size"] > self.max_bytes:
            row["download"] = stage(
                SKIP,
                f"{size_label(variant['size'])} is over the "
                f"{size_label(self.max_bytes)} limit; raise --max-size-gb to include it.",
            )
            return row
        if self.plan_only:
            row["download"] = stage(SKIP, "Planned; nothing downloaded with --plan.")
            return row
        model, job = self.download(row, details, variant)
        if model is None:
            if job:
                row["files"] = "kept"
            return row
        self.inspect(model, row)
        row["files"] = self.tidy(job, row)
        return row

    def resolve(self, repo):
        """Look the repository up, waiting out a connection that has dropped."""
        for wait in (*self.lookup_waits, None):
            try:
                return self.hub.provider.details(repo)
            except HubError as exc:
                if wait is None or str(exc) != UNREACHABLE:
                    raise
                self.report(f"    Hub unreachable; trying again in {wait} s")
                time.sleep(wait)

    def inspect(self, model, row):
        row.update(
            family=model.get("family"),
            quantization=model.get("quantization"),
            path=model.get("source"),
        )
        row["weights"] = self.read_weights(model)
        if not model["inference_ready"]:
            row["generate"] = stage(NA, " ".join(model["inference_reasons"]))
            return
        row["generate"] = self.generate(model, row)
        capabilities = model["capabilities"]
        if row["generate"]["status"] != PASS:
            row["attention"] = stage(SKIP, "Generation did not pass.")
            row["lens"] = stage(SKIP, "Generation did not pass.")
            return
        row["attention"] = (
            self.capture(model)
            if capabilities["attention"]
            else stage(NA, capabilities["attention_reason"])
        )
        row["lens"] = (
            self.read_blocks(model)
            if capabilities["lens"]
            else stage(NA, capabilities["lens_reason"])
        )

    def tidy(self, job, row):
        """Remove a model that passed; keep one that failed so a fix can be re-tested."""
        failed = any(row[name]["status"] == FAIL for name in STAGES)
        folder = self.hub._folder(job)
        # Only ever delete inside the sweep's own model storage.
        if self.keep_models or failed or self.data / "models" / "hub" != folder.parent:
            return "kept"
        shutil.rmtree(folder, ignore_errors=True)
        return "removed"

    def download(self, row, details, variant):
        """Download through the app's manager, which resumes dropped transfers itself."""
        try:
            job = self.hub.start(row["repo"], details["revision"], variant["id"])
            job = self.wait_for_download(job["id"])
        except HubError as exc:
            row["download"] = stage(FAIL, str(exc))
            return None, None
        if job["status"] != "completed":
            row["download"] = stage(FAIL, job.get("error") or job["status"])
            return None, job
        resumed = job.get("retries")
        note = f"Connection dropped and resumed: {resumed}." if resumed else ""
        row["download"] = stage(PASS, note)
        return self.catalog.model(job["model_id"]), job

    def wait_for_download(self, job_id):
        reported = -1
        while True:
            job = self.hub.get(job_id)
            if job["status"] in DOWNLOAD_DONE:
                return job
            total = job.get("total_bytes") or 0
            tenth = int(10 * (job.get("downloaded_bytes") or 0) / total) if total else 0
            if job["status"] == "downloading" and tenth > reported:
                reported = tenth
                self.report(f"    downloading {tenth * 10}% of {size_label(total)}")
            time.sleep(0.2)

    def read_weights(self, model):
        """Decode a block of one tensor per stored dtype, e.g. each GGUF quantization."""
        try:
            tensors = self.catalog.search(model["id"], limit=1_000_000)["items"]
            samples = {}
            for tensor in sorted(
                tensors, key=lambda t: (len(t["shape"]) < 2, t["numel"])
            ):
                if tensor["numel"]:
                    samples.setdefault(tensor["dtype"], tensor)
            for dtype, tensor in samples.items():
                leading = [0] * max(0, len(tensor["shape"]) - 2)
                tile = self.catalog.tile(tensor["id"], rows=4, cols=8, prefix=leading)
                if not tile["stats"]["finite"]:
                    return stage(
                        FAIL, f"{dtype} tensor {tensor['name']} has no finite values."
                    )
            return stage(
                PASS, f"{len(tensors)} tensors; read {', '.join(sorted(samples))}"
            )
        except Exception as exc:
            return stage(FAIL, describe(exc))

    def run(self, model, **settings):
        request = RunRequest(
            model_id=model["id"],
            prompt=self.prompt,
            chat=bool(model.get("has_chat_template")),
            temperature=0,
            device=self.device,
            **settings,
        )
        run = self.manager.submit(model, request.model_dump(exclude={"model_id"}))
        return self.wait_for_run(run["id"])

    def wait_for_run(self, rid):
        deadline = time.monotonic() + self.run_timeout
        while time.monotonic() < deadline:
            run = self.manager.get(rid)
            if run["status"] in TERMINAL:
                return run
            time.sleep(0.1)
        # Stop the worker so one stuck model cannot block the rest of the sweep.
        self.manager.cancel(rid)
        if self.manager.process:
            self.manager.process.terminate()
        stopped = time.monotonic() + 30
        while time.monotonic() < stopped and self.manager.active == rid:
            time.sleep(0.1)
        raise TimeoutError(f"No result after {self.run_timeout} seconds.")

    def generate(self, model, row):
        try:
            run = self.run(model, max_new_tokens=self.new_tokens)
        except Exception as exc:
            return stage(FAIL, describe(exc))
        manifest, metrics = run.get("manifest") or {}, run.get("metrics") or {}
        row["device"] = manifest.get("device")
        if manifest.get("fallback_reason"):
            row["note"] = manifest["fallback_reason"]
        if run["status"] != "completed":
            return stage(FAIL, run.get("error") or run["status"])
        if not run.get("output_token_ids"):
            return stage(FAIL, "Completed without producing a token.")
        row["tokens_per_second"] = round(metrics.get("tokens_per_second") or 0, 1)
        row["response"] = run.get("response", "")[:120]
        return stage(
            PASS,
            f"{metrics.get('output_tokens')} tokens, finish: {run.get('finish_reason')}",
        )

    def capture(self, model):
        try:
            run = self.run(model, max_new_tokens=4, capture_attention=True)
            if run["status"] != "completed":
                return stage(FAIL, run.get("error") or run["status"])
            return read_back_attention(self.data / "runs" / run["id"] / "attention")
        except Exception as exc:
            return stage(FAIL, describe(exc))

    def read_blocks(self, model):
        try:
            run = self.run(model, max_new_tokens=4, capture_lens=True)
            if run["status"] != "completed":
                return stage(FAIL, run.get("error") or run["status"])
            return read_back_lens(self.manager.event_rows(run["id"]))
        except Exception as exc:
            return stage(FAIL, describe(exc))


def environment():
    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return "not installed"

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": version("torch"),
        "transformers": version("transformers"),
        "llama-cpp-python": version("llama-cpp-python"),
    }


def markdown(rows, env):
    """A table to paste into an issue or the README, with the reasons listed below it."""
    lines = [
        f"Dihedra compatibility sweep: {env['platform']}, Python {env['python']}, "
        f"torch {env['torch']}, transformers {env['transformers']}, "
        f"llama-cpp-python {env['llama-cpp-python']}",
        "",
        "| Model | Format | Family | Size | Download | Weights | Generate | Attention | Lens | Device | Tokens/s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        kind = (
            f"GGUF {row.get('quantization') or ''}".strip()
            if row["format"] == "gguf"
            else "Safetensors"
        )
        cells = [
            row["repo"],
            kind,
            row.get("family") or "",
            size_label(row.get("size_bytes")),
            *(row[name]["status"] for name in STAGES),
            row.get("device") or "",
            str(row.get("tokens_per_second") or ""),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    notes = [
        f"- {row['repo']} ({row['format']}), {name}: {row[name]['status']}. {row[name]['detail']}"
        for row in rows
        for name in STAGES
        if row[name]["status"] != PASS and row[name]["detail"]
    ]
    notes += [
        f"- {row['repo']} ({row['format']}), device: {row['note']}"
        for row in rows
        if row.get("note")
    ]
    if notes:
        lines += ["", "Details:", *notes]
    return "\n".join(lines) + "\n"


def load_models(path):
    models = json.loads(Path(path).read_text()) if path else DEFAULT_MODELS
    if not isinstance(models, list) or not models:
        raise ValueError("The model list must be a non-empty JSON array.")
    for entry in models:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("repo"), str)
            or entry.get("format") not in ("gguf", "safetensors")
        ):
            raise ValueError(
                'Each entry needs "repo" and "format" ("gguf" or "safetensors"); '
                f"got {entry!r}."
            )
    return models


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m dihedra.sweep",
        description="Download real checkpoints and check weights, generation and attention capture.",
    )
    parser.add_argument(
        "--models",
        type=Path,
        help='JSON array of {"repo", "format"[, "prefer"]} entries; defaults to the built-in list',
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="TEXT",
        help="only repositories whose ID contains TEXT (repeatable)",
    )
    parser.add_argument(
        "--format",
        choices=["gguf", "safetensors"],
        help="only checkpoints of this format",
    )
    parser.add_argument(
        "--max-size-gb",
        type=float,
        default=2.0,
        help="skip checkpoints larger than this (default: 2)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu"],
        default="auto",
        help="auto uses Metal, MPS or CUDA when available (default); cpu forces CPU",
    )
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="seconds to wait for one generation run, including model load",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="resolve variants and sizes without downloading anything",
    )
    parser.add_argument(
        "--keep-models",
        action="store_true",
        help="keep every download for the next sweep (default: remove models that pass, keep ones that fail)",
    )
    parser.add_argument(
        "--list", action="store_true", help="print the built-in model list as JSON"
    )
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps(DEFAULT_MODELS, indent=2))
        return 0
    try:
        models = load_models(args.models)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    wanted = [text.lower() for text in args.only]
    models = [
        m
        for m in models
        if (not wanted or any(text in m["repo"].lower() for text in wanted))
        and args.format in (None, m["format"])
    ]
    sweep = Sweep(
        args.data_dir,
        device=args.device,
        max_bytes=int(args.max_size_gb * 1e9),
        prompt=args.prompt,
        run_timeout=args.timeout,
        plan_only=args.plan,
        keep_models=args.keep_models,
    )
    rows = []
    try:
        for index, spec in enumerate(models, 1):
            print(f"[{index}/{len(models)}] {spec['repo']} ({spec['format']})")
            row = sweep.check(spec)
            rows.append(row)
            print(
                "    " + ", ".join(f"{name}: {row[name]['status']}" for name in STAGES)
            )
    except KeyboardInterrupt:
        print("Interrupted; writing the results so far.")
    finally:
        sweep.close()
    env = environment()
    table = markdown(rows, env)
    print("\n" + table)
    if args.plan:
        planned = sum(
            row.get("size_bytes") or 0
            for row in rows
            if row["download"]["detail"].startswith("Planned")
        )
        print(f"Total download for this plan: {size_label(planned)}")
        return 0
    results = sweep.data / "sweep-results.json"
    results.write_text(json.dumps({"environment": env, "results": rows}, indent=2))
    results.with_suffix(".md").write_text(table)
    print(f"Saved to {results.with_suffix('.md')} and {results}")
    kept = sum(row.get("files") == "kept" for row in rows)
    removed = sum(row.get("files") == "removed" for row in rows)
    if kept or removed:
        print(
            f"Models removed after passing: {removed}. "
            f"Kept: {kept} (in {sweep.data / 'models'})."
        )
    failed = any(row[name]["status"] == FAIL for row in rows for name in STAGES)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
