"""Make a smaller GGUF from one in the library, with the llama.cpp bundled here.

The work runs in a separate process so it can be stopped and cannot stall the app.
Run as a module, this file is that process.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from importlib.metadata import version
from pathlib import Path

import gguf
from gguf import GGMLQuantizationType as Kind

from . import hardware
from .catalog import ModelError
from .quantization import stored_bits

# id, the type most weights end up in, what the choice means
TARGETS = (
    ("F16", "F16", "16-bit floats. Nothing is rounded to a shared grid."),
    ("Q8_0", "Q8_0", "8 bits. Very hard to tell from the original."),
    ("Q6_K", "Q6_K", "6 bits. Close to the original."),
    ("Q5_K_M", "Q5_K", "5 bits, with some sensitive tensors kept at 6."),
    ("Q5_K_S", "Q5_K", "5 bits for nearly everything."),
    (
        "Q4_K_M",
        "Q4_K",
        "4 bits, with some sensitive tensors kept at 6. The usual choice.",
    ),
    ("Q4_K_S", "Q4_K", "4 bits for nearly everything."),
    ("Q4_0", "Q4_0", "The simple 4-bit format the lab shows. Less accurate than Q4_K."),
    ("Q3_K_L", "Q3_K", "3 bits, with some sensitive tensors kept at 5."),
    ("Q3_K_M", "Q3_K", "3 bits, with some sensitive tensors kept at 4."),
    ("Q3_K_S", "Q3_K", "3 bits for nearly everything. Quality falls noticeably."),
    ("Q2_K", "Q2_K", "2 bits for most weights. Quality falls sharply."),
)
# What llama.cpp uses instead when a tensor's rows cannot be cut into blocks of 256.
FALLBACK = {
    "Q2_K": "Q4_0",
    "Q3_K": "Q4_0",
    "Q4_K": "Q5_0",
    "Q5_K": "Q5_1",
    "Q6_K": "Q8_0",
}
FULL_PRECISION = {"ALL_F32", "F16", "BF16", "F32"}
SUFFIX = re.compile(r"[-._](?:f32|f16|bf16|all_f32|i?q\d[a-z0-9_]*)$", re.IGNORECASE)


def bits(kind):
    block, size = gguf.GGML_QUANT_SIZES[Kind[kind]]
    return size * 8 / block


def tensor_bits(tensor, kind):
    """Bits per weight one tensor takes after quantizing most weights to kind."""
    now = stored_bits(tensor) or 32
    # llama.cpp only quantizes weight matrices; vectors and biases stay as they are.
    if len(tensor["shape"]) < 2 or not tensor["name"].endswith("weight"):
        return now
    for choice in (kind, FALLBACK.get(kind), "F16"):
        if choice and tensor["cols"] % gguf.GGML_QUANT_SIZES[Kind[choice]][0] == 0:
            return bits(choice)
    return now


def output_name(model, target):
    stem = SUFFIX.sub("", Path(model["name"]).name.removesuffix(".gguf"))
    return f"{stem}.{target}.gguf"


class Quantizer:
    """One quantization at a time, tracked so the app can show and stop it."""

    def __init__(self, catalog):
        self.catalog = catalog
        self.folder = catalog.data_dir / "quantized"
        self.lock = threading.Lock()
        self.jobs = {}
        self.process = None
        self.thread = None

    def tensors(self, model_id):
        with self.catalog.connect() as db:
            rows = db.execute(
                "SELECT record FROM tensors WHERE model_id=?", (model_id,)
            ).fetchall()
        return [json.loads(row["record"]) for row in rows]

    def options(self, model_id):
        """What this checkpoint can be quantized to, and how each result fits this machine."""
        model = self.catalog.model(model_id)
        if model.get("format") != "gguf":
            return {
                "available": False,
                "reason": "Quantizing starts from a GGUF file and writes a GGUF file. "
                "Converting Safetensors to GGUF is not built yet.",
                "targets": [],
            }
        tensors = self.tensors(model_id)
        stored = sum(t["numel"] * (stored_bits(t) or 32) / 8 for t in tensors)
        # Metadata and the tokenizer travel with the file unchanged.
        overhead = max(0, model["storage_bytes"] - stored)
        machine = hardware.machine(self.catalog.data_dir)
        source = model.get("quantization") or "unknown"
        targets = []
        for name, kind, about in TARGETS:
            size = int(
                overhead + sum(t["numel"] * tensor_bits(t, kind) / 8 for t in tensors)
            )
            targets.append(
                {
                    "id": name,
                    "bits_per_weight": bits(kind),
                    "about": about,
                    "estimated_bytes": size,
                    "needs": hardware.needs(
                        size, download_bytes=size, basis="estimate"
                    ),
                    "fit": hardware.fit(machine, size, download_bytes=size, cuda=False),
                    "same": name == source,
                }
            )
        return {
            "available": True,
            "reason": None,
            "source": {
                "quantization": source,
                "bytes": model["storage_bytes"],
                "full_precision": source in FULL_PRECISION,
            },
            "note": None
            if source in FULL_PRECISION
            else f"This file is already quantized ({source}). Quantizing it again "
            "adds a second rounding error on top of the first, so start from a "
            "16- or 32-bit file when you have one.",
            "disk_free_bytes": machine["disk_free_bytes"],
            "targets": targets,
            "tool": f"llama.cpp (llama-cpp-python {version('llama-cpp-python')})",
        }

    def listing(self):
        with self.lock:
            return sorted(
                (dict(job) for job in self.jobs.values()),
                key=lambda job: job["started"],
                reverse=True,
            )

    def start(self, model_id, target):
        options = self.options(model_id)
        if not options["available"]:
            raise ModelError(options["reason"])
        choice = next((t for t in options["targets"] if t["id"] == target), None)
        if choice is None:
            raise ModelError("Choose one of the listed formats.")
        free = options["disk_free_bytes"]
        if free is not None and choice["estimated_bytes"] > free:
            raise ModelError(
                f"This needs about {amount(choice['estimated_bytes'])} of disk and "
                f"{amount(free)} is free."
            )
        model = self.catalog.model(model_id)
        with self.lock:
            if self.process is not None:
                raise ModelError(
                    "Another quantization is running. Wait for it or stop it first."
                )
            self.folder.mkdir(parents=True, exist_ok=True)
            output = self.folder / output_name(model, target)
            count = 2
            while output.exists():
                output = output.with_name(
                    output_name(model, target).removesuffix(".gguf") + f"-{count}.gguf"
                )
                count += 1
            job = {
                "id": uuid.uuid4().hex,
                "model_id": model_id,
                "source_name": model["name"],
                "source_quantization": options["source"]["quantization"],
                "target": target,
                "status": "running",
                "estimated_bytes": choice["estimated_bytes"],
                "written_bytes": 0,
                "started": time.time(),
                "finished": None,
                "error": None,
                "result_model_id": None,
                "output": str(output),
            }
            partial = output.with_suffix(".partial")
            log = output.with_suffix(".log")
            command = [
                sys.executable,
                "-m",
                "dihedra.quantizer",
                # llama.cpp finds the other parts of a split checkpoint from the first.
                model["files"][0]["path"],
                str(partial),
                target,
                "0" if options["source"]["full_precision"] else "1",
            ]
            with log.open("wb") as stream:
                self.process = subprocess.Popen(
                    command,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    cwd=Path(__file__).parent.parent,
                )
            self.jobs[job["id"]] = job
            self.thread = threading.Thread(
                target=self.watch,
                args=(job["id"], self.process, model, partial, output, log),
                daemon=True,
            )
            self.thread.start()
            return dict(job)

    def watch(self, job_id, process, model, partial, output, log):
        while process.poll() is None:
            self.update(job_id, written_bytes=size_of(partial))
            time.sleep(0.2)
        with self.lock:
            cancelled = self.jobs[job_id]["status"] == "cancelling"
        changes = {"finished": time.time()}
        try:
            if cancelled:
                changes["status"] = "cancelled"
            elif process.returncode != 0 or not partial.is_file():
                changes["status"] = "failed"
                changes["error"] = failure(log)
            else:
                os.replace(partial, output)
                made = self.catalog.register_gguf(
                    output,
                    provenance={
                        **(model.get("provenance") or {}),
                        "quantized": {
                            "source_model_id": model["id"],
                            "source_name": model["name"],
                            "source_quantization": model.get("quantization"),
                            "target": self.jobs[job_id]["target"],
                            "tool": "llama.cpp (llama-cpp-python "
                            f"{version('llama-cpp-python')})",
                        },
                    },
                )
                changes.update(
                    status="completed",
                    result_model_id=made["id"],
                    written_bytes=made["storage_bytes"],
                )
        except (OSError, ValueError) as exc:
            changes.update(status="failed", error=str(exc))
        finally:
            partial.unlink(missing_ok=True)
            log.unlink(missing_ok=True)
            with self.lock:
                self.jobs[job_id].update(changes)
                self.process = None

    def update(self, job_id, **changes):
        with self.lock:
            self.jobs[job_id].update(changes)

    def cancel(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise KeyError("Quantization not found")
            if job["status"] == "running" and self.process is not None:
                job["status"] = "cancelling"
                self.process.terminate()
            return dict(job)

    def close(self):
        with self.lock:
            process = self.process
            for job in self.jobs.values():
                if job["status"] == "running":
                    job["status"] = "cancelling"
        if process is not None:
            process.terminate()
        if self.thread:
            self.thread.join(timeout=5)


def amount(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"


def size_of(path):
    try:
        return path.stat().st_size
    except OSError:
        return 0


def failure(log):
    """llama.cpp's own last words, which say why it stopped."""
    try:
        lines = log.read_text(errors="replace").strip().splitlines()
    except OSError:
        lines = []
    wanted = [
        line for line in lines if "error" in line.lower() or "fail" in line.lower()
    ]
    detail = (wanted or lines or ["no message"])[-1].strip()
    return f"llama.cpp could not quantize this file: {detail[-300:]}"


def main(source, output, target, requantize):
    import ctypes

    import llama_cpp

    llama_cpp.llama_backend_init()
    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = getattr(llama_cpp, f"LLAMA_FTYPE_MOSTLY_{target}")
    params.allow_requantize = requantize == "1"
    code = llama_cpp.llama_model_quantize(
        source.encode(), output.encode(), ctypes.byref(params)
    )
    sys.exit(int(code))


if __name__ == "__main__":
    main(*sys.argv[1:])
