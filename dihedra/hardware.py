"""What this machine has, what a checkpoint needs, and whether the two fit.

Nothing here is tied to one computer. Memory, accelerator and free disk are read from
the machine Dihedra is running on, so the same checkpoint gets a different verdict on
a laptop and on a workstation.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from functools import lru_cache

GIB = 1024**3
# Bytes per stored element, by Safetensors dtype name. Unknown names count as 16-bit.
DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}
# Floating tensors that Transformers converts when Dihedra asks for one precision.
CONVERTED = {"F64", "F32", "F16", "BF16"}
# A 4-bit GGUF with its higher-precision embeddings, for repositories whose
# individual files have not been inspected yet.
GGUF_4BIT_BYTES_PER_PARAMETER = 0.65
# Running needs the weights plus room for activations, caches and the runtime.
OVERHEAD = 1.15
BASELINE = GIB // 2
# Share of a machine's memory a model can take comfortably, and at a stretch.
COMFORTABLE = 0.7
TIGHT = 0.9
# Common memory sizes, used to name the smallest machine a checkpoint suits.
MEMORY_TIERS_GIB = (
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
)


def output(command):
    """A command's output, or None when it is missing, slow or fails."""
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=3, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def nvidia_gpu():
    """The NVIDIA GPU with the most memory, from nvidia-smi."""
    listing = output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    best = None
    for line in (listing or "").splitlines():
        name, _, mebibytes = line.rpartition(",")
        try:
            memory = int(float(mebibytes)) * 1024**2
        except ValueError:
            continue
        if best is None or memory > best["memory_bytes"]:
            best = {
                "kind": "cuda",
                "name": name.strip(),
                "memory_bytes": memory,
                "shared": False,
            }
    return best


@lru_cache(maxsize=1)
def fixed():
    """Processor, memory and accelerator, which do not change while Dihedra runs."""
    system, arch = platform.system(), platform.machine().lower()
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        memory = None
    processor = accelerator = None
    if system == "Darwin":
        processor = output(["sysctl", "-n", "machdep.cpu.brand_string"])
        if arch in ("arm64", "aarch64"):
            # Apple Silicon shares one pool of memory between the CPU and the GPU.
            accelerator = {
                "kind": "metal",
                "name": processor or "Apple GPU",
                "memory_bytes": memory,
                "shared": True,
            }
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo") as stream:
                for line in stream:
                    if line.startswith("model name"):
                        processor = line.partition(":")[2].strip()
                        break
        except OSError:
            pass
    return {
        "system": "macOS" if system == "Darwin" else system,
        "arch": arch,
        "processor": processor or platform.processor() or arch,
        "memory_bytes": memory,
        "accelerator": accelerator or nvidia_gpu(),
    }


def machine(data_dir):
    """This machine now. Free disk is read each time because downloads change it."""
    try:
        free = shutil.disk_usage(data_dir).free
    except OSError:
        free = None
    return {**fixed(), "disk_free_bytes": free}


def stored_bytes(parameters):
    """Size of a checkpoint's tensors as stored, from its parameter count per dtype."""
    return sum(n * DTYPE_BYTES.get(dtype, 2) for dtype, n in parameters.items())


def converted_bytes(parameters, width):
    """Size once floating tensors are loaded at `width` bytes per element."""
    return sum(
        n * (width if dtype in CONVERTED else DTYPE_BYTES.get(dtype, 2))
        for dtype, n in parameters.items()
    )


def running_memory(weights_bytes):
    return int(weights_bytes * OVERHEAD) + BASELINE


def recommended_memory(memory_bytes):
    """The smallest common machine size that runs it comfortably, if there is one."""
    for tier in MEMORY_TIERS_GIB:
        if memory_bytes <= tier * GIB * COMFORTABLE:
            return tier * GIB
    return None


def needs(weights_bytes, *, download_bytes=None, basis, parameters=None):
    """What any machine needs to run this checkpoint.

    basis says where the size came from: "files" (exact file sizes), "parameters"
    (the Hub's parameter counts) or "estimate" (a typical 4-bit GGUF).
    parameters: as for fit(). With them, memory is for the 32-bit floats Dihedra
    uses on a CPU or Apple GPU, and gpu_memory_bytes for 16-bit on an NVIDIA GPU.
    Without them, memory is for the weights as they are stored.
    """
    memory = running_memory(
        converted_bytes(parameters, 4) if parameters else weights_bytes
    )
    return {
        "download_bytes": download_bytes,
        "memory_bytes": memory,
        "gpu_memory_bytes": running_memory(converted_bytes(parameters, 2))
        if parameters
        else None,
        "recommended_memory_bytes": recommended_memory(memory),
        "basis": basis,
    }


def fit(machine, weights_bytes, *, download_bytes=None, parameters=None, cuda=True):
    """Whether this machine can hold a checkpoint, and on which device.

    parameters: pass the per-dtype counts when Dihedra itself would load the
    checkpoint through Transformers, which converts it to 32-bit floats on the CPU
    or an Apple GPU and to 16-bit floats on an NVIDIA GPU.
    cuda: False for GGUF, which Dihedra runs on the CPU or an Apple GPU only.
    """
    memory, accelerator = machine["memory_bytes"], machine["accelerator"]
    result = {
        "verdict": "unknown",
        "memory_bytes": None,
        "device": None,
        "precision": "stored",
    }
    free = machine["disk_free_bytes"]
    if download_bytes is not None and free is not None and download_bytes > free:
        return {**result, "verdict": "no_space"}
    if not memory:
        return result
    system = "metal" if accelerator and accelerator["kind"] == "metal" else "cpu"
    nvidia = (
        accelerator["memory_bytes"]
        if cuda and accelerator and accelerator["kind"] == "cuda"
        else None
    )
    if parameters:
        options = [(converted_bytes(parameters, 4), memory, system, "float32")]
        if nvidia:
            options.insert(
                0, (converted_bytes(parameters, 2), nvidia, "cuda", "float16")
            )
    else:
        options = [(weights_bytes, memory, system, "stored")]
        if nvidia:
            options.insert(0, (weights_bytes, nvidia, "cuda", "stored"))
    graded = []
    for weights, budget, device, precision in options:
        need = running_memory(weights)
        verdict = (
            "fits"
            if need <= budget * COMFORTABLE
            else "tight"
            if need <= budget * TIGHT
            else "too_large"
        )
        graded.append(
            {
                "verdict": verdict,
                "memory_bytes": need,
                "device": device,
                "precision": precision,
            }
        )
    order = ("fits", "tight", "too_large")
    return min(graded, key=lambda option: order.index(option["verdict"]))
