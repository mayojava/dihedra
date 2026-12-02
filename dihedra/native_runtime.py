"""Device discovery and the small, version-pinned GGML backend ABI we use."""

from __future__ import annotations

import ctypes as C
import platform
import sys
from functools import lru_cache
from types import SimpleNamespace

PINNED_VERSION = "0.3.38"


@lru_cache(maxsize=1)
def backend_library():
    import llama_cpp

    if llama_cpp.__version__ != PINNED_VERSION:
        raise ValueError(f"GGUF requires llama-cpp-python {PINNED_VERSION}.")
    # Resolve through libllama and its actual dependencies. Loading a second copy
    # of libggml by an unversioned filename can create a separate device registry.
    from llama_cpp import llama_cpp as api

    native = api._lib
    lib = SimpleNamespace(_library=native)
    signatures = {
        "ggml_get_name": ([C.c_void_p], C.c_char_p),
        "ggml_nbytes": ([C.c_void_p], C.c_size_t),
        "ggml_backend_tensor_get": (
            [C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t],
            None,
        ),
        "ggml_backend_dev_count": ([], C.c_size_t),
        "ggml_backend_dev_get": ([C.c_size_t], C.c_void_p),
        "ggml_backend_dev_name": ([C.c_void_p], C.c_char_p),
        "ggml_backend_dev_description": ([C.c_void_p], C.c_char_p),
        "ggml_backend_dev_backend_reg": ([C.c_void_p], C.c_void_p),
        "ggml_backend_reg_name": ([C.c_void_p], C.c_char_p),
        "ggml_backend_dev_init": ([C.c_void_p, C.c_char_p], C.c_void_p),
        "ggml_backend_free": ([C.c_void_p], None),
        "ggml_backend_buffer_get_type": ([C.c_void_p], C.c_void_p),
        "ggml_backend_buft_get_device": ([C.c_void_p], C.c_void_p),
        "ggml_backend_buft_name": ([C.c_void_p], C.c_char_p),
    }
    for symbol, (args, result) in signatures.items():
        function = getattr(native, symbol)
        function.argtypes, function.restype = args, result
        setattr(lib, symbol, function)
    return lib


def device_info(pointer):
    if not pointer:
        raise ValueError("The native buffer did not report a device.")
    lib = backend_library()
    backend = lib.ggml_backend_reg_name(
        lib.ggml_backend_dev_backend_reg(pointer)
    ).decode()
    return {
        "name": lib.ggml_backend_dev_name(pointer).decode(),
        "description": lib.ggml_backend_dev_description(pointer).decode(),
        "backend": "Metal" if backend in ("MTL", "Metal") else backend,
        "registry": backend,
    }


@lru_cache(maxsize=1)
def metal_device():
    """Return a usable Metal device pointer, rather than assuming macOS implies GPU."""
    if sys.platform != "darwin" or platform.machine().lower() not in (
        "arm64",
        "aarch64",
    ):
        return None
    from llama_cpp import llama_cpp as api

    lib = backend_library()
    api.llama_backend_init()
    for index in range(lib.ggml_backend_dev_count()):
        pointer = lib.ggml_backend_dev_get(index)
        if device_info(pointer)["backend"].lower() != "metal":
            continue
        backend = lib.ggml_backend_dev_init(pointer, None)
        if backend:
            lib.ggml_backend_free(backend)
            return pointer
    return None


def capabilities():
    reason = None
    pointer = None
    try:
        pointer = metal_device()
        if pointer is None:
            reason = "No usable Apple Silicon Metal device in this llama.cpp runtime. Automatic will use CPU."
    except (ImportError, OSError, ValueError, AttributeError) as exc:
        reason = str(exc)
    return {
        "backend": "llama.cpp",
        "binding_version": PINNED_VERSION,
        "devices": ["auto", "cpu"] + (["metal"] if pointer else []),
        "metal": {
            "available": bool(pointer),
            **(device_info(pointer) if pointer else {}),
            "reason": reason,
        },
    }
