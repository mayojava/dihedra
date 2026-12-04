"""Machine detection, checkpoint requirements and the fit between the two."""

import platform

import pytest

from dihedra import hardware
from dihedra.hardware import GIB, fit, machine, needs

EIGHT_BILLION_BF16 = {"BF16": 8_000_000_000, "I64": 35}


def a_machine(memory_gib, *, accelerator=None, free_gib=500):
    kinds = {
        "metal": {"kind": "metal", "name": "Apple GPU", "shared": True},
        "cuda": {"kind": "cuda", "name": "NVIDIA GPU", "shared": False},
    }
    kind, gpu_gib = accelerator or (None, None)
    return {
        "system": "test",
        "arch": "test",
        "processor": "test",
        "memory_bytes": memory_gib * GIB,
        "accelerator": {**kinds[kind], "memory_bytes": gpu_gib * GIB} if kind else None,
        "disk_free_bytes": free_gib * GIB,
    }


@pytest.fixture
def detection():
    """Let a test fake the platform without leaking into other tests."""
    hardware.fixed.cache_clear()
    yield
    hardware.fixed.cache_clear()


def test_this_machine_is_measured_not_assumed(tmp_path):
    here = machine(tmp_path)
    assert here["memory_bytes"] > GIB // 4
    assert 0 < here["disk_free_bytes"]
    assert here["processor"] and here["arch"] == platform.machine().lower()
    assert here["accelerator"] is None or here["accelerator"]["memory_bytes"] > 0
    assert machine(tmp_path / "missing")["disk_free_bytes"] is None


def test_apple_silicon_shares_system_memory_with_its_gpu(detection, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(
        hardware.os,
        "sysconf",
        lambda name: {"SC_PHYS_PAGES": 4, "SC_PAGE_SIZE": 9}[name],
    )
    monkeypatch.setattr(
        hardware,
        "output",
        lambda command: "Apple M9" if command[0] == "sysctl" else None,
    )
    found = hardware.fixed()
    assert found["system"] == "macOS" and found["processor"] == "Apple M9"
    assert found["memory_bytes"] == 36
    assert found["accelerator"] == {
        "kind": "metal",
        "name": "Apple M9",
        "memory_bytes": 36,
        "shared": True,
    }


def test_the_largest_nvidia_gpu_is_reported(detection, monkeypatch):
    listing = "NVIDIA RTX A2000, 12282\nbroken line\nNVIDIA GeForce RTX 4090, 24564\n"
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        hardware,
        "output",
        lambda command: listing if command[0] == "nvidia-smi" else None,
    )
    assert hardware.fixed()["accelerator"] == {
        "kind": "cuda",
        "name": "NVIDIA GeForce RTX 4090",
        "memory_bytes": 24564 * 1024**2,
        "shared": False,
    }
    monkeypatch.setattr(hardware, "output", lambda command: None)
    assert hardware.nvidia_gpu() is None
    assert hardware.output(["dihedra-no-such-command"]) is None


def test_sizes_follow_the_stored_and_the_loaded_precision():
    counts = {"BF16": 10, "I64": 2, "U8": 4, "NEW_TYPE": 3}
    assert hardware.stored_bytes(counts) == 20 + 16 + 4 + 6
    # Only floating tensors change size when a precision is requested.
    assert hardware.converted_bytes(counts, 4) == 40 + 16 + 4 + 6
    assert hardware.converted_bytes({"F32": 10, "F64": 1}, 2) == 22


def test_requirements_name_the_smallest_machine_that_is_comfortable():
    small = needs(4 * GIB, download_bytes=4 * GIB, basis="files")
    assert small["memory_bytes"] == int(4 * GIB * 1.15) + GIB // 2
    assert small["recommended_memory_bytes"] == 8 * GIB
    assert small["download_bytes"] == 4 * GIB and small["basis"] == "files"
    # 600 GiB of weights needs about 690 GiB, so a 768 GiB machine is not enough.
    assert (
        needs(600 * GIB, basis="parameters")["recommended_memory_bytes"] == 1024 * GIB
    )
    assert needs(5000 * GIB, basis="parameters")["recommended_memory_bytes"] is None
    assert small["gpu_memory_bytes"] is None
    # A checkpoint Dihedra loads itself is sized as 32-bit floats, or 16-bit on NVIDIA.
    stored = hardware.stored_bytes(EIGHT_BILLION_BF16)
    loaded = needs(stored, basis="parameters", parameters=EIGHT_BILLION_BF16)
    assert loaded["memory_bytes"] == int((32_000_000_000 + 280) * 1.15) + GIB // 2
    assert loaded["gpu_memory_bytes"] == int((16_000_000_000 + 280) * 1.15) + GIB // 2
    assert loaded["recommended_memory_bytes"] == 64 * GIB


def test_the_same_checkpoint_gets_a_different_verdict_on_each_machine():
    stored = hardware.stored_bytes(EIGHT_BILLION_BF16)  # about 16 GB
    # At its stored precision it needs about 19 GB.
    assert fit(a_machine(64), stored)["verdict"] == "fits"
    assert fit(a_machine(24), stored)["verdict"] == "tight"
    assert fit(a_machine(16), stored)["verdict"] == "too_large"
    assert fit(a_machine(64, accelerator=("metal", 64)), stored)["device"] == "metal"
    # Loaded by Dihedra on a CPU or Apple GPU it becomes 32-bit: about 37 GB.
    converted = {"parameters": EIGHT_BILLION_BF16}
    mac = fit(a_machine(64, accelerator=("metal", 64)), stored, **converted)
    assert (mac["verdict"], mac["device"], mac["precision"]) == (
        "fits",
        "metal",
        "float32",
    )
    assert (
        mac["memory_bytes"]
        == int(hardware.converted_bytes(EIGHT_BILLION_BF16, 4) * 1.15) + GIB // 2
    )
    assert fit(a_machine(48), stored, **converted)["verdict"] == "tight"
    assert fit(a_machine(32), stored, **converted)["verdict"] == "too_large"


def test_nvidia_memory_counts_for_transformers_but_not_for_gguf():
    stored = hardware.stored_bytes(EIGHT_BILLION_BF16)
    workstation = a_machine(16, accelerator=("cuda", 48))
    on_gpu = fit(workstation, stored, parameters=EIGHT_BILLION_BF16)
    assert (on_gpu["verdict"], on_gpu["device"], on_gpu["precision"]) == (
        "fits",
        "cuda",
        "float16",
    )
    # Dihedra runs GGUF on the CPU or an Apple GPU, so only system memory counts.
    as_gguf = fit(workstation, stored, cuda=False)
    assert (as_gguf["verdict"], as_gguf["device"]) == ("too_large", "cpu")
    # A small GPU does not rule out a machine whose system memory is enough.
    roomy = fit(
        a_machine(128, accelerator=("cuda", 8)), stored, parameters=EIGHT_BILLION_BF16
    )
    assert (roomy["verdict"], roomy["device"], roomy["precision"]) == (
        "fits",
        "cpu",
        "float32",
    )


def test_disk_space_and_unknown_memory_are_reported_as_such():
    full = fit(a_machine(64, free_gib=1), 2 * GIB, download_bytes=2 * GIB)
    assert full["verdict"] == "no_space" and full["memory_bytes"] is None
    assert fit(a_machine(64, free_gib=1), 2 * GIB)["verdict"] == "fits"
    unmeasured = {**a_machine(64), "memory_bytes": None}
    assert fit(unmeasured, 2 * GIB)["verdict"] == "unknown"
