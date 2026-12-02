import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from dihedra import service


def isolated_state(monkeypatch, root):
    monkeypatch.setattr(service, "ROOT", root)
    monkeypatch.setattr(service, "STATE_DIR", root / ".dihedra")
    monkeypatch.setattr(service, "STATE", root / ".dihedra/server.json")
    monkeypatch.setattr(service, "LOG", root / ".dihedra/server.log")


def test_stale_pid_never_stops_unrelated_process(monkeypatch, tmp_path):
    isolated_state(monkeypatch, tmp_path)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        service.STATE_DIR.mkdir()
        service.STATE.write_text(
            json.dumps(
                {
                    "pid": other.pid,
                    "port": 1,
                    "instance": uuid.uuid4().hex,
                    "project_root": str(tmp_path),
                    "data_directory": str(service.STATE_DIR),
                }
            )
        )
        assert service.stop() == 0
        assert other.poll() is None
        assert not service.STATE.exists()
    finally:
        other.terminate()
        other.wait(timeout=5)


def test_start_refuses_an_occupied_port(monkeypatch, tmp_path):
    isolated_state(monkeypatch, tmp_path)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        args = argparse.Namespace(
            port=listener.getsockname()[1], data_dir=str(tmp_path / "data")
        )
        with pytest.raises(RuntimeError, match="occupied"):
            service.start(args)
        assert not service.STATE.exists()


def test_background_lifecycle_survives_start_command_exit(tmp_path):
    project = tmp_path / "project"
    shutil.copytree(
        Path(service.__file__).parent,
        project / "dihedra",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    environment = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "DIHEDRA_DATA_DIR",
        "DIHEDRA_SERVER_INSTANCE",
        "LATTICE_DATA_DIR",
        "LATTICE_SERVER_INSTANCE",
    ):
        environment.pop(key, None)

    def command(action):
        return subprocess.run(
            [sys.executable, "-m", "dihedra.service", action, "--port", str(port)],
            cwd=project,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )

    try:
        started = command("start")
        assert started.returncode == 0, started.stderr
        state = json.loads((project / ".dihedra/server.json").read_text())
        assert command("status").returncode == 0
        again = command("start")
        assert again.returncode == 0 and "already running" in again.stdout
        assert (
            json.loads((project / ".dihedra/server.json").read_text())["pid"]
            == state["pid"]
        )
        stopped = command("stop")
        assert stopped.returncode == 0, stopped.stderr
        assert command("status").returncode == 1
        assert command("stop").returncode == 0
        assert not (project / ".dihedra/server.json").exists()
    finally:
        command("stop")
