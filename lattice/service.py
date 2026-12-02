"""Local background server lifecycle; only signal a verified Lattice instance."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.request import HTTPCookieProcessor, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / ".lattice"
STATE = STATE_DIR / "server.json"
LOG = STATE_DIR / "server.log"


@contextmanager
def lifecycle_lock():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with (STATE_DIR / "server.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_state():
    try:
        state = json.loads(STATE.read_text())
        if (
            state["project_root"] == str(ROOT)
            and isinstance(state["pid"], int)
            and state["pid"] > 1
            and 1 <= int(state["port"]) <= 65535
            and uuid.UUID(state["instance"]).hex == state["instance"]
        ):
            return state
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def health(state):
    opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))
    url = f"http://127.0.0.1:{state['port']}"
    try:
        with opener.open(url + "/", timeout=1) as response:
            response.read(1024)
        with opener.open(url + "/api/health", timeout=1) as response:
            result = json.loads(response.read(65536))
        if (
            result.get("server_instance") == state["instance"]
            and result.get("server_pid") == state["pid"]
            and result.get("project_root") == str(ROOT)
        ):
            return result
    except (OSError, ValueError):
        pass
    return None


def owns_process(state):
    if health(state):
        return True
    # Check the unique launch nonce when HTTP is down. Stale PID records must
    # never let stop.sh kill a different process that later reused that PID.
    try:
        result = subprocess.run(
            ["ps", "-ww", "-p", str(state["pid"]), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        args = shlex.split(result.stdout)
        return (
            result.returncode == 0
            and "lattice.service" in args
            and "serve" in args
            and state["instance"] in args
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def port_busy(port):
    with socket.socket() as connection:
        connection.settimeout(0.5)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def start(args):
    with lifecycle_lock():
        state = read_state()
        if state and owns_process(state):
            if health(state):
                print(
                    f"Lattice is already running at http://127.0.0.1:{state['port']} (PID {state['pid']})."
                )
                return 0
            raise RuntimeError(
                f"Lattice PID {state['pid']} is still starting or unhealthy. Check {LOG} or run ./stop.sh."
            )
        if port_busy(args.port):
            raise RuntimeError(
                f"Port {args.port} is occupied by another server. Stop it or use ./start.sh --port 7780."
            )
        STATE.unlink(missing_ok=True)
        data = Path(args.data_dir).expanduser().resolve()
        instance = uuid.uuid4().hex
        environment = os.environ.copy()
        environment.pop("PYTHONHOME", None)
        environment.pop("PYTHONPATH", None)
        environment["PYTHONUNBUFFERED"] = "1"
        with LOG.open("ab") as output:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "lattice.service",
                    "serve",
                    "--instance",
                    instance,
                    "--port",
                    str(args.port),
                    "--data-dir",
                    str(data),
                ],
                cwd=ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        state = {
            "pid": process.pid,
            "port": args.port,
            "instance": instance,
            "project_root": str(ROOT),
            "data_directory": str(data),
        }
        temporary = STATE.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(STATE)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if process.poll() is not None:
                STATE.unlink(missing_ok=True)
                raise RuntimeError(f"Server exited during startup. Check {LOG}.")
            if health(state):
                print(
                    f"Lattice is running at http://127.0.0.1:{args.port} (PID {process.pid})."
                )
                print(f"Log: {LOG}\nStop: {ROOT / 'stop.sh'}")
                return 0
            time.sleep(0.2)
        raise RuntimeError(
            f"Server has not become ready yet. Check {LOG}; ./stop.sh can stop this instance."
        )


def stop():
    with lifecycle_lock():
        state = read_state()
        if state is None or not owns_process(state):
            STATE.unlink(missing_ok=True)
            print("Lattice is stopped. No verified Lattice process was signalled.")
            return 0
        os.kill(state["pid"], signal.SIGTERM)
        deadline = time.monotonic() + 15
        while owns_process(state) and time.monotonic() < deadline:
            time.sleep(0.2)
        if owns_process(state):
            # The isolated group includes inference workers. Only force it
            # after a graceful shutdown timeout and another identity check.
            if os.getpgid(state["pid"]) == state["pid"]:
                os.killpg(state["pid"], signal.SIGKILL)
            else:
                os.kill(state["pid"], signal.SIGKILL)
        STATE.unlink(missing_ok=True)
        print("Lattice stopped. Models and saved runs are preserved.")
        return 0


def status():
    with lifecycle_lock():
        state = read_state()
        if state and health(state):
            print(
                f"Lattice is running at http://127.0.0.1:{state['port']} (PID {state['pid']})."
            )
            print(f"Data: {state['data_directory']}\nLog: {LOG}")
            return 0
        if state and owns_process(state):
            print(
                f"Lattice PID {state['pid']} is running but HTTP is not ready. Check {LOG}."
            )
            return 1
        print("Lattice is stopped.")
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "status", "serve"])
    parser.add_argument(
        "--port", type=int, default=os.environ.get("LATTICE_PORT", "7777")
    )
    parser.add_argument(
        "--data-dir", default=os.environ.get("LATTICE_DATA_DIR", str(STATE_DIR))
    )
    parser.add_argument("--instance")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    if args.action == "serve":
        if not args.instance:
            parser.error("serve is internal; use ./start.sh")
        os.environ["LATTICE_SERVER_INSTANCE"] = args.instance
        os.environ["LATTICE_DATA_DIR"] = str(Path(args.data_dir).resolve())
        import uvicorn

        uvicorn.run(
            "lattice.app:create_app",
            factory=True,
            host="127.0.0.1",
            port=args.port,
            access_log=False,
        )
        return 0
    try:
        return (
            start(args)
            if args.action == "start"
            else stop()
            if args.action == "stop"
            else status()
        )
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
