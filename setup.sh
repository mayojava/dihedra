#!/usr/bin/env bash
set -euo pipefail
lattice_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$lattice_root"
if [[ -L .venv ]]; then
  echo "Refusing to install through a .venv symlink. Remove the link, then run ./setup.sh." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  lattice_python="${LATTICE_PYTHON:-}"
  if [[ -z "$lattice_python" ]]; then
    for lattice_candidate in "$lattice_root/.python/bin/python3.12" python3.12 python3.13 python3; do
      if command -v "$lattice_candidate" >/dev/null 2>&1 && "$lattice_candidate" -c 'import sys; assert (3,12) <= sys.version_info[:2] < (3,14)' 2>/dev/null; then
        lattice_python="$lattice_candidate"
        break
      fi
    done
  fi
  if [[ -z "$lattice_python" ]]; then
    echo "Install Python 3.12 or 3.13, or set LATTICE_PYTHON to its executable." >&2
    exit 1
  fi
  "$lattice_python" -m venv .venv
fi
CMAKE_ARGS="${CMAKE_ARGS:--DGGML_CCACHE=OFF}" .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
cp requirements.txt .venv/.lattice-ready
echo "Lattice's local environment is ready. Start with ./start.sh"
