#!/usr/bin/env bash
set -euo pipefail
dihedra_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$dihedra_root"
if [[ -L .venv ]]; then
  echo "Refusing to install through a .venv symlink. Remove the link, then run ./setup.sh." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  dihedra_python="${DIHEDRA_PYTHON:-${LATTICE_PYTHON:-}}"
  if [[ -z "$dihedra_python" ]]; then
    for dihedra_candidate in "$dihedra_root/.python/bin/python3.12" python3.12 python3.13 python3; do
      if command -v "$dihedra_candidate" >/dev/null 2>&1 && "$dihedra_candidate" -c 'import sys; assert (3,12) <= sys.version_info[:2] < (3,14)' 2>/dev/null; then
        dihedra_python="$dihedra_candidate"
        break
      fi
    done
  fi
  if [[ -z "$dihedra_python" ]]; then
    echo "Install Python 3.12 or 3.13, or set DIHEDRA_PYTHON to its executable." >&2
    exit 1
  fi
  "$dihedra_python" -m venv .venv
fi
CMAKE_ARGS="${CMAKE_ARGS:--DGGML_CCACHE=OFF}" .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
cp requirements.txt .venv/.dihedra-ready
echo "Dihedra's local environment is ready. Start with ./start.sh"
