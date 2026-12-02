#!/usr/bin/env bash
set -euo pipefail
lattice_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$lattice_root"
if [[ -L .venv ]]; then
  echo "Lattice needs its own .venv directory. Run ./setup.sh after removing the old environment link." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python || ! -f .venv/.lattice-ready ]] || ! cmp -s requirements.txt .venv/.lattice-ready; then
  ./setup.sh
fi
exec .venv/bin/python -m lattice.service start "$@"
