#!/usr/bin/env bash
set -euo pipefail
dihedra_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$dihedra_root"
if [[ -L .venv ]]; then
  echo "Dihedra needs its own .venv directory. Run ./setup.sh after removing the old environment link." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python || ! -f .venv/.dihedra-ready ]] || ! cmp -s requirements.txt .venv/.dihedra-ready; then
  ./setup.sh
fi
exec .venv/bin/python -m dihedra.service start "$@"
