#!/usr/bin/env bash
set -euo pipefail
dihedra_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$dihedra_root"
if [[ ! -x .venv/bin/python ]]; then
  echo "No local environment found. Run ./setup.sh first." >&2
  exit 1
fi
exec .venv/bin/python -m dihedra.service status "$@"
