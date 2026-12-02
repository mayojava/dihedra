#!/usr/bin/env bash
set -euo pipefail
lattice_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if ! command -v npm >/dev/null 2>&1; then
  echo "Building the frontend requires Node.js 22.12 or newer and npm. Prebuilt assets work with ./start.sh without Node." >&2
  exit 1
fi
cd "$lattice_root/frontend"
npm ci
npm run build
