#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export SRAVANI_PRELOAD="${SRAVANI_PRELOAD:-true}"
export SRAVANI_DEVICE="${SRAVANI_DEVICE:-auto}"
export SRAVANI_PORT="${SRAVANI_PORT:-8010}"
exec /home/sai-nikhil/Dysthric_1/.venv_nemo/bin/python services/sravani_asr/serve_sravani.py
