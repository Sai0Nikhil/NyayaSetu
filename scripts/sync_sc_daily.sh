#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

START_YEAR="${1:-2025}"
END_YEAR="${2:-$(date +%Y)}"

.venv/bin/python services/case_engine/sync_s3_sc.py \
  --start-year "$START_YEAR" \
  --end-year "$END_YEAR" \
  --incremental

if docker compose ps --status running case-engine | grep -q case-engine; then
  docker compose restart case-engine >/dev/null
  echo "[sync_sc_daily] Restarted case-engine to serve newly synced S3 judgments."
fi
