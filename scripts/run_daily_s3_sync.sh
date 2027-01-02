#!/usr/bin/env bash
set -euo pipefail

# Daily AWS S3 Supreme Court eSCR delta sync with flock guard & container reload.
# Recommended crontab entry (runs daily at 03:00):
#   0 3 * * * /home/sai-nikhil/Genai_Project/scripts/run_daily_s3_sync.sh >> /home/sai-nikhil/Genai_Project/data/cases/s3_daily_sync.log 2>&1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_FILE="/tmp/nyayasetu_sc_sync.lock"
CUR_YEAR="$(date -u +%Y)"

exec 200>"$LOCK_FILE"
if ! flock -n 200; then
  echo "[$(date -Is)] Sync already running; exiting cleanly."
  exit 0
fi

cd "$ROOT_DIR"
BEFORE_COUNT="$("$ROOT_DIR/.venv/bin/python" -c "import json; from pathlib import Path; p=Path('data/cases/s3_last_check.json'); print(json.loads(p.read_text()).get('total_cases', 0) if p.exists() else 0)")"

echo "[$(date -Is)] Running daily S3 SC delta check (2026..${CUR_YEAR})..."
"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/services/case_engine/sync_s3_sc.py" \
  --start-year 2026 \
  --end-year "$CUR_YEAR" \
  --incremental

AFTER_COUNT="$("$ROOT_DIR/.venv/bin/python" -c "import json; from pathlib import Path; p=Path('data/cases/s3_last_check.json'); print(json.loads(p.read_text()).get('total_cases', 0) if p.exists() else 0)")"

if [ "$AFTER_COUNT" -gt "$BEFORE_COUNT" ]; then
  echo "[$(date -Is)] New SC cases added (${BEFORE_COUNT} -> ${AFTER_COUNT}). Restarting case-engine workers..."
  docker compose restart case-engine
else
  echo "[$(date -Is)] No new S3 batches today (${AFTER_COUNT} total cases). Refreshing sync timestamp only."
  docker compose restart case-engine >/dev/null 2>&1 || true
fi
