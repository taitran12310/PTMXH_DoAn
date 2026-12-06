#!/usr/bin/env bash
# Unattended safety net, started next to run.sh:  setsid nohup bash watchdog.sh >> logs/watchdog.log 2>&1 &
# - run.sh ends WITHOUT "RESULTS UPLOADED" (e.g. failed during setup/smoke, where run.sh itself does not stop the machine)
#   -> push the logs to the results branch, then STOP the instance (GPU billing ends; disk kept for debugging).
# - run.sh still running after MAX_HOURS (hung) -> same.
# A successful run destroys the instance itself; the watchdog then does nothing.
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE" || exit 1
MAX_HOURS=${MAX_HOURS:-14}
[ -f "/venv/${ACTIVE_VENV:-main}/bin/activate" ] && . "/venv/${ACTIVE_VENV:-main}/bin/activate"
# shellcheck disable=SC1091
. ./upload.env; TAG=${TAG:-7b}; RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)_watchdog}
die() { echo "watchdog: $*"; }
# shellcheck disable=SC1091
. ./cloud.sh
[ "${AUTO_SHUTDOWN:-0}" = 1 ] || { echo "watchdog: AUTO_SHUTDOWN is not 1 - nothing to do"; exit 0; }

for o in $(pgrep -f "^bash watchdog.sh$"); do [ "$o" != $$ ] && { echo "watchdog already running (pid $o)"; exit 0; }; done
start=$(date +%s); reason=""
echo "watchdog started $(date -u), max ${MAX_HOURS}h"
# wait for run.sh to be running (deploy.sh starts the watchdog before run.sh)
alive() { local p; p=$(cat logs/run.pid 2>/dev/null) && [ -n "$p" ] && kill -0 "$p" 2>/dev/null && grep -q "run.sh" "/proc/$p/cmdline" 2>/dev/null; }
until alive; do
  [ $(( $(date +%s) - start )) -gt 900 ] && { reason="run.sh did not start within 15 min"; break; }
  sleep "${WATCHDOG_POLL:-10}"
done
[ -z "$reason" ] && echo "watchdog: watching run.sh pid $(cat logs/run.pid)"
while [ -z "$reason" ]; do
  if ! alive; then
    grep -q "RESULTS UPLOADED" logs/run.log 2>/dev/null && { echo "watchdog: results uploaded, run.sh handles destroy - exiting"; exit 0; }
    reason="run.sh ended without uploading results"; break
  fi
  [ $(( $(date +%s) - start )) -gt $(( MAX_HOURS * 3600 )) ] && { reason="still running after ${MAX_HOURS}h"; break; }
  sleep "${WATCHDOG_POLL:-60}"
done
echo "watchdog: $reason at $(date -u) - saving logs and stopping the instance"
[ -n "${WATCHDOG_DRYRUN:-}" ] && { echo "watchdog: dry run - not stopping"; exit 0; }
command -v vastai >/dev/null || python -m pip install -q vastai
tar czf "$HERE/g27_${TAG}_WATCHDOG_logs.tar.gz" -C "$HERE" logs
upload "$HERE/g27_${TAG}_WATCHDOG_logs.tar.gz"
GRACE=60 shutdown_instance stop
