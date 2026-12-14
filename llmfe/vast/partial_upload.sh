#!/usr/bin/env bash
# Push each dataset's finished job files to the results branch as soon as that dataset is complete, so a machine
# failure later in the run never loses finished datasets. Started next to run.sh:
#   setsid nohup bash partial_upload.sh >> logs/partial_upload.log 2>&1 < /dev/null &
# Uploads runs/<RUN_ID>/g27_<TAG>_part_<ds>.tar.gz (jobs_<TAG>/<ds>_s*_f*.npz + logs/jobs/<ds>_*.log).
# To resume on a new machine: extract the npz files into jobs_<TAG>/ - run_jobs.py skips finished jobs.
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE" || exit 1
[ -f "/venv/${ACTIVE_VENV:-main}/bin/activate" ] && . "/venv/${ACTIVE_VENV:-main}/bin/activate"
# shellcheck disable=SC1091
. ./upload.env; TAG=${TAG:-7b}; SEEDS=${SEEDS:-2}; DATASETS=${DATASETS:-cora citeseer instagram reddit}
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)_partial}; JOBS="$HERE/jobs_$TAG"
die() { echo "partial_upload: $*"; }
# shellcheck disable=SC1091
. ./cloud.sh
for o in $(pgrep -f "^bash partial_upload.sh$"); do [ "$o" != $$ ] && { echo "partial_upload already running (pid $o)"; exit 0; }; done
need=$((SEEDS * 5)); mkdir -p logs
echo "partial_upload started $(date -u), run id $RUN_ID, datasets: $DATASETS"
alive() { local p; p=$(cat logs/run.pid 2>/dev/null) && [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
while true; do
  left=0
  for d in $DATASETS; do
    [ -f "logs/.partial_up_${TAG}_$d" ] && continue
    n=$(ls "$JOBS/${d}"_s*_f*.npz 2>/dev/null | wc -l)
    if [ "$n" -ge "$need" ]; then
      f="$HERE/g27_${TAG}_part_$d.tar.gz"
      tar czf "$f" -C "$HERE" $(cd "$HERE" && ls "jobs_$TAG/${d}"_s*_f*.npz logs/jobs/"${d}"_*.log 2>/dev/null)
      if upload "$f"; then touch "logs/.partial_up_${TAG}_$d"; echo "$(date -u +%H:%M) $d uploaded ($n jobs)"; else left=$((left+1)); fi
    else left=$((left+1)); fi
  done
  [ "$left" = 0 ] && { echo "partial_upload: all datasets uploaded - exiting"; exit 0; }
  alive || { echo "partial_upload: run.sh no longer running - exiting ($left dataset(s) not uploaded)"; exit 0; }
  sleep "${PARTIAL_POLL:-120}"
done
