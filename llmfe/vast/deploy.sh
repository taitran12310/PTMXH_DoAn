#!/usr/bin/env bash
# Run on the Mac. Sends this package to a rented vast.ai machine and starts run.sh there.
#   bash deploy.sh "ssh -p 12345 root@1.2.3.4"        (paste the SSH command shown on the vast.ai instance card)
# When the run finishes, the machine pushes g27_7b_results.tar.gz to branch RESULTS_BRANCH of RESULTS_REPO (private GitHub repo) and destroys itself.
# Options (environment): RESULTS_REPO, RESULTS_BRANCH (defaults below), AUTO_SHUTDOWN=1 (0 = keep the machine), DATASETS="cora citeseer instagram"
set -euo pipefail
cd "$(dirname "$0")"
RESULTS_REPO=${RESULTS_REPO:-git@github.com:taitran12310/llm-for-gnn.git}
RESULTS_BRANCH=${RESULTS_BRANCH:-vast-results}
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-1}
KEY=${KEY:-$HOME/doan_work/vast_deploy_key}

[ $# -ge 1 ] || { sed -n '2,5p' "$0"; exit 1; }
PORT=$(echo "$*" | sed -nE 's/.*-p[[:space:]]*([0-9]+).*/\1/p'); HOST=$(echo "$*" | grep -oE '[A-Za-z0-9._-]+@[A-Za-z0-9._-]+' | head -1)
[ -n "$PORT" ] && [ -n "$HOST" ] || { echo "Cannot read port/host from: $*  (expected: ssh -p PORT root@HOST)"; exit 1; }
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$HOST")
SCP=(scp -P "$PORT" -o StrictHostKeyChecking=accept-new)

# 1. deploy key: a key that can only write to the results repo
if [ ! -f "$KEY" ]; then
  ssh-keygen -q -t ed25519 -N "" -C "vast-g27-results" -f "$KEY"
  echo "Created deploy key. Add it ONCE to GitHub, then run this script again:"
  R=${RESULTS_REPO#git@github.com:}; echo "  1) the repo must be PRIVATE: https://github.com/${R%.git}"
  echo "  2) repo Settings -> Deploy keys -> Add deploy key, tick 'Allow write access', paste:"; echo; cat "$KEY.pub"; echo
  exit 1
fi
echo "== checking the deploy key can reach $RESULTS_REPO"
GIT_SSH_COMMAND="ssh -F /dev/null -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes" git ls-remote "$RESULTS_REPO" >/dev/null \
  || { echo "Cannot read $RESULTS_REPO with $KEY.pub - is the repo created and the deploy key added (with write access)?"; exit 1; }

# 2. package (fresh, without local runtime files)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
(cd .. && COPYFILE_DISABLE=1 tar czf "$TMP/vast_7b.tar.gz" --exclude='__pycache__' --exclude='.venv' --exclude='logs' --exclude='hf_cache' \
   --exclude='jobs_*' --exclude='smoke_*' --exclude='results' --exclude='upload.env' --exclude='deploy_key' --exclude='*.tar.gz' vast)
printf 'RESULTS_REPO=%q\nRESULTS_BRANCH=%q\nAUTO_SHUTDOWN=%q\n' "$RESULTS_REPO" "$RESULTS_BRANCH" "$AUTO_SHUTDOWN" > "$TMP/upload.env"
[ -n "${DATASETS:-}" ] && printf 'DATASETS=%q\n' "$DATASETS" >> "$TMP/upload.env"

# 3. send + start
echo "== sending package to $HOST:$PORT"
"${SSH[@]}" "mkdir -p /workspace"
"${SCP[@]}" "$TMP/vast_7b.tar.gz" "$HOST:/workspace/"
"${SSH[@]}" "cd /workspace && tar xzf vast_7b.tar.gz && rm vast_7b.tar.gz"
"${SCP[@]}" "$TMP/upload.env" "$HOST:/workspace/vast/upload.env"
"${SCP[@]}" "$KEY" "$HOST:/workspace/vast/deploy_key"
"${SSH[@]}" "chmod 600 /workspace/vast/deploy_key"
"${SSH[@]}" "cd /workspace/vast && mkdir -p logs && (setsid nohup bash watchdog.sh >> logs/watchdog.log 2>&1 < /dev/null &)"   # stops the machine if run.sh fails or hangs
"${SSH[@]}" "cd /workspace/vast && (RUN_ID=\$(date +%Y%m%d_%H%M%S)_partial setsid nohup bash partial_upload.sh >> logs/partial_upload.log 2>&1 < /dev/null &)"   # pushes each finished dataset
echo "== starting run.sh (Ctrl-C only stops watching; the run continues on the machine)"
ssh -t -p "$PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$HOST" "cd /workspace/vast && bash run.sh"
