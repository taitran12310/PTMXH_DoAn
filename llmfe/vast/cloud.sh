# Helpers sourced by run.sh: push results to a private GitHub repo and shut the vast.ai instance down.
# Settings come from upload.env (written by deploy.sh on the Mac):
#   RESULTS_REPO   git SSH url of a PRIVATE repo, e.g. git@github.com:taitran12310/llm-for-gnn.git
#   RESULTS_BRANCH branch for results (default vast-results; created if missing, main is never touched)
#   AUTO_SHUTDOWN  1 = after a successful upload destroy the instance; after a failure in the long run stop it (0 = do nothing)
#   deploy_key     private key file next to this script (GitHub deploy key with write access to RESULTS_REPO only)

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
GRACE=${GRACE:-120}   # seconds between "uploaded" and "destroy", to allow a last-minute cancel (kill the run)

load_vast_env() {   # SSH sessions on vast may not carry CONTAINER_ID / CONTAINER_API_KEY; PID 1 always has them
  if [ -z "${CONTAINER_ID:-}" ] || [ -z "${CONTAINER_API_KEY:-}" ]; then
    local kv
    while IFS= read -r kv; do
      case "$kv" in CONTAINER_ID=*|CONTAINER_API_KEY=*) export "${kv?}";; esac
    done < <(tr '\0' '\n' < /proc/1/environ 2>/dev/null || true)
  fi
}

git_ssh() { echo "ssh -F /dev/null -i $HERE/deploy_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes"; }

# upload <file> [<file>...] -> commits them under runs/<RUN_ID>/ of RESULTS_REPO, branch RESULTS_BRANCH (created as an
# orphan branch if missing, so it never touches the code on main), verifies the push. Returns 0/1.
upload() {
  [ -n "${RESULTS_REPO:-}" ] || { echo "  (no RESULTS_REPO set - upload skipped)"; return 1; }
  local tmp try br=${RESULTS_BRANCH:-vast-results}; tmp=$(mktemp -d)
  for try in 1 2 3; do
    rm -rf "$tmp/r"; mkdir -p "$tmp/r"
    if (cd "$tmp/r" && git init -q && git remote add origin "$RESULTS_REPO" \
          && { heads=$(GIT_SSH_COMMAND=$(git_ssh) git ls-remote --heads origin "$br") || exit 1
               if [ -n "$heads" ]; then GIT_SSH_COMMAND=$(git_ssh) git fetch -q --depth 1 origin "$br" && git checkout -q -B "$br" FETCH_HEAD
               else git checkout -q --orphan "$br"; fi; }) 2>"$tmp/err"; then
      mkdir -p "$tmp/r/runs/$RUN_ID" && cp "$@" "$tmp/r/runs/$RUN_ID/"
      (cd "$tmp/r" && git add -f runs && git -c user.name="vast-run" -c user.email="vast-run@localhost" commit -q -m "G27 $TAG run $RUN_ID: $(basename "$1")" \
        && GIT_SSH_COMMAND=$(git_ssh) git push -q origin "HEAD:refs/heads/$br") 2>>"$tmp/err" \
        && [ "$(cd "$tmp/r" && GIT_SSH_COMMAND=$(git_ssh) git ls-remote origin "refs/heads/$br" | cut -f1)" = "$(cd "$tmp/r" && git rev-parse HEAD)" ] \
        && { echo "  uploaded to $RESULTS_REPO runs/$RUN_ID/: $(for f in "$@"; do basename "$f"; done | tr '\n' ' ')"; rm -rf "$tmp"; return 0; }
    fi
    echo "  upload try $try failed: $(tail -2 "$tmp/err" | tr '\n' ' ')"; sleep 20
  done
  rm -rf "$tmp"; return 1
}

check_upload_and_shutdown() {   # called before the long run: proves both work, so we never finish with nowhere to put results
  if [ -n "${RESULTS_REPO:-}" ]; then
    [ -f "$HERE/deploy_key" ] || die "RESULTS_REPO is set but deploy_key is missing (run deploy.sh from the Mac)"
    chmod 600 "$HERE/deploy_key"
    command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git openssh-client >/dev/null; } || die "git not installed"
    { echo "started $(date -u) on $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } > "$HERE/logs/started.txt"
    upload "$HERE/logs/started.txt" "$HERE/logs/env_check.txt" || die "cannot push to $RESULTS_REPO (deploy key added with write access? repo exists?)"
  fi
  if [ "${AUTO_SHUTDOWN:-0}" = 1 ]; then
    load_vast_env
    [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ] || die "AUTO_SHUTDOWN=1 but CONTAINER_ID / CONTAINER_API_KEY not found (not a vast.ai instance?)"
    [ -n "${RESULTS_REPO:-}" ] || die "AUTO_SHUTDOWN=1 needs RESULTS_REPO, otherwise the results would be destroyed with the instance"
    python -m pip install -q vastai || die "pip install vastai failed"
    vastai show instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >/dev/null 2>&1 \
      || die "vastai CLI cannot see this instance with CONTAINER_API_KEY - auto shutdown would not work"
    echo "  auto shutdown ready: instance $CONTAINER_ID will be DESTROYED after the results are uploaded (stopped if the run fails)"
  fi
}

shutdown_instance() {   # $1 = destroy | stop
  [ "${AUTO_SHUTDOWN:-0}" = 1 ] || return 0
  load_vast_env
  echo "  $1 instance $CONTAINER_ID in ${GRACE}s (kill $$ to cancel)"; sleep "$GRACE"
  local n; for n in 1 2 3; do
    printf "y\ny\n" | vastai "$1" instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" && return 0
    echo "  vastai $1 failed (try $n)"; sleep 30
  done
  [ "$1" = destroy ] && { echo "  destroy failed - trying stop"; printf "y\ny\n" | vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"; }
}
