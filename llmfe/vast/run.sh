#!/usr/bin/env bash
# G27: fine-tune Qwen2.5-7B (QLoRA 4-bit) as expert E16 on vast.ai - stack2.py ADDENDUM 29/29b.
# One command does everything:  bash run.sh
#   1. checks GPU/driver/disk    2. sets up Python env (.venv)    3. checks the env (torch on these GPUs, bitsandbytes 4-bit)
#   4. checks the data files     5. downloads the model           6. smoke test (tiny job on every GPU)
#   7. full run (resumable)      8. assembles results -> results/<ds>_ft_7b.npz and g27_7b_results.tar.gz
# It runs in the background (survives SSH disconnect); the screen only follows the log. Ctrl-C stops watching, not the run.
# Run it again at any time: finished jobs are kept and skipped.
# Options (environment):  DATASETS="cora citeseer instagram"  (default: all 4)   STOP_AFTER=check|smoke   FOREGROUND=1
set -Eeuo pipefail
cd "$(dirname "$(readlink -f "$0")")"
HERE=$(pwd)
mkdir -p logs

# ---------- run detached, follow the log
if [ -z "${RUN_DETACHED:-}" ] && [ -z "${FOREGROUND:-}" ]; then
  if [ -f logs/run.pid ] && kill -0 "$(cat logs/run.pid)" 2>/dev/null && grep -q "run.sh" "/proc/$(cat logs/run.pid)/cmdline" 2>/dev/null; then
    echo "run.sh is already running here (pid $(cat logs/run.pid)) - following its log. Ctrl-C stops watching only."
  else
    [ -s logs/run.log ] && mv logs/run.log "logs/run.$(date +%m%d_%H%M%S).log"
    : > logs/run.log
    RUN_DETACHED=1 setsid nohup bash "$HERE/run.sh" "$@" >> logs/run.log 2>&1 < /dev/null &
    echo $! > logs/run.pid
    echo "Started in background (pid $!). Log: $HERE/logs/run.log - Ctrl-C stops watching only; 'bash run.sh' again re-attaches."
  fi
  exec tail -n +1 -F logs/run.log --pid="$(cat logs/run.pid)"
fi

# ---------- fixed protocol (same as the Kaggle 1.5B/3B runs; do not change: pre-registered, ADDENDUM 28/29)
export MODEL=${MODEL:-Qwen/Qwen2.5-7B} TAG=${TAG:-7b}
export FT_MODEL=$MODEL FT_MAXLEN=256 FT_BS=8 FT_ACC=2 FT_LR=2e-4 FT_R=16 FT_STEPS=1500 FT_4BIT=${FT_4BIT:-1}
DATASETS=${DATASETS:-"cora citeseer instagram reddit"}; SEEDS=2
export HF_HOME=${HF_HOME:-$HERE/hf_cache} PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
JOBS=$HERE/jobs_$TAG; RES=$HERE/results
step() { echo; echo "==== [$(date '+%H:%M:%S')] $*"; }
die() { echo; echo "!!!! STOPPED: $*"; echo "!!!! Fix the problem above, then run 'bash run.sh' again (finished work is kept)."; exit 1; }
trap 'die "unexpected error at line $LINENO (exit $?)"' ERR
echo "G27 $TAG run started $(date) on $(hostname) | model $MODEL | 4bit=$FT_4BIT | datasets: $DATASETS"

# ---------- 1. machine
step "1/8 GPU, driver, disk"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this machine has no NVIDIA driver (pick a GPU instance)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || die "nvidia-smi failed"
NG=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l); echo "  $NG GPU(s)"
df -h "$HERE" | tail -1
PY=$(command -v python3 || command -v python) || die "python3 not found"
"$PY" -c 'import sys; assert sys.version_info >= (3, 9), sys.version' || die "need Python >= 3.9"

# ---------- 2. python env: venv that reuses the image's torch when it works on these GPUs
step "2/8 Python environment"
if "$PY" -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix else 1)' && "$PY" check_env.py torch >/dev/null 2>&1; then
  # image already runs inside a venv with a working torch (e.g. vast /venv/main): use it directly
  echo "  using the image's Python env at $("$PY" -c 'import sys; print(sys.prefix)')"
  PYBIN=$(dirname "$PY"); export PATH="$PYBIN:$PATH"
else
  if [ ! -x .venv/bin/python ] || ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    rm -rf .venv
    "$PY" -m venv --system-site-packages .venv 2>/dev/null || { rm -rf .venv; "$PY" -m pip install -q virtualenv && "$PY" -m virtualenv --system-site-packages .venv; } \
      || die "cannot create .venv (on Debian/Ubuntu: apt-get install -y python3-venv)"
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
python -m pip install -q --upgrade pip >/dev/null
rc=0; python check_env.py torch || rc=$?
[ $rc = 4 ] && die "a GPU has less than 16 GB memory - 7B QLoRA needs >= 16 GB per GPU (24 GB+ recommended)"
if [ $rc != 0 ]; then
  echo "  torch missing or cannot run on these GPUs -> installing torch for CUDA 12.8 (supports RTX 30xx/40xx/50xx, A100, H100)"
  python -m pip install -q --upgrade torch --index-url https://download.pytorch.org/whl/cu128 || die "torch install failed"
  python check_env.py torch || die "torch still cannot use the GPUs (driver too old for CUDA 12.8? see nvidia-smi driver version, need >= 570 for RTX 50xx)"
fi
python -m pip install -q "transformers>=4.51" "peft>=0.15" "accelerate>=1.0" "bitsandbytes>=0.46" "huggingface_hub>=0.30" hf_transfer packaging numpy \
  || die "pip install of transformers/peft/bitsandbytes failed"

# ---------- 3. environment check
step "3/8 Environment check"
python check_env.py full | tee logs/env_check.txt || die "environment check failed (see [ERR] lines)"
python -c "import torch, transformers, peft, bitsandbytes as b; print('versions: torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| bitsandbytes', b.__version__)" | tee -a logs/env_check.txt
if [ "${STOP_AFTER:-}" = check ]; then echo "STOP_AFTER=check -> done."; exit 0; fi

# ---------- 4. data
step "4/8 Data files"
(cd data && sha256sum -c SHA256SUMS) || die "data files missing or changed (expected data/*.json.gz matching data/SHA256SUMS)"
python - <<'EOF' || die "ft_worker.py is not the pre-registered version"
import hashlib; h = hashlib.sha256(open('ft_worker.py', 'rb').read()).hexdigest(); exp = open('ft_worker.sha256').read().split()[0]
print('  ft_worker.py sha256', h[:16], 'OK' if h == exp else 'MISMATCH'); assert h == exp
EOF

# ---------- 5. model
step "5/8 Download $MODEL (~15 GB, once)"
HF_HUB_ENABLE_HF_TRANSFER=1 python - <<EOF || die "model download failed (network / Hugging Face). Set HF_TOKEN=... if rate-limited."
from huggingface_hub import snapshot_download
p = snapshot_download('$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', 'tokenizer*'])
print('  model at', p)
EOF
export HF_HUB_OFFLINE=1   # workers load from the local cache only

# ---------- 6. smoke test: tiny job on every GPU through the real worker (4-bit load, LoRA, train, predict, save)
step "6/8 Smoke test (tiny job on each GPU, ~5 min)"
if [ -f "$JOBS/.smoke_ok_$TAG" ]; then echo "  passed before -> skipped (delete $JOBS/.smoke_ok_$TAG to redo)"
else
  python run_jobs.py smoke --out "$HERE/smoke_$TAG" --logs "$HERE/logs/smoke" || die "smoke test failed - see the log lines above (logs/smoke/)"
  mkdir -p "$JOBS"; date > "$JOBS/.smoke_ok_$TAG"; rm -rf "$HERE/smoke_$TAG"
fi
if [ "${STOP_AFTER:-}" = smoke ]; then echo "STOP_AFTER=smoke -> done."; exit 0; fi

# ---------- 7. full run
step "7/8 Full run: $(echo $DATASETS | wc -w) datasets x $SEEDS seeds x 5 folds on $NG GPU(s) (per-job logs: logs/jobs/)"
python run_jobs.py run --out "$JOBS" --logs "$HERE/logs/jobs" --datasets "$(echo $DATASETS | tr ' ' ',')" --seeds $SEEDS \
  || die "some jobs failed twice"

# ---------- 8. assemble + pack
step "8/8 Assemble results"
mkdir -p "$RES"
for d in $DATASETS; do
  python assemble_ft.py "data/$d.json.gz" "$JOBS" "$RES/${d}_ft_$TAG.npz" $SEEDS | tee "logs/assemble_$d.txt" || die "assemble $d failed"
done
tar czf "g27_${TAG}_results.tar.gz" results logs
echo; echo "ALL DONE $(date). Download: $HERE/g27_${TAG}_results.tar.gz"
echo "Then on the Mac: see README.md section 4 (copy results to ~/doan_work/kaggle_ft/out and run g26_queue.sh with TAG=$TAG)."
echo "Remember to DESTROY the vast instance after downloading (it keeps billing while it exists)."
