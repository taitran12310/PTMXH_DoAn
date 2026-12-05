"""Environment check for the G27 7B run (stack2.py ADDENDUM 29/29b). Called by run.sh.
Usage: python check_env.py torch   -> exit 3 if torch is missing / has no CUDA / cannot run on these GPUs, 4 if a GPU < 16 GB
       python check_env.py full    -> also checks transformers, peft, bitsandbytes 4-bit on every GPU, disk space
Prints one line per check; exit code 0 = all good."""
import sys, os, shutil, importlib

mode = sys.argv[1] if len(sys.argv) > 1 else 'full'
ok = True


def say(flag, msg):
    global ok
    print(f"  [{'OK ' if flag else 'ERR'}] {msg}", flush=True)
    ok = ok and flag


# ---------- torch + CUDA
try:
    import torch
except Exception as e:  # noqa: BLE001
    print(f'  [ERR] import torch: {e}'); sys.exit(3)
say(True, f'python {sys.version.split()[0]}, torch {torch.__version__}, CUDA build {torch.version.cuda}')
if not torch.cuda.is_available():
    print('  [ERR] torch.cuda.is_available() = False'); sys.exit(3)
ng = torch.cuda.device_count()
for i in range(ng):
    p = torch.cuda.get_device_properties(i); cap = torch.cuda.get_device_capability(i)
    try:
        a = torch.randn(256, 256, device=f'cuda:{i}', dtype=torch.float16); (a @ a).sum().item()
        say(True, f'GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB, sm_{cap[0]}{cap[1]} - fp16 matmul OK')
    except Exception as e:  # noqa: BLE001 - e.g. "no kernel image is available" on a GPU newer than this torch build
        print(f'  [ERR] GPU {i}: {p.name} sm_{cap[0]}{cap[1]} cannot run kernels with this torch: {e}'); sys.exit(3)
    if p.total_memory < 15 * 2**30: say(False, f'GPU {i} has < 16 GB; 7B QLoRA needs >= 16 GB (24 GB+ recommended)')
if mode == 'torch':
    sys.exit(0 if ok else 4)  # 3 = torch unusable (reinstall helps), 4 = GPU too small (reinstall does not help)

# ---------- libraries
need = {'transformers': '4.51', 'peft': '0.15', 'bitsandbytes': '0.46', 'accelerate': '1.0'}
from packaging.version import Version
for m, v in need.items():
    try:
        mod = importlib.import_module(m); have = mod.__version__
        say(Version(have) >= Version(v), f'{m} {have} (need >= {v})')
    except Exception as e:  # noqa: BLE001
        say(False, f'import {m}: {e}')
try:
    from transformers import BitsAndBytesConfig, AutoModelForSequenceClassification  # noqa: F401
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: F401
    say(True, 'transformers / peft imports used by ft_worker.py')
except Exception as e:  # noqa: BLE001
    say(False, f'ft_worker imports: {e}')

# ---------- bitsandbytes NF4 forward + backward on every GPU (what QLoRA needs)
try:
    import bitsandbytes as bnb
    for i in range(ng):
        lin = bnb.nn.Linear4bit(512, 512, bias=False, compute_dtype=torch.float16, quant_type='nf4').to(f'cuda:{i}')
        x = torch.randn(4, 512, device=f'cuda:{i}', dtype=torch.float16, requires_grad=True)
        y = lin(x); y.float().sum().backward()
        good = torch.isfinite(y).all().item() and x.grad is not None and torch.isfinite(x.grad).all().item()
        say(good, f'GPU {i}: bitsandbytes NF4 forward/backward')
except Exception as e:  # noqa: BLE001
    say(False, f'bitsandbytes 4-bit test: {e}')

# ---------- disk (model ~15 GB + venv + outputs)
hf = os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
os.makedirs(hf, exist_ok=True)
free = shutil.disk_usage(hf).free / 2**30
model = os.environ.get('MODEL', 'Qwen/Qwen2.5-7B')
cached = os.path.isdir(os.path.join(hf, 'hub', 'models--' + model.replace('/', '--')))
need_gb = 5 if cached else 25
say(free >= need_gb, f'free disk at {hf}: {free:.0f} GB (need >= {need_gb} GB; model {"already" if cached else "not yet"} downloaded)')
print('ENV CHECK:', 'PASSED' if ok else 'FAILED', flush=True)
sys.exit(0 if ok else 1)
