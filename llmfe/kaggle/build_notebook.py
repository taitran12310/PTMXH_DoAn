"""Builds ft_llm_oof.ipynb from ft_worker.py + assemble_ft.py (so the notebook always embeds the tested code)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); rd = lambda f: open(f'{H}/{f}').read()
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
cells = [
md("""# G26 — Fine-tune LLM làm expert cho stacking LLM+GNN (OOF 5 fold, 2 seed)

Notebook này fine-tune **Qwen2.5 (1.5B / 3B / 7B-QLoRA, chọn bằng `SIZE`) + LoRA** để phân loại nút từ văn bản gốc trên Cora, Citeseer, Instagram, Reddit (GLBench),
dùng **đúng các fold của `stack2.py`** (đã xuất sẵn trong dữ liệu). Kết quả là xác suất OOF, đưa về máy chạy `stack2.py` với `FTP=...`.
Tiêu chí đã đăng ký trước: ADDENDUM 28/28a trong `stack2.py` (C3).

**Chuẩn bị (một lần)**
1. *Add Input* → bộ dữ liệu **private** chứa 4 file `cora.json.gz, citeseer.json.gz, instagram.json.gz, reddit.json.gz`
   (tải lên từ `~/doan_work/kaggle_ft/`).
2. *Settings* → Accelerator **GPU T4 x2**; **Internet ON** (để tải model từ Hugging Face; cần xác minh số điện thoại).
   Nếu không bật được Internet: *Add Input* → Models → `Qwen2.5` (transformers, 1.5b) và notebook sẽ tự tìm thư mục model.
3. Chạy nền: **Save Version → Save & Run All (Commit)**. Giới hạn 12 giờ/lần; notebook lưu từng job nên chạy lại được.

**Thời gian ước tính trên 2×T4**: Cora + Citeseer ~0.5 giờ, Instagram ~0.5 giờ, Reddit ~3–4 giờ.
Nếu hết giờ: mở lại, *Add Input* → output của version trước (notebook tự chép các job đã xong), rồi chạy tiếp.
"""),
code("""# ==== CẤU HÌNH ====
SIZE = '1.5B'                 # '1.5B' -> '3B' -> '7B' (đăng ký trước ADDENDUM 29); mỗi cỡ chạy riêng một version
DATASETS = ['cora', 'citeseer', 'instagram', 'reddit']   # chạy theo thứ tự này (7B: Reddit có thể bỏ nếu hết quota)
SEEDS = 2                     # đúng như đăng ký trước, không đổi
MODEL, Q4 = {'1.5B': ('Qwen/Qwen2.5-1.5B', False), '3B': ('Qwen/Qwen2.5-3B', False), '7B': ('Qwen/Qwen2.5-7B', True)}[SIZE]
TAG = SIZE.lower()
ENV = dict(FT_MAXLEN='256', FT_BS='8', FT_ACC='2', FT_LR='2e-4', FT_R='16', FT_STEPS='1500', FT_4BIT='1' if Q4 else '0')
import os, glob, shutil, subprocess, sys, time, torch
WORK = '/kaggle/working'; JOBS = f'{WORK}/ft_jobs_{TAG}'; RES = f'{WORK}/results'; os.makedirs(JOBS, exist_ok=True); os.makedirs(RES, exist_ok=True)
# Kaggle có thể tự giải nén .gz khi tải lên -> nhận cả .json.gz và .json
data = {}
for p in sorted(glob.glob('/kaggle/input/**/*.json*', recursive=True)):
    b = os.path.basename(p); n = b.split('.')[0]
    if (b.endswith('.json') or b.endswith('.json.gz')) and n in DATASETS and n not in data: data[n] = p
print('data files:', data)
missing = [d for d in DATASETS if d not in data]
if missing:
    print('Nội dung /kaggle/input:'); [print('  ', p) for p in sorted(glob.glob('/kaggle/input/**', recursive=True))[:60]]
    raise SystemExit(f'thiếu dữ liệu: {missing} -> kiểm tra đã Add Input dataset chưa')
cands = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/config.json', recursive=True) if 'qwen' in p.lower() and f'/{TAG}' in p.lower() and 'instruct' not in p.lower()]
if cands and not os.environ.get('FORCE_HF'): MODEL = cands[0]
print('size:', SIZE, '| model:', MODEL, '| 4-bit:', Q4, '| GPUs:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
# tiếp tục từ version trước: chép các job đã xong CỦA CÙNG CỠ MODEL (bản cũ không có nhãn = 1.5B)
prev = glob.glob(f'/kaggle/input/**/ft_jobs_{TAG}/*.npz', recursive=True) + (glob.glob('/kaggle/input/**/ft_jobs/*.npz', recursive=True) if TAG == '1.5b' else [])
for p in prev:
    q = f'{JOBS}/{os.path.basename(p)}'
    if not os.path.exists(q): shutil.copy(p, q)
print('jobs có sẵn:', len(glob.glob(f'{JOBS}/*.npz')))
"""),
code("""# torchao cũ có sẵn trên Kaggle làm peft báo ImportError; notebook không dùng torchao nên gỡ đi
!pip uninstall -y -q torchao
if Q4:
    !pip install -q -U bitsandbytes
try:
    import peft; print('peft', peft.__version__)
except ImportError:
    !pip install -q peft
import transformers; print('transformers', transformers.__version__)
# kiểm tra nhanh trong tiến trình mới (giống worker) trước khi chạy dài
!{sys.executable} -c "import peft, transformers; from peft import LoraConfig, get_peft_model; print('import OK')"
"""),
code("%%writefile ft_worker.py\n" + rd('ft_worker.py')),
code("%%writefile assemble_ft.py\n" + rd('assemble_ft.py')),
code("""# ==== CHẠY: mỗi bộ 10 job (2 seed x 5 fold), chia đều cho các GPU ====
ng = max(1, torch.cuda.device_count())
for ds in DATASETS:
    jobs = [f'{s}:{f}' for s in range(SEEDS) for f in range(5) if not os.path.exists(f'{JOBS}/{ds}_s{s}_f{f}.npz')]
    if not jobs: print(ds, 'xong từ trước'); continue
    t0 = time.time(); procs = []
    for g in range(ng):
        part = jobs[g::ng]
        if not part: continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), FT_MODEL=MODEL, TOKENIZERS_PARALLELISM='false', **ENV)
        log = open(f'{WORK}/log_{ds}_gpu{g}.txt', 'w')
        procs.append((subprocess.Popen([sys.executable, 'ft_worker.py', data[ds], JOBS, ','.join(part)], env=env, stdout=log, stderr=subprocess.STDOUT), g))
    for p, g in procs: p.wait()
    for g in range(ng):
        f = f'{WORK}/log_{ds}_gpu{g}.txt'
        if os.path.exists(f): print(''.join(l for l in open(f) if 'epoch' in l or 'DONE' in l or 'Error' in l or 'Traceback' in l))
    print(f'== {ds}: {time.time() - t0:.0f}s, exit codes', [p.returncode for p, _ in procs])
    bad = [g for p, g in procs if p.returncode != 0]
    for g in bad: print(f'--- 40 dòng cuối log GPU {g} ---'); print(''.join(open(f'{WORK}/log_{ds}_gpu{g}.txt').readlines()[-40:]))
    if bad: raise SystemExit(f'{ds}: worker lỗi trên GPU {bad}, dừng lại (xem log ở trên)')
"""),
code("""# ==== GỘP OOF -> file cho stack2 (FTP) ====
for ds in DATASETS:
    if all(os.path.exists(f'{JOBS}/{ds}_s{s}_f{f}.npz') for s in range(SEEDS) for f in range(5)):
        !python assemble_ft.py {data[ds]} {JOBS} {RES}/{ds}_ft_{TAG}.npz {SEEDS}
    else: print(ds, 'CHƯA ĐỦ JOB, chạy lại notebook để tiếp tục')
shutil.make_archive(f'{WORK}/g26_results_{TAG}', 'zip', RES); print(os.listdir(RES))
"""),
md("""**Sau khi chạy xong**: tải `g26_results_<cỡ>.zip` ở tab Output, giải nén vào `~/doan_work/kaggle_ft/out/` trên máy, rồi chạy
`TAG=<cỡ> bash ~/doan_work/g26_queue.sh` (ví dụ `TAG=1.5b`). Mỗi cỡ model (1.5B, 3B, 7B) là một version riêng: chỉ đổi `SIZE`."""),
]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
for c in nb['cells']: c['source'] = c['source'].splitlines(True)
json.dump(nb, open(f'{H}/ft_llm_oof.ipynb', 'w'), ensure_ascii=False, indent=1); print('written', f'{H}/ft_llm_oof.ipynb')
