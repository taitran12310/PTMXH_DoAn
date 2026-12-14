"""G26 worker (stack2.py ADDENDUM 28): LoRA fine-tune of an LLM classifier on node texts, one (seed, fold) job at a time.
Train on the 4 other folds of TRAIN, pick the epoch with the best VAL accuracy, then predict every node with that epoch.
Writes <OUT>/<ds>_s<seed>_f<fold>.npz (probs float16 [N, K], val acc, epoch). Existing job files are skipped (resumable).
Usage: python ft_worker.py <data .json.gz> <out dir> <jobs, e.g. 0:0,0:1,1:3>
Env: FT_MODEL (HF id or local dir), FT_MAXLEN (256), FT_BS (8), FT_ACC (2), FT_LR (2e-4), FT_R (16), FT_STEPS (1500),
     FT_LIMIT (debug: use only the first n train/val/predict nodes), FT_DEVICE (cuda/mps/cpu, auto),
     FT_4BIT=1 (QLoRA: base in 4-bit NF4 via bitsandbytes, CUDA only; used for 7B, stack2.py ADDENDUM 29)."""
import sys, os, json, gzip, math, time, numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model

src, OUT, jobs = sys.argv[1], sys.argv[2], [tuple(map(int, j.split(':'))) for j in sys.argv[3].split(',')]
E = lambda k, d: type(d)(os.environ.get(k, d))
MODEL, MAXLEN, BS, ACC, LR, R = E('FT_MODEL', 'Qwen/Qwen2.5-1.5B'), E('FT_MAXLEN', 256), E('FT_BS', 8), E('FT_ACC', 2), E('FT_LR', 2e-4), E('FT_R', 16)
STEPS, LIMIT, Q4 = E('FT_STEPS', 1500), E('FT_LIMIT', 0), os.environ.get('FT_4BIT') == '1'
dev = os.environ.get('FT_DEVICE') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
amp = dev == 'cuda'
os.makedirs(OUT, exist_ok=True)
with (gzip.open(src, 'rt', encoding='utf-8') if src.endswith('.gz') else open(src, encoding='utf-8')) as f: D = json.load(f)
ds, K = D['ds'], D['K']; y = np.array(D['y']); tr, va = np.array(D['tr']), np.array(D['va']); N = len(y)
texts = [t.strip() or '[empty]' for t in D['texts']]
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token = tok.eos_token
print(f'[{ds}] N={N} K={K} model={MODEL} 4bit={Q4} dev={dev} maxlen={MAXLEN} jobs={jobs}', flush=True)
ids = tok(texts, truncation=True, max_length=MAXLEN, add_special_tokens=True)['input_ids']
lens = np.array([len(i) for i in ids])

def batches(idx, bs, shuffle=False, rng=None):
    idx = np.asarray(idx)
    if shuffle: idx = idx[rng.permutation(len(idx))]
    else: idx = idx[np.argsort(-lens[idx], kind='stable')]  # length-sorted for fast inference
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]; L = int(lens[b].max()); x = np.full((len(b), L), tok.pad_token_id); m = np.zeros((len(b), L), np.int64)
        for j, n in enumerate(b): x[j, :lens[n]] = ids[n]; m[j, :lens[n]] = 1
        yield b, torch.tensor(x, device=dev), torch.tensor(m, device=dev)

@torch.no_grad()
def predict(model, idx, bs):
    model.eval(); out = np.zeros((N, K), np.float32)
    for b, x, m in batches(idx, bs):
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp): lo = model(input_ids=x, attention_mask=m).logits
        out[b] = torch.softmax(lo.float(), -1).cpu().numpy()
    return out

for sd, fo in jobs:
    fn = f'{OUT}/{ds}_s{sd}_f{fo}.npz'
    if os.path.exists(fn): print(f'  skip {fn} (exists)', flush=True); continue
    t0 = time.time(); fid = np.array(D[f'fold_s{sd}']); trn = tr[fid != fo]
    vset, pset = va, np.arange(N)
    if LIMIT: trn, vset, pset = trn[:LIMIT], vset[:LIMIT], np.r_[tr[:LIMIT], va[:LIMIT]]
    torch.manual_seed(1000 * sd + fo); rng = np.random.default_rng(1000 * sd + fo)
    if Q4:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        base = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=K, quantization_config=bnb, torch_dtype=torch.float16, device_map={'': 0})
        base.config.pad_token_id = tok.pad_token_id
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=K, torch_dtype=torch.float16 if amp else torch.float32)
        base.config.pad_token_id = tok.pad_token_id
    model = get_peft_model(base, LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.05, task_type='SEQ_CLS',
                                            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
    for n_, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()  # LoRA + head in fp32 (needed by GradScaler)
    if amp and not Q4: model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    if not Q4: model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01); scaler = torch.amp.GradScaler('cuda', enabled=amp)
    steps_ep = math.ceil(len(trn) / (BS * ACC)); EP = int(np.clip(math.ceil(STEPS / max(len(trn), 1)), 3, 15)) if not LIMIT else 2
    tot = steps_ep * EP; sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(1, tot // 10)) * max(0., (tot - s) / tot))
    best, best_ep, best_state = -1, -1, None
    for ep in range(EP):
        model.train(); k = 0
        for b, x, m in batches(trn, BS, True, rng):
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(input_ids=x, attention_mask=m).logits.float(), torch.tensor(y[b], device=dev)) / ACC
            scaler.scale(loss).backward(); k += 1
            if k % ACC == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        if k % ACC: scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        pv = predict(model, vset, 2 * BS); v = (pv[vset].argmax(1) == y[vset]).mean()
        print(f'  {ds} s{sd} f{fo} epoch {ep + 1}/{EP}: val acc {100 * v:.2f}  ({time.time() - t0:.0f}s)', flush=True)
        if v > best: best, best_ep, best_state = v, ep + 1, {n_: p.detach().clone() for n_, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for n_, p in model.named_parameters():
            if n_ in best_state: p.copy_(best_state[n_])
    Pall = predict(model, pset, 2 * BS)
    np.savez_compressed(fn + '.tmp.npz', P=Pall.astype(np.float16), val=best, epoch=best_ep, n_train=len(trn), model=MODEL, maxlen=MAXLEN, q4=Q4)
    os.replace(fn + '.tmp.npz', fn)
    print(f'  DONE {ds} s{sd} f{fo}: best val {100 * best:.2f} at epoch {best_ep}, {time.time() - t0:.0f}s -> {fn}', flush=True)
    del model, base, opt, best_state
    if dev == 'cuda': torch.cuda.empty_cache()
