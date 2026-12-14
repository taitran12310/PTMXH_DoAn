"""G33d (stack2.py ADDENDUM 35): Fox8 bge-small embedding without self-revealing tweets -> fox8f_s0-4 (same graph/splits)."""
import gzip, json, ast, re, time, os, numpy as np, torch
from transformers import AutoTokenizer, AutoModel
D = os.path.expanduser('~/doan_work/data')
R = re.compile(r"as an ai|language model|i'm sorry|i am sorry|i cannot|i can't (fulfill|provide|comply)|openai|chatgpt", re.I)
rows = [json.loads(l) for l in gzip.open('data/raw/fox8_23/fox8.ndjson.gz', 'rt')]
T = []
for r in rows:
    tws = r['user_tweets'] if isinstance(r['user_tweets'], list) else ast.literal_eval(r['user_tweets'] or '[]')
    T.append([t.get('full_text') or t.get('text') or '' for t in tws[:20]] or [''])
name = 'BAAI/bge-small-en-v1.5'; tok = AutoTokenizer.from_pretrained(name); m = AutoModel.from_pretrained(name).eval().to('mps')
flat = [(i, t) for i, ts in enumerate(T) for t in ts]; F = np.zeros((len(flat), 384), np.float32); t0 = time.time()
with torch.no_grad():
    for b in range(0, len(flat), 256):
        x = tok([t for _, t in flat[b:b + 256]], padding=True, truncation=True, max_length=96, return_tensors='pt').to('mps')
        F[b:b + 256] = torch.nn.functional.normalize(m(**x).last_hidden_state[:, 0], dim=-1).cpu().numpy()
print(f'embedded {len(flat)} tweets in {time.time()-t0:.0f}s')
def agg(keep):
    emb = np.zeros((len(T), 384), np.float32); cnt = np.zeros(len(T))
    for k, ((i, _), f) in enumerate(zip(flat, F)):
        if keep[k]: emb[i] += f; cnt[i] += 1
    emb /= np.maximum(cnt, 1)[:, None]; return emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-9), cnt
old, _ = agg(np.ones(len(flat), bool)); new, cnt = agg(np.array([not R.search(t) for _, t in flat]))
z0 = np.load(f'{D}/fox8_s0.npz'); print('reproduces old embedding: max cos gap', float(1 - (old * z0['txt']).sum(1).min()), '| accounts left with 0 tweets', int((cnt == 0).sum()))
for s in range(5):
    z = dict(np.load(f'{D}/fox8_s{s}.npz')); z['txt'] = new; np.savez(f'{D}/fox8f_s{s}.npz', **z)
print('saved fox8f_s0-4')
