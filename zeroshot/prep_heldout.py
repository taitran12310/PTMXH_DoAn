"""Held-out datasets for the zero-shot consensus rule (never used while designing it).
fox8-23: real ChatGPT botnet vs humans on Twitter; undirected mention/reply graph inside the dataset; bge-small mean of <=20 tweets.
TwiUSD-Biden: Biden supporters vs critics ('none' dropped); undirected follow graph inside the dataset; reuse cached bge-small embeddings."""
import sys, gzip, json, ast, csv, numpy as np, torch
from transformers import AutoTokenizer, AutoModel
csv.field_size_limit(10**9)
which, OUT = sys.argv[1], sys.argv[2]
if which == 'fox8':
    rows = [json.loads(l) for l in gzip.open('data/raw/fox8_23/fox8.ndjson.gz', 'rt')]
    ids = [str(r['user_id']) for r in rows]; pos = {u: i for i, u in enumerate(ids)}
    y = np.array([1 if r['label'] == 'bot' else 0 for r in rows]); E = set(); T = []
    for i, r in enumerate(rows):
        tws = r['user_tweets'] if isinstance(r['user_tweets'], list) else ast.literal_eval(r['user_tweets'] or '[]')
        T.append([t.get('full_text') or t.get('text') or '' for t in tws[:20]] or [''])
        for tw in tws:
            tg = {str(m['id']) for m in (tw.get('entities') or {}).get('user_mentions', [])}
            if tw.get('in_reply_to_user_id'): tg.add(str(tw['in_reply_to_user_id']))
            for v in tg:
                if v in pos and pos[v] != i: E.add((i, pos[v]))
    name = 'BAAI/bge-small-en-v1.5'; tok = AutoTokenizer.from_pretrained(name); m = AutoModel.from_pretrained(name).eval().to('mps')
    flat = [(i, t) for i, ts in enumerate(T) for t in ts]; F = np.zeros((len(flat), 384), np.float32)
    with torch.no_grad():
        for b in range(0, len(flat), 256):
            x = tok([t for _, t in flat[b:b + 256]], padding=True, truncation=True, max_length=96, return_tensors='pt').to('mps')
            F[b:b + 256] = torch.nn.functional.normalize(m(**x).last_hidden_state[:, 0], dim=-1).cpu().numpy()
    emb = np.zeros((len(ids), 384), np.float32); cnt = np.zeros(len(ids))
    for (i, _), f in zip(flat, F): emb[i] += f; cnt[i] += 1
    emb /= np.maximum(cnt, 1)[:, None]; labels = ['Human Users', 'Bot Users']
else:
    Z = np.load(sys.argv[3], allow_pickle=True)['emb'].item(); rows, embs = [], []
    for s in ('train', 'valid', 'test'):
        rr = []
        with open(f'data/raw/twiusd/biden/{s}.csv', newline='', encoding='utf-8') as f:
            try:
                for r in csv.DictReader(f):
                    if r.get('stance') in ('favor', 'against', 'none'): rr.append(r)
            except Exception: pass
        for r, e in zip(rr, Z[('biden', s)]):
            if r['stance'] in ('favor', 'against'): rows.append(r); embs.append(e)
    ids = [r['id'] for r in rows]; pos = {u: i for i, u in enumerate(ids)}
    y = np.array([1 if r['stance'] == 'favor' else 0 for r in rows]); E = set()
    for i, r in enumerate(rows):
        for v in (ast.literal_eval(r['follow']) if r['follow'].startswith('[') else []):
            if str(v) in pos and pos[str(v)] != i: E.add((i, pos[str(v)]))
    emb = np.array(embs, np.float32); labels = ['Biden Critics', 'Biden Supporters']
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-9)
E = np.array(sorted(E)).T if E else np.zeros((2, 0), int)
np.savez(OUT, edge_index=E, y=y, emb=emb, label_name=np.array(labels))
deg = np.bincount(np.r_[E[0], E[1]], minlength=len(y))
print(which, 'nodes', len(y), 'edges', E.shape[1], 'pos', y.mean().round(3), 'isolated frac', (deg == 0).mean().round(3))
