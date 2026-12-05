"""Pilot on TwiUSD (ACL'26 user stance). Train CSVs on GitHub are truncated (~75% rows recovered); valid/test intact.
Signals: (T) text = bge-small mean embedding of description + up to 20 tweets; (F) bag-of-followees; (T+F).
In-target (official valid/test) and cross-target (train on one target, test on the other; 'favor'/'against' flipped? no - same labels).
Metric as paper: F_favor, F_against, F_avg = mean of the two, Acc (3-way)."""
import csv, ast, sys, numpy as np, torch, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from transformers import AutoTokenizer, AutoModel
csv.field_size_limit(10**9)
D = sys.argv[1]; OUT = sys.argv[2]
L = {'favor': 0, 'against': 1, 'none': 2, 'neutral': 2}

def load(t, s):
    rows = []
    with open(f'{D}/{t}/{s}.csv', newline='', encoding='utf-8') as f:
        try:
            for r in csv.DictReader(f):
                if r.get('stance') in L: rows.append(r)
        except Exception: pass
    return rows

def texts(r):
    try: tw = ast.literal_eval(r['tweets'])
    except Exception: tw = []
    return [r['description'] or ''] + [str(x) for x in tw[:20]]

data = {(t, s): load(t, s) for t in ('biden', 'trump') for s in ('train', 'valid', 'test')}
try:
    z = np.load(OUT, allow_pickle=True); EMB = z['emb'].item()
except FileNotFoundError:
    name = 'BAAI/bge-small-en-v1.5'; tok = AutoTokenizer.from_pretrained(name); m = AutoModel.from_pretrained(name).eval().to('mps')
    EMB = {}
    for k, rows in data.items():
        flat = [(i, x) for i, r in enumerate(rows) for x in texts(r)]; E = np.zeros((len(flat), 384), np.float32)
        with torch.no_grad():
            for b in range(0, len(flat), 256):
                x = tok([t for _, t in flat[b:b + 256]], padding=True, truncation=True, max_length=96, return_tensors='pt').to('mps')
                E[b:b + 256] = torch.nn.functional.normalize(m(**x).last_hidden_state[:, 0], dim=-1).cpu().numpy()
        out = np.zeros((len(rows), 384), np.float32); cnt = np.zeros(len(rows))
        for (i, _), e in zip(flat, E): out[i] += e; cnt[i] += 1
        EMB[k] = out / np.maximum(cnt, 1)[:, None]; print('embedded', k, len(rows), flush=True)
    np.savez(OUT, emb=np.array(EMB, dtype=object))

allf = sorted({str(v) for rows in data.values() for r in rows for v in (ast.literal_eval(r['follow']) if r['follow'].startswith('[') else [])})
fid = {v: i for i, v in enumerate(allf)}
def F(rows):
    M = sp.lil_matrix((len(rows), len(allf)))
    for i, r in enumerate(rows):
        for v in (ast.literal_eval(r['follow']) if r['follow'].startswith('[') else []): M[i, fid[str(v)]] = 1
    return M.tocsr()
y = {k: np.array([L[r['stance']] for r in rows]) for k, rows in data.items()}

def ev(name, Xtr, ytr, Xte, yte):
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced').fit(Xtr, ytr); p = clf.predict(Xte)
    ff, fa = f1_score(yte, p, labels=[0, 1], average=None) * 100
    print(f'    {name:28s} Ffavor={ff:5.1f} Fagainst={fa:5.1f} Favg={(ff + fa) / 2:5.1f} Acc={accuracy_score(yte, p) * 100:5.1f}', flush=True)

feat = {'text (bge-small)': lambda k: EMB[k], 'followees (bag)': lambda k: F(data[k]),
        'text + followees': lambda k: sp.hstack([sp.csr_matrix(EMB[k]), F(data[k])]).tocsr()}
for tr_t, te_t in [('biden', 'biden'), ('trump', 'trump'), ('trump', 'biden'), ('biden', 'trump')]:
    print(f'\n  train {tr_t} -> test {te_t}  (train n={len(y[(tr_t, "train")])}, test n={len(y[(te_t, "test")])})')
    for n, f in feat.items(): ev(n, f((tr_t, 'train')), y[(tr_t, 'train')], f((te_t, 'test')), y[(te_t, 'test')])
