"""G30 (stack2.py ADDENDUM 32): degree-aware stacking on the saved G29 predictions (SAVEP, LLM 1.5B, 2 seeds).
Experts = those of arm LMFTG (NOTEXT + LM + E16 + E17). Three stackers, same rule as stack2 arms (multinomial LR on TRAIN
out-of-fold log-probs, C in {.01,.1,1,10} chosen on val, val fallback to the best single expert):
  BASE = Z (must reproduce OURS-ABL-LMFTG+FB)
  DEG  = [Z, Z*1[bin=b] for 4 degree bins, onehot(bin)]   (shared weights + per-bin deviations, L2-shrunk to shared)
  DEGR = same as DEG with the bins randomly permuted over nodes (control: extra parameters without degree information)
Bins on input-graph degree: 0-1 | 2-5 | 6-20 | >20 (as G29).
Usage: python deg_fuse.py [datasets...]   (default instagram reddit cora citeseer)"""
import sys, os, glob, numpy as np, warnings
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph
warnings.filterwarnings('ignore')
SP = os.path.expanduser('~/doan_work/g29_savep')
EXP = ['E5 MLP[S]', 'E6 label propagation', 'A1 GCN[S]', 'A2 MLP[S,Lab]', 'E1 GCN[bge]', 'E7 MLP[text,S,Lab]',
       'A3 GCN[PROTO-bge]', 'A4 MLP[PROTO-bge,S,Lab]', 'E16 FT-LLM', 'E17 GCN[bge,LLM]']
EDGES = [(0, 1), (2, 5), (6, 20), (21, 10**9)]; BN = ['0-1', '2-5', '6-20', '>20']
lg = lambda P: np.log(np.clip(P, 1e-4, 1))

def stack(Z, y, tr, va, ex):
    vacc = lambda P: (P[va].argmax(1) == y[va]).mean()
    best_c, bs = 1.0, -1
    for c in (.01, .1, 1, 10):
        v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
        if v > bs: bs, best_c = v, c
    sa = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z)
    bk = max(ex, key=lambda k: vacc(ex[k])); return (sa if vacc(sa) >= vacc(ex[bk]) else ex[bk]), vacc(sa) >= vacc(ex[bk])

def deg_feats(Z, b):
    oh = np.eye(4)[b]; return np.concatenate([Z] + [Z * oh[:, [i]] for i in range(4)] + [oh], 1)

out = {}
for ds in (sys.argv[1:] or ['instagram', 'reddit', 'cora', 'citeseer']):
    fs = sorted(glob.glob(f'{SP}/{ds}_1_s*.npz'))
    if not fs: continue
    deg = np.asarray(graph(ds)[0]['deg']).ravel(); b = np.zeros(len(deg), int)
    for i, (lo, hi) in enumerate(EDGES): b[(deg >= lo) & (deg <= hi)] = i
    r = {k: [] for k in ('SAVED', 'BASE', 'DEG', 'DEGR', 'match')}; pb = {k: np.zeros(4) for k in ('BASE', 'DEG')}; nb = np.zeros(4)
    for sd, f in enumerate(fs):
        z = np.load(f, allow_pickle=True); names = list(z['names']); y, tr, va, te = z['y'], z['tr'], z['va'], z['te']
        P = {k: z['P'][names.index(k)].astype(np.float64) for k in EXP}; Z = np.concatenate([lg(P[k]) for k in EXP], 1)
        saved = z['P'][names.index('OURS-ABL-LMFTG+FB')]
        br = np.random.default_rng(3000 + sd).permutation(b)
        res = {'BASE': stack(Z, y, tr, va, P), 'DEG': stack(deg_feats(Z, b), y, tr, va, P), 'DEGR': stack(deg_feats(Z, br), y, tr, va, P)}
        acc = lambda p, m=te: (p[m].argmax(1) == y[m]).mean() * 100
        r['SAVED'].append(acc(saved)); r['match'].append((res['BASE'][0][te].argmax(1) == saved[te].argmax(1)).mean() * 100)
        for k, (p, used) in res.items(): r[k].append(acc(p)); print(f'  {ds} s{sd} {k:5s} test {acc(p):.2f} ({"stack" if used else "fallback"})', flush=True)
        for i in range(4):
            m = te[b[te] == i]; nb[i] += len(m) / len(fs)
            for k in ('BASE', 'DEG'): pb[k][i] += acc(res[k][0], m) / len(fs)
    a = {k: np.mean(v) for k, v in r.items()}; out[ds] = a
    print(f'== {ds}: saved LMFTG {a["SAVED"]:.2f} | BASE {a["BASE"]:.2f} (pred. agreement with saved {a["match"]:.2f}%) | DEG {a["DEG"]:.2f} | DEGR {a["DEGR"]:.2f}'
          f' | DEG-LMFTG {a["DEG"] - a["SAVED"]:+.2f} | DEG-DEGR {a["DEG"] - a["DEGR"]:+.2f}')
    print('   by degree bin (n, BASE, DEG, DEG-BASE): ' + ' | '.join(f'{BN[i]} {nb[i]:.0f} {pb["BASE"][i]:.2f} {pb["DEG"][i]:.2f} {pb["DEG"][i] - pb["BASE"][i]:+.2f}' for i in range(4)), flush=True)
soc = [d for d in ('instagram', 'reddit') if d in out]
if len(soc) == 2:
    g1 = np.mean([out[d]['DEG'] - out[d]['SAVED'] for d in soc]); g2 = np.mean([out[d]['DEG'] - out[d]['DEGR'] for d in soc])
    rd = out['reddit']['DEG'] - out['reddit']['SAVED']; worst = min(out[d]['DEG'] - out[d]['SAVED'] for d in out)
    ok = g1 >= .3 and g2 >= .3 and rd > 0 and worst > -.5 and len(out) == 4
    print(f'C6: mean social DEG-LMFTG {g1:+.2f} (>= +0.3), DEG-DEGR {g2:+.2f} (>= +0.3), Reddit DEG-LMFTG {rd:+.2f} (> 0), '
          f'worst of {len(out)} datasets {worst:+.2f} (> -0.5) -> {"PASS" if ok else "FAIL"}')
