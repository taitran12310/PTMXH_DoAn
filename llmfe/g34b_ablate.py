"""ADDENDUM 36 (G34b): leave-one-expert-out on saved OOF predictions (nothing retrained). Same train-only LR stacking
(C in .01,.1,1,10 chosen on val) + fallback to the best expert by val, as stack2.py. Also reports E7 MLP[text,S,Lab]
(all sources concatenated in one model) and macro-F1 of the full stack (G34a).
Usage: g34b_ablate.py  (reads ~/doan_work/preds, preds_brg, g34/savep)"""
import os, glob, numpy as np, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from scipy import stats
warnings.filterwarnings('ignore'); W = os.path.expanduser('~/doan_work')
lg = lambda P: np.log(np.clip(P, 1e-4, 1))
def stack(P, ks, y, tr, va):
    Z = np.concatenate([lg(P[k]) for k in ks], 1); best_c, bs = 1.0, -1
    for c in (.01, .1, 1, 10):
        v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
        if v > bs: bs, best_c = v, c
    s = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z)
    vacc = lambda Q: (Q[va].argmax(1) == y[va]).mean(); bk = max(ks, key=lambda k: vacc(P[k]))
    return s if vacc(s) >= vacc(P[bk]) else P[bk]
SETS = [('Cresci-15', [f'{W}/preds_brg/cresci15_off_1_s{s}.npz' for s in (0, 1)], 'OURS-BRG+FB')]
SETS += [('Reddit', [f'{W}/preds/reddit_1_s{s}.npz' for s in (0, 1)], 'OURS-FAIR+FB'), ('Instagram', [f'{W}/preds/instagram_1_s{s}.npz' for s in (0, 1, 2)], 'OURS-FAIR+FB')]
for d in ('fox8', 'botsim', 'twiusd_biden'):
    SETS += [(f'{d}_s{k}', [f'{W}/g34/savep/{d}_s{k}_1_s{s}.npz' for s in (0, 1)], 'OURS-FAIR+FB') for k in range(5)]
R = {}
for lab, files, ours in SETS:
    if not all(os.path.exists(f) for f in files): print(f'{lab}: missing files'); continue
    acc = {}; f1 = []; chk = []
    for f in files:
        z = np.load(f); n = list(z['names']); P = dict(zip(n, z['P'])); y, tr, va, te = z['y'], z['tr'], z['va'], z['te']
        ex = [k for k in n if k[0] == 'E' and '(full train)' not in k]; a = lambda Q: (Q[te].argmax(1) == y[te]).mean() * 100
        full = stack(P, ex, y, tr, va); chk.append(abs(a(full) - a(P[ours]))); acc.setdefault('ALL', []).append(a(full))
        f1.append(f1_score(y[te], P[ours][te].argmax(1), average='macro') * 100)
        for k in ex: acc.setdefault(k, []).append(a(P[k])); acc.setdefault('-' + k, []).append(a(stack(P, [e for e in ex if e != k], y, tr, va)))
    R[lab] = {k: np.mean(v) for k, v in acc.items()}; R[lab]['F1'] = np.mean(f1)
    print(f'== {lab}: full stack {R[lab]["ALL"]:.2f} (reproduces saved {ours}: max diff {max(chk):.2f}), macro-F1 {np.mean(f1):.2f}')
    for k in ex: print(f'   {k:28s} alone {R[lab][k]:6.2f} | stack without it {R[lab]["-" + k]:6.2f} ({R[lab]["-" + k] - R[lab]["ALL"]:+.2f})')
print('== 5-split summaries (mean over splits; paired t and Nadeau-Bengio over splits)')
SZ = dict(fox8=(1368, 456), botsim=(1744, 582), twiusd_biden=(3318, 1107))
for d in ('fox8', 'botsim', 'twiusd_biden'):
    L = [R.get(f'{d}_s{k}') for k in range(5)]
    if any(x is None for x in L): continue
    full = np.array([x['ALL'] for x in L]); print(f' {d}: OURS {full.mean():.2f}, macro-F1 {np.mean([x["F1"] for x in L]):.2f}')
    for k in [k for k in L[0] if k.startswith('-')] + ['E7 MLP[text,S,Lab]']:
        v = np.array([x[k] for x in L]); dd = full - v if not k.startswith('-') else v - full
        p = stats.ttest_rel(full, v).pvalue if dd.std() > 0 else 1.0
        tc = dd.mean() / np.sqrt((1 / 5 + SZ[d][1] / SZ[d][0]) * dd.var(ddof=1)) if dd.var(ddof=1) > 0 else 0; pc = 2 * stats.t.sf(abs(tc), 4)
        nm = ('without ' + k[1:]) if k.startswith('-') else 'OURS minus ' + k
        print(f'   {nm:40s} {dd.mean():+.2f}  (paired t p={p:.3f}, NB p={pc:.3f})')
