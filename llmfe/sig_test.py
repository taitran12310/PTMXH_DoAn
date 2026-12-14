"""G22 significance tests (pre-registered in stack2.py ADDENDUM 25, written before this script was run).
Per-split numbers are copied from the logs: OURS final config = G9 / G9c run logs (BRG+FB, not included);
reproduced RGT = repro_official.py official protocol, seeds 0-4 = splits off0-4 (MGTAB reshuffle per seed).
(b) bootstrap: mean over saved seeds of test accuracy, per resample of test nodes (no probability averaging).
Usage: sig_test.py   (reads ~/doan_work/preds*, prints a report)"""
import os, numpy as np
from scipy import stats
W = os.path.expanduser('~/doan_work')
def pt(a, b, lab):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b
    t = stats.ttest_rel(a, b); w = stats.wilcoxon(a, b) if len(a) > 1 and (d != 0).any() else None
    print(f'  {lab:46s} n={len(d):2d}  mean diff {d.mean():+.2f} (sd {d.std(ddof=1):.2f}, wins {(d > 0).sum()}/{len(d)})  '
          f'paired t p={t.pvalue:.4f}  Wilcoxon p={w.pvalue:.4f}' if w else '', flush=True)
def one(a, mu, lab):
    a = np.asarray(a, float); t = stats.ttest_1samp(a, mu)
    print(f'  {lab:46s} n={len(a):2d}  mean {a.mean():.2f} vs {mu:.2f} ({a.mean() - mu:+.2f})  one-sample t p={t.pvalue:.4f}', flush=True)

print('== (a) MGTAB full labels, 5 official splits (seed-mean per split)')
M = dict(stance=dict(ours=[87.99, 90.39, 87.65, 88.68, 90.20], rgt=[85.20, 86.86, 83.33, 84.71, 85.00], pub=87.78),
         bot=dict(ours=[91.52, 92.50, 92.94, 93.33, 92.60], rgt=[88.33, 89.61, 90.29, 90.10, 89.90], pub=92.12))
for k, v in M.items():
    pt(v['ours'], v['rgt'], f'{k}: OURS vs reproduced RGT'); one(v['ours'], v['pub'], f'{k}: OURS vs published RGT mean')

print('== (b) single-split datasets: 95% bootstrap CI of OURS test acc (2000 resamples of test nodes)')
B = [('Cresci-15 (BRG+FB)', 'preds_brg/cresci15_off_1', 'OURS-BRG+FB', 2, 98.6),
     ('Reddit (FAIR+FB)', 'preds/reddit_1', 'OURS-FAIR+FB', 2, 67.19),
     ('Instagram (FAIR+FB, saved run WITHOUT LLM caches)', 'preds/instagram_1', 'OURS-FAIR+FB', 3, 67.62)]
rng = np.random.default_rng(0)
for lab, f, nm, ns, pub in B:
    C = []
    for s in range(ns):
        z = np.load(f'{W}/{f}_s{s}.npz'); te = z['te']; i = list(z['names']).index(nm); C.append(z['P'][i][te].argmax(1) == z['y'][te])
    C = np.array(C, float); acc = 100 * C.mean(); n = C.shape[1]
    bs = np.array([100 * C[:, rng.integers(0, n, n)].mean() for _ in range(2000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
    verdict = 'TIE (published inside CI)' if lo <= pub <= hi else ('ABOVE' if lo > pub else 'BELOW')
    print(f'  {lab:52s} n_test={n:5d} acc {acc:.2f}  CI [{lo:.2f}, {hi:.2f}]  published best {pub:.2f} -> {verdict}', flush=True)

print('== (c) low labels: OURS vs RGT on the SAME selected label sets (G18 FL + G21 FeatProp), MGTAB stance splits 1-4')
OF = [80.05, 76.52, 79.36, 80.15, 82.99, 79.02, 81.47, 81.62]; RF = [77.35, 70.69, 77.84, 77.84, 80.00, 76.67, 78.73, 78.92]
OP = [81.13, 79.07, 73.97, 78.43, 81.57, 79.90, 77.70, 78.14]; RP = [77.16, 74.31, 72.45, 71.76, 78.14, 76.18, 77.25, 77.65]
pt(OF + OP, RF + RP, 'pre-registered: 16 cells (FL + FP)')
pt(OF, RF, '  FL only (8 cells)'); pt(OP, RP, '  FP only (8 cells)')
print('  reported extra (not pre-registered in (c)): random label sets, splits 1-2 (G4/G16)')
pt([79.22, 74.31, 80.34, 75.74], [77.35, 73.53, 78.73, 75.98], '  random sets (4 cells)')
