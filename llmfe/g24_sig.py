"""G24 (stack2.py ADDENDUM 26/26a): one-sample t-test of per-split OURS-BRG+FB means vs published RGT.
off0-4 from the G9/G9c run logs (not included); off5+ parsed from ~/doan_work/g24_split.txt. Usage: g24_sig.py"""
import os, re, numpy as np
from scipy import stats
OLD = dict(stance=[87.99, 90.39, 87.65, 88.68, 90.20], bot=[91.52, 92.50, 92.94, 93.33, 92.60]); PUB = dict(stance=87.78, bot=92.12)
t = open(os.path.expanduser('~/doan_work/g24_split.txt')).read(); new = dict(stance={}, bot={})
for blk in t.split('== ')[1:]:
    m = re.match(r'mgtab_(stance|bot)_off(\d+)', blk); a = re.search(r'OURS-BRG\+FB +acc= *([0-9.]+)', blk)
    if m and a: new[m.group(1)][int(m.group(2))] = float(a.group(1))
for k in ('stance', 'bot'):
    nv = [new[k][s] for s in sorted(new[k])]; allv = np.array(OLD[k] + nv); n = len(allv)
    print(f'== {k}: new splits {sorted(new[k])} -> ' + ' '.join(f'{x:.2f}' for x in nv))
    if nv: print(f'   new splits only: mean {np.mean(nv):.2f} ({np.mean(nv) - PUB[k]:+.2f} vs published {PUB[k]})')
    p = stats.ttest_1samp(allv, PUB[k]).pvalue if n > 1 else float('nan')
    tag = 'PRE-REGISTERED 10 splits' if n == 10 else f'REDUCED ({n} splits, not the registered 10; no significance claim)'
    print(f'   all {n} splits: mean {allv.mean():.2f} sd {allv.std(ddof=1):.2f} ({allv.mean() - PUB[k]:+.2f})  one-sample t p={p:.4f}  [{tag}]'
          + (f'  -> {"SIGNIFICANT" if p < 0.05 else "NOT significant"}' if n == 10 else ''))
