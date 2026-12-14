"""G27 summary (stack2.py ADDENDUM 29): LLM size scaling of the fine-tuned expert E16. Reads ~/doan_work/g26_ft_{1.5b,3b,7b}.txt."""
import os, re, numpy as np
TAGS = ('1.5b', '3b', '7b'); R = {}
for tg in TAGS:
    f = os.path.expanduser(f'~/doan_work/g26_ft_{tg}.txt')
    if not os.path.exists(f): continue
    for blk in open(f).read().split('\n== ')[1:]:
        ds = blk.split()[0]; v = R.setdefault(ds, {})
        for an in ('LMFT', 'LMRND'):
            m = re.search(rf'OURS-ABL-{an}\+FB +acc= *([0-9.]+)', blk)
            if m: v[(an, tg)] = float(m.group(1))
        e = re.findall(r'E16 FT-LLM +acc= *([0-9.]+)', blk)
        if e: v[('E16', tg)] = float(np.mean([float(x) for x in e]))
g = lambda v, k: v.get(k, float('nan'))
print(f'{"dataset":11s}' + ''.join(f'{"E16 " + t:>10s}' for t in TAGS) + ''.join(f'{"LMFT " + t:>11s}' for t in TAGS))
for ds, v in R.items(): print(f'{ds:11s}' + ''.join(f'{g(v, ("E16", t)):10.2f}' for t in TAGS) + ''.join(f'{g(v, ("LMFT", t)):11.2f}' for t in TAGS))
big = '7b' if any(('E16', '7b') in v for v in R.values()) else '3b'; lab = '' if big == '7b' else ' [reduced (3B)]'
D = [ds for ds, v in R.items() if ('E16', big) in v and ('E16', '1.5b') in v]
if D:
    da = [R[d][('E16', big)] - R[d][('E16', '1.5b')] for d in D]
    mono = [d for d in D if R[d].get(('E16', '1.5b'), 0) <= R[d].get(('E16', '3b'), 1e9) + .3 and R[d].get(('E16', '3b'), -1e9) <= R[d].get(('E16', '7b'), R[d].get(('E16', '3b'))) + .3]
    need = 3 if len(D) == 4 else 2
    print(f'C4a{lab} ({len(D)} datasets): mean E16 {big}-1.5b {np.mean(da):+.2f}, monotone(0.3) {len(mono)}/{len(D)} -> '
          f'{"PASS" if np.mean(da) >= 1.0 and len(mono) >= need and len(D) >= 3 else "FAIL"}')
    db = [R[d][('LMFT', big)] - R[d][('LMFT', '1.5b')] for d in D if ('LMFT', big) in R[d]]
    dr = [R[d][('LMFT', big)] - R[d][('LMRND', big)] for d in D if ('LMRND', big) in R[d]]
    if db: print(f'C4b{lab}: mean LMFT {big}-1.5b {np.mean(db):+.2f}, mean LMFT {big}-LMRND {np.mean(dr):+.2f} -> '
                 f'{"PASS" if np.mean(db) >= .3 and np.mean(dr) >= .3 and len(D) >= 3 else "FAIL"}')
# ADDENDUM 29b: decision rule for running 7B (needs 1.5b and 3b on all 4 datasets)
D3 = [ds for ds, v in R.items() if ('E16', '3b') in v and ('E16', '1.5b') in v and ('LMFT', '3b') in v and ('LMFT', '1.5b') in v]
if len(D3) == 4:
    d1 = np.mean([R[d][('E16', '3b')] - R[d][('E16', '1.5b')] for d in D3]); d2 = np.mean([R[d][('LMFT', '3b')] - R[d][('LMFT', '1.5b')] for d in D3])
    print(f'7B rule (ADD. 29b): D1 mean E16 3b-1.5b {d1:+.2f} (>= +0.5), D2 mean LMFT 3b-1.5b {d2:+.2f} (> 0) -> '
          f'{"RUN 7B" if d1 >= .5 and d2 > 0 else "STOP at 3B"}')
elif D3: print(f'7B rule (ADD. 29b): incomplete ({len(D3)}/4 datasets with 1.5b and 3b)')
