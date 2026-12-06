"""G28 summary (stack2.py ADDENDUM 30): LLM probs as GNN features (E17). Reads ~/doan_work/g28_{1.5b,3b,7b}.txt."""
import os, re, numpy as np
TAGS = ('1.5b', '3b', '7b'); SOC = ('instagram', 'reddit'); R = {}
for tg in TAGS:
    f = os.path.expanduser(f'~/doan_work/g28_{tg}.txt')
    if not os.path.exists(f): continue
    for blk in open(f).read().split('\n== ')[1:]:
        ds = blk.split()[0]; v = R.setdefault(ds, {})
        for k in ('OURS-ABL-LM+FB', 'OURS-ABL-LMFT+FB', 'OURS-ABL-LMFTG+FB', 'OURS-ABL-LMFTGR+FB', 'OURS-ABL-LMG+FB', 'E1 GCN[bge]', 'E16 FT-LLM', 'E17 GCN[bge,LLM]', 'R17 GCN[bge,RND]'):
            m = re.search(re.escape(k) + r' +acc= *([0-9.]+)', blk)
            if m: v[(k, tg)] = float(m.group(1))
g = lambda d, k, t: R[d].get((k, t), float('nan'))
cols = [('E1 GCN[bge]', 'E1'), ('E17 GCN[bge,LLM]', 'E17'), ('OURS-ABL-LMFT+FB', 'LMFT'), ('OURS-ABL-LMFTG+FB', 'LMFTG'), ('OURS-ABL-LMFTGR+FB', 'LMFTGR'), ('OURS-ABL-LMG+FB', 'LMG')]
for t in TAGS:
    print(f'--- {t}'); print(f'{"dataset":11s}' + ''.join(f'{c:>9s}' for _, c in cols) + f'{"G-FT":>8s}{"G-GR":>8s}')
    for d in R: print(f'{d:11s}' + ''.join(f'{g(d, k, t):9.2f}' for k, _ in cols) + f'{g(d, "OURS-ABL-LMFTG+FB", t) - g(d, "OURS-ABL-LMFT+FB", t):+8.2f}{g(d, "OURS-ABL-LMFTG+FB", t) - g(d, "OURS-ABL-LMFTGR+FB", t):+8.2f}')
def crit(D, lab):
    done = [(d, t) for d in D for t in TAGS if not np.isnan(g(d, 'OURS-ABL-LMFTG+FB', t))] if all(d in R for d in D) else []
    if len(done) < len(D) * len(TAGS): print(f'{lab}: incomplete ({len(done)}/{len(D) * len(TAGS)})'); return
    a = np.mean([g(d, 'OURS-ABL-LMFTG+FB', t) - g(d, 'OURS-ABL-LMFT+FB', t) for d, t in done])
    b = np.mean([g(d, 'OURS-ABL-LMFTG+FB', t) - g(d, 'OURS-ABL-LMFTGR+FB', t) for d, t in done])
    per = {d: np.mean([g(d, 'OURS-ABL-LMFTG+FB', t) - g(d, 'OURS-ABL-LMFT+FB', t) for t in TAGS]) for d in D}
    ok = a >= .3 and b >= .3 and min(per.values()) > -.3
    print(f'{lab}: mean LMFTG-LMFT {a:+.2f}, mean LMFTG-LMFTGR {b:+.2f}, per dataset ' + ', '.join(f'{d} {v:+.2f}' for d, v in per.items()) + f' -> {"PASS" if ok else "FAIL"}')
crit(SOC, 'C5 (social: Instagram, Reddit; 3 sizes)')
crit(tuple(R), f'C5-all (reported only, {len(R)} datasets)')
