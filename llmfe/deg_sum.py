"""G29 (stack2.py ADDENDUM 31): accuracy by node degree from SAVEP files. Descriptive, hypothesis H6/H6b.
Usage: python deg_sum.py [savep_dir]   (default ~/doan_work/g29_savep)"""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph
SP = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/doan_work/g29_savep')
BINS = [(0, 1, '0-1'), (2, 5, '2-5'), (6, 20, '6-20'), (21, 10**9, '>20')]
COLS = [('NOTEXT', 'OURS-ABL-NOTEXT+FB'), ('LM', 'OURS-ABL-LM+FB'), ('LMFT', 'OURS-ABL-LMFT+FB'), ('LMFTG', 'OURS-ABL-LMFTG+FB'),
        ('E1 bge', 'E1 GCN[bge]'), ('E16 LLM', 'E16 FT-LLM')]
MINN = 100
res = {}
for ds in ('instagram', 'reddit', 'cora', 'citeseer'):
    fs = sorted(glob.glob(f'{SP}/{ds}_1_s*.npz'))
    if not fs: continue
    G = graph(ds)[0]; deg = np.asarray(G['deg']).ravel()
    acc = {}   # (bin, col) -> list over seeds
    for f in fs:
        z = np.load(f, allow_pickle=True); names = list(z['names']); P = z['P']; y = z['y']; te = z['te']
        for lo, hi, bn in BINS:
            m = te[(deg[te] >= lo) & (deg[te] <= hi)]
            for cn, key in COLS:
                acc.setdefault((bn, cn), []).append((P[names.index(key)][m].argmax(1) == y[m]).mean() * 100 if len(m) else np.nan)
            acc.setdefault((bn, 'n'), []).append(len(m))
    a = {k: np.mean(v) for k, v in acc.items()}
    print(f'== {ds} ({len(fs)} seeds), test nodes by degree')
    print(f'{"bin":>6} {"n":>6} ' + ' '.join(f'{c:>8}' for c, _ in COLS) + f' {"LM-NOTX":>8} {"LMFT-LM":>8} {"G-LMFT":>8}')
    for _, _, bn in BINS:
        n = int(a[(bn, 'n')]); g = lambda c: a[(bn, c)]
        print(f'{bn:>6} {n:>6} ' + ' '.join(f'{g(c):8.2f}' for c, _ in COLS)
              + f' {g("LM") - g("NOTEXT"):+8.2f} {g("LMFT") - g("LM"):+8.2f} {g("LMFTG") - g("LMFT"):+8.2f}' + ('  (unreliable, n<100)' if n < MINN else ''))
    rel = [bn for _, _, bn in BINS if a[(bn, 'n')] >= MINN]; res[ds] = (a, rel)
    print()
for h, (c1, c0) in (('H6  LM-NOTEXT', ('LM', 'NOTEXT')), ('H6b LMFT-LM', ('LMFT', 'LM'))):
    out = []
    for ds in ('instagram', 'reddit'):
        if ds not in res: out.append(None); continue
        a, rel = res[ds]; lo, hi = rel[0], rel[-1]
        gl, gh = a[(lo, c1)] - a[(lo, c0)], a[(hi, c1)] - a[(hi, c0)]; out.append(bool(gl > gh))
        print(f'{h} {ds}: bin {lo} {gl:+.2f} vs bin {hi} {gh:+.2f} -> {"low > high" if gl > gh else "not"}')
    print(f'{h}: {"HOLDS" if all(o is True for o in out) else ("INCOMPLETE" if None in out else "DOES NOT HOLD")} on both social datasets')
