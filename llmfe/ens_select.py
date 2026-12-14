"""G11 (ADDENDUM 16 in stack2.py): Caruana ensemble selection on val over saved SAVEP predictions.
Usage: ens_select.py <npz> [<npz> ...]   prints per file: +FB test acc, ENS test acc, chosen members."""
import sys, collections, numpy as np
ROUNDS = 30
def acc(p, y, idx): return (p[idx].argmax(1) == y[idx]).mean() * 100
def nll(p, y, idx): return -np.log(np.clip(p[idx, y[idx]], 1e-9, 1)).mean()
for f in sys.argv[1:]:
    z = np.load(f); names = [str(n) for n in z['names']]; P = z['P'].astype(np.float64); y, va, te = z['y'], z['va'], z['te']
    stk = next(s for s in ('OURS-BRG stacking', 'OURS-REL stacking', 'OURS-FAIR stacking (train-only)') if s in names)
    fb = {'OURS-BRG stacking': 'OURS-BRG+FB', 'OURS-REL stacking': 'OURS-REL+FB'}.get(stk, 'OURS-FAIR+FB')
    cand = [i for i, n in enumerate(names) if n[0] == 'E' and '(full train)' not in n] + [names.index(stk)]
    s, cnt, pick = np.zeros_like(P[0]), 0, collections.Counter()
    for _ in range(ROUNDS):
        best = max(cand, key=lambda i: (acc((s + P[i]) / (cnt + 1), y, va), -nll((s + P[i]) / (cnt + 1), y, va)))
        s += P[best]; cnt += 1; pick[names[best].split()[0]] += 1
    E = s / cnt
    print(f'{f.split("/")[-1]:32s} FB {acc(P[names.index(fb)], y, te):6.2f}  ENS {acc(E, y, te):6.2f}  (val FB {acc(P[names.index(fb)], y, va):.2f} ENS {acc(E, y, va):.2f})  {dict(pick)}', flush=True)
