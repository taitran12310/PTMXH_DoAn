"""G26 summary (stack2.py ADDENDUM 28/28a): parse a g26 log (default ~/doan_work/g26_ft_1.5b.txt); arms LM / LMRND / LMFT / LLM / LLMFT and criterion C3."""
import os, re, numpy as np
import sys
t = open(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/doan_work/g26_ft_1.5b.txt')).read(); R = {}; A = ('NOTEXT', 'LM', 'LMRND', 'LMFT', 'LLM', 'LLMFT')
for blk in t.split('\n== ')[1:]:
    ds = blk.split()[0]
    for an in A:
        m = re.search(rf'OURS-ABL-{an}\+FB +acc= *([0-9.]+)', blk)
        if m: R.setdefault(ds, {})[an] = float(m.group(1))
    e = re.findall(r'E16 FT-LLM +acc= *([0-9.]+)', blk)
    if e: R.setdefault(ds, {})['E16'] = float(np.mean([float(x) for x in e]))
g = lambda v, a: v.get(a, float('nan'))
print(f'{"dataset":12s}' + ''.join(f'{a:>8s}' for a in A + ('E16',)) + f'{"FT-LM":>8s}{"FT-RND":>8s}{"LLMFT-LLM":>10s}')
for ds, v in R.items():
    print(f'{ds:12s}' + ''.join(f'{g(v, a):8.2f}' for a in A + ('E16',)) + f'{g(v, "LMFT") - g(v, "LM"):+8.2f}{g(v, "LMFT") - g(v, "LMRND"):+8.2f}{g(v, "LLMFT") - g(v, "LLM"):+10.2f}')
d1 = [v['LMFT'] - v['LM'] for v in R.values() if 'LMFT' in v and 'LM' in v]; d2 = [v['LMFT'] - v['LMRND'] for v in R.values() if 'LMFT' in v and 'LMRND' in v]
if d1:
    ok = len(d1) == 4 and len(d2) == 4 and np.mean(d1) >= .3 and np.mean(d2) >= .3 and min(d1) > -.5
    print(f'C3 (n={len(d1)}): mean LMFT-LM {np.mean(d1):+.2f}, mean LMFT-LMRND {np.mean(d2):+.2f}, min LMFT-LM {min(d1):+.2f} -> '
          f'{"PASS" if ok else ("FAIL" if len(d1) == 4 else "incomplete")}')
