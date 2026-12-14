"""G25 summary (stack2.py ADDENDUM 27): parse ~/doan_work/g25_abl.txt, print arms NOTEXT / LM / LLM and criteria C1, C2."""
import os, re, numpy as np
t = open(os.path.expanduser('~/doan_work/g25_abl.txt')).read(); R = {}
for blk in t.split('\n== ')[1:]:
    ds = blk.split()[0]
    for an in ('NOTEXT', 'LM', 'LLM'):
        m = re.search(rf'OURS-ABL-{an}\+FB +acc= *([0-9.]+)', blk)
        if m: R.setdefault(ds, {})[an] = float(m.group(1))
tw = [R.pop(k) for k in sorted(list(R)) if k.startswith('twiusd')]
if tw: R['twiusd(mean %d splits)' % len(tw)] = {a: float(np.mean([x[a] for x in tw])) for a in ('NOTEXT', 'LM')}
print(f'{"dataset":26s} {"NOTEXT":>7s} {"LM":>7s} {"LLM":>7s} {"LM-NT":>7s} {"LLM-LM":>7s}')
for ds, v in R.items():
    g = lambda a: v.get(a, float('nan'))
    print(f'{ds:26s} {g("NOTEXT"):7.2f} {g("LM"):7.2f} {g("LLM"):7.2f} {g("LM") - g("NOTEXT"):+7.2f} {g("LLM") - g("LM"):+7.2f}')
d1 = [v['LM'] - v['NOTEXT'] for v in R.values() if 'LM' in v and 'NOTEXT' in v]
d2 = {k: v['LLM'] - v['LM'] for k, v in R.items() if 'LLM' in v}
if d1: print(f'C1 (n={len(d1)}): mean LM-NOTEXT {np.mean(d1):+.2f}, positive {sum(x > 0 for x in d1)}/{len(d1)} -> '
             f'{"PASS" if len(d1) == 5 and np.mean(d1) >= 1.0 and sum(x > 0 for x in d1) >= 4 else "FAIL/incomplete"}')
if d2: print(f'C2 (n={len(d2)}): mean LLM-LM {np.mean(list(d2.values())):+.2f}, min {min(d2.values()):+.2f} -> '
             f'{"PASS" if len(d2) == 4 and np.mean(list(d2.values())) >= .3 and min(d2.values()) > -.5 else "FAIL/incomplete"}')
