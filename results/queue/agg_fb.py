import os,re,collections,numpy as np
cur=None; R=collections.defaultdict(dict)
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'logs', 'fair_fb.txt')):
    m=re.match(r'### (\S+)',l)
    if m: cur=m.group(1); continue
    m=re.match(r'\s+(E\d .*?|OURS-FAIR stacking \(train-only\)|OURS-FAIR\+FB)\s+acc=\s*([\d.]+)',l)
    if m and cur and '(full train)' not in m.group(1): R[cur][m.group(1).strip()]=float(m.group(2))
grp=lambda k: re.sub(r'(_s\d|_off\d|_off)$','',k)
G=collections.defaultdict(list)
for k in R:
    if 'OURS-FAIR+FB' in R[k]: G[grp(k)].append(k)
for g,ks in G.items():
    ex={n:np.mean([R[k][n] for k in ks]) for n in R[ks[0]] if n[0]=='E'}; bn=max(ex,key=ex.get)
    o=np.mean([R[k]['OURS-FAIR stacking (train-only)'] for k in ks]); f=np.mean([R[k]['OURS-FAIR+FB'] for k in ks])
    print(f'{g:14s} n={len(ks)} stack={o:.2f} FB={f:.2f} best={bn} {ex[bn]:.2f} FB-best={f-ex[bn]:+.2f}')
