"""G21 (DOAN-4): FeatProp (Wu et al. 2019) label selection for stack2 / repro_official SELIDX, same budget as LOWLAB.
KMeans(B, seed 0) on row-normalised Ahat^2 Z over the train pool (Z, Ahat exactly as in fl_idx.py), node nearest each
centroid. If two centroids share a nearest node, the set is topped up with the next-nearest unused node of the
emptiest cluster so |S| = B exactly.  Usage: fp_idx.py <ds> <frac> <out.npy>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph
from al_select import nrm, rn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
ds, frac, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
G, y, tr, va, te = graph(ds); Ah = rn(G['A']); tr = np.sort(tr)
B = len(train_test_split(tr, train_size=frac, stratify=y[tr], random_state=0)[0])
F0 = G['T'] if G['P'] is None or G['P'].shape[1] == 0 else np.c_[G['T'], StandardScaler().fit_transform(G['P'])]
F0 = StandardScaler().fit_transform(F0); Z0 = PCA(min(128, F0.shape[1]), random_state=0).fit_transform(F0)
Z = nrm(Z0[:, :64]); X2 = nrm(Ah @ (Ah @ Z))
d = KMeans(B, n_init=1, random_state=0).fit(X2[tr]).transform(X2[tr])
S = list(dict.fromkeys(d.argmin(0).tolist()))
for c in np.argsort(-d.min(0)):
    if len(S) >= B: break
    for j in np.argsort(d[:, c]):
        if j not in S: S.append(int(j)); break
S = np.sort(tr[np.array(S[:B])]); np.save(out, S)
print(ds, frac, 'B =', B, '|S| =', len(S), 'class counts', np.bincount(y[S], minlength=int(y.max()) + 1))
