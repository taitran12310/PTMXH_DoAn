"""Write facility-location label selections (same as al_select.py FL, coverage subsample seed 0) for stack2 SELIDX.
The budget equals the LOWLAB subset size, so FL and stratified-random use exactly the same number of labels.
Usage: fl_idx.py <ds> <frac> <out.npy>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph
from al_select import fl, nrm, rn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
ds, frac, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
G, y, tr, va, te = graph(ds); Ah = rn(G['A'])
B = len(train_test_split(np.sort(tr), train_size=frac, stratify=y[np.sort(tr)], random_state=0)[0])
F0 = G['T'] if G['P'] is None or G['P'].shape[1] == 0 else np.c_[G['T'], StandardScaler().fit_transform(G['P'])]
F0 = StandardScaler().fit_transform(F0); Z0 = PCA(min(128, F0.shape[1]), random_state=0).fit_transform(F0)
Z = nrm(Z0[:, :64]); XU = nrm(np.c_[Z, nrm(Ah @ Z), nrm(Ah @ (Ah @ Z))])
S = np.sort(fl(XU, tr, B, np.random.default_rng(0))); np.save(out, S)
print(ds, frac, 'B =', B, 'class counts', np.bincount(y[S], minlength=int(y.max()) + 1), 'train ratio', np.round(np.bincount(y[tr]) / len(tr), 2))
