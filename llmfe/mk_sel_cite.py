"""G20 (DOAN-4): label-budget selections for Cora / Citeseer (GLBench split: 140/120 train, 500 val, rest test).
The official train set is too small to select from, so (as in the label-selection literature) the pool is built from
non-val nodes: for resplit r, the non-val nodes are shuffled (seed r) and halved -> pool / new test. Val is unchanged.
Arms (all of exactly B nodes, all inside the pool):  RAND = class-stratified random (seed r, uses labels: conservative),
FP = FeatProp (KMeans(B) on Ahat^2 Z, node nearest each centroid, seed r), FL = facility location (al_select.fl).
B = 5 and 20 labels per class (Cora 35 / 140, Citeseer 30 / 120).
Usage: mk_sel_cite.py <ds> <outdir>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph
from al_select import fl, nrm, rn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
ds, out = sys.argv[1], sys.argv[2]
G, y, tr, va, te = graph(ds); N = G['N']; K = int(y.max()) + 1; Ah = rn(G['A'])
F0 = StandardScaler().fit_transform(G['T']); Z0 = PCA(min(128, F0.shape[1]), random_state=0).fit_transform(F0)
Z = nrm(Z0[:, :64]); XU = nrm(np.c_[Z, nrm(Ah @ Z), nrm(Ah @ (Ah @ Z))]); X2 = nrm(Ah @ (Ah @ Z))
nv = np.setdiff1d(np.arange(N), va)
for r in range(3):
    p = np.random.default_rng(r).permutation(nv); pool, test = np.sort(p[:len(p) // 2]), np.sort(p[len(p) // 2:])
    np.save(f'{out}/{ds}_r{r}_te.npy', test)
    for per in (5, 20):
        B = per * K
        S = {'rand': np.sort(train_test_split(pool, train_size=B, stratify=y[pool], random_state=r)[0]),
             'fl': np.sort(fl(XU, pool, B, np.random.default_rng(r)))}
        d = KMeans(B, n_init=1, random_state=r).fit(X2[pool]).transform(X2[pool]); S['fp'] = np.unique(pool[d.argmin(0)])
        for k, v in S.items():
            np.save(f'{out}/{ds}_r{r}_{per}_{k}.npy', v); print(ds, r, per, k, len(v), np.bincount(y[v], minlength=K), flush=True)
