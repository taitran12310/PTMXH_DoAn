"""Direction B / Hướng 2 (DOAN-4): which few nodes to label on social graphs (label-budget selection), pilot.

PRE-REGISTRATION (written 01/12/2026 BEFORE any run of this file):
Setting: pool = official train set; a selector picks B nodes WITHOUT seeing labels (except SRAND); only those B labels are
used. B in {20, 50, 100}. Val is NOT used (true low-budget regime). Test = official test set.
Node features Z0 = PCA-128 of standardised [text/official feature, profile props]. Union graph Ahat = row-normalised A.
Selectors:
  RAND  : uniform random from pool (10 seeds).        SRAND: class-stratified random (uses labels; reference only, 10 seeds).
  DEG   : top degree.                                  PR   : top PageRank.
  FP    : FeatProp (Wu et al. 2019): KMeans(B) on Ahat^2 Z (Z = PCA-64), node nearest each centroid (5 seeds).
  FL    : greedy facility location, sim = relu(cos) on X = [Z, Ahat Z, Ahat^2 Z] (row-normalised), coverage measured over
          all N nodes (random 6000 subsample if N > 6000).
  OURS  : FL with relation-aware X: for MGTAB X concatenates [Ahat_r Z, Ahat_r^2 Z] over the 7 relations (+ Z); for
          single-relation sets OURS == FL (reported once).
Evaluator (same for every selector): logistic regression (C=1, lbfgs) on standardised SGC features [Z0, Ahat Z0, Ahat^2 Z0];
also label propagation (alpha .9, 10 it) reported separately. Metric: test accuracy (and macro-F1). A class absent from the B labels is simply never predicted (counted as missing-class).
Datasets: mgtab_stance_off1, mgtab_bot_off1, cresci15_off, reddit, instagram, botsim_s0, twiusd_biden_s0.
Success criteria (mean over the 7 datasets and 3 budgets, LR evaluator):
  S1: best non-oracle selector beats RAND by >= +2.0 (selection matters at all on these graphs).
  S2: OURS beats max(FP, FL-on-union for MGTAB, DEG, PR) by >= +0.5 averaged over the MGTAB sets (relation-awareness matters).
  S3 (needed for a contribution): S1 and S2 hold, then confirm with stack2 (SELIDX) on >= 2 sets: gain over RAND >= +1.0.
If S1 fails, label selection is not a lever on these social benchmarks and Hướng 2 is reported as not working.
POST-HOC robustness (added after the first run, NOT pre-registered): FLSEEDS=n repeats FL/OURS over n coverage
subsamples (only matters for N > 6000, i.e. MGTAB and Reddit).
Usage: al_select.py <ds> [ds ...]   (env MGTABDIR)"""
import sys, os, time, numpy as np, scipy.sparse as sp, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score
BUD = (20, 50, 100)
nrm = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
rn = lambda A: (sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A).tocsr()
def fl(X, pool, B, rng):
    ev = np.arange(len(X)) if len(X) <= 6000 else rng.choice(len(X), 6000, replace=False)
    S = np.maximum(X[pool] @ X[ev].T, 0).astype(np.float32); cur = np.zeros(len(ev), np.float32); sel = []
    for _ in range(B):
        g = np.maximum(S - cur, 0).sum(1); g[sel] = -1; j = int(g.argmax()); sel.append(j); cur = np.maximum(cur, S[j])
    return pool[np.array(sel)]
def run(ds):
    t0 = time.time(); G, y, tr, va, te = graph(ds); N = G['N']; K = int(y.max()) + 1; A = G['A']; Ah = rn(A)
    F0 = G['T'] if G['P'] is None or G['P'].shape[1] == 0 else np.c_[G['T'], StandardScaler().fit_transform(G['P'])]
    F0 = StandardScaler().fit_transform(F0); Z0 = PCA(min(128, F0.shape[1]), random_state=0).fit_transform(F0)
    XE = StandardScaler().fit_transform(np.c_[Z0, Ah @ Z0, Ah @ (Ah @ Z0)])
    Z = nrm(Z0[:, :64]); XU = nrm(np.c_[Z, nrm(Ah @ Z), nrm(Ah @ (Ah @ Z))])
    RA = None
    if ds.startswith('mgtab'):
        d = os.environ['MGTABDIR']; ei = torch.load(f'{d}/edge_index.pt').numpy(); et = torch.load(f'{d}/edge_type.pt').numpy(); RA = []
        for r in range(int(et.max()) + 1):
            e = ei[:, (et == r) & (ei[0] != ei[1])]; Ar = sp.csr_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(N, N)); RA.append(rn(((Ar + Ar.T) > 0).astype(np.float64)))
        XR = nrm(np.c_[tuple([Z] + [nrm(M) for Ar in RA for M in (Ar @ Z, Ar @ (Ar @ Z))])])
    deg = G['deg']; pr = np.ones(N) / N
    for _ in range(30): pr = .15 / N + .85 * (Ah.T @ pr)
    Yoh = np.eye(K)
    def evaluate(S):
        S = np.asarray(S)
        p = np.full(len(te), y[S][0]) if len(np.unique(y[S])) == 1 else LogisticRegression(C=1, max_iter=2000).fit(XE[S], y[S]).predict(XE[te])
        Yl = np.zeros((N, K)); Yl[S] = Yoh[y[S]]; F = Yl.copy()
        for _ in range(10): F = .9 * (Ah @ F) + .1 * Yl
        return (p == y[te]).mean() * 100, f1_score(y[te], p, average='macro') * 100, (F[te].argmax(1) == y[te]).mean() * 100
    res = {}
    for B in BUD:
        sel = {}
        sel['RAND'] = [np.random.default_rng(s).choice(tr, B, replace=False) for s in range(10)]
        sel['SRAND'] = []
        for s in range(10):
            rng = np.random.default_rng(s); q = np.bincount(y[tr], minlength=K) / len(tr); n = np.maximum(1, np.round(q * B)).astype(int)
            sel['SRAND'].append(np.concatenate([rng.choice(tr[y[tr] == c], n[c], replace=False) for c in range(K)]))
        sel['DEG'] = [tr[np.argsort(-deg[tr])[:B]]]; sel['PR'] = [tr[np.argsort(-pr[tr])[:B]]]
        X2 = nrm(Ah @ (Ah @ Z)); sel['FP'] = []
        for s in range(5):
            d = KMeans(B, n_init=1, random_state=s).fit(X2[tr]).transform(X2[tr]); sel['FP'].append(np.unique(tr[d.argmin(0)]))
        NFL = int(os.environ.get('FLSEEDS', 1)); sel['FL'] = [fl(XU, tr, B, np.random.default_rng(s)) for s in range(NFL)]
        if RA is not None: sel['OURS'] = [fl(XR, tr, B, np.random.default_rng(s)) for s in range(NFL)]
        for k, L in sel.items():
            r = np.array([evaluate(S) for S in L]); miss = sum(len(np.unique(y[S])) < K for S in L)
            res[(B, k)] = tuple(r.mean(0)) + (miss, len(r))
            a = res[(B, k)]; print(f'{ds:18s} B={B:3d} {k:6s} LR acc {a[0]:6.2f} F1 {a[1]:6.2f} | LP acc {a[2]:6.2f} | missing-class {miss}/{len(r)}', flush=True)
    print(f'  {ds} done {time.time()-t0:.0f}s', flush=True)
    return res
if __name__ == '__main__':
    for ds in sys.argv[1:]: run(ds)
