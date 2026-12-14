"""PROTO pilot (PRE-REGISTERED, written before any run): compress LLM representations into class-prototype similarities
over (LLM layer x graph hop), then fuse them with low-dimensional structural and label signals.
Motivation (pilots 28/11): concatenating a 384-3584 d LLM embedding with 5-20 d structural / label features lets the text
block dominate (SAGE[concat] 67.7 vs MLP 70.0 on Reddit) and overfits small train sets (Instagram: 1,160 train nodes).
PROTO features: for each embedding source E_l (bge + mean-pooled hidden states of several LLM layers) and hop h in {0,1,2}
(row-normalised adjacency Dn^h E_l), for each class c: cos(Dn^h E_l(v), mu_{l,h,c}) - mean_c (centred), mu = class mean of
TRAIN nodes. Leakage control: train nodes get prototypes computed without their own fold (5 folds); val/test use all train.
-> L x 3 x K features (e.g. 13 x 3 x 2 = 78 for Instagram) instead of thousands of dims.
Models (3 seeds): MLP[text, S, Lab] (best simple baseline of the previous pilot) | HGB[S, Lab] | HGB[PROTO, S, Lab] (ours) |
MLP[PROTO, S, Lab] (ours) ; S = R5 + structural library, Lab = labelled-neighbour fractions (1,2 hops, fold-masked).
FAIRNESS (added before re-run): the baseline MLP[text,S,Lab] is the best-on-val of 4 recipes (text scaled or raw x 2 dropout/lr).
PRE-REGISTERED criterion: best of ours > MLP[text, S, Lab] on both Instagram and Reddit by > +0.3 acc (mean of 3 seeds);
reported against GLBench best (67.62 / 67.19) and our stacking (67.38 / 71.22).
Usage: protofeat.py <dataset> <comma list of LLM layer caches or -> [seeds]"""
import sys, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph, roles, library, D, GLBD
from llmfe3 import masks_for, lab_std
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import f1_score
torch.set_num_threads(6)
ds = sys.argv[1]; caches = [c for c in sys.argv[2].split(',') if c != '-']; SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
G, y, tr, va, te = graph(ds); N = G['N']; K = int(y.max()) + 1
Y = np.zeros((N, K), np.float32); Y[tr, y[tr]] = 1; G['Y'] = Y; ms = masks_for(N, tr)
Dn = sp.diags(1 / np.maximum(G['deg'], 1)) @ G['A']
srcs = [('text', G['T'])]
for c in caches:
    q = torch.load(f'{GLBD}/{c}' if os.path.exists(f'{GLBD}/{c}') else f'{D}/{c}', weights_only=True).float().numpy()
    for l in range(q.shape[0]): srcs.append((f'{c.split("_")[1]}L{l}', q[l]))
nrm = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
def proto(E):
    out = []; Eh = nrm(E - E[tr].mean(0))
    for h in range(3):
        Z = nrm(Eh); f = np.zeros((N, K), np.float32)
        for vis, rows in ms:
            idx = tr[vis[tr] > 0]; mu = nrm(np.stack([Z[idx][y[idx] == c].mean(0) for c in range(K)]))
            s = Z[rows] @ mu.T; f[rows] = s - s.mean(1, keepdims=True)
        out.append(f); Eh = Dn @ Eh
    return np.concatenate(out, 1)
PR = np.concatenate([proto(E) for _, E in srcs], 1)
S = np.c_[roles(G), np.sign(library(G)) * np.log1p(np.abs(library(G)))]; LB = lab_std(G, ms)
if G['P'] is not None: S = np.c_[S, G['P']]
print(f'== {ds} sources={len(srcs)} PROTO dims={PR.shape[1]}', flush=True)

def mlp(Xf, sd, epochs=300, raw=0, dp=.5, lr=3e-3, ret_val=False):
    """raw = number of leading columns (the text embedding) left unscaled (L2-normalised as given)."""
    torch.manual_seed(sd); Xs = np.c_[Xf[:, :raw], StandardScaler().fit_transform(Xf[:, raw:])] if raw else StandardScaler().fit_transform(Xf)
    X = torch.tensor(Xs.astype(np.float32)); yt = torch.tensor(y)
    f = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(dp), nn.Linear(128, K)); opt = torch.optim.Adam(f.parameters(), lr, weight_decay=5e-4); best, res = -1, None
    for ep in range(epochs):
        f.train(); loss = F.cross_entropy(f(X)[tr], yt[tr]); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 4:
            f.eval()
            with torch.no_grad(): p = f(X).argmax(1).numpy()
            v = (p[va] == y[va]).mean()
            if v > best: best, res = v, p
    return (res, best) if ret_val else res
def mlp_tuned(Xf, sd, raw):
    """baseline given every chance (added before the fairness re-run): 4 recipes, the one with best val acc is reported."""
    c = [mlp(Xf, sd, raw=r, dp=d, lr=l, ret_val=True) for r in (0, raw) for d, l in ((.5, 3e-3), (.3, 5e-3))]
    return max(c, key=lambda t: t[1])[0]
from torch_geometric.nn import GCNConv
EI = torch.tensor(np.array(G['A'].nonzero()), dtype=torch.long)
def gcn(Xf, sd, raw=0, dp=.5, ret_val=False, epochs=300):
    """2-layer GCN (added before the GCN re-run, GLBench's strongest baseline on Planetoid)."""
    torch.manual_seed(sd); Xs = Xf if raw >= Xf.shape[1] else (np.c_[Xf[:, :raw], StandardScaler().fit_transform(Xf[:, raw:])] if raw else StandardScaler().fit_transform(Xf))
    X = torch.tensor(Xs.astype(np.float32)); yt = torch.tensor(y); c1, c2 = GCNConv(X.shape[1], 64), GCNConv(64, K)
    opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), 1e-2, weight_decay=5e-4); best, res = -1, None
    for ep in range(epochs):
        o = c2(F.dropout(F.relu(c1(F.dropout(X, dp, True), EI)), dp, True), EI); loss = F.cross_entropy(o[tr], yt[tr]); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 4:
            with torch.no_grad(): p = c2(F.relu(c1(X, EI)), EI).argmax(1).numpy()
            v = (p[va] == y[va]).mean()
            if v > best: best, res = v, p
    return (res, best) if ret_val else res
def gcn_tuned(Xf, sd, raw):
    c = [gcn(Xf, sd, raw=r, dp=d, ret_val=True) for r in sorted({0, raw}) for d in (.5, .8)]
    return max(c, key=lambda t: t[1])[0]
def hgb(Xf, sd): return H(random_state=sd, max_iter=300, learning_rate=.05, early_stopping=False).fit(Xf[tr], y[tr]).predict(Xf)
dT = G['T'].shape[1]
V = {'GCN[text]': (lambda X_, s_: gcn_tuned(X_, s_, dT), G['T']), 'GCN[PROTO]': (lambda X_, s_: gcn_tuned(X_, s_, 0), PR), 'GCN[text+PROTO]': (lambda X_, s_: gcn_tuned(X_, s_, dT), np.c_[G['T'], PR]), 'GCN[text+PROTO+S+Lab]': (lambda X_, s_: gcn_tuned(X_, s_, dT), np.c_[G['T'], PR, S, LB]),  'MLP[text,S,Lab]': (lambda X_, s_: mlp_tuned(X_, s_, dT), np.c_[G['T'], S, LB]), 'HGB[S,Lab]': (hgb, np.c_[S, LB]), 'HGB[PROTO,S,Lab]': (hgb, np.c_[PR, S, LB]),
     'MLP[PROTO,S,Lab]': (mlp, np.c_[PR, S, LB]), 'MLP[PROTO,S,Lab] tuned': (lambda X_, s_: mlp_tuned(X_, s_, 0), np.c_[PR, S, LB]), 'HGB[PROTO only]': (hgb, PR)}
if len(srcs) > 1 and os.environ.get('CTRL', '1') == '1':  # information-matched controls (added before this re-run)
    from sklearn.decomposition import PCA
    ALL = np.concatenate([StandardScaler().fit_transform(E).astype(np.float32) for _, E in srcs], 1)
    PC = PCA(PR.shape[1], random_state=0).fit_transform(ALL)  # unsupervised, all nodes (transductive, no labels)
    PC = PC.astype(np.float32)
    V['MLP[all LLM layers,S,Lab]'] = (lambda X_, s_: mlp_tuned(X_, s_, 0), np.c_[ALL, S, LB])
    V['MLP[PCA-same-dim,S,Lab]'] = (lambda X_, s_: mlp_tuned(X_, s_, 0), np.c_[PC, S, LB])
r = {}
for k, (fn, Xf) in V.items():
    a = np.array([[(p[te] == y[te]).mean() * 100, f1_score(y[te], p[te], average='macro') * 100] for p in (fn(Xf, s) for s in range(SEEDS))])
    r[k] = a[:, 0].mean(); print(f'  {k:18s} acc={a[:, 0].mean():6.2f}±{a[:, 0].std():.2f}  macroF1={a[:, 1].mean():6.2f}', flush=True)
print(f'  DELTA best-ours vs MLP[text,S,Lab]: {max(r["HGB[PROTO,S,Lab]"], r["MLP[PROTO,S,Lab]"]) - r["MLP[text,S,Lab]"]:+.2f}', flush=True)
