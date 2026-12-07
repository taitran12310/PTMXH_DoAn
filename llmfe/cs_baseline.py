"""G33c (stack2.py ADDENDUM 35, written BEFORE this run): Correct & Smooth baseline on a val-tuned MLP[text, S].
Usage: cs_baseline.py <ds or prefix> [splits e.g. 0-4 or -] [seeds]"""
import sys, os, itertools, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph, roles, library
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
torch.set_num_threads(int(os.environ.get("NTH", 3)))
pre = sys.argv[1]; sa = sys.argv[2] if len(sys.argv) > 2 else '-'; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
DSS = [pre] if sa == '-' else [f'{pre}_s{s}' for s in range(int(sa.split('-')[0]), int(sa.split('-')[1]) + 1)]
def mlp_run(X, y, tr, va, dp, lr, sd, K):
    torch.manual_seed(sd); np.random.seed(sd)
    m = nn.Sequential(nn.Dropout(dp), nn.Linear(X.shape[1], 128), nn.ELU(), nn.Dropout(dp), nn.Linear(128, K))
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=5e-4); best, bp, wait = -1, None, 0
    for ep in range(400):
        m.train(); opt.zero_grad(); F.cross_entropy(m(X)[tr], y[tr]).backward(); opt.step(); m.eval()
        with torch.no_grad(): p = F.softmax(m(X), 1)
        v = (p[va].argmax(1) == y[va]).float().mean().item()
        if v > best: best, bp, wait = v, p.numpy().astype(np.float64), 0
        else:
            wait += 1
            if wait >= 50: break
    return best, bp
def cs(P0, Y, tr, Dn, a1, a2, it=50):
    E = np.zeros_like(P0); E[tr] = Y[tr] - P0[tr]; Ec = E.copy()
    for _ in range(it): Ec = a1 * (Dn @ Ec) + (1 - a1) * E
    sc = np.abs(E[tr]).sum(1).mean(); nrm = np.abs(Ec).sum(1, keepdims=True); Ec = np.where(nrm > 0, Ec * sc / np.maximum(nrm, 1e-12), 0)  # autoscale
    H = P0 + Ec; H[tr] = Y[tr]; Hc = H.copy()
    for _ in range(it): Hc = a2 * (Dn @ Hc) + (1 - a2) * H
    return Hc
out = []
for ds in DSS:
    G, y, tr, va, te = graph(ds); N = G['N']; K = int(y.max()) + 1
    S = np.c_[roles(G), np.sign(library(G)) * np.log1p(np.abs(library(G)))]
    if G['P'] is not None and G['P'].shape[1]: S = np.c_[S, G['P']]
    X = np.c_[G['T'], S]; X = torch.tensor(StandardScaler().fit(X[tr]).transform(X), dtype=torch.float32)
    Dn = sp.diags(1 / np.maximum(G['deg'], 1)) @ G['A']; Y = np.zeros((N, K)); Y[tr, y[tr]] = 1; yt = torch.tensor(y)
    trt, vat = torch.tensor(tr), torch.tensor(va); res = []
    for sd in range(NS):
        v, P0, cfg = max(((*mlp_run(X, yt, trt, vat, dp, lr, sd, K), (dp, lr)) for dp, lr in itertools.product((.3, .5), (1e-2, 3e-3))), key=lambda t: t[0])
        cands = [((cs(P0, Y, tr, Dn, a1, a2)[va].argmax(1) == y[va]).mean(), a1, a2) for a1 in (.5, .8, .9) for a2 in (.5, .8, .9)]
        bv, a1, a2 = max(cands, key=lambda t: t[0]); H = cs(P0, Y, tr, Dn, a1, a2)
        am = 100 * (P0[te].argmax(1) == y[te]).mean(); ac = 100 * (H[te].argmax(1) == y[te]).mean(); fc = 100 * f1_score(y[te], H[te].argmax(1), average='macro')
        res.append((am, ac, fc)); print(f'  {ds} seed {sd}: MLP {am:.2f} (val {100*v:.2f}, {cfg}) -> C&S {ac:.2f} F1 {fc:.2f} (val {100*bv:.2f}, a1 {a1} a2 {a2})', flush=True)
    r = np.mean(res, 0); out.append(r); print(f'== {ds}: MLP {r[0]:.2f}  C&S {r[1]:.2f}  F1 {r[2]:.2f}', flush=True)
if len(out) > 1: print(f'== SUMMARY {pre}: MLP {np.mean([o[0] for o in out]):.2f}  C&S {np.mean([o[1] for o in out]):.2f}  per split ' + ' '.join(f'{o[1]:.2f}' for o in out))
