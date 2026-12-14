"""MC-GNN pilot (PRE-REGISTERED, written before any run): signal-decoupled multi-channel LLM-GNN trained end-to-end.
GAP / diagnosis: LLM-as-enhancer methods feed ONE GNN with [LLM text embedding (384-768 d) || few structural / label
features (5-20 d)]. On social graphs the low-dimensional signals carry much of the label (Reddit: 5 role stats alone 67.8 >
every GLBench method) but are drowned by the text block and mixed by neighbour averaging ("dimensional dominance").
Evidence: SAGE[X,R5,Lib] 66.9 on Reddit vs 71.2 for separate experts combined afterwards (stacking).
MC-GNN: channels  T = 2-layer SAGE on LLM text emb (+P) | S = MLP on structural features [R5, Lib] | L = MLP on standard
label features (labelled-neighbour fractions 1/2 hops, 5-fold masked, train labels only) | P = MLP on profile props (if any).
Fusion: logits = sum_c a_c(x) * logits_c with a node-wise softmax gate a(x) = softmax(W [R5, Lib]) (structure decides
whom to trust); loss = CE(fused) + lambda * mean_c CE(logits_c) (deep supervision keeps every channel alive), lambda=.5;
channel dropout p=.2 during training (a whole channel zeroed) so the gate cannot collapse on the text channel.
Baselines (same features, same splits, 3 seeds): SAGE[X] | SAGE[X, R5, Lib, Lab] (concatenation = enhancer practice)
| MLP[all] . Early stopping on val acc.
PRE-REGISTERED criterion: MC-GNN > SAGE[X,R5,Lib,Lab] on >= 4 of 5 datasets and never < -0.3 (acc, mean of 3 seeds).
Reported for context: GLBench best Reddit 67.19 / Instagram 67.62; MGTAB-paper RGT 92.1 / 87.8 / 98.6 (different protocol).
Usage: mcgnn.py <dataset> [seeds] [out]"""
import sys, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph, roles, library
from llmfe3 import masks_for, lab_std
from torch_geometric.nn import SAGEConv
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(6)
ds = sys.argv[1]; SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
G, y, tr, va, te = graph(ds); N = G['N']; K = int(y.max()) + 1
Y = np.zeros((N, K), np.float32); Y[tr, y[tr]] = 1; G['Y'] = Y
sl = lambda M: np.sign(M) * np.log1p(np.abs(M)); st = lambda M: torch.tensor(StandardScaler().fit_transform(M).astype(np.float32))
XT = torch.tensor(G['T'].astype(np.float32)); S = st(np.c_[roles(G), sl(library(G))]); L = st(lab_std(G, masks_for(N, tr))); P = st(G['P']) if G['P'] is not None else None
ei = torch.tensor(np.array(G['A'].nonzero()), dtype=torch.long); yt = torch.tensor(y)

def mlp(i, o, h=64): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Dropout(.3), nn.Linear(h, o))

class MC(nn.Module):
    def __init__(s):
        super().__init__(); s.t1, s.t2 = SAGEConv(XT.shape[1], 128), SAGEConv(128, K); s.s = mlp(S.shape[1], K); s.l = mlp(L.shape[1], K)
        s.p = mlp(P.shape[1], K) if P is not None else None; s.nc = 3 + (P is not None); s.g = nn.Linear(S.shape[1], s.nc)
    def forward(s, train):
        zt = s.t2(F.dropout(F.relu(s.t1(F.dropout(XT, .2, train), ei)), .5, train), ei)
        Z = [zt, s.s(S), s.l(L)] + ([s.p(P)] if s.p is not None else []); Z = torch.stack(Z, 1)  # N x C x K
        a = torch.softmax(s.g(S), 1)
        if train: a = a * (torch.rand(N, s.nc) > .2).float(); a = a / (a.sum(1, keepdim=True) + 1e-9)
        return (a.unsqueeze(2) * Z).sum(1), Z

class Sage(nn.Module):
    def __init__(s, X):
        super().__init__(); s.X = X; s.c1, s.c2 = SAGEConv(X.shape[1], 128), SAGEConv(128, K)
    def forward(s, train): return s.c2(F.dropout(F.relu(s.c1(s.X, ei)), .5, train), ei), None

class Mlp(nn.Module):
    def __init__(s, X): super().__init__(); s.X = X; s.f = mlp(X.shape[1], K, 128)
    def forward(s, train): return s.f(s.X), None

def fit(m, sd, lam=.5, epochs=300):
    opt = torch.optim.Adam(m.parameters(), 5e-3, weight_decay=5e-4); best, res = -1, None
    for ep in range(epochs):
        m.train(); o, Z = m(True); loss = F.cross_entropy(o[tr], yt[tr])
        if Z is not None: loss = loss + lam * sum(F.cross_entropy(Z[tr, c], yt[tr]) for c in range(Z.shape[1])) / Z.shape[1]
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 4:
            m.eval()
            with torch.no_grad(): p = m(False)[0].argmax(1).numpy()
            v = (p[va] == y[va]).mean()
            if v > best: best, res = v, ((p[te] == y[te]).mean() * 100, f1(p))
    return res

def f1(p):
    from sklearn.metrics import f1_score
    return f1_score(y[te], p[te], average='macro') * 100

XA = torch.cat([XT, S, L] + ([P] if P is not None else []), 1); XP = torch.cat([XT, P], 1) if P is not None else XT
V = {'SAGE[X]': lambda: Sage(XP), 'SAGE[X,S,L] (concat)': lambda: Sage(XA), 'MLP[all]': lambda: Mlp(XA), 'MC-GNN (ours)': MC}
print(f'== {ds} N={N} K={K}', flush=True); r = {}
for k, mk in V.items():
    a = []
    for sd in range(SEEDS): torch.manual_seed(sd); a.append(fit(mk(), sd))
    a = np.array(a); r[k] = a[:, 0].mean(); print(f'  {k:22s} acc={a[:, 0].mean():6.2f}±{a[:, 0].std():.2f}  macroF1={a[:, 1].mean():6.2f}', flush=True)
print(f'  DELTA MC-GNN vs concat: {r["MC-GNN (ours)"] - r["SAGE[X,S,L] (concat)"]:+.2f}', flush=True)
