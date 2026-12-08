"""ADDENDUM 36 (G34c): rerun the 27/11 tuned GCN[bge] of protofeat.py (same gcn / gcn_tuned code, raw=dT -> grid over
scaled/raw x dropout .5/.8, best on val) with seeds 0,1 and save test predictions for McNemar vs OURS."""
import sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GCNConv
torch.set_num_threads(int(os.environ.get('NTH', 3)))
ds = sys.argv[1]; out = sys.argv[2]
G, y, tr, va, te = graph(ds); K = int(y.max()) + 1
EI = torch.tensor(np.array(G['A'].nonzero()), dtype=torch.long)
def gcn(Xf, sd, raw=0, dp=.5, epochs=300):
    torch.manual_seed(sd); Xs = Xf if raw >= Xf.shape[1] else (np.c_[Xf[:, :raw], StandardScaler().fit_transform(Xf[:, raw:])] if raw else StandardScaler().fit_transform(Xf))
    X = torch.tensor(Xs.astype(np.float32)); yt = torch.tensor(y); c1, c2 = GCNConv(X.shape[1], 64), GCNConv(64, K)
    opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), 1e-2, weight_decay=5e-4); best, res = -1, None
    for ep in range(epochs):
        o = c2(F.dropout(F.relu(c1(F.dropout(X, dp, True), EI)), dp, True), EI); loss = F.cross_entropy(o[tr], yt[tr]); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 4:
            with torch.no_grad(): p = c2(F.relu(c1(X, EI)), EI).argmax(1).numpy()
            v = (p[va] == y[va]).mean()
            if v > best: best, res = v, p
    return res, best
dT = G['T'].shape[1]
for sd in (0, 1):
    p = max((gcn(G['T'], sd, raw=r, dp=d) for r in sorted({0, dT}) for d in (.5, .8)), key=lambda t: t[1])[0]
    np.save(f'{out}/{ds}_gcntuned_s{sd}.npy', p); print(f'{ds} seed {sd}: tuned GCN test acc {(p[te] == y[te]).mean() * 100:.2f}', flush=True)
