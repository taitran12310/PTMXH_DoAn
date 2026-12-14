"""G23 (pre-registered in stack2.py ADDENDUM 25, written BEFORE this run): tuned standard GNN baselines on Fox8, BotSim,
TwiUSD-Biden, same 60/20/20 splits s0-4 as stack2.py, 2 seeds. Models MLP, GCN, GraphSAGE, GAT (2 layers, hidden 128,
wd 5e-4, Adam, up to 400 epochs, early stop on val acc, patience 50). Per (model, split, seed) the config is chosen on VAL
over input {bge, [bge, S]} x dropout {.3, .5} x lr {1e-2, 3e-3}; S = same structural features as stack2 (roles + library).
Usage: baselines.py <dataset prefix e.g. twiusd_biden> [splits=0-4] [seeds=2]"""
import sys, os, time, itertools, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph, roles, library
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
torch.set_num_threads(int(os.environ.get("NTH", 3)))
pre = sys.argv[1]; sa = sys.argv[2] if len(sys.argv) > 2 else '0-4'; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
SPL = range(int(sa.split('-')[0]), int(sa.split('-')[1]) + 1)

class Net(nn.Module):
    def __init__(s, kind, d, K, dp, h=128):
        super().__init__(); s.kind, s.dp = kind, dp
        if kind == 'MLP': s.l1, s.l2 = nn.Linear(d, h), nn.Linear(h, K)
        elif kind == 'GCN': s.l1, s.l2 = GCNConv(d, h), GCNConv(h, K)
        elif kind == 'SAGE': s.l1, s.l2 = SAGEConv(d, h), SAGEConv(h, K)
        else: s.l1, s.l2 = GATConv(d, h // 8, heads=8, dropout=dp), GATConv(h, K, heads=1, dropout=dp)
    def forward(s, x, ei):
        f = (lambda l, z: l(z)) if s.kind == 'MLP' else (lambda l, z: l(z, ei))
        x = F.dropout(x, s.dp, s.training); x = F.elu(f(s.l1, x)); x = F.dropout(x, s.dp, s.training); return f(s.l2, x)

def run(kind, X, ei, y, tr, va, te, dp, lr, sd):
    torch.manual_seed(sd); np.random.seed(sd); K = int(y.max()) + 1
    m = Net(kind, X.shape[1], K, dp); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=5e-4)
    best, bst, wait = -1, None, 0
    for ep in range(400):
        m.train(); opt.zero_grad(); F.cross_entropy(m(X, ei)[tr], y[tr]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): p = m(X, ei).argmax(1)
        v = (p[va] == y[va]).float().mean().item()
        if v > best: best, bst, wait = v, p.clone(), 0
        else:
            wait += 1
            if wait >= 50: break
    yt, pt = y[te].numpy(), bst[te].numpy()
    return best, 100 * (pt == yt).mean(), 100 * f1_score(yt, pt, average='macro')

res = {}
for s in SPL:
    ds = f'{pre}_s{s}'; G, y, tr, va, te = graph(ds); t0 = time.time()
    S = np.c_[roles(G), np.sign(library(G)) * np.log1p(np.abs(library(G)))]
    if G['P'] is not None and G['P'].shape[1]: S = np.c_[S, G['P']]
    st = lambda M: torch.tensor(StandardScaler().fit(M[tr]).transform(M), dtype=torch.float32)
    INP = {'bge': st(G['T']), 'bge+S': st(np.c_[G['T'], S])}
    ei = torch.tensor(np.array(G['A'].nonzero()), dtype=torch.long); yt = torch.tensor(y)
    trt, vat, tet = (torch.tensor(np.asarray(a)) for a in (tr, va, te))
    for kind in ('MLP', 'GCN', 'SAGE', 'GAT'):
        for sd in range(NS):
            cands = [(run(kind, INP[i], ei, yt, trt, vat, tet, dp, lr, sd), i, dp, lr) for i, dp, lr in itertools.product(INP, (.3, .5), (1e-2, 3e-3))]
            (v, a, f), i, dp, lr = max(cands, key=lambda c: c[0][0])
            res.setdefault((kind, s), []).append((a, f))
            print(f'  {ds} {kind:5s} seed {sd}: val {100*v:.2f} test acc {a:.2f} F1 {f:.2f}  [{i}, dp {dp}, lr {lr}]', flush=True)
    print(f'  split {s} done ({time.time() - t0:.0f}s)', flush=True)
print(f'== SUMMARY {pre} (mean over splits of seed-mean)')
for kind in ('MLP', 'GCN', 'SAGE', 'GAT'):
    a = [np.mean([r[0] for r in res[(kind, s)]]) for s in SPL]; f = [np.mean([r[1] for r in res[(kind, s)]]) for s in SPL]
    print(f'  {kind:5s} acc {np.mean(a):.2f}±{np.std(a):.2f}  F1 {np.mean(f):.2f}   per split ' + ' '.join(f'{x:.2f}' for x in a), flush=True)
