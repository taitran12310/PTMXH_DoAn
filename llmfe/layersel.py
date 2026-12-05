"""LAYERSEL pilot (PRE-REGISTERED, written before any run): label-free selection of the LLM layer to feed a GNN.
Question: GNN accuracy per frozen-LLM layer (mean-pooled hidden states) vs a sentence encoder (bge), and whether an
UNSUPERVISED graph-consistency score picks a good layer without labels.
Score(layer) = mean cosine over edges - mean cosine over random node pairs, on PCA-128 whitened embeddings (edge contrast).
Reported per dataset: GCN acc for every source (2 seeds), oracle best layer, layer picked by the score, last layer, bge.
PRE-REGISTERED go criterion: GCN[score-picked layer] >= GCN[bge] + 0.5 on >= 3 of 4 datasets (Cora, Citeseer, Instagram, Reddit)
and never < GCN[bge] - 0.3.
Usage: layersel.py <dataset> <comma list of layer caches>"""
import sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph, D, GLBD
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GCNConv
torch.set_num_threads(6)
ds, caches = sys.argv[1], sys.argv[2].split(','); G, y, tr, va, te = graph(ds); N = G['N']; K = int(y.max()) + 1
EI = torch.tensor(np.array(G['A'].nonzero()), dtype=torch.long)
srcs = [('bge', G['T'])]
for c in caches:
    q = torch.load(f'{GLBD}/{c}' if os.path.exists(f'{GLBD}/{c}') else f'{D}/{c}', weights_only=True).float().numpy()
    for l in range(q.shape[0]): srcs.append((f'{c.split("_")[1]}L{l}', q[l]))
rng = np.random.RandomState(0); e = np.array(G['A'].nonzero()); pick = rng.choice(e.shape[1], min(50000, e.shape[1]), replace=False)
ra, rb = rng.randint(0, N, 50000), rng.randint(0, N, 50000)
def score(E):
    Z = PCA(min(128, E.shape[1] - 1), whiten=True, random_state=0).fit_transform(StandardScaler().fit_transform(E)); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    return (Z[e[0, pick]] * Z[e[1, pick]]).sum(1).mean() - (Z[ra] * Z[rb]).sum(1).mean()
def gcn(E, sd):
    torch.manual_seed(sd); X = torch.tensor(StandardScaler().fit_transform(E).astype(np.float32)); yt = torch.tensor(y)
    c1, c2 = GCNConv(X.shape[1], 64), GCNConv(64, K); opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), 1e-2, weight_decay=5e-4); best, res = -1, None
    for ep in range(300):
        o = c2(F.dropout(F.relu(c1(F.dropout(X, .5, True), EI)), .5, True), EI); loss = F.cross_entropy(o[tr], yt[tr]); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 4:
            with torch.no_grad(): p = c2(F.relu(c1(X, EI)), EI).argmax(1).numpy()
            v = (p[va] == y[va]).mean()
            if v > best: best, res = v, (p[te] == y[te]).mean() * 100
    return res
rows = []
for name, E in srcs:
    s = score(E); a = np.mean([gcn(E, sd) for sd in range(2)]); rows.append((name, s, a)); print(f'  {name:12s} score={s:.3f}  GCN acc={a:6.2f}', flush=True)
llm = [r for r in rows if r[0] != 'bge']; byS = max(llm, key=lambda r: r[1]); orc = max(llm, key=lambda r: r[2]); bge = rows[0][2]
print(f'== {ds}: bge {bge:.2f} | last layer {llm[-1][2]:.2f} | oracle {orc[0]} {orc[2]:.2f} | score-picked {byS[0]} {byS[2]:.2f} -> vs bge {byS[2] - bge:+.2f}', flush=True)
