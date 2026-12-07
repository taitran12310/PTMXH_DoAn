"""G33a/b (stack2.py ADDENDUM 35): edge homophily per dataset; Reddit degree-only classifiers."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph, roles
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def hedge(ds):
    G, y, tr, va, te = graph(ds); r, c = G['A'].nonzero(); m = r < c
    return (y[r[m]] == y[c[m]]).mean(), m.sum(), G, y, tr, va, te
for name, dss in [('Cresci-15', ['cresci15_off']), ('Fox8-23', [f'fox8_s{s}' for s in range(1)]), ('BotSim-24', ['botsim_s0']),
                  ('TwiUSD-Biden', ['twiusd_biden_s0']), ('Instagram', ['instagram']), ('Reddit', ['reddit']), ('Cora', ['cora']), ('Citeseer', ['citeseer'])]:
    h, ne, G, y, *_ = hedge(dss[0]); K = y.max() + 1; pc = np.bincount(y) / len(y)
    print(f'{name:14s} h_edge {h:.3f}  edges {ne}  chance-level sum p_c^2 {np.sum(pc**2):.3f}  isolated {(G["deg"]==0).mean():.3f}', flush=True)
G, y, tr, va, te = graph('reddit')
print('Reddit majority (test):', 100 * max(np.mean(y[te] == 0), np.mean(y[te] == 1)))
for nm, X in [('log(1+deg)', np.log1p(G['deg'])[:, None]), ('5 role features', roles(G)),
              ('log(1+deg) one-hot bins', np.eye(30)[np.minimum(np.log1p(G['deg']) * 4, 29).astype(int)])]:
    X = StandardScaler().fit(X[tr]).transform(X); best = max(((LogisticRegression(C=c, max_iter=3000).fit(X[tr], y[tr]).score(X[va], y[va]), c) for c in (.01, .1, 1, 10)))
    m = LogisticRegression(C=best[1], max_iter=3000).fit(X[tr], y[tr]); print(f'Reddit LR[{nm}]: val {100*best[0]:.2f} test {100*m.score(X[te], y[te]):.2f}')
