"""LLM-FE: a local LLM writes graph feature PROGRAMS for a GNN (CAAFE-style loop, adapted to graphs). PRE-REGISTERED.
GAP: LLM-for-GNN work uses the LLM to encode / explain node TEXT (TAPE, ENGINE, GraphAdapter, LLaGA). On social graphs the
label often depends on structural / behavioural patterns (pilot: 5 hand-made role statistics alone beat every GLBench
method on Reddit). Nobody lets the LLM *design* those structural features. Closest: CAAFE (tabular, NeurIPS'23),
F2 / programmatic representation learning (non-graph), LLM4GNAS (selects existing PyG transforms, does not write features).
Loop (fixed for every dataset): for it in 1..ITERS:
  prompt(dataset card, API, features kept so far + their val gain, last failures) -> LLM writes `def feature(G)` -> run in a
  child process with timeout -> proxy score = val acc of HistGradientBoosting on [kept features (+ profile P if any) + new]
  -> keep iff gain > 0.1 acc point.
Final evaluation (3 seeds, official splits): SAGE on X | SAGE on [X, R5 hand-made roles] | SAGE on [X, F_llm] | SAGE on [X, R5, F_llm]
PRE-REGISTERED pilot criterion (go / no-go):
  (a) SAGE[X, R5, F_llm] > SAGE[X, R5] on >= 3 of the 5 datasets, and never < -0.3;
  (b) on Reddit / Instagram, SAGE[X, R5, F_llm] compared with GLBench best (67.19 / 67.62), reported, not required.
Usage: llmfe.py gen <dataset> <out dir> [iters] [model] | llmfe.py eval <dataset> <out dir> [seeds]"""
import sys, os, re, json, time, collections, subprocess, textwrap, numpy as np
D = os.path.expanduser('~/doan_work/data')
GLBD = os.path.expanduser('~/doan_work/glbench_dl'); GLB = ('cora', 'citeseer', 'pubmed', 'wikics')
CARDS = {
 'reddit': 'Nodes are Reddit users. An undirected edge joins two users if one replied to the other. Node text = the user\'s last 3 posts. '
           'Label 1 = "popular" user: the average score (up-votes) of the user\'s posts is above the median of all users; 0 = normal user.',
 'instagram': 'Nodes are Instagram users. An undirected edge joins two users with a following relation. Node text = the user\'s profile/post text. '
              'Label 1 = commercial user (business / brand account), 0 = normal user.',
 'cresci15': 'Nodes are Twitter accounts (Cresci-2015: genuine accounts vs fake-follower accounts bought online). Directed edges: follower / friend relations. '
             'P has 6 profile columns: 5 numeric (followers count, friends count, statuses count, favourites count, listed count; standardised) and 1 categorical. '
             'Label 1 = bot (fake follower), 0 = genuine human account.',
 'mgtab_bot': 'Nodes are Twitter users (MGTAB). Directed edges: follower / friend relations. P has 20 profile properties (min-max scaled; counts such as followers, friends, statuses, '
              'favourites, listed, account age, plus boolean profile flags). Label 1 = bot, 0 = human.',
 'mgtab_stance': 'Nodes are Twitter users (MGTAB) discussing a political topic. Directed edges: follower / friend relations. P has 20 profile properties (min-max scaled). '
                 'Label = stance of the user: 0 neutral, 1 against, 2 support.',
}
API = textwrap.dedent('''
    Write ONE python function `def feature(G):` that returns a numpy float array of shape (N,) or (N, k) with k <= 4.
    G is a dict with:
      G['N']: number of nodes; G['A']: scipy.sparse.csr_matrix (N x N) undirected 0/1 adjacency, no self loops;
      G['Aout'], G['Ain']: directed adjacency csr (row i -> col j) or None if the graph is undirected;
      G['deg']: numpy array (N,) undirected degree; G['T']: numpy (N, d) L2-normalised text embedding of each node;
      G['P']: numpy (N, p) profile properties or None.
    Only numpy (np) and scipy.sparse (sp) are available (already imported). No loops over all nodes in pure python
    (N can be 30k, edges 1.5M): use sparse matrix operations. Handle division by zero. Return finite values.
    Output only the code in one ```python block, with a one-line comment explaining the hypothesis.''')

def load(ds):
    import torch
    if ds in ('reddit', 'instagram') or ds in GLB:
        from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
        from torch_geometric.data.storage import GlobalStorage
        torch.serialization.add_safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage, collections.OrderedDict])
        base = GLBD if ds in GLB else D
        d = torch.load(f'{base}/{ds}.pt', weights_only=True); y = d.y.numpy(); e = d.edge_index.numpy(); T = np.load(f'{base}/{ds}_bge.npy'); P = None; ed = None
        def m0(m):  # GLBench: Planetoid sets store a list of 10 masks, WikiCS an N x 20 matrix -> split 0 (the classic one)
            m = m[0] if isinstance(m, list) else m
            m = m[:, 0] if m.dim() == 2 else m
            return np.where(m.numpy())[0]
        tr, va, te = (m0(m) for m in (d.train_mask, d.val_mask, d.test_mask))
    else:
        z = np.load(f'{D}/{ds}.npz'); y = z['y']; ed = z['edge_index']; e = ed; T = z['txt'].astype(np.float32); P = z['prop'].astype(np.float32); tr, va, te = z['tr'], z['va'], z['te']
    if os.environ.get('TEMB'):  # ADDENDUM 33: swap the text encoder (same nodes, same order)
        T = np.load(f"{GLBD if ds in GLB else D}/{ds.split('_s')[0] if ds.startswith('twiusd') else ds}_{os.environ['TEMB']}.npy").astype(np.float32); assert len(T) == len(y)
    return y, e, ed, T, P, tr, va, te

def graph(ds):
    import scipy.sparse as sp
    y, e, ed, T, P, tr, va, te = load(ds); N = len(y)
    m = e[0] != e[1]; e = e[:, m]
    A = sp.csr_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(N, N)); A = ((A + A.T) > 0).astype(np.float64).tocsr()
    G = dict(N=N, A=A, deg=np.asarray(A.sum(1)).ravel(), T=T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9), P=P, Aout=None, Ain=None)
    if ed is not None:
        ed = ed[:, ed[0] != ed[1]]; Ao = sp.csr_matrix((np.ones(ed.shape[1]), (ed[0], ed[1])), shape=(N, N)); Ao.data[:] = 1; G['Aout'] = Ao.tocsr(); G['Ain'] = Ao.T.tocsr()
    return G, y, tr, va, te

def roles(G):
    import scipy.sparse as sp
    A, deg, N = G['A'], G['deg'], G['N']; zs = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    Dn = sp.diags(1 / np.maximum(deg, 1)) @ A; tri = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2
    e = A.nonzero(); nmax = np.zeros(N); np.maximum.at(nmax, e[0], deg[e[1]])
    return np.c_[zs(np.log1p(deg)), zs(np.log1p(Dn @ deg)), zs(np.log1p(nmax)), zs(tri / np.maximum(deg * (deg - 1) / 2, 1)), zs((deg <= 1).astype(float))].astype(np.float32)

def library(G):
    """No-LLM control (added before any eval run): standard structural feature library = PageRank, 2-core/3-core flags via
    iterative peeling (k-core number capped at 10), eigen-like centrality (20 power iterations), clustering coefficient,
    in/out degree, reciprocity (directed graphs only), neighbour text similarity (mean cosine to neighbours)."""
    import scipy.sparse as sp
    A, N, deg = G['A'], G['N'], G['deg']; Dn = sp.diags(1 / np.maximum(deg, 1)) @ A
    pr = np.ones(N) / N
    for _ in range(30): pr = .15 / N + .85 * (Dn.T @ pr)
    ev = np.ones(N)
    for _ in range(20): ev = A @ ev; ev /= np.linalg.norm(ev) + 1e-12
    core = np.zeros(N); alive = np.ones(N, bool); d = deg.copy()
    for k in range(1, 11):
        while True:
            rm = alive & (d < k)
            if not rm.any(): break
            alive[rm] = False; d = np.asarray(A @ alive.astype(float)).ravel()
        core[alive] = k
    tri = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2; cc = tri / np.maximum(deg * (deg - 1) / 2, 1)
    T = G['T']; sim = np.asarray((Dn @ T * T).sum(1)).ravel()
    cols = [np.log(pr * N), ev, core, cc, sim]
    if G['Aout'] is not None:
        o = np.asarray(G['Aout'].sum(1)).ravel(); i = np.asarray(G['Ain'].sum(1)).ravel(); rec = np.asarray(G['Aout'].multiply(G['Ain']).sum(1)).ravel()
        cols += [np.log1p(o), np.log1p(i), rec / np.maximum(o, 1)]
    return np.c_[tuple(cols)].astype(np.float32)

BANNED = re.compile(r'\b(import\s+os|subprocess|open\(|eval\(|exec\(|__import__|socket|shutil|sys\.|pickle|requests)')
RUNNER = '''
import sys, numpy as np, scipy.sparse as sp, pickle
G = pickle.load(open(sys.argv[1], "rb")); src = open(sys.argv[2]).read(); ns = {"np": np, "sp": sp}
exec(src, ns); f = np.asarray(ns["feature"](G), dtype=np.float64)
f = f.reshape(G["N"], -1)[:, :4]; np.save(sys.argv[3], f)
'''

def run_feature(code, gpath, wd, timeout=120):
    if BANNED.search(code): return None, 'banned construct'
    open(f'{wd}/cand.py', 'w').write(code); open(f'{wd}/runner.py', 'w').write(RUNNER)
    try:
        r = subprocess.run([sys.executable, '-I', f'{wd}/runner.py', gpath, f'{wd}/cand.py', f'{wd}/cand.npy'], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired: return None, f'timeout > {timeout}s (too slow: use sparse ops)'
    if r.returncode: return None, (r.stderr.strip().splitlines() or ['error'])[-1][:300]
    f = np.load(f'{wd}/cand.npy')
    if not np.all(np.isfinite(f)): f = np.nan_to_num(f, nan=0, posinf=0, neginf=0)
    if f.std(0).max() < 1e-12: return None, 'constant feature'
    return f.astype(np.float32), None

def proxy(F, y, tr, va, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    m = HGB(random_state=seed, max_iter=200, early_stopping=False).fit(F[tr], y[tr]); return (m.predict(F[va]) == y[va]).mean() * 100

def gen(ds, out, iters=20, mname='mlx-community/Qwen2.5-Coder-7B-Instruct-4bit'):
    import pickle
    from mlx_lm import load as mload, generate
    from mlx_lm.sample_utils import make_sampler
    os.makedirs(out, exist_ok=True); G, y, tr, va, te = graph(ds); gpath = f'{out}/G_{ds}.pkl'; pickle.dump(G, open(gpath, 'wb'))
    model, tok = mload(mname); base = [G['P']] if G['P'] is not None else []
    kept, log, fails = [], [], []
    cur = proxy(np.concatenate(base, 1), y, tr, va) if base else 100 * max(np.bincount(y[va])) / len(va)
    print(f'[{ds}] N={G["N"]} edges={G["A"].nnz // 2} start proxy val acc={cur:.2f}', flush=True)
    for it in range(iters):
        hist = '\n'.join(f'- kept (val +{g:.2f}): {c.splitlines()[0][:150]}' for c, g, _ in kept) or '- none yet'
        bad = '\n'.join(f'- rejected: {d}' for d in fails[-5:]) or '- none'
        msg = (f'Task: node classification on a social network. {CARDS[ds]}\n{API}\n'
               f'Current proxy validation accuracy (gradient boosting on profile properties + kept features): {cur:.2f}%.\n'
               f'Features already kept:\n{hist}\nRecent attempts that were rejected (do not repeat):\n{bad}\n'
               f'Propose a NEW structural / behavioural / text-graph feature that is different from the ones above and likely to '
               f'separate the classes. Think about how the two kinds of users differ in how they connect and whom they connect to.')
        prompt = tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, tokenize=False)
        t0 = time.time(); txt = generate(model, tok, prompt=prompt, max_tokens=700, sampler=make_sampler(temp=0.8, top_p=0.95), verbose=False)
        mm = re.search(r'```python\n(.*?)```', txt, re.S); code = mm.group(1) if mm else txt
        hyp = next((l.strip('# ').strip() for l in code.splitlines() if l.strip().startswith('#')), '')
        f, err = run_feature(code, gpath, out)
        if err: fails.append(f'{hyp[:100]} -> {err}'); log.append(dict(it=it, hyp=hyp, err=err, code=code)); print(f'  it{it} FAIL {err[:90]} ({time.time() - t0:.0f}s)', flush=True); continue
        F = np.concatenate(base + [k[2] for k in kept] + [f], 1); s = proxy(F, y, tr, va); g = s - cur
        log.append(dict(it=it, hyp=hyp, gain=g, code=code))
        if g > 0.1: kept.append((code, g, f)); cur = s; print(f'  it{it} KEEP +{g:.2f} -> {cur:.2f}  {hyp[:90]} ({time.time() - t0:.0f}s)', flush=True)
        else: fails.append(f'{hyp[:100]} -> no validation gain ({g:+.2f})'); print(f'  it{it} drop {g:+.2f}  {hyp[:90]} ({time.time() - t0:.0f}s)', flush=True)
    Fk = np.concatenate([k[2] for k in kept], 1) if kept else np.zeros((G['N'], 0), np.float32)
    np.save(f'{out}/F_{ds}.npy', Fk); json.dump(log, open(f'{out}/log_{ds}.json', 'w'), indent=1)
    print(f'[{ds}] kept {len(kept)} programs, {Fk.shape[1]} columns, proxy {cur:.2f}', flush=True)

def evaluate(ds, out, seeds=3):
    import torch, torch.nn.functional as Fn
    from torch_geometric.nn import SAGEConv
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(8); G, y, tr, va, te = graph(ds); K = int(y.max()) + 1
    X = np.c_[G['T']] if G['P'] is None else np.c_[G['T'], G['P']]; R = roles(G); FL = np.load(f'{out}/F_{ds}.npy')
    FL = np.sign(FL) * np.log1p(np.abs(FL)) if FL.shape[1] else FL
    ei = torch.tensor(np.array(G['A'].nonzero()), dtype=torch.long); yt = torch.tensor(y)
    def sage(Xf, sd):
        torch.manual_seed(sd); Xt = torch.tensor(StandardScaler().fit_transform(Xf).astype(np.float32))
        c1, c2 = SAGEConv(Xt.shape[1], 128), SAGEConv(128, K); opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), 1e-2, weight_decay=5e-4); best, res = -1, None
        for ep in range(200):
            out_ = c2(Fn.dropout(Fn.relu(c1(Xt, ei)), .5, True), ei); loss = Fn.cross_entropy(out_[tr], yt[tr]); opt.zero_grad(); loss.backward(); opt.step()
            if ep % 5 == 4:
                with torch.no_grad(): p = c2(Fn.relu(c1(Xt, ei)), ei).argmax(1).numpy()
                v = (p[va] == y[va]).mean()
                if v > best: best, res = v, (p[te] == y[te]).mean() * 100
        return res
    LB = library(G)
    V = {'SAGE[X]': X, 'SAGE[X,R5]': np.c_[X, R], 'SAGE[X,R5,Lib]': np.c_[X, R, LB], 'SAGE[X,F_llm]': np.c_[X, FL], 'SAGE[X,R5,F_llm]': np.c_[X, R, FL]}
    print(f'== {ds}  F_llm columns={FL.shape[1]}', flush=True); r = {}
    for k, Xf in V.items():
        a = np.array([sage(Xf, s) for s in range(seeds)]); r[k] = a.mean(); print(f'  {k:18s} acc={a.mean():6.2f}±{a.std():.2f}', flush=True)
    print(f'  DELTA vs SAGE[X,R5]: {r["SAGE[X,R5,F_llm]"] - r["SAGE[X,R5]"]:+.2f}', flush=True)

if __name__ == '__main__':
    mode, ds, out = sys.argv[1:4]
    if mode == 'gen': gen(ds, out, int(sys.argv[4]) if len(sys.argv) > 4 else 20, *(sys.argv[5:6]))
    else: evaluate(ds, out, int(sys.argv[4]) if len(sys.argv) > 4 else 3)
