"""LLM-FE v2 (PRE-REGISTERED, written after v1 Reddit result and before any v2 run).
v1 lesson (Reddit): 60% of programs crashed on sparse-API details, the 7B LLM rediscovered degree / mean neighbour degree,
and a fixed no-LLM structural library beat it (+1.02 vs +0.59 over SAGE[X,R5]).
v2 changes (the method):
  1. the LLM must go BEYOND a base set: proxy starts from [P, R5, Lib] (Lib = standard structural library, llmfe.library);
  2. helper API (nbr_mean / nbr_max / nbr_std / out_mean / in_mean / two_hop / text_sim_nbr) to remove sparse-API crashes;
  3. self-repair: on an error the traceback is sent back and the LLM fixes its code (<= 2 repairs);
  4. family-guided generation: iteration i asks for a feature from family FAMILIES[i % len] (diversity, no re-discovery);
  5. novelty filter: reject if |corr| > 0.95 with any base or kept column.
Final evaluation (3 seeds, official splits): SAGE[X,R5,Lib] vs SAGE[X,R5,Lib,F_llm]; also HGB on structure only.
PRE-REGISTERED criterion: F_llm adds > +0.3 acc over SAGE[X,R5,Lib] on >= 3 of 5 datasets and never < -0.3.
Usage: llmfe2.py gen <dataset> <out dir> [iters] | llmfe2.py eval <dataset> <out dir> [seeds]"""
import sys, os, re, json, time, subprocess, textwrap, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import CARDS, graph, roles, library, proxy, BANNED
FAMILIES = ['asymmetry between outgoing and incoming links (use G["Aout"], G["Ain"]; if None use degree heterogeneity among neighbours)',
            'how a node compares with its neighbours (relative / rank of its own value vs the neighbourhood mean or max)',
            'text-graph agreement: how similar the node text is to its neighbours, or how diverse its neighbours\' texts are',
            'two-hop structure: overlap of neighbourhoods, number of 2-hop nodes per neighbour, brokerage between groups',
            'profile properties of the neighbourhood (mean / std / max of neighbours\' P columns) when G["P"] is not None, else neighbour degree spread',
            'concentration: whether a node\'s links go to a few hubs or to many low-degree nodes (entropy / Gini of neighbour degrees)']
API = textwrap.dedent('''
    Write ONE python function `def feature(G):` returning a numpy float array of shape (N,) or (N, k), k <= 4.
    G (dict): G['N'] nodes; G['A'] scipy csr (N x N) undirected 0/1 adjacency; G['Aout'], G['Ain'] directed csr or None;
    G['deg'] np (N,) degree; G['T'] np (N, d) L2-normalised text embeddings; G['P'] np (N, p) profile properties or None.
    Ready-made helpers (use them, they are fast and safe; v is a np array of shape (N,)):
      nbr_mean(G, v), nbr_max(G, v), nbr_min(G, v), nbr_std(G, v), nbr_sum(G, v)   -> np (N,) over undirected neighbours (0 if isolated)
      out_mean(G, v), in_mean(G, v)                                  -> np (N,) over out-/in-neighbours (directed graphs only)
      two_hop(G)                                                      -> np (N,) number of distinct nodes at distance exactly 2
      text_sim_nbr(G)                                                 -> np (N,) mean cosine between a node's text and its neighbours'
      safe_div(a, b)                                                  -> a / b with 0 where b == 0
    Rules: only np, sp and the helpers; no python loops over nodes; never densify A (N up to 33k); return finite values.
    Output only the code in one ```python block, starting with a one-line # comment stating the hypothesis.''')
HELPERS = '''
import numpy as np, scipy.sparse as sp
def safe_div(a, b): a = np.asarray(a, float); b = np.asarray(b, float); return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)
def nbr_sum(G, v): return np.asarray(G['A'] @ np.asarray(v, float)).ravel()
def nbr_mean(G, v): return safe_div(nbr_sum(G, v), G['deg'])
def nbr_max(G, v):
    A = G['A'].tocoo(); out = np.full(G['N'], -np.inf); np.maximum.at(out, A.row, np.asarray(v, float)[A.col]); out[np.isinf(out)] = 0; return out
def nbr_min(G, v): return -nbr_max(G, -np.asarray(v, float))
def nbr_std(G, v): v = np.asarray(v, float); m = nbr_mean(G, v); return np.sqrt(np.maximum(nbr_mean(G, v * v) - m * m, 0))
def _dm(M, v): return safe_div(np.asarray(M @ np.asarray(v, float)).ravel(), np.asarray(M.sum(1)).ravel()) if M is not None else np.zeros(len(v))
def out_mean(G, v): return _dm(G['Aout'], v)
def in_mean(G, v): return _dm(G['Ain'], v)
def two_hop(G):
    A = G['A']; A2 = (A @ A).tocsr(); A2.setdiag(0); A2.eliminate_zeros(); B = A2 - A2.multiply(A); B.eliminate_zeros(); return np.diff(B.indptr).astype(float)
def text_sim_nbr(G): return safe_div(np.asarray((G['A'] @ G['T']) * G['T']).sum(1), G['deg'])
'''
RUNNER = '''
import sys, numpy as np, pickle
G = pickle.load(open(sys.argv[1], "rb")); ns = {}
exec(open(sys.argv[4]).read(), ns); exec(open(sys.argv[2]).read(), ns)
f = np.asarray(ns["feature"](G), dtype=np.float64).reshape(G["N"], -1)[:, :4]; np.save(sys.argv[3], f)
'''

def run(code, gpath, wd, timeout=150):
    if BANNED.search(code): return None, 'banned construct (os/subprocess/open/eval)'
    for n, s in (('cand.py', code), ('runner.py', RUNNER), ('helpers.py', HELPERS)): open(f'{wd}/{n}', 'w').write(s)
    try: r = subprocess.run([sys.executable, '-I', f'{wd}/runner.py', gpath, f'{wd}/cand.py', f'{wd}/cand.npy', f'{wd}/helpers.py'], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired: return None, f'timeout > {timeout}s: too slow, use the helpers / sparse ops'
    if r.returncode: return None, '\n'.join(r.stderr.strip().splitlines()[-3:])[:500]
    f = np.nan_to_num(np.load(f'{wd}/cand.npy'), nan=0, posinf=0, neginf=0)
    if f.std(0).max() < 1e-12: return None, 'the feature is constant'
    return f.astype(np.float32), None

def novel(f, base):
    for j in range(f.shape[1]):
        if f[:, j].std() < 1e-12: continue
        c = np.abs(np.corrcoef(np.c_[f[:, j], base].T)[0, 1:]); c = c[np.isfinite(c)]
        if len(c) and c.max() > .95: return False
    return True

def gen(ds, out, iters=24, mname='mlx-community/Qwen2.5-Coder-7B-Instruct-4bit'):
    from mlx_lm import load as mload, generate
    from mlx_lm.sample_utils import make_sampler
    os.makedirs(out, exist_ok=True); G, y, tr, va, te = graph(ds); gpath = f'{out}/G_{ds}.pkl'; pickle.dump(G, open(gpath, 'wb'))
    model, tok = mload(mname); samp = make_sampler(temp=0.7, top_p=0.95)
    B = np.c_[tuple(([G['P']] if G['P'] is not None else []) + [roles(G), library(G)])]
    ask = lambda msg: generate(model, tok, prompt=tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False), max_tokens=700, sampler=samp, verbose=False)
    code_of = lambda t: (re.search(r'```python\n(.*?)```', t, re.S) or re.search(r'(.*)', t, re.S)).group(1)
    kept, log, fails = [], [], []; cur = proxy(B, y, tr, va)
    print(f'[{ds}] N={G["N"]} base proxy (P,R5,Lib) val acc={cur:.2f}', flush=True)
    for it in range(iters):
        fam = FAMILIES[it % len(FAMILIES)]
        hist = '\n'.join(f'- kept (+{g:.2f}): {c.splitlines()[0][:140]}' for c, g, _ in kept) or '- none yet'
        bad = '\n'.join(f'- {d}' for d in fails[-6:]) or '- none'
        msg = [{'role': 'user', 'content': f'Task: node classification on a social network. {CARDS[ds]}\n{API}\n'
                f'The model already has: profile properties, degree, mean/max neighbour degree, triangles/clustering, PageRank, '
                f'eigenvector centrality, k-core, neighbour text similarity, in/out degree and reciprocity. Do NOT recompute those.\n'
                f'Kept so far:\n{hist}\nRejected recently:\n{bad}\nNow propose ONE new feature from this family: {fam}. '
                f'Explain in the comment why it should differ between the classes of this dataset.'}]
        t0 = time.time(); txt = ask(msg); code = code_of(txt); f, err = run(code, gpath, out); rep = 0
        while err and rep < 2:
            msg = msg + [{'role': 'assistant', 'content': txt}, {'role': 'user', 'content': f'Your code failed with:\n{err}\nFix it. Output only the corrected ```python block.'}]
            txt = ask(msg); code = code_of(txt); f, err = run(code, gpath, out); rep += 1
        hyp = next((l.strip('# ').strip() for l in code.splitlines() if l.strip().startswith('#')), '')[:120]
        if err: fails.append(f'{hyp} -> failed'); log.append(dict(it=it, fam=fam, hyp=hyp, err=err, code=code)); print(f'  it{it} FAIL after {rep} repairs: {err.splitlines()[-1][:80]} ({time.time() - t0:.0f}s)', flush=True); continue
        F = np.c_[tuple([B] + [k[2] for k in kept])]
        if not novel(f, F): fails.append(f'{hyp} -> duplicate of an existing feature'); log.append(dict(it=it, fam=fam, hyp=hyp, err='duplicate', code=code)); print(f'  it{it} DUP  {hyp[:80]}', flush=True); continue
        s = proxy(np.c_[F, f], y, tr, va); g = s - cur; log.append(dict(it=it, fam=fam, hyp=hyp, gain=g, repairs=rep, code=code))
        if g > 0.1: kept.append((code, g, f)); cur = s; print(f'  it{it} KEEP +{g:.2f} -> {cur:.2f} [{rep} rep] {hyp[:80]} ({time.time() - t0:.0f}s)', flush=True)
        else: fails.append(f'{hyp} -> no validation gain'); print(f'  it{it} drop {g:+.2f} [{rep} rep] {hyp[:80]} ({time.time() - t0:.0f}s)', flush=True)
    Fk = np.c_[tuple(k[2] for k in kept)] if kept else np.zeros((G['N'], 0), np.float32)
    np.save(f'{out}/F2_{ds}.npy', Fk); json.dump(log, open(f'{out}/log2_{ds}.json', 'w'), indent=1)
    n_ok = sum('gain' in l for l in log); print(f'[{ds}] ran OK {n_ok}/{iters}, kept {len(kept)} programs ({Fk.shape[1]} cols), proxy {cur:.2f}', flush=True)

def evaluate(ds, out, seeds=3):
    import torch, torch.nn.functional as Fn
    from torch_geometric.nn import SAGEConv
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(8); G, y, tr, va, te = graph(ds); K = int(y.max()) + 1
    X = G['T'] if G['P'] is None else np.c_[G['T'], G['P']]; R = roles(G); LB = library(G); FL = np.load(f'{out}/F2_{ds}.npy')
    sl = lambda M: np.sign(M) * np.log1p(np.abs(M)); LB, FL = sl(LB), sl(FL)
    ei = torch.tensor(np.array(G['A'].nonzero()), dtype=torch.long); yt = torch.tensor(y)
    def sage(Xf, sd):
        torch.manual_seed(sd); Xt = torch.tensor(StandardScaler().fit_transform(Xf).astype(np.float32))
        c1, c2 = SAGEConv(Xt.shape[1], 128), SAGEConv(128, K); opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), 1e-2, weight_decay=5e-4); best, res = -1, None
        for ep in range(200):
            o = c2(Fn.dropout(Fn.relu(c1(Xt, ei)), .5, True), ei); loss = Fn.cross_entropy(o[tr], yt[tr]); opt.zero_grad(); loss.backward(); opt.step()
            if ep % 5 == 4:
                with torch.no_grad(): p = c2(Fn.relu(c1(Xt, ei)), ei).argmax(1).numpy()
                v = (p[va] == y[va]).mean()
                if v > best: best, res = v, (p[te] == y[te]).mean() * 100
        return res
    def hgb(Xf, sd):
        from sklearn.ensemble import HistGradientBoostingClassifier as H
        return (H(random_state=sd, max_iter=200, early_stopping=False).fit(Xf[tr], y[tr]).predict(Xf[te]) == y[te]).mean() * 100
    S = [M for M in ([G['P']] if G['P'] is not None else []) + [R, LB]]; S = np.c_[tuple(S)]
    V = {'SAGE[X,R5,Lib]': (sage, np.c_[X, R, LB]), 'SAGE[X,R5,Lib,F_llm]': (sage, np.c_[X, R, LB, FL]),
         'HGB[struct]': (hgb, S), 'HGB[struct,F_llm]': (hgb, np.c_[S, FL])}
    print(f'== {ds}  F_llm columns={FL.shape[1]}', flush=True); r = {}
    for k, (fn, Xf) in V.items():
        a = np.array([fn(Xf, s) for s in range(seeds)]); r[k] = a.mean(); print(f'  {k:22s} acc={a.mean():6.2f}±{a.std():.2f}', flush=True)
    print(f'  DELTA SAGE: {r["SAGE[X,R5,Lib,F_llm]"] - r["SAGE[X,R5,Lib]"]:+.2f}   DELTA HGB: {r["HGB[struct,F_llm]"] - r["HGB[struct]"]:+.2f}', flush=True)

if __name__ == '__main__':
    mode, ds, out = sys.argv[1:4]
    if mode == 'gen': gen(ds, out, int(sys.argv[4]) if len(sys.argv) > 4 else 24)
    else: evaluate(ds, out, int(sys.argv[4]) if len(sys.argv) > 4 else 3)
