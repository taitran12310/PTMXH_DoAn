"""LLM-FE v3 (PRE-REGISTERED, written before any v3 run; after v2 showed a noisy proxy: val SE ~0.9 acc point on Reddit).
Changes vs v2 (the method):
  1. proxy = repeated stratified 5-fold CV (2 repeats) of HistGradientBoosting on TRAIN U VAL (test never touched); keep a
     program iff the paired fold-wise gain has mean > 0 and t > 1.5 (instead of a single val split and gain > 0.1);
  2. LABEL-AWARE programs: G['Y'] = one-hot labels of TRAIN nodes only (zero rows elsewhere), with leakage control by
     5-fold masking: a program is executed 6 times; train nodes of fold k take their feature from the run where fold k's
     labels are hidden; val/test nodes from the run with all train labels visible. Val labels are never visible.
  3. the base set adds standard label features (fraction of labelled neighbours per class, 1 and 2 hops) -> the LLM must go
     beyond structure library + standard label propagation features.
Helpers as v2 plus lab_nbr(G) (N,K) and lab_cnt(G) (N,).
Evaluation (3 seeds, official splits): SAGE[X,R5,Lib,LabStd] vs SAGE[X,R5,Lib,LabStd,F_llm]; HGB[struct+LabStd] vs +F_llm.
PRE-REGISTERED criterion: F_llm adds > +0.3 acc to SAGE on >= 3 of 5 datasets and never < -0.3.
Usage: llmfe3.py gen <dataset> <out dir> [iters] | llmfe3.py eval <dataset> <out dir> [seeds]"""
import sys, os, re, json, time, subprocess, textwrap, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import CARDS, graph, roles, library, BANNED
import llmfe2
FAMILIES = llmfe2.FAMILIES + ['label neighbourhood: how the labelled neighbours (G["Y"]) are distributed, at 1 or 2 hops, by direction, weighted by degree or text similarity',
                              'label x structure: combine labelled-neighbour fractions with degree, reciprocity or text similarity of those neighbours']
API = llmfe2.API.replace("G['P'] np (N, p) profile properties or None.",
      "G['P'] np (N, p) profile properties or None.\n    G['Y'] np (N, K) one-hot labels of the labelled (training) nodes, zero rows for unlabelled nodes; K classes.") \
      .replace("      safe_div(a, b)", "      lab_nbr(G) -> np (N, K) fraction of labelled neighbours in each class; lab_cnt(G) -> np (N,) number of labelled neighbours\n      safe_div(a, b)")
HELPERS = llmfe2.HELPERS + '''
def lab_cnt(G): return np.asarray(G['A'] @ G['Y'].sum(1)).ravel()
def lab_nbr(G): return safe_div(np.asarray(G['A'] @ G['Y']), lab_cnt(G)[:, None])
'''
RUNNER = '''
import sys, numpy as np, pickle
G = pickle.load(open(sys.argv[1], "rb")); masks = pickle.load(open(sys.argv[5], "rb")); ns = {}
exec(open(sys.argv[4]).read(), ns); exec(open(sys.argv[2]).read(), ns)
Y0 = G["Y"]; out = None
for vis, rows in masks:
    G["Y"] = Y0 * vis[:, None]; f = np.asarray(ns["feature"](G), dtype=np.float64).reshape(G["N"], -1)[:, :4]
    if out is None: out = np.zeros_like(f)
    out[rows] = f[rows]
np.save(sys.argv[3], out)
'''

def masks_for(N, tr, seed=0):
    rng = np.random.RandomState(seed); p = rng.permutation(tr); folds = np.array_split(p, 5); full = np.zeros(N, bool); full[tr] = True
    ms = [(full.astype(float), np.setdiff1d(np.arange(N), tr))]
    for f in folds: v = full.copy(); v[f] = False; ms.append((v.astype(float), f))
    return ms

def run(code, gpath, mpath, wd, timeout=300):
    if BANNED.search(code): return None, 'banned construct (os/subprocess/open/eval)'
    for n, s in (('cand.py', code), ('runner3.py', RUNNER), ('helpers3.py', HELPERS)): open(f'{wd}/{n}', 'w').write(s)
    try: r = subprocess.run([sys.executable, '-I', f'{wd}/runner3.py', gpath, f'{wd}/cand.py', f'{wd}/cand.npy', f'{wd}/helpers3.py', mpath], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired: return None, f'timeout > {timeout}s: too slow, use the helpers / sparse ops'
    if r.returncode: return None, '\n'.join(r.stderr.strip().splitlines()[-3:])[:500]
    f = np.nan_to_num(np.load(f'{wd}/cand.npy'), nan=0, posinf=0, neginf=0)
    if f.std(0).max() < 1e-12: return None, 'the feature is constant'
    return f.astype(np.float32), None

def lab_std(G, ms):
    """standard label features (base): fraction of labelled neighbours per class at 1 and 2 hops, same fold masking."""
    A = G['A']; A2 = (A @ A).tocsr(); A2.setdiag(0); A2.eliminate_zeros(); A2.data[:] = 1; out = None
    for vis, rows in ms:
        Y = G['Y'] * vis[:, None]; f = []
        for M in (A, A2):
            c = np.asarray(M @ Y.sum(1)).ravel(); f += [np.asarray(M @ Y) / np.maximum(c, 1)[:, None], np.log1p(c)[:, None]]
        f = np.concatenate(f, 1)
        if out is None: out = np.zeros_like(f)
        out[rows] = f[rows]
    return out.astype(np.float32)

def cv_scores(F, y, idx, seeds=(0, 1)):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.model_selection import StratifiedKFold
    s = []
    for sd in seeds:
        for a, b in StratifiedKFold(5, shuffle=True, random_state=sd).split(idx, y[idx]):
            m = H(random_state=sd, max_iter=150, early_stopping=False).fit(F[idx[a]], y[idx[a]]); s.append((m.predict(F[idx[b]]) == y[idx[b]]).mean() * 100)
    return np.array(s)

def setup(ds, out):
    G, y, tr, va, te = graph(ds); K = int(y.max()) + 1; Y = np.zeros((G['N'], K), np.float32); Y[tr, y[tr]] = 1; G['Y'] = Y
    ms = masks_for(G['N'], tr); gpath, mpath = f'{out}/G3_{ds}.pkl', f'{out}/M3_{ds}.pkl'; pickle.dump(G, open(gpath, 'wb')); pickle.dump(ms, open(mpath, 'wb'))
    B = np.c_[tuple(([G['P']] if G['P'] is not None else []) + [roles(G), library(G), lab_std(G, ms)])]
    return G, y, tr, va, te, ms, gpath, mpath, B

def gen(ds, out, iters=24, mname='mlx-community/Qwen2.5-Coder-7B-Instruct-4bit'):
    from mlx_lm import load as mload, generate
    from mlx_lm.sample_utils import make_sampler
    os.makedirs(out, exist_ok=True); G, y, tr, va, te, ms, gpath, mpath, B = setup(ds, out); tv = np.r_[tr, va]
    model, tok = mload(mname); samp = make_sampler(temp=0.7, top_p=0.95)
    ask = lambda msg: generate(model, tok, prompt=tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False), max_tokens=700, sampler=samp, verbose=False)
    code_of = lambda t: (re.search(r'```python\n(.*?)```', t, re.S) or re.search(r'(.*)', t, re.S)).group(1)
    kept, log, fails = [], [], []; cur = cv_scores(B, y, tv)
    print(f'[{ds}] N={G["N"]} base CV acc (P,R5,Lib,LabStd)={cur.mean():.2f}', flush=True)
    for it in range(iters):
        fam = FAMILIES[it % len(FAMILIES)]
        hist = '\n'.join(f'- kept (+{g:.2f}): {c.splitlines()[0][:140]}' for c, g, _ in kept) or '- none yet'
        bad = '\n'.join(f'- {d}' for d in fails[-6:]) or '- none'
        msg = [{'role': 'user', 'content': f'Task: node classification on a social network. {CARDS[ds]}\n{API}\n'
                f'The model already has: profile properties, degree, mean/max neighbour degree, triangles/clustering, PageRank, eigenvector centrality, '
                f'k-core, neighbour text similarity, in/out degree, reciprocity, and the fraction of labelled neighbours per class at 1 and 2 hops. Do NOT recompute those.\n'
                f'Kept so far:\n{hist}\nRejected recently:\n{bad}\nNow propose ONE new feature from this family: {fam}. '
                f'Explain in the comment why it should differ between the classes of this dataset. Do not shadow helper names.'}]
        t0 = time.time(); txt = ask(msg); code = code_of(txt); f, err = run(code, gpath, mpath, out); rep = 0
        while err and rep < 2:
            msg = msg + [{'role': 'assistant', 'content': txt}, {'role': 'user', 'content': f'Your code failed with:\n{err}\nFix it. Output only the corrected ```python block.'}]
            txt = ask(msg); code = code_of(txt); f, err = run(code, gpath, mpath, out); rep += 1
        hyp = next((l.strip('# ').strip() for l in code.splitlines() if l.strip().startswith('#')), '')[:120]
        if err: fails.append(f'{hyp} -> failed'); log.append(dict(it=it, fam=fam, hyp=hyp, err=err, code=code)); print(f'  it{it} FAIL {err.splitlines()[-1][:80]} ({time.time() - t0:.0f}s)', flush=True); continue
        F = np.c_[tuple([B] + [k[2] for k in kept])]
        if not llmfe2.novel(f, F): fails.append(f'{hyp} -> duplicate of an existing feature'); log.append(dict(it=it, fam=fam, hyp=hyp, err='duplicate', code=code)); print(f'  it{it} DUP  {hyp[:80]}', flush=True); continue
        s = cv_scores(np.c_[F, f], y, tv); d = s - cur; t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-9)
        log.append(dict(it=it, fam=fam, hyp=hyp, gain=float(d.mean()), t=float(t), repairs=rep, code=code))
        if d.mean() > 0 and t > 1.5: kept.append((code, d.mean(), f)); cur = s; print(f'  it{it} KEEP +{d.mean():.2f} (t={t:.1f}) -> {cur.mean():.2f} {hyp[:80]} ({time.time() - t0:.0f}s)', flush=True)
        else: fails.append(f'{hyp} -> no validation gain'); print(f'  it{it} drop {d.mean():+.2f} (t={t:.1f}) {hyp[:80]} ({time.time() - t0:.0f}s)', flush=True)
    Fk = np.c_[tuple(k[2] for k in kept)] if kept else np.zeros((G['N'], 0), np.float32)
    np.save(f'{out}/F3_{ds}.npy', Fk); json.dump(log, open(f'{out}/log3_{ds}.json', 'w'), indent=1)
    print(f'[{ds}] ran OK {sum("gain" in l for l in log)}/{iters}, kept {len(kept)} programs ({Fk.shape[1]} cols), CV {cur.mean():.2f}', flush=True)

def evaluate(ds, out, seeds=3):
    import torch, torch.nn.functional as Fn
    from torch_geometric.nn import SAGEConv
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    torch.set_num_threads(8); G, y, tr, va, te, ms, gpath, mpath, B = setup(ds, out); K = int(y.max()) + 1
    X = G['T'] if G['P'] is None else np.c_[G['T'], G['P']]; FL = np.load(f'{out}/F3_{ds}.npy')
    sl = lambda M: np.sign(M) * np.log1p(np.abs(M)); Bs, FL = sl(B), sl(FL)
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
    hgb = lambda Xf, sd: (H(random_state=sd, max_iter=200, early_stopping=False).fit(Xf[tr], y[tr]).predict(Xf[te]) == y[te]).mean() * 100
    V = {'SAGE[X]': (sage, X), 'SAGE[X,base]': (sage, np.c_[X, Bs]), 'SAGE[X,base,F_llm]': (sage, np.c_[X, Bs, FL]),
         'HGB[base]': (hgb, B), 'HGB[base,F_llm]': (hgb, np.c_[B, FL])}
    print(f'== {ds}  F_llm columns={FL.shape[1]}', flush=True); r = {}
    for k, (fn, Xf) in V.items():
        a = np.array([fn(Xf, s) for s in range(seeds)]); r[k] = a.mean(); print(f'  {k:20s} acc={a.mean():6.2f}±{a.std():.2f}', flush=True)
    print(f'  DELTA SAGE: {r["SAGE[X,base,F_llm]"] - r["SAGE[X,base]"]:+.2f}   DELTA HGB: {r["HGB[base,F_llm]"] - r["HGB[base]"]:+.2f}', flush=True)

if __name__ == '__main__':
    mode, ds, out = sys.argv[1:4]
    if mode == 'gen': gen(ds, out, int(sys.argv[4]) if len(sys.argv) > 4 else 24)
    else: evaluate(ds, out, int(sys.argv[4]) if len(sys.argv) > 4 else 3)
