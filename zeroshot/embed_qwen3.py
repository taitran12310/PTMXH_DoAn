"""ADDENDUM 33 (G31): Qwen3-Embedding node text embeddings, same nodes / order as the bge files read by llmfe.load.
Last-token pooling (left padding), L2-normalised, no instruction prefix (documents), max 256 tokens.
TwiUSD-Biden: mean over description + up to 20 tweets (96 tokens each), rows rebuilt exactly as zeroshot/prep_heldout.py.
Usage: embed_qwen3.py <ds> [model=Qwen/Qwen3-Embedding-0.6B] [tag=qwen3e06]
ADDENDUM 34 (G32): INST=1 prepends the Qwen3-Embedding task instruction 'Instruct: <task>\nQuery:' (INSTR below) and raises
max_length by 40 tokens so the node text itself keeps the same token budget (256; TwiUSD 96 per text).
ADDENDUM 36 (G34e): a BAAI/bge-* model name switches to right padding + CLS pooling (bge's own recipe), nothing else changes."""
import sys, os, csv, ast, collections, time, numpy as np, torch
from transformers import AutoTokenizer, AutoModel
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'llmfe'))
from llmfe import D, GLBD, GLB
ds = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else 'Qwen/Qwen3-Embedding-0.6B'; tag = sys.argv[3] if len(sys.argv) > 3 else 'qwen3e06'
BGE = 'bge' in name.lower()
tok = AutoTokenizer.from_pretrained(name, padding_side='right' if BGE else 'left')
m = AutoModel.from_pretrained(name, torch_dtype=torch.float16).eval().to('mps')
INSTR = {'cora': 'Given the title and abstract of a research paper, classify its research topic',
         'citeseer': 'Given the title and abstract of a research paper, classify its research topic',
         'instagram': 'Given the profile text of an Instagram user, classify whether the user is a normal user or a commercial user',
         'reddit': 'Given recent posts of a Reddit user, classify whether the user is a normal user or a popular user',
         'twiusd_biden': "Given a Twitter user's profile or tweet, identify the user's stance toward Joe Biden: favor or against"}
INST = os.environ.get('INST') == '1'; PFX = f'Instruct: {INSTR[ds]}\nQuery:' if INST else ''; XTRA = 40 if INST else 0

def encode(T, maxlen, bs):
    order = sorted(range(len(T)), key=lambda i: len(T[i])); E = None; t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(order), bs):
            ii = order[b:b + bs]; x = tok([PFX + (T[i] if T[i].strip() else ' ') for i in ii], padding=True, truncation=True, max_length=maxlen + XTRA, return_tensors='pt').to('mps')
            h = m(**x).last_hidden_state[:, 0 if BGE else -1].float(); h = torch.nn.functional.normalize(h, dim=-1).cpu().numpy()
            if E is None: E = np.zeros((len(T), h.shape[1]), np.float32)
            E[ii] = h
            if (b // bs) % 50 == 0: print(f'  {b}/{len(T)} {time.time() - t0:.0f}s', flush=True)
    return E

if ds == 'twiusd_biden':
    rows = []
    for s in ('train', 'valid', 'test'):
        rr = []
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'raw', 'twiusd', 'biden', f'{s}.csv'), newline='', encoding='utf-8') as f:
            csv.field_size_limit(10**9)
            try:
                for r in csv.DictReader(f):
                    if r.get('stance') in ('favor', 'against', 'none'): rr.append(r)
            except Exception: pass
        rows += [r for r in rr if r['stance'] in ('favor', 'against')]
    y = np.array([1 if r['stance'] == 'favor' else 0 for r in rows]); z = np.load(f'{D}/twiusd_biden_s0.npz')
    assert len(y) == len(z['y']) and (y == z['y']).all(), 'row order differs from the npz'
    def texts(r):
        try: tw = ast.literal_eval(r['tweets'])
        except Exception: tw = []
        return [r['description'] or ''] + [str(x) for x in tw[:20]]
    flat = [(i, t) for i, r in enumerate(rows) for t in texts(r)]
    F = encode([t for _, t in flat], 96, 64); E = np.zeros((len(rows), F.shape[1]), np.float32); cnt = np.zeros(len(rows))
    for (i, _), f in zip(flat, F): E[i] += f; cnt[i] += 1
    E /= np.maximum(cnt, 1)[:, None]; E /= np.linalg.norm(E, axis=1, keepdims=True).clip(1e-9); out = f'{D}/twiusd_biden_{tag}.npy'
else:
    from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage
    torch.serialization.add_safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage, collections.OrderedDict])
    base = GLBD if ds in GLB else D; d = torch.load(f'{base}/{ds}.pt', weights_only=True)
    E = encode(list(d.raw_texts), 256, 16); out = f'{base}/{ds}_{tag}.npy'
np.save(out, E); print('saved', out, E.shape, flush=True)
