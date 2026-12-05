"""G12: zero-shot LLM prior per node (no labels used). Asks a local 4-bit mlx chat LLM whether the node text belongs to
label_name[1] rather than label_name[0]; stores logit(Yes) - logit(No) of the first answer token.
Usage: prior_mlx.py <glbench .pt> <out .npy> <mlx model id> [maxtok] [limit]"""
import sys, collections, time, numpy as np, torch, mlx.core as mx
from mlx_lm import load
from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
torch.serialization.add_safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage, collections.OrderedDict])
pt, out, name = sys.argv[1:4]; MAXTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 96
d = torch.load(pt, weights_only=True); ln = list(d.label_name); texts = [t if t.strip() else '(empty)' for t in d.raw_texts]
if len(sys.argv) > 5: texts = texts[:int(sys.argv[5])]
model, tok = load(name)
yes = [tok.encode(w, add_special_tokens=False)[0] for w in ('Yes', ' Yes')]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ('No', ' No')]
res = np.zeros(len(texts), np.float32); t0 = time.time()
for i, t in enumerate(texts):
    body = tok.decode(tok.encode(t, add_special_tokens=False)[:MAXTOK])
    msg = [{'role': 'user', 'content': f'Social network profile text:\n"""{body}"""\n\nIs this account one of the "{ln[1]}" rather than the "{ln[0]}"? Answer with Yes or No only.'}]
    ids = tok.apply_chat_template(msg, add_generation_prompt=True)
    h = model.model(mx.array([ids]))[:, -1:]
    lg = (model.lm_head(h) if hasattr(model, 'lm_head') else model.model.embed_tokens.as_linear(h))[0, -1].astype(mx.float32); lg = np.array(lg)
    res[i] = np.logaddexp.reduce(lg[yes]) - np.logaddexp.reduce(lg[no])
    if i % 1000 == 0: print(i, '/', len(texts), f'{time.time() - t0:.0f}s', flush=True)
np.save(out, res); print('saved', res.shape, f'{time.time() - t0:.0f}s')
