"""Cache mean-pooled hidden states of selected layers of a local 4-bit mlx LLM (free, already downloaded) for every node text.
Usage: cache_mlx.py <glbench .pt> <out .pt> <mlx model id> [maxtok]. Output float16 tensor [L, N, d]."""
import sys, collections, time, numpy as np, torch, mlx.core as mx
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
torch.serialization.add_safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage, collections.OrderedDict])
pt, out, name = sys.argv[1:4]; MAXTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 96
d = torch.load(pt, weights_only=True); texts = [t if t.strip() else ' ' for t in d.raw_texts]
model, tok = load(name); inner = model.model; nl = len(inner.layers)
LAYERS = sorted({nl // 4 - 1, nl // 2 - 1, 3 * nl // 4 - 1, nl - 1})
res = np.zeros((len(LAYERS), len(texts), inner.embed_tokens.weight.shape[1] if hasattr(inner.embed_tokens, 'weight') else 0), np.float16) if False else None
t0 = time.time()
for i, t in enumerate(texts):
    ids = tok.encode(t)[:MAXTOK]; h = inner.embed_tokens(mx.array([ids])); mask = create_attention_mask(h, None); keep = []
    for li, layer in enumerate(inner.layers):
        h = layer(h, mask, cache=None)
        if li in LAYERS: keep.append((inner.norm(h) if li == nl - 1 else h)[0].mean(0))
    v = np.array(mx.stack(keep).astype(mx.float32))
    if res is None: res = np.zeros((len(LAYERS), len(texts), v.shape[1]), np.float16); print('layers', LAYERS, 'dim', v.shape[1], flush=True)
    res[:, i] = np.clip(v, -6e4, 6e4)
    if i % 1000 == 0: print(i, '/', len(texts), f'{time.time() - t0:.0f}s', flush=True)
torch.save(torch.from_numpy(res), out); print('saved', res.shape, f'{time.time() - t0:.0f}s')
