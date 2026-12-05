"""bge-small CLS embeddings (normalized) of node raw texts for a GLBench .pt file."""
import sys, collections, numpy as np, torch
from transformers import AutoTokenizer, AutoModel
from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
torch.serialization.add_safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage, collections.OrderedDict])
d = torch.load(sys.argv[1], weights_only=True); T = [t if t.strip() else ' ' for t in d.raw_texts]
name = 'BAAI/bge-small-en-v1.5'; tok = AutoTokenizer.from_pretrained(name); m = AutoModel.from_pretrained(name).eval().to('mps')
order = sorted(range(len(T)), key=lambda i: len(T[i])); E = np.zeros((len(T), 384), np.float32)
with torch.no_grad():
    for b in range(0, len(order), 128):
        ii = order[b:b + 128]; x = tok([T[i] for i in ii], padding=True, truncation=True, max_length=256, return_tensors='pt').to('mps')
        E[ii] = torch.nn.functional.normalize(m(**x).last_hidden_state[:, 0], dim=-1).cpu().numpy()
np.save(sys.argv[2], E); print('saved', E.shape)
