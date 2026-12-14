"""ENGINE-style cache: mean-pooled hidden states of selected layers of a frozen LLM (Qwen2.5-0.5B, free, local)
for every node text of a GLBench dataset. Output: <out>/<name>_layers.pt = float16 tensor [L, N, d]."""
import sys, collections, math, torch
from transformers import AutoTokenizer, AutoModel
from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
torch.serialization.add_safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage, collections.OrderedDict])

pt, out, MAXLEN = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 256
LAYERS = [0, 4, 8, 12, 16, 20, 24]                     # like ENGINE layer_select (7 ladders)
name = 'Qwen/Qwen2.5-0.5B-Instruct'
d = torch.load(pt, weights_only=True); texts = [t if t.strip() else ' ' for t in d.raw_texts]
tok = AutoTokenizer.from_pretrained(name); tok.padding_side = 'right'
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
model = AutoModel.from_pretrained(name, torch_dtype=torch.float16).to(dev).eval()
order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # length bucketing for speed
res = torch.zeros(len(LAYERS), len(texts), model.config.hidden_size, dtype=torch.float16)
B = 32
with torch.no_grad():
    for s in range(0, len(order), B):
        idx = order[s:s + B]
        x = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAXLEN, return_tensors='pt').to(dev)
        hs = model(**x, output_hidden_states=True).hidden_states
        m = x['attention_mask'].unsqueeze(-1).half()
        for j, l in enumerate(LAYERS):
            res[j, idx] = ((hs[l] * m).sum(1) / m.sum(1).clamp(min=1)).float().clamp(-6e4, 6e4).half().cpu()
        if (s // B) % 200 == 0: print(s, '/', len(order), flush=True)
torch.save(res, out)
print('saved', tuple(res.shape))
