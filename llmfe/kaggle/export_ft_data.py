"""G26 (stack2.py ADDENDUM 28): export raw texts + labels + split + the EXACT stack2 fold ids for the Kaggle fine-tuning
notebook. One gzip JSON per dataset in ~/doan_work/kaggle_ft/ (upload that folder as a PRIVATE Kaggle dataset).
Usage: export_ft_data.py [datasets=cora,citeseer,instagram,reddit] [seeds=2]"""
import sys, os, json, gzip, collections, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llmfe import graph, GLBD
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
torch.serialization.add_safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage, collections.OrderedDict])
DS = (sys.argv[1] if len(sys.argv) > 1 else 'cora,citeseer,instagram,reddit').split(','); NS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
OUT = os.path.expanduser('~/doan_work/kaggle_ft'); os.makedirs(OUT, exist_ok=True)
for ds in DS:
    G, y, tr, va, te = graph(ds); tr, va, te = (np.asarray(a) for a in (tr, va, te))
    d = torch.load(f'{GLBD}/{ds}.pt', weights_only=False); texts = [str(t) for t in d.raw_texts]
    assert len(texts) == len(y) and (d.y.numpy().ravel() == y).all(), ds
    rec = dict(ds=ds, texts=texts, y=y.tolist(), tr=tr.tolist(), va=va.tolist(), te=te.tolist(), K=int(y.max()) + 1,
               label_name=[str(x) for x in getattr(d, 'label_name', [])] or None)
    for sd in range(NS):
        fid = np.full(len(tr), -1)
        for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=sd).split(tr, y[tr])): fid[b] = f
        rec[f'fold_s{sd}'] = fid.tolist()
    with gzip.open(f'{OUT}/{ds}.json.gz', 'wt', encoding='utf-8') as f: json.dump(rec, f, ensure_ascii=False)
    L = np.array([len(t) for t in texts])
    print(f'{ds}: N={len(y)} K={rec["K"]} |tr|={len(tr)} |va|={len(va)} |te|={len(te)} text chars mean {L.mean():.0f} p95 {np.percentile(L, 95):.0f}', flush=True)
