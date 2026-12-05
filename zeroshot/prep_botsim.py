"""BotSim-24 -> zero-shot format: undirected reply graph, labels (0 human, 1 bot), bge-small content embedding (no metadata)."""
import csv, json, sys, numpy as np
D, FEATS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(FEATS); ids = list(z['ids']); y = z['y']; emb = z['emb']; pos = {u: i for i, u in enumerate(ids)}
data = json.load(open(D + '/upc.json', encoding='utf-8')); author = {}
for uid, r in data.items():
    for p in r.get('posts') or []: author[p['submission_id']] = uid
    for k in ('comment_1', 'comment_2'):
        for c in r.get(k) or []: author[c['comment_id']] = uid
E = set()
for uid, r in data.items():
    for k in ('comment_1', 'comment_2'):
        for c in r.get(k) or []:
            for par in (c.get('parent_id') or '', c.get('link_id') or ''):
                v = author.get(par[3:])
                if v and v != uid and uid in pos and v in pos: E.add((pos[uid], pos[v])); break
E = np.array(sorted(E)).T
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
np.savez(OUT, edge_index=E, y=y, emb=emb, label_name=np.array(['Human Users', 'Bot Users']))
print('saved', len(y), 'nodes', E.shape[1], 'edges', 'bots', y.sum())
