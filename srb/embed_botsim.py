"""Per-user content features for BotSim-24 (content only, no metadata): mean bge-small embedding of up to K texts.
Output: feats.npz with ids, y, emb (N x 384)."""
import csv, json, sys, random, re
import numpy as np, torch
from transformers import AutoTokenizer, AutoModel

D, OUT, K = sys.argv[1], sys.argv[2], 20
rng = random.Random(0)
users = list(csv.DictReader(open(D + '/users.csv', encoding='utf-8')))
ids = [u['user_id'] for u in users]; y = np.array([0 if i < 1907 else 1 for i in range(len(ids))])
data = json.load(open(D + '/upc.json', encoding='utf-8'))
RE = re.compile(r"(https?://\S+|www\.\S+)")
def texts(r):
    out = [p.get('posts') or '' for p in r.get('posts') or []]
    for k in ('comment_1', 'comment_2'):
        out += [c.get('comment_body') or '' for c in r.get(k) or []]
    out = [RE.sub(' ', t).strip() for t in out]
    return [t for t in out if t and t not in ('[deleted]', '[removed]')]
T = []
for u in ids:
    t = texts(data.get(u, {}))
    T.append(rng.sample(t, min(K, len(t))) if t else [''])
name = 'BAAI/bge-small-en-v1.5'
tok = AutoTokenizer.from_pretrained(name); model = AutoModel.from_pretrained(name).eval()
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; model.to(dev)
flat = [(i, t) for i, ts in enumerate(T) for t in ts]
E = np.zeros((len(flat), 384), np.float32)
with torch.no_grad():
    for s in range(0, len(flat), 256):
        b = [t for _, t in flat[s:s + 256]]
        x = tok(b, padding=True, truncation=True, max_length=96, return_tensors='pt').to(dev)
        h = model(**x).last_hidden_state[:, 0]
        E[s:s + 256] = torch.nn.functional.normalize(h, dim=-1).cpu().numpy()
        if s % 10240 == 0: print(s, '/', len(flat), flush=True)
emb = np.zeros((len(ids), 384), np.float32); cnt = np.zeros(len(ids))
for (i, _), e in zip(flat, E): emb[i] += e; cnt[i] += 1
emb /= cnt[:, None]
np.savez(OUT, ids=np.array(ids), y=y, emb=emb)
print('saved', emb.shape)
