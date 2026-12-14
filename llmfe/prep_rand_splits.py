"""Write BotSim-24 / fox8-23 / TwiUSD-Biden with the 60/20/20 stratified random splits
(train_test_split random_state = split seed s), in the npz format read by llmfe.load: <ds>_s{s}.npz."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import D
from sklearn.model_selection import train_test_split
for ds in ('botsim', 'fox8', 'twiusd_biden'):
    z = np.load(f'{D}/{ds}.npz'); y = z['y']; N = len(y)
    for s in range(5):
        tr, rest = train_test_split(np.arange(N), train_size=.6, stratify=y, random_state=s)
        va, te = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=s)
        np.savez(f'{D}/{ds}_s{s}.npz', y=y, edge_index=z['edge_index'], txt=z['emb'], prop=np.zeros((N, 0), np.float32), tr=tr, va=va, te=te)
    print(ds, N, z['emb'].shape, z['edge_index'].shape, np.bincount(y))
