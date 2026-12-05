"""Convert MGTAB (bot, stance) and standardised Cresci-15 (GraphDetec release, CC BY-NC-ND 4.0, research use) to npz.
Keys: txt (LM text embedding), prop (profile properties), edge_index, edge_type (0 follower, 1 friend), groups (txt chunk sizes), y, tr/va/te.
MGTAB: features = 20 property cols (MinMax) + 768 LaBSE tweet cols; edges = follower(0)+friend(1) as in the paper's Table 5;
       split = official code (Dataset.py): contiguous 70/20/10 (node order is already shuffled).
Cresci-15: txt = [description, tweets] (768 each), prop = [num, cat]; official train/val/test idx.
Usage: prep_mgtab.py <MGTAB dir> <Cresci-15 dir> <out dir>"""
import sys, os, numpy as np, torch
mg, cr, out = sys.argv[1:4]
L = lambda d, f: torch.load(os.path.join(d, f), weights_only=True)
X = L(mg, 'features.pt').numpy(); ei = L(mg, 'edge_index.pt'); et = L(mg, 'edge_type.pt')
keep = (et <= 1) & (ei[0] != ei[1]); ei = ei[:, keep].numpy(); et = et[keep].numpy(); N = X.shape[0]; idx = np.arange(N)
sp = dict(tr=idx[:int(.7 * N)], va=idx[int(.7 * N):int(.9 * N)], te=idx[int(.9 * N):])
for task, f in (('mgtab_bot', 'labels_bot.pt'), ('mgtab_stance', 'labels_stance.pt')):
    np.savez(os.path.join(out, task + '.npz'), txt=X[:, 20:], prop=X[:, :20], edge_index=ei, edge_type=et, y=L(mg, f).numpy(), groups=np.array([768]), **sp)
ei = L(cr, 'edge_index.pt'); et = L(cr, 'edge_type.pt'); m = ei[0] != ei[1]; ei = ei[:, m].numpy(); et = et[m].numpy()
np.savez(os.path.join(out, 'cresci15.npz'), txt=np.c_[L(cr, 'des_tensor.pt').numpy(), L(cr, 'tweets_tensor.pt').numpy()],
         prop=np.c_[L(cr, 'num_properties_tensor.pt').numpy(), L(cr, 'cat_properties_tensor.pt').numpy()], edge_index=ei, edge_type=et, groups=np.array([768, 768]),
         y=L(cr, 'label.pt').numpy(), tr=L(cr, 'train_idx.pt').numpy(), va=L(cr, 'val_idx.pt').numpy(), te=L(cr, 'test_idx.pt').numpy())
print('done')
