"""G26: combine the 5 fold jobs of each seed into the stack2 FTP file, with the same rule as stack2 oof():
train node of fold f -> probs of the model that did NOT train on fold f; every other node -> mean of the 5 fold models.
Usage: python assemble_ft.py <data .json.gz> <job dir> <out .npz> [seeds=2]"""
import sys, json, gzip, numpy as np
src, jd, out = sys.argv[1:4]; NS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
with (gzip.open(src, 'rt', encoding='utf-8') if src.endswith('.gz') else open(src, encoding='utf-8')) as f: D = json.load(f)
ds = D['ds']; y = np.array(D['y']); tr, va, te = (np.array(D[k]) for k in ('tr', 'va', 'te')); N = len(y)
R = dict(tr=tr)
for sd in range(NS):
    fid = np.array(D[f'fold_s{sd}']); R[f'fold_s{sd}'] = fid; S = np.zeros((N, D['K'])); m = np.ones(N, bool); m[tr] = False
    for fo in range(5):
        z = np.load(f'{jd}/{ds}_s{sd}_f{fo}.npz'); p = z['P'].astype(np.float64); S[m] += p[m] / 5; S[tr[fid == fo]] = p[tr[fid == fo]]
        print(f'  {ds} s{sd} f{fo}: val {100 * float(z["val"]):.2f} epoch {int(z["epoch"])} model {z["model"]}')
    R[f'P_s{sd}'] = S.astype(np.float32)
    acc = lambda I: 100 * (S[I].argmax(1) == y[I]).mean()
    print(f'{ds} seed {sd}: OOF train acc {acc(tr):.2f}  val {acc(va):.2f}  test {acc(te):.2f}')
np.savez_compressed(out, **R); print('saved', out)
