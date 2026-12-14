"""Reproduce the MGTAB-paper baselines with the authors' own code path (github.com/GraphDetec/MGTAB: models.py,
Cresci15-GNN.py, MGTAB-GNN.py), to find out why our BotRGCN-style expert E8 on Cresci-15 (95.66) is below the
published BotRGCN (98.5).
Differences between the official scripts and our protocol (read from the source, 2026-11-26):
  P1 Cresci-15: Dataset.py SWAPS the files: val = test_idx.pt (535 nodes), test = val_idx.pt (1058 nodes).
  P2 MGTAB: MGTAB-GNN.py / RGT.py re-shuffle the 70/20/10 split with sklearn shuffle(random_state=seed) per seed;
     Dataset.py's contiguous split is overwritten.
  P3 Model selection: val acc taken from the TRAINING forward pass (dropout on), every epoch; test acc reported at that epoch.
  P4 Hyper-parameters: hidden 256, lr 1e-3, AdamW, wd 5e-3 (Cresci) / 5e-4 (MGTAB), dropout .3, 200 epochs, kaiming init.
  RGT (RGT.py): hidden 128, out_channel 64, 4 transformer heads, 4 semantic heads, dropout .5, lr 1e-3, wd 5e-3, 200 epochs;
     RGT.py's default split seeds are 1..5 (the GNN script uses 0..4) -> seeds argument may be a range "a-b".
  Models copied verbatim from models.py / layer.py (incl. reusing the same RGCN layer twice, and BotRGCN's hard-coded column indices).
protocol 'official' = P1+P2+P3+P4;  protocol 'ours' = official idx files unswapped / contiguous MGTAB split, eval-mode val.
G18 (02/12 ~01:20, written BEFORE the run): SELIDX=<path with {sd}> replaces the train set by the facility-location
  selection made for stack2 (fl_idx.py, file per split = seed), asserted to be a subset of this seed's train split.
  Runs: task stance, RGT official, seeds 1-4, SELIDX for 1% and 2%. PRE-REGISTERED criterion G18: mean over the 8 cells
  of (OURS-FAIR+FB on FL, from G16/G17) - (RGT on the SAME FL set) >= +1.0, and OURS ahead in >= 6 of 8 cells.
  Also reported: RGT-FL - RGT-random on splits 1-2 (does FL help RGT too?).
G21 (02/12 ~12:15, written BEFORE the run): same SELIDX mechanism with the FeatProp sets (llmfe/fp_idx.py), stance,
  seeds 1-4, 1% and 2%. Criterion G21b is pre-registered in llmfe/stack2.py ADDENDUM 24.
Usage: repro_official.py <cresci dir> <mgtab dir> <task: cresci15|bot|stance> <models comma> <protocols comma> [seeds]"""
import sys, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GCNConv, RGCNConv, TransformerConv
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score, f1_score
torch.set_num_threads(int(os.environ.get("NTH", 8)))
cr, mg, task, models, protos = sys.argv[1:6]; sa = sys.argv[6] if len(sys.argv) > 6 else '5'
SEEDS = range(int(sa.split('-')[0]), int(sa.split('-')[1]) + 1) if '-' in sa else range(int(sa))
L = lambda p: torch.load(p, weights_only=True)

class BotRGCN(nn.Module):  # models.py (MGTAB repo), verbatim
    def __init__(s, emb, h=128, out=3, rn=2, dp=.3):
        super().__init__(); s.dp = dp
        s.t = nn.Sequential(nn.Linear(768, int(h * 3 / 4)), nn.LeakyReLU())
        s.n = nn.Sequential(nn.Linear(10, int(h / 8)), nn.LeakyReLU()); s.b = nn.Sequential(nn.Linear(10, int(h / 8)), nn.LeakyReLU())
        s.inp = nn.Sequential(nn.Linear(h, h), nn.LeakyReLU()); s.rgcn = RGCNConv(h, h, num_relations=rn)
        s.o1 = nn.Sequential(nn.Linear(h, h), nn.LeakyReLU()); s.o2 = nn.Linear(h, out)
    def forward(s, f, ei, et):
        x = torch.cat((s.t(f[:, -768:]), s.n(f[:, [4, 6, 7, 8, 10, 11, 12, 13, 14, 15]]), s.b(f[:, [1, 2, 3, 5, 9, 16, 17, 18, 19, 20]])), 1)
        x = s.rgcn(s.inp(x), ei, et); x = F.dropout(x, s.dp, s.training); x = s.rgcn(x, ei, et); return s.o2(x)

class RGCN(nn.Module):
    def __init__(s, emb, h=128, out=3, rn=2, dp=.3):
        super().__init__(); s.dp = dp; s.inp = nn.Sequential(nn.Linear(emb, h), nn.LeakyReLU())
        s.rgcn1 = RGCNConv(h, h, num_relations=rn); s.rgcn2 = RGCNConv(h, h, num_relations=rn)
        s.o1 = nn.Sequential(nn.Linear(h, h), nn.LeakyReLU()); s.o2 = nn.Linear(h, out)
    def forward(s, f, ei, et):
        x = s.rgcn1(s.inp(f), ei, et); x = F.dropout(x, s.dp, s.training); x = s.rgcn1(x, ei, et); return s.o2(x)

class GCN(nn.Module):
    def __init__(s, emb, h=128, out=3, rn=2, dp=.3):
        super().__init__(); s.dp = dp; s.inp = nn.Sequential(nn.Linear(emb, h), nn.LeakyReLU())
        s.g1, s.g2 = GCNConv(h, h), GCNConv(h, h); s.o1 = nn.Sequential(nn.Linear(h, h), nn.LeakyReLU()); s.o2 = nn.Linear(h, out)
    def forward(s, f, ei, et):
        x = s.g1(s.inp(f), ei); x = F.dropout(x, s.dp, s.training); x = s.g2(x, ei); return s.o2(x)

class SemAtt(nn.Module):  # layer.py SemanticAttention, verbatim
    def __init__(s, c, nh, hs=128):
        super().__init__(); s.nh = nh; s.att = nn.ModuleList([nn.Sequential(nn.Linear(c, hs), nn.Tanh(), nn.Linear(hs, 1, bias=False)) for _ in range(nh)])
    def forward(s, z):
        o = 0
        for a in s.att: beta = torch.softmax(a(z).mean(0), 0); o = o + (beta.expand((z.shape[0],) + beta.shape) * z).sum(1)
        return o / s.nh

class RGTLayer(nn.Module):  # layer.py, verbatim (2 relations)
    def __init__(s, ne, c, oc, th, sh, dp):
        super().__init__(); s.gate = nn.Sequential(nn.Linear(c + oc, c), nn.Sigmoid()); s.ne = ne
        s.tl = nn.ModuleList([TransformerConv(c, oc, heads=th, dropout=dp, concat=False) for _ in range(ne)]); s.sa = SemAtt(oc, sh)
    def forward(s, f, ei, et):
        z = []
        for i in range(s.ne):
            u = s.tl[i](f, ei[:, et == i]).flatten(1); a = s.gate(torch.cat((u, f), 1)); z.append(torch.tanh(u) * a + f * (1 - a))
        return s.sa(torch.stack(z, 1))

class RGT(nn.Module):  # models.py RGT, verbatim (same RGT layer applied twice)
    def __init__(s, emb, h=128, out=3, rn=2, dp=.5, oc=64):
        super().__init__(); s.l1 = nn.Linear(emb, h); s.r1 = RGTLayer(rn, h, h, 4, 4, dp); s.o1 = nn.Linear(h, oc); s.o2 = nn.Linear(oc, out)
        s.drop = nn.Dropout(dp); s.act = nn.LeakyReLU()
        for m in s.modules():
            if isinstance(m, nn.Linear): nn.init.kaiming_uniform_(m.weight);  m.bias is not None and m.bias.data.fill_(0.)
    def forward(s, f, ei, et):
        x = s.drop(s.act(s.l1(f))); x = s.act(s.r1(x, ei, et)); x = s.act(s.r1(x, ei, et)); return s.o2(s.drop(s.act(s.o1(x))))

if task == 'cresci15':
    x = torch.cat([L(cr + '/cat_properties_tensor.pt'), L(cr + '/num_properties_tensor.pt'), L(cr + '/des_tensor.pt'), L(cr + '/tweets_tensor.pt')], 1)
    y = L(cr + '/label.pt'); ei = L(cr + '/edge_index.pt'); et = L(cr + '/edge_type.pt'); WD = 5e-3
    a, b, c = L(cr + '/train_idx.pt').numpy(), L(cr + '/val_idx.pt').numpy(), L(cr + '/test_idx.pt').numpy()
    split = lambda proto, sd: (a, c, b) if proto == 'official' else (a, b, c)  # P1: official val=test_idx.pt, test=val_idx.pt
else:
    x = L(mg + '/features.pt').float(); y = L(mg + f'/labels_{task}.pt'); ei = L(mg + '/edge_index.pt'); et = L(mg + '/edge_type.pt'); WD = 5e-4
    k = et <= 1; ei, et = ei[:, k], et[k]; N = len(y)
    def split(proto, sd):
        idx = shuffle(np.arange(N), random_state=sd) if proto == 'official' else np.arange(N)  # P2
        return idx[:int(.7 * N)], idx[int(.7 * N):int(.9 * N)], idx[int(.9 * N):]
K = int(y.max()) + 1; ys = y.numpy()

def run(Model, proto, sd):
    torch.manual_seed(sd); np.random.seed(sd); tr, va, te = split(proto, sd)
    if os.environ.get('LOWLAB'):
        from sklearn.model_selection import train_test_split
        _t = np.sort(np.asarray(tr)); tr = np.sort(train_test_split(_t, train_size=float(os.environ['LOWLAB']), stratify=ys[_t], random_state=0)[0])
    if os.environ.get('SELIDX'):
        S = np.sort(np.load(os.environ['SELIDX'].format(sd=sd))); assert np.isin(S, tr).all(), 'SELIDX not inside train split'
        tr = S; print(f'    SELIDX seed {sd}: |tr|={len(tr)} counts {np.bincount(ys[tr], minlength=K)}', flush=True)
    if Model is RGT: m = RGT(x.shape[1], 128, K, 2, .5); wd = 5e-3
    else:
        m = Model(x.shape[1], 256, K, 2, .3); wd = WD
        m.apply(lambda l: nn.init.kaiming_uniform_(l.weight) if type(l) == nn.Linear else None)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd); best, res = -1, None
    for ep in range(200):
        m.train(); out = m(x, ei, et); loss = F.cross_entropy(out[tr], y[tr])
        p_tr = out.argmax(1).numpy(); opt.zero_grad(); loss.backward(); opt.step()
        if proto == 'official': v = accuracy_score(ys[va], p_tr[va])  # P3; the eval pass is only needed when val improves
        if proto != 'official' or v > best:
            m.eval()
            with torch.no_grad(): p_ev = m(x, ei, et).argmax(1).numpy()
            if proto != 'official': v = accuracy_score(ys[va], p_ev[va])
        if v > best: best, res = v, (accuracy_score(ys[te], p_ev[te]) * 100, f1_score(ys[te], p_ev[te], average='macro') * 100)
    return res

print(f'== {task}  N={len(y)} K={K} edges={ei.shape[1]}', flush=True)
for mn in models.split(','):
    for proto in protos.split(','):
        t0 = time.time(); r = np.array([run({'BotRGCN': BotRGCN, 'RGCN': RGCN, 'GCN': GCN, 'RGT': RGT}[mn], proto, sd) for sd in SEEDS])
        print(f'    per seed {list(SEEDS)}: ' + ' '.join(f'{a:.2f}' for a in r[:, 0]), flush=True)
        print(f'  {mn:8s} {proto:9s} acc={r[:, 0].mean():6.2f}±{r[:, 0].std():.2f}  macroF1={r[:, 1].mean():6.2f}  ({time.time() - t0:.0f}s)', flush=True)
