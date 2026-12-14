"""Hình 5.1 (G27): độ chính xác theo kích thước LLM fine-tune. Đọc results/logs/g26_ft_{1.5b,3b,7b}.txt (cỡ nào chưa có thì bỏ qua).
Trái: E16 đơn lẻ; phải: cả hệ LMFT, đường ngang nét đứt = LM (không có E16). Chạy: python results/figs/fig_g27_v2.py"""
import os, re, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")

ALL = (('1.5b', 1.5, '1.5B'), ('3b', 3, '3B'), ('7b', 7, '7B (4 bit)'))
# 7B chỉ vẽ khi có log (bản rút gọn 1.5B → 3B khi không đủ quota)
ALL = [a for a in ALL if a[0] != '7b' or os.path.exists(os.path.join(LOGS, 'g26_ft_7b.txt'))]
TAGS, XS, LAB = zip(*ALL)
DS = ('cora', 'citeseer', 'instagram', 'reddit'); NAME = dict(cora='Cora', citeseer='Citeseer', instagram='Instagram', reddit='Reddit')
R = {}
for tg in TAGS:
    f = os.path.join(LOGS, f'g26_ft_{tg}.txt')
    if not os.path.exists(f): continue
    for blk in open(f).read().split('\n== ')[1:]:
        ds = blk.split()[0]
        for key, pat in (('E16', r'E16 FT-LLM +acc= *([0-9.]+)'), ('LMFT', r'OURS-ABL-LMFT\+FB +acc= *([0-9.]+)'), ('LM', r'OURS-ABL-LM\+FB +acc= *([0-9.]+)')):
            m = re.search(pat, blk)
            if m: R[(ds, key, tg)] = float(m.group(1))

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for ds, c in zip(DS, ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728')):
    for a, key in zip(ax, ('E16', 'LMFT')):
        pts = [(x, R[(ds, key, t)]) for x, t in zip(XS, TAGS) if (ds, key, t) in R]
        if pts: a.plot(*zip(*pts), 'o-', color=c, label=NAME[ds])
    if (ds, 'LM', '1.5b') in R: ax[1].axhline(R[(ds, 'LM', '1.5b')], color=c, ls='--', lw=0.8)
for a, t in zip(ax, ('(a) LLM tinh chỉnh dùng riêng', '(b) Cả hệ có LLM (nét đứt: hệ không có LLM)')):
    a.set_xscale('log'); a.set_xticks(XS); a.set_xticklabels(LAB); a.set_xlim(XS[0] / 1.4, XS[-1] * 1.4); a.minorticks_off()
    a.set_xlabel('Kích thước Qwen2.5'); a.set_ylabel('Độ chính xác (%)'); a.set_title(t); a.grid(alpha=.3)
ax[0].legend(fontsize=9)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hinh_kichthuoc.png')
fig.savefig(out, dpi=200); print('wrote', out, '| sizes:', sorted({t for (_, _, t) in R}))
