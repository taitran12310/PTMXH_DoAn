"""Hình 1 — sơ đồ quy trình (vẽ bằng matplotlib, xuất hinh_quytrinh.png cạnh script; Hình 3.1 của báo cáo)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family'] = 'Times New Roman'
fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200); ax.set_xlim(0, 110); ax.set_ylim(0, 56); ax.axis('off')
C = dict(src='#E8EEF7', enc='#FFF2CC', exp='#E2F0D9', st='#FCE4D6', out='#EDE7F6')
def box(x, y, w, h, t, c, fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4', fc=C[c], ec='#444', lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', color='#333', lw=0.9))
box(1, 40, 15, 8, 'Văn bản nút\n(bio, bài đăng, tóm tắt)', 'src', 8.5)
box(1, 12, 15, 8, 'Đồ thị\n(+ nhiều loại quan hệ)', 'src', 9.3)
box(21, 40, 17, 8, 'Mô hình ngôn ngữ\nbge-small / tầng ẩn LLM\n/ LLM tinh chỉnh (LoRA)', 'enc', 8.7)
box(21, 27, 17, 8, 'Độ tương đồng với\nnguyên mẫu lớp\n(0, 1 và 2 bước nhảy)', 'enc', 8.9)
box(21, 12, 17, 8, 'Đặc trưng cấu trúc\n+ nhãn lân cận', 'enc', 9.5)
ex = ['GCN trên văn bản', 'GCN / MLP trên nguyên mẫu', 'MLP trên văn bản + cấu trúc', 'MLP trên cấu trúc',
      'Lan truyền nhãn', 'Mô hình đa quan hệ', 'LLM tinh chỉnh']
for i, t in enumerate(ex): box(44, 49 - i * 7, 19, 4.6, t, 'exp', 8.2)
box(68, 24, 14, 10, 'Dự đoán chéo\n5 phần trên\ntập huấn luyện', 'st')
box(86, 33, 21, 9, 'Bộ gộp hồi quy logistic\nchỉ học trên\ntập huấn luyện', 'st', 9.5)
box(86, 16, 21, 9, 'Kiểm tra trên tập kiểm định:\nbộ gộp kém mô hình con\ntốt nhất thì dùng mô hình đó', 'out', 8.4)
box(91, 2, 11, 6, 'Dự đoán', 'out')
arr(16.6, 44, 20.6, 44); arr(29.5, 39.6, 29.5, 35.4); arr(16.6, 16, 20.6, 16); arr(16.6, 18, 20.6, 29)
for i in range(7):
    yy = 49 - i * 7 + 2.3
    src = (38.4, 44) if i in (0, 2, 6) else (38.4, 31) if i == 1 else (38.4, 16)
    arr(*src, 43.6, yy); arr(63.4, yy, 67.6, 29)
arr(82.4, 31, 85.6, 37); arr(96.5, 32.6, 96.5, 25.4); arr(96.5, 15.6, 96.5, 8.4)
import os; plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hinh_quytrinh.png'), bbox_inches='tight', facecolor='white')
