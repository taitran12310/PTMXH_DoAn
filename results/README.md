# Kết quả thực nghiệm

Thư mục này chứa log của các lần chạy, lệnh đã dùng để chạy và các hình trong báo cáo. Phần lớn log là đầu ra in ra màn hình của `llmfe/stack2.py`, gồm độ chính xác của từng mô hình con (E1, E3, ...) và của bộ gộp (OURS); các log còn lại là đầu ra của script tổng hợp hoặc kiểm định. Mã thí nghiệm G1 đến G34 khớp với các mục ADDENDUM ở đầu `llmfe/stack2.py`, nơi ghi ngưỡng đánh giá trước khi chạy.

Không có tệp dự đoán từng nút (`.npz`), vì các tệp này chứa nhãn của dữ liệu gốc và giấy phép của Cresci-15, MGTAB, TwiUSD không cho phân phối lại.

## Cấu trúc

- `logs/`: log của từng thí nghiệm, tên tệp theo mã thí nghiệm.
  - `finetune_kaggle/`: log tinh chỉnh Qwen2.5 trên Kaggle (hai GPU T4).
  - `finetune_7b/`: log chạy bản 7B trên GPU thuê và log ghép kết quả.
- `queue/`: các lệnh chạy (`g*_queue.sh`) đúng như đã dùng, nên vẫn trỏ tới thư mục làm việc `~/doan_work` và không phải log nào cũng có tệp lệnh riêng. `agg_fb.py` tổng hợp `logs/fair_fb.txt` theo từng bộ.
- `figs/`: hai hình trong báo cáo và script vẽ. `fig_pipeline_v2.py` vẽ Hình 3.1, `fig_g27_v2.py` vẽ Hình 5.1 từ `logs/g26_ft_*.txt`; chạy lại hai script này cho ra đúng hai tệp hình hiện có.

## Tra cứu theo báo cáo

| Mục báo cáo | Nội dung | Log |
|---|---|---|
| 3.3 | Bộ gộp chỉ học trên tập huấn luyện và bước kiểm tra trên tập kiểm định | `fair_official.txt`, `fair_other5.txt`, `fair_reddit.txt`, `fair_fb.txt` |
| 3.4 | Cora: bộ gộp học trên tập kiểm định 85.12, chỉ học trên tập huấn luyện 81.37 | `recovered_1127_runs.txt` (khối 27/11 19:58 và khối 27/11 20:30, khoảng dòng 866 đến 912; khối 81.37 là đoạn chép lại, chỉ còn một phần mô hình con) |
| 4.1 | Tỉ lệ đồng chất (Bảng 4.1), độ dài tiểu sử Instagram | `g33ab.txt`, `g33g_insta_len.txt` |
| 4.2 | Thời gian và bộ nhớ | `g33e_cost.txt` |
| 4.4, Bảng 4.2 | Hệ chính: Cresci-15 98.53 và BotRGCN 98.77 | `g9_brg.txt`, `g11_cresci.txt` |
| 4.4, Bảng 4.2 | Hệ chính: Instagram 66.78, Fox8, BotSim, TwiUSD theo từng lần chia | `fair_fb.txt` (tổng hợp bằng `queue/agg_fb.py`); trung bình 5 lần chia ở `g34b_ablate.txt` |
| 4.4, Bảng 4.2 | Hệ chính: Reddit 71.25 (2 giá trị khởi tạo, có lưu dự đoán) | `g7_ego.txt`, `g11_ens_saved.txt`; lần chạy 3 giá trị khởi tạo (71.23) ở `fair_fb.txt` |
| 4.3, 4.4 | Mô hình so sánh MLP, GCN, SAGE, GAT | `g23_base.txt`; GCN tự tinh chỉnh trên Reddit 69.97 và các cấu hình thăm dò ở `recovered_1127_runs.txt` |
| 4.4 | Correct & Smooth (Bảng 4.3) | `g33c_cs.txt` |
| 4.4 | Fox8 sau khi bỏ câu tự lộ | `g33d_fox8f.txt`, `g33d_counts.txt`, `g33d_prep.txt` |
| 4.5 | Khoảng tin cậy, macro-F1, bỏ lần lượt từng mô hình con, McNemar, hiệu chỉnh Nadeau và Bengio | `g22_sig.txt`, `g33f_f1.txt`, `g34_cpu.txt`, `g34b_ablate.txt`, `g34c_cresci.txt`, `g34c_reddit.txt`, `g34d_nb.txt` |
| 5.1 | Đóng góp của văn bản; LLM giữ nguyên trọng số | `g25_abl.txt`, `g25_result.txt` |
| 5.2 | Văn bản theo bậc nút | `g29_savep.txt`, `g29_result.txt` |
| 5.3 | Qwen3-Embedding thay và thêm cạnh bge-small; đối chứng bge-large (trung bình 5 lần chia tính từ số theo từng lần chia) | `g31_result.txt`, `g32_result.txt`, `g34_gpu.txt`, `g34e_bgel.txt` |
| 5.4, Bảng 5.5, Hình 5.1 | LLM tinh chỉnh 1.5B, 3B, 7B | `g26_ft_*.txt`, `g26_result_*.txt`, `g27_result.txt`, `finetune_kaggle/`, `finetune_7b/` |
| 5.4 | Dự đoán của LLM làm đặc trưng cho GCN | `g28_1.5b.txt`, `g28_3b.txt`, `g28_7b.txt`, `g28_result.txt` |
| 5.6 | Nguyên mẫu theo hướng cạnh | `g1_dir.txt` |
| 5.6 | Instagram thêm tầng ẩn LLM làm nguồn nguyên mẫu (67.14; mô hình con tốt nhất 67.41) | `g2_insta.txt` |
| 5.6 | C&S áp lên đầu ra của bộ gộp (dừng sớm, Reddit chưa chạy xong) | `g45_ours.txt` |
| 5.6 | Tách nút và lân cận | `g7_ego.txt` |
| 5.6 | Quan hệ suy ra từ văn bản | `g8_irel.txt` |
| 5.6 | Chọn mô hình con tham lam | `g11_cresci.txt`, `g11_ens_saved.txt` |
| 5.6 | Hỏi LLM trực tiếp | `g12_prior.txt` |
| 5.6 | Đặc trưng LLM 4096 chiều của GLBench | `g13_glbx.txt` |
| 5.6 | Tự huấn luyện bằng nhãn giả | `g14_self.txt` |
| 5.6 | Gộp theo bậc nút | `g30_degfuse.txt` |
| Phụ lục A | MGTAB và Cresci-15 đủ nhãn: số của hệ | `fair_official.txt`, `fair_fb.txt`; xác nhận BotRGCN trên MGTAB ở `g9c_brg.txt` |
| Phụ lục A | Quan hệ của MGTAB | `g6_rel.txt`, `g6a_union.txt`, `g6ac_union.txt`, `g6c_rel.txt` |
| Phụ lục A | MGTAB so với RGT công bố, 10 lần chia | `g24_split.txt`, `g24_result_full.txt` (10 lần chia, số dùng trong báo cáo); `g24_result.txt` là bản 6 lần chia trước đó |
| Phụ lục A | Thí nghiệm ít nhãn và chọn nút để gán nhãn | `g3_ours.txt`, `g3_rgt.txt`, `g4_ours.txt`, `g4_rgt.txt`, `g16_fl.txt`, `g17_stance.txt`, `g18_rgt_fl.txt`, `g19_twiusd.txt`, `g20_cite.txt`, `g21_fp.txt`, `b2_al_pilot.txt`, `b2_al_robust.txt` |

## Kết quả không có log

Một số con số trong báo cáo không còn log riêng:

- RGT tái lập khi đủ nhãn (Cresci-15 98.03, MGTAB bot 89.65, lập trường 85.02): chỉ được ghi lại trong các mục ADDENDUM của `llmfe/stack2.py`.
- GCN tự tinh chỉnh trên Instagram (66.42) và MLP 65.72.
- Ba hướng ở mục 5.6: LLM tự viết đặc trưng, GNN nhiều kênh và chọn tầng LLM không cần nhãn. Mã nằm ở `llmfe/llmfe*.py`, `llmfe/mcgnn.py`, `llmfe/layersel.py`.

`recovered_1127_runs.txt` là đầu ra của các lần chạy ngày 25 và 27/11 chỉ in ra màn hình, được chép lại từ nhật ký phiên làm việc.
