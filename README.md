# Lịch sử ghi ngưỡng trước khi chạy

Nhánh này giữ các commit dùng để đối chiếu với mục 3.5 của báo cáo: ở thí nghiệm theo kích thước LLM (bản 7B chạy ngày 06/12), các thí nghiệm ngày 06/12, 07/12 và đợt kiểm tra cuối ngày 08/12 (G34), ngưỡng đánh giá được ghi vào chú thích đầu tệp `llmfe/stack2.py` (các mục ADDENDUM) và commit trước khi chạy. Thời điểm commit giữ nguyên như trong kho làm việc gốc. Commit đầu tiên là toàn bộ mã nguồn lúc 05/12 23:13; commit `vast` tiếp theo gộp các thay đổi lệnh chạy bản 7B trên GPU thuê, mang thời điểm của thay đổi cuối cùng.

Nội dung đã được làm sạch giống nhánh `main`: chỉ giữ mã nguồn mà báo cáo dùng, bỏ các tệp ghi chú và đường dẫn cá nhân. Mã nguồn đầy đủ, log thí nghiệm và hướng dẫn tải dữ liệu xem ở nhánh `main`.

| Thí nghiệm | Commit ghi ngưỡng | Commit mã |
|---|---|---|
| G27: LLM tinh chỉnh theo kích thước, điều kiện chạy bản 7B (mục 5.4) | 05/12 23:13 (ADDENDUM 29, 29b) | các thay đổi lệnh chạy từ 05/12 23:54 đến 06/12 14:34, gộp thành một commit mang thời điểm 06/12 14:34; log chạy 7B bắt đầu 06/12 13:59 giờ Việt Nam (06:59 UTC) ở `results/logs/finetune_7b/` của nhánh `main` |
| G28: dự đoán LLM làm đặc trưng cho GCN (mục 5.4) | 06/12 20:48 | 06/12 20:50 |
| G29: văn bản theo bậc nút (mục 5.2) | 06/12 22:37 | 07/12 00:17 (`deg_sum.py`, sửa lại 23 giây sau) |
| G30: gộp theo bậc nút (mục 5.6) | 07/12 00:17, cùng commit với mã (`deg_fuse.py`) | |
| G31: thay bge-small bằng Qwen3-Embedding (mục 5.3) | 07/12 01:54 | 07/12 05:24 |
| G32: thêm mô hình con trên nhúng LLM (mục 5.3) | 07/12 09:48, cùng commit với mã câu hướng dẫn | |
| G33: tỉ lệ đồng chất, Correct & Smooth, Fox8 bỏ câu tự lộ, chi phí (mục 4.1 đến 4.4) | không có: ngưỡng và mã commit cùng lúc 08/12 02:52, sau khi đã chạy (xem mục 3.5 của báo cáo) | 08/12 02:52 |
| G34: macro-F1, bỏ từng mô hình con, McNemar, Nadeau và Bengio, bge-large (mục 4.4, 4.5, 5.3) | 08/12 09:59 | 08/12 10:50 |
