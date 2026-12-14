# G27 · Chạy Qwen2.5-7B (QLoRA 4 bit) trên vast.ai

Gói này dùng để huấn luyện mô hình con E16 bằng Qwen2.5-7B. Thiết lập giữ y hệt các lần chạy 1.5B và 3B trên Kaggle:
- cùng `ft_worker.py` (có kiểm tra mã băm), cùng dữ liệu, cùng cách chia;
- cùng tham số: 256 token, lô 8×2, tốc độ học 2e-4, LoRA r=16;
- 2 seed × 5 phần × 4 bộ = 40 lượt huấn luyện.

Chỉ khác ở chỗ nén 4 bit, đã khai báo trước trong ADDENDUM 29 của `stack2.py`.

## 1. Thuê máy

- GPU: 1–2 × RTX 4090 / RTX 5090 / L40S / A6000, mỗi GPU cần ≥ 24 GB VRAM. Code tự chia việc cho tất cả GPU trên máy.
- Template: loại PyTorch có CUDA ≥ 12.8 (RTX 50xx bắt buộc CUDA 12.8). Nếu torch có sẵn trên image không chạy được thì `run.sh` tự cài torch cu128.
- Loại thuê: On-demand, không chọn Interruptible (máy có thể bị lấy lại giữa chừng).
- Ổ đĩa: ≥ 80 GB (mô hình ~15 GB, cộng thư viện).
- Driver: ≥ 570 nếu dùng RTX 50xx (xem cột driver trên vast).

## 2. Chuẩn bị một lần trên GitHub (để máy tự gửi kết quả về)

Khi chạy xong, máy vast đẩy kết quả lên nhánh `vast-results` của repo code (private) rồi tự huỷ, nên không tốn thêm tiền chờ mình tải về. Nhánh này tách hẳn khỏi `main`, không đụng vào code.

1. Repo `llm-for-gnn` phải để **Private**.
2. Vào repo đó: Settings → Deploy keys → Add deploy key, tick **Allow write access**, dán khoá công khai `~/doan_work/vast_deploy_key.pub`.
   Khoá này chỉ ghi được vào đúng repo đó. Nếu chưa có khoá, chạy `bash deploy.sh` một lần, script sẽ tạo và in ra.

## 3. Chạy

Thuê máy xong, chép lệnh SSH trên thẻ máy vast rồi chạy trên Mac (đứng ở `pilot/llmfe/vast/`):

```bash
bash deploy.sh "ssh -p PORT root@HOST"
```

`deploy.sh` kiểm tra khoá đọc được repo kết quả, gửi gói lên máy và khởi chạy `run.sh`. `run.sh` làm lần lượt:

1. Kiểm tra GPU, driver, ổ đĩa.
2. Tạo môi trường Python, cài thư viện.
3. Kiểm tra môi trường; thử đẩy một file nhỏ lên repo kết quả và thử lệnh tắt máy của vast. Hỏng ở đây thì dừng ngay, trước khi tốn tiền chạy dài.
4. Kiểm tra dữ liệu (SHA256) và mã băm `ft_worker.py`.
5. Tải mô hình.
6. Chạy thử mỗi GPU một lượt nhỏ qua đúng code thật.
7. Chạy thật (có ETA, log từng lượt ở `logs/jobs/`).
8. Gộp kết quả, đóng gói `g27_7b_results.tar.gz`, đẩy lên nhánh `vast-results`, thư mục `runs/<thời điểm>/`, chờ 2 phút rồi **huỷ máy**.

Trong bước 7, mỗi bộ chạy xong (đủ 10 job) được đẩy ngay lên `runs/<thời điểm>_partial/g27_7b_part_<bộ>.tar.gz` (`partial_upload.sh`, `deploy.sh` tự bật). Nếu máy hỏng giữa chừng, thuê máy mới, giải nén các file này vào `/workspace/vast/` (tạo lại `jobs_7b/`) trước khi chạy `run.sh`: các job đã xong được bỏ qua.

Nếu bước 7–8 bị lỗi: log được đẩy lên repo (`g27_7b_FAILED_logs.tar.gz`) và máy chuyển sang **Stop** (giữ ổ đĩa, không tính tiền GPU) để còn xem lại. Nếu không đẩy lên được thì máy cũng chỉ Stop, không huỷ.

Ctrl-C chỉ thôi theo dõi, máy vẫn chạy. Muốn xem lại: `ssh -p PORT root@HOST` rồi `cd /workspace/vast && bash run.sh`.

Tuỳ chọn khi gọi `deploy.sh`:
- `AUTO_SHUTDOWN=0 bash deploy.sh "..."`: không tự tắt máy.
- `DATASETS="cora citeseer instagram" bash deploy.sh "..."`: bỏ Reddit (ghi là "3 bộ" theo ADDENDUM 29).

Không dùng `deploy.sh` cũng được: chép thư mục `vast/` lên máy rồi `bash run.sh`; khi đó không có bước đẩy kết quả và tự tắt máy.

## 4. Lấy kết quả về Mac

```bash
cd pilot && git fetch origin vast-results && git worktree add ~/doan_work/vast-results origin/vast-results
```

File kết quả nằm ở `~/doan_work/vast-results/runs/<thời điểm>/g27_7b_results.tar.gz`. Giải nén, chép `results/*_ft_7b.npz` vào `~/doan_work/kaggle_ft/out/` rồi chạy `TAG=7b bash ~/doan_work/g26_queue.sh`.

Sau khi xong, kiểm tra trên trang vast.ai rằng máy đã biến mất (Destroyed). Nếu máy đang ở trạng thái Stopped thì nghĩa là có lỗi: xem log trong nhánh `vast-results`, rồi tự Destroy khi không cần nữa.
