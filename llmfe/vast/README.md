# G27 · Chạy Qwen2.5-7B (QLoRA 4 bit) trên vast.ai

Gói này dùng để huấn luyện mô hình con E16 bằng Qwen2.5-7B. Thiết lập giữ y hệt các lần chạy 1.5B và 3B trên Kaggle:
- cùng `ft_worker.py` (có kiểm tra mã băm), cùng dữ liệu, cùng cách chia;
- cùng tham số: 256 token, lô 8×2, tốc độ học 2e-4, LoRA r=16;
- 2 seed × 5 phần × 4 bộ = 40 lượt huấn luyện.

Chỉ khác ở chỗ nén 4 bit, đã khai báo trước trong ADDENDUM 29 của `stack2.py`.

## 1. Thuê máy

- GPU: 1–2 × RTX 4090 / RTX 5090 / L40S / A6000, mỗi GPU cần ≥ 24 GB VRAM. Code tự chia việc cho tất cả GPU trên máy.
- Template: loại PyTorch có CUDA ≥ 12.8 (RTX 50xx bắt buộc CUDA 12.8). Nếu torch có sẵn trên image không chạy được thì `run.sh` tự cài torch cu128.
- Ổ đĩa: ≥ 80 GB (mô hình ~15 GB, cộng thư viện).
- Driver: ≥ 570 nếu dùng RTX 50xx (xem cột driver trên vast).

## 2. Đưa gói lên máy

Gói đã đóng sẵn ở `~/doan_work/vast_7b.tar.gz` (13 MB, gồm cả dữ liệu). Nếu có sửa gì trong `vast/` thì đóng gói lại bằng lệnh sau, đứng ở `pilot/llmfe/`:
`COPYFILE_DISABLE=1 tar czf ~/doan_work/vast_7b.tar.gz vast`.
Thay `PORT` và `HOST` theo lệnh SSH mà vast cung cấp:

```bash
scp -P PORT ~/doan_work/vast_7b.tar.gz root@HOST:/workspace/
ssh -p PORT root@HOST "cd /workspace && tar xzf vast_7b.tar.gz"
```

## 3. Chạy

```bash
ssh -p PORT root@HOST
cd /workspace/vast && bash run.sh
```

`run.sh` tự làm lần lượt 8 bước:

1. Kiểm tra GPU, driver, ổ đĩa.
2. Tạo `.venv` và cài thư viện.
3. Kiểm tra môi trường: torch chạy được trên GPU, bitsandbytes 4 bit chạy được lượt thuận và lượt ngược trên từng GPU.
4. Kiểm tra dữ liệu (SHA256) và mã băm `ft_worker.py`.
5. Tải mô hình.
6. Chạy thử: mỗi GPU chạy một lượt nhỏ qua đúng code thật rồi kiểm tra file kết quả. Có lỗi thì dừng luôn ở bước này, chưa tốn giờ chạy thật.
7. Chạy thật, có ETA trên màn hình; log từng lượt nằm ở `logs/jobs/`.
8. Gộp kết quả thành `results/<bộ>_ft_7b.npz` và đóng gói `g27_7b_results.tar.gz`.

Lưu ý khi chạy:
- Lệnh chạy nền nên mất kết nối SSH cũng không sao. Ctrl-C chỉ là thôi theo dõi; gõ lại `bash run.sh` để xem tiếp.
- Nếu bị dừng giữa chừng (lỗi, máy khởi động lại) thì gõ lại `bash run.sh`, lượt nào xong rồi sẽ được bỏ qua.

Tuỳ chọn:
- `STOP_AFTER=check bash run.sh`: chỉ kiểm tra môi trường.
- `STOP_AFTER=smoke bash run.sh`: dừng sau bước chạy thử.
- `DATASETS="cora citeseer instagram" bash run.sh`: bỏ Reddit; khi đó kết quả ghi là "3 bộ" theo ADDENDUM 29.

## 4. Lấy kết quả về Mac

```bash
scp -P PORT root@HOST:/workspace/vast/g27_7b_results.tar.gz ~/doan_work/
cd ~/doan_work && mkdir -p g27_7b && tar xzf g27_7b_results.tar.gz -C g27_7b && cp g27_7b/results/*_ft_7b.npz kaggle_ft/out/
TAG=7b bash ~/doan_work/g26_queue.sh
```

Lệnh cuối chạy stack2, sau đó `g27_sum.py` và vẽ lại Hình 2.

Tải về xong nhớ DESTROY máy trên vast. Máy còn tồn tại là còn bị tính tiền, kể cả khi đã Stop.
