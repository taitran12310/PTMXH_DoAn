# LLM cho GNN trong phân tích mạng xã hội

Mã nguồn đồ án môn Phân tích mạng xã hội, đề tài "Kết hợp LLM và GNN trong phân tích mạng xã hội".
Nhóm dùng mô hình ngôn ngữ để biến văn bản của nút (tiểu sử, bài đăng, tóm tắt bài báo) thành đặc trưng, sau đó gộp với các mô hình con dùng cấu trúc đồ thị và nhãn hàng xóm bằng stacking. Bài toán là phân loại nút: phát hiện bot, xác định lập trường, phân loại người dùng.

## Cấu trúc

- `llmfe/`: phần chính của đồ án.
  - `stack2.py`: các mô hình con và bộ gộp. Đầu tệp ghi các tiêu chí đặt ra trước khi chạy (ADDENDUM). Các biến môi trường `FAIR`, `BRG`, `ABL`, `FTP`, `TEMB2` bật các cấu hình trong báo cáo.
  - `llmfe.py`, `llmfe2.py`, `llmfe3.py`: hàm đọc dữ liệu và dựng đồ thị mà `stack2.py` dùng; đồng thời là hướng "LLM tự viết đặc trưng" (mục 5.6).
  - `baselines.py`, `cs_baseline.py`, `protofeat.py`, `g34c_gcn.py`: các mô hình so sánh (MLP, GCN, SAGE, GAT, Correct & Smooth, GCN tự tinh chỉnh).
  - `sig_test.py`, `g34b_ablate.py`, `g33ab.py`: khoảng tin cậy và kiểm định thống kê, bỏ lần lượt từng mô hình con, macro-F1, tỉ lệ đồng chất (chương 4). `g34_cpu.sh`, `g34_gpu.sh` là lệnh chạy của đợt kiểm tra cuối.
  - `g25_sum.py` đến `g28_sum.py`, `deg_sum.py`: tổng hợp kết quả chương 5 (đóng góp văn bản, theo bậc nút, LLM tinh chỉnh).
  - `g24_sig.py`: so với RGT công bố trên MGTAB (Phụ lục A).
  - `prep_rand_splits.py`, `fox8_filter.py`: tạo 5 lần chia ngẫu nhiên cho Fox8, BotSim, TwiUSD và bản Fox8 bỏ câu tự lộ.
  - `mcgnn.py`, `layersel.py`, `deg_fuse.py`, `ens_select.py`: các hướng không đạt ngưỡng (mục 5.6).
  - `al_select.py`, `fl_idx.py`, `fp_idx.py`, `mk_sel_cite.py`: thí nghiệm ít nhãn (Phụ lục A).
  - `kaggle/`: tinh chỉnh Qwen2.5 bằng LoRA trên Kaggle (1.5B, 3B): `export_ft_data.py`, notebook `ft_llm_oof.ipynb` (sinh bằng `build_notebook.py`), `ft_worker.py`, `assemble_ft.py`.
  - `vast/`: chạy bản 7B (QLoRA 4 bit) trên GPU thuê, xem `vast/README.md`.
- `zeroshot/`: mã hoá văn bản bằng bge-small (`embed_bge.py`) và Qwen3-Embedding (`embed_qwen3.py`, `INST=1` bật câu hướng dẫn), chuẩn bị Fox8, BotSim, TwiUSD (`prep_heldout.py`, `prep_botsim.py`).
- `social3/`: chuyển Cresci-15 và MGTAB sang định dạng chung, cách chia chính thức, tái lập RGT và BotRGCN.
- `srb/embed_botsim.py`, `twiusd/pilot_twiusd.py`: mã hoá văn bản BotSim-24 và TwiUSD.
- `llmstack/`: lấy tầng ẩn của Llama-3.2-3B giữ nguyên trọng số (mục 5.4) và câu trả lời trực tiếp của LLM (mục 5.6).
- `engine/cache_layers.py`: lấy tầng ẩn của Qwen2.5-0.5B cho hướng chọn tầng LLM không cần nhãn (mục 5.6).
- `results/`: log của từng thí nghiệm, lệnh chạy và hình trong báo cáo; `results/README.md` cho biết mục nào của báo cáo lấy số từ log nào.

## Dữ liệu

Kho mã nguồn không kèm dữ liệu. Mỗi bộ tải từ nguồn gốc và dùng theo giấy phép của bộ đó.

| Bộ | Dùng ở | Nguồn tải |
|---|---|---|
| Cora, Citeseer, Instagram, Reddit | Chương 4, 5 | GLBench: https://github.com/NineAbyss/GLBench (mục Datasets, thư mục Google Drive) |
| Cresci-15 | Chương 4, Phụ lục A | Bản chuẩn hoá của nhóm MGTAB: https://github.com/GraphDetec/MGTAB (mục Datasets download) |
| Fox8-23 | Chương 4 | https://zenodo.org/records/8035289, mô tả tại https://github.com/osome-iu/AIBot_fox8 |
| BotSim-24 | Chương 4 | https://github.com/QQQQQQBY/BotSim |
| TwiUSD (Biden) | Chương 4, 5 | https://github.com/PhilomathTse/TwiUSD-dataset |
| MGTAB | Phụ lục A | https://github.com/GraphDetec/MGTAB |

MGTAB và Cresci-15 dùng giấy phép CC BY-NC-ND 4.0, không được phân phối lại. TwiUSD chỉ dùng cho mục đích nghiên cứu.

Vị trí đặt dữ liệu mà các script đọc:

- Dữ liệu gốc, đặt trong `data/raw/` và chạy script từ thư mục gốc của kho mã nguồn:
  - Fox8-23: đổi tên `fox8_23_dataset.ndjson.gz` thành `data/raw/fox8_23/fox8.ndjson.gz`.
  - TwiUSD: chép cả hai thư mục `biden/` và `trump/` vào `data/raw/twiusd/`. `twiusd/pilot_twiusd.py` nhận `data/raw/twiusd` làm tham số đầu tiên và đọc cả hai thư mục; `zeroshot/prep_heldout.py` đọc `data/raw/twiusd/biden/{train,valid,test}.csv`.
  - BotSim-24: đổi tên `Users.csv` thành `users.csv` và `user_post_comment.json` thành `upc.json`. `srb/embed_botsim.py` đọc cả hai tệp, `zeroshot/prep_botsim.py` chỉ đọc `upc.json`; cả hai nhận thư mục này làm tham số đầu tiên.
  - Cresci-15 và MGTAB: thư mục giải nén truyền cho `social3/prep_mgtab.py`.
- Dữ liệu đã xử lý: `~/doan_work/data` (Instagram, Reddit và các tệp `.npz` do các script chuẩn bị ở trên tạo ra) và `~/doan_work/glbench_dl` (Cora, Citeseer), xem `llmfe/llmfe.py`.

## Môi trường

Python 3.12, PyTorch, PyTorch Geometric, scikit-learn, transformers, peft.
