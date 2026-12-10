# Notebook thực nghiệm — thứ tự demo trước Thầy

Mỗi notebook trả lời **một** câu hỏi "vì sao nhóm chọn cách làm này", và **không** tự sinh
số liệu chính thức: số chính thức luôn đọc từ CSV trong `experiments/`, do script `.py` sinh ra.

| # | File | Câu hỏi | Nguồn số liệu | Thời gian chạy |
| --- | --- | --- | --- | --- |
| 1 | `rgb2binary.ipynb` | Vì sao tiền xử lý bằng Gray + CLAHE thay vì HSV/Lab? | `rgb2binary_results.csv` | ~15 s |
| 2 | `feature_matching.ipynb` | Vì sao chọn ORB thay vì SIFT/AKAZE? | `summary.csv`, `per_pair.csv` | ~40 s |
| 3 | `detection_params.ipynb` | Vì sao chốt `floor20_open2` và chấp nhận đánh đổi gì? | `detection_params_summary.csv` | ~20 s |
| 4 | `classification.ipynb` | Vì sao Random Forest, và vì sao báo cáo 7 lớp lẫn 6 lớp? | `classifier_dataset.csv`, `classify_results*.csv` | ~20 s |
| 5 | `pipeline_steps.ipynb` | Từng bước B1–B8 (CLAHE → blur → diff → mask → box) trông thế nào? | Demo 1 cặp, không dùng CSV | ~10 s |
| 6 | `02_error_analysis.ipynb` | Còn sót bao nhiêu, vì sao, có cứu được không? | `d2_missed/*.csv`, `gt_projection_summary.csv`, `domain_scale_*`, `visa/*.csv` | ~30 s |
| 7 | `03_visa_demo.ipynb` | Trên VisA (bo có linh kiện) pipeline nhìn thấy gì, vì sao precision sụp? | `visa/*.csv`, chạy lại 8 cặp demo | ~15 s |

## Cách chạy

```powershell
# Cài Jupyter một lần (hiện .venv chưa có)
.\.venv\Scripts\python.exe -m pip install jupyterlab ipykernel

# Mở notebook
.\.venv\Scripts\python.exe -m jupyter lab experiments\notebooks
```

Trước khi chụp ảnh báo cáo: **Kernel → Restart & Run All** để output khớp code hiện tại.

## Nguyên tắc chung

1. **Một nguồn logic**: notebook import hàm từ `experiments/exp_*.py` và các module gốc,
   không chép lại thuật toán.
2. **Chỉ đọc dữ liệu**: không ghi đè `data/`, `labels/`, `results/`, `crops/` hay CSV chính thức.
   Hình vẽ ghi ra `%TEMP%/pcb_notebook_charts/`.
3. **Số chính thức lấy từ CSV**, không lấy từ output cell — notebook chạy demo trên vài cặp,
   còn bảng trong `PROGRESS_REPORT.md` lấy từ lần chạy đủ 693 cặp.
4. **Xoá output trước khi commit**:

```powershell
jupyter nbconvert --clear-output --inplace experiments\notebooks\*.ipynb
```

## Sai lệch dữ liệu đã biết (nói thật khi bị hỏi)

* `experiments/summary.csv` và `per_pair.csv` **đã đủ ORB + SIFT + AKAZE của cùng một lần chạy**
  (`fm_chot2`, cấu hình chốt `floor20/open2`). Các chỉ số căn chỉnh không phụ thuộc default;
  recall/precision/F1 trong đó đo trong điều kiện ảnh test bị nắn lệch giả lập rồi căn lại,
  nên thấp hơn §4.2 báo cáo (đo trên ảnh gốc, GT chiếu qua `H`).
* `detection_params_summary.csv` giữ `is_baseline=True` ở `floor30_open3` — đó là cấu hình gốc
  **lúc chạy lưới**, không phải default hiện tại (`floor20_open2`).
* Trên VisA, cột `align_ok=1` trong `domain_scale_per_pair_VisA.csv` chỉ nghĩa là
  `align_images_robust` trả về được `H`, **không** đồng nghĩa `verified` (NCC ≥ 0,90).
  Nhiều cặp `pcb1`/`pcb3` có H hợp lệ nhưng NCC 0,77–0,90; xem
  `experiments/visa_demo/alignment_probe.csv` và notebook `03_visa_demo.ipynb`.
