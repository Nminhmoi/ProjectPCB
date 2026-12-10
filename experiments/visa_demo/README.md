# Demo trực quan pipeline trên VisA-PCB

Mục đích: trả lời câu hỏi "trên bo mạch có linh kiện thì pipeline nhìn thấy gì?"
bằng **cùng** pipeline của đồ án (ORB + RANSAC → CLAHE → trừ vi sai → Otsu +
opening → bbox), không sửa thuật toán, không đổi `DEFAULT_*`.

Bộ dựng ảnh: `experiments/exp_visa_demo.py`. Notebook thuyết trình:
`experiments/notebooks/03_visa_demo.ipynb`.

## 1. Chạy lại

```powershell
# Cần data/VisA/pcb1..pcb4 (ảnh gốc, không commit) — xem data/VisA/README.md mục 2
python experiments/exp_visa_demo.py

# Đổi điểm làm việc / số bbox vẽ lên panel
python experiments/exp_visa_demo.py --min-area 100 --max-pred-draw 300
```

Lần chạy đầu mất ~1–2 phút vì phải thử căn chỉnh trên các ứng viên; kết quả lưu ở
`alignment_probe.csv` nên các lần sau chỉ vài giây.

## 2. Cách chọn cặp

Đọc `experiments/visa/domain_scale_per_pair_VisA.csv` (điều kiện `clean`,
`min_area = 20` — đúng điểm làm việc đã báo cáo ở §5). Mỗi subset `pcb1–pcb4`:

* **cặp dễ**: bắt đủ GT (`gt_center == n_gt`), chọn NCC cao nhất;
* **cặp khó**: nhiều blob giả nhất (`n_pred - pred_center`), chọn NCC cao nhất.

NCC được đo lại bằng `align_images_robust` trên từng ứng viên (không có trong CSV)
và cache ở `alignment_probe.csv`. Lý do: `align_ok = 1` trong CSV chỉ nghĩa là
hàm trả về được `H`, **không** đồng nghĩa `verified` (NCC ≥ 0,90).

Kết quả chọn nằm ở `selection.csv`.

## 3. File sinh ra

| File | Nội dung |
| :--- | :--- |
| `pcbX_YYY_good_panel.jpg` | Panel 2×4 của cặp dễ: template, test + GT, matches, bàn cờ, difference map, mask, pred vs GT, số liệu |
| `pcbX_YYY_bad_panel.jpg` | Panel 2×4 của cặp khó (cùng bố cục) |
| `steps_pcb1_086.jpg` | 12 ảnh trung gian B1–B8 của cặp dễ pcb1 |
| `selection.csv` | Danh sách cặp đã chọn + số liệu CSV + NCC đo lại |
| `alignment_probe.csv` | Cache NCC/verified cho các ứng viên (để chọn cặp) |

Panel vẽ tối đa 200 bbox lớn nhất khi cặp có quá nhiều blob; dòng `panel ve` trong
ô số liệu ghi rõ việc rút gọn này.

## 4. Kết quả 8 cặp demo

| Subset | Cặp dễ | pred / GT | Cặp khó | pred / GT |
| :--- | :--- | ---: | :--- | ---: |
| pcb1 | `pcb1_086` | 789 / 1 | `pcb1_051` | 1365 / 5 |
| pcb2 | `pcb2_082` | 1283 / 1 | `pcb2_062` | 1976 / 1 |
| pcb3 | `pcb3_041` | 215 / 2 | `pcb3_058` | 1076 / 2 |
| pcb4 | `pcb4_069` | 381 / 3 | `pcb4_014` | 548 / 7 |

Đọc hình:

* Panel 4 (bàn cờ) và 5 (difference map) cho thấy viền bo và bóng linh kiện bị tính
  là sai khác — đây là nguồn blob giả chính.
* Panel 6 (mask) cho thấy opening 2×2 gần như không dọn được nhiễu hạt mịn của domain.
* Panel 7 (pred đỏ / GT xanh) cho thấy GT thật vẫn được chạm, nhưng nằm giữa hàng trăm
  blob khác — đúng với kết luận "chuyển được mức phát hiện, không chuyển được mức
  phân biệt" (Recall 0,908 / Precision 0,023).

## 5. Phát hiện thêm: NCC trên VisA

6/8 cặp demo đạt `verified` (NCC ≥ 0,90). Hai cặp `pcb1` thì không: H hợp lệ
(reprojection ~1,2 px) nhưng NCC 0,881 / 0,897. Nguyên nhân là template chỉ là **một**
ảnh `Normal/0000.JPG` cố định, còn test là board/lần chụp khác — đúng giả định đã nêu
ở §6 báo cáo. Bật fallback SIFT cho `pcb1_086`:

```text
ORB (mặc định)      NCC=0.8814  verified=False  reproj=1.25 px
ORB + SIFT fallback NCC=0.9144  verified=True   reproj=0.80 px
```

Đây là minh chứng định lượng cho thiết kế "ORB mặc định, SIFT chỉ khi bị từ chối".
Số liệu chính thức của VisA vẫn lấy từ CSV trong `experiments/visa/`, không lấy từ
8 cặp demo này.
