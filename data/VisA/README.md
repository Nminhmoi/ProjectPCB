# VisA-PCB — bộ dữ liệu đối chứng "khó hơn" PKU

Dùng để trả lời yêu cầu của thầy: *đánh giá trên một bộ dữ liệu phức tạp hơn*.
PKU-Market-PCB là **bo trần, nền đồng, một con bo duy nhất**; VisA-PCB là **bo có
linh kiện (transistor, tụ, chip), nền cấu trúc, chụp nhiều tư thế** — đúng nghĩa
domain shift.

## 1. Nguồn

- Bộ gốc: **VisA** (Visual Anomaly), ECCV 2022 — <https://github.com/amazon-science/spot-diff>
- Tải trực tiếp (1,80 GB): <https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar>
- Giấy phép: CC BY 4.0 (theo repo gốc).

## 2. Dựng lại từ đầu (ảnh không commit vì nặng ~1,9 GB)

```powershell
# 1. Tải
curl.exe -L -o data\VisA\_download\VisA_20220922.tar `
  https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar

# 2. Chỉ giải nén 4 subset PCB (bỏ 8 subset còn lại: candle, capsules, ...)
tar -xf data\VisA\_download\VisA_20220922.tar -C data\VisA pcb1 pcb2 pcb3 pcb4

# 3. Sinh manifest + nhãn GT (mask -> bbox)
python experiments/build_visa_manifest.py --visa-dir data/VisA --out-dir data/VisA
```

Kết quả phải ra **400 cặp / 1.288 GT** (pcb1 271, pcb2 307, pcb3 252, pcb4 458).

## 3. Quy ước chuyển đổi (ghi rõ để không bị hỏi ngược)

| Vấn đề | Cách làm | Lý do |
| :--- | :--- | :--- |
| Template | ảnh `Normal/0000.JPG` của từng subset (`--template-index` để đổi) | VisA không có sẵn cặp template–test; 1 ảnh sạch làm mẫu, đổi được để kiểm tra độ nhạy |
| Test | toàn bộ `Data/Images/Anomaly/*.JPG` | 100 ảnh/subset |
| Mask -> bbox | ngưỡng `> 0` (mask VisA lưu 0/1, **không phải 0/255**), connected components 8-liên thông, bỏ thành phần < 16 px | pipeline đánh giá theo bbox, không theo pixel |
| Toạ độ nhãn | toạ độ **ảnh test** (giống PKU) | phải chiếu qua H trước khi so với bbox phát hiện (`evaluation.project_boxes`, như D1) |
| Nhiều thành phần | giữ nhiều bbox/ảnh (`--max-boxes 0`) | mask VisA hay bị đứt thành nhiều mảng |

## 4. Chạy đánh giá

```powershell
# Recall/precision với GT chiếu qua H (dùng lại đúng script D1)
python experiments/exp_gt_projection.py --data-dir data/VisA --conditions clean `
  --output-dir experiments/visa

# Quét min_area (điểm làm việc theo cỡ lỗi của từng domain)
python experiments/exp_domain_scale.py --data-dir data/VisA `
  --min-areas 20 100 200 300 500 700 1000 1500 --output-dir experiments/visa

# Dựng panel trực quan 8 cặp đại diện (4 subset × dễ/khó)
python experiments/exp_visa_demo.py
```

Ảnh panel và notebook thuyết trình: `experiments/visa_demo/`,
`experiments/notebooks/03_visa_demo.ipynb`.

## 5. File được commit

```
data/VisA/
  pairs_manifest.csv     # 400 dòng, schema giống PKU
  labels/*.txt           # "x y w h class_id" theo toạ độ ảnh test
  visa_gt_stats.csv      # phân bố kích thước GT (để biện luận ngưỡng)
  pcb1..pcb4/            # KHÔNG commit (ảnh gốc, gitignore)
```
