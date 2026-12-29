# D2 — Phân tích 8 ca sót còn lại (PKU, 693 cặp)

Số liệu cho Chương 3 (phân tích lỗi còn sót) của báo cáo cuối. Tất cả đo trên **8 cặp chứa 8 GT
bị sót** ở cấu hình chốt `floor20_open2_single_area20` (điều kiện clean và resample),
dùng `experiments/exp_detection_params.py`.

Vì sao chỉ chạy 8 cặp: 8 GT sót nằm rải ở 8 cặp (mỗi cặp 1 GT), và **không cặp nào
trong 8 cặp này thuộc nhóm 3 cặp lệch sẵn** (7/28/47 px), nên đo trên nhãn gốc là
hợp lệ — không cần chiếu GT qua H.

## File

| File | Nội dung |
| :--- | :--- |
| `diagnosis_8cases.csv` | Chẩn đoán từng GT: `diff_max`, ngưỡng Otsu, số px vượt ngưỡng, sau opening, blob lớn nhất, nút thắt (`stage`) |
| `base_8pairs.csv` | Cấu hình chốt trên 8 cặp (mốc so sánh: recall 0,68 / precision 0,947) |
| `sweep_min_area_8pairs.csv` | Quét `min_area` = 20 / 15 / 10 / 5 / 1 |
| `sweep_floor_open_8pairs.csv` | Hạ `floor`/`opening` nhưng **giữ** `min_area = 20` → chứng minh `min_area` mới là nút thắt |
| `ceiling_floor0_open1_area1.csv` | Trần lý thuyết `floor0/open1/area1` (recall 0,96 = 24/25 GT) |
| `hysteresis_0.5_8pairs.csv` | Ngưỡng kép `hysteresis = 0.5`, giữ `min_area = 20` (recall 0,88 clean / 0,92 resample) |
| `sweep_area_full693.csv` | Quét `min_area` = 1 / 5 / 20 trên **toàn 693 cặp** (bảng giá phải trả ở §4.4; tiêu chí chạm 5 px, GT chưa chiếu) |

## Lệnh tái lập

```powershell
$pairs = 01_spur_01 01_spur_02 01_spur_04 01_spur_05 01_spur_08 01_spur_12 01_spurious_copper_13 12_spur_03

# chẩn đoán + mốc
python experiments/exp_detection_params.py --pairs $pairs --inspect `
  --floors 20 --opens 2 --min-areas 20 --output-dir experiments/d2_missed

# quét min_area
python experiments/exp_detection_params.py --pairs $pairs --no-per-pair `
  --floors 20 --opens 2 --min-areas 1 5 10 15 20 --output-dir experiments/d2_missed

# hạ floor/opening, giữ min_area = 20
python experiments/exp_detection_params.py --pairs $pairs --no-per-pair `
  --floors 0 --opens 1 --min-areas 20 --output-dir experiments/d2_missed

# trần lý thuyết
python experiments/exp_detection_params.py --pairs $pairs --no-per-pair `
  --floors 0 --opens 1 --min-areas 1 --output-dir experiments/d2_missed

# ngưỡng kép
python experiments/exp_detection_params.py --pairs $pairs --no-per-pair `
  --hysteresis 0.5 --floors 20 --opens 2 --min-areas 20 --output-dir experiments/d2_missed

# bảng giá phải trả trên toàn 693 cặp (bỏ --pairs)
python experiments/exp_detection_params.py --no-per-pair `
  --floors 20 --opens 2 --min-areas 1 5 20 --output-dir experiments/d2_missed
```

Lưu ý: `--inspect` ghi thêm ảnh vào `experiments/inspect/` (đã gitignore).

## Kết luận (tóm tắt)

* **7/8 GT**: blob lớn nhất sau opening chỉ 4–17 px < `min_area = 20` → bị lọc.
* **1/8 GT** (`01_spurious_copper_13`): `diff_max = 23` đúng bằng ngưỡng Otsu → 0 px vượt ngưỡng, mask rỗng. Giới hạn của ngưỡng toàn cục.
* Cả 7 ca đầu **tối ưu được** bằng 2 đòn bẩy độc lập (ngưỡng kép hoặc hạ `min_area`), nhưng đều đổi recall lấy precision; xem bảng giá phải trả ở §4.4 báo cáo.
