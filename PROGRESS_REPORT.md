# BÁO CÁO TIẾN ĐỘ THỰC HIỆN ĐỒ ÁN (BUỔI 4 – 03/12/2026)

---

## 1. TIẾP THU VÀ GIẢI QUYẾT CÁC GÓP Ý TỪ THẦY (BUỔI 2)

| STT | Vấn đề / Câu hỏi của Thầy | Hướng giải quyết & Minh chứng của Nhóm |
| :---: | :--- | :--- |
| **1** | Đánh giá chỉ số các phương pháp khác nhau, giải thích tại sao dùng ORB mà không dùng SIFT? | Xây dựng script benchmark đối sánh **ORB vs SIFT vs AKAZE** đo đạc định lượng: thời gian thực thi (ms), số lượng inlier, sai số tái chiếu (reprojection error). |
| **2** | Tại sao lại dùng `max_features = 2000`, có số liệu chứng minh không? | Thực hiện khảo sát tham số trên dải 500 đến 10.000 điểm đặc trưng, đo sai số góc (corner error) và F1 phát hiện lỗi trên cả 693 cặp để chỉ ra 2000 là điểm cân bằng tốc độ/độ chính xác. |
| **3** | Dữ liệu đầu vào: Xử lý đối với ảnh màu (chụp bằng camera công nghiệp) $\rightarrow$ chuyển sang ảnh nhị phân? | Chuyển đổi toàn bộ sang dataset ảnh màu công nghiệp **PKU-Market-PCB**. So sánh 4 phương pháp trên cả 693 cặp (`gray_otsu`, `lab_a_otsu`, `lab_b_otsu`, `clahe_otsu`) và chọn **Gray + CLAHE + Gaussian 3×3 + Otsu** vì bảo toàn biên cạnh tốt nhất (§3.2, §3.3). |
| **4** | Chạy xong phải có trực quan hóa (visual lines) các kết quả, sau khi homography khớp như thế nào? | Bổ sung 2 hình thức trực quan hóa: ảnh vẽ đường nối cặp đặc trưng (`drawMatches`) và ảnh bàn cờ (`checkerboard composite`) kiểm tra độ khít của đường mạch. |
| **5** | Làm mờ tại sao dùng 3x3, có dùng 5x5 hay 6x6 được không? Nêu điểm tối ưu? | Chứng minh cơ sở toán học (kernel phải lẻ để có tâm đối xứng) và thực nghiệm chỉ ra kernel 3x3 bảo toàn vết lỗi vi mô (micro-defects) tốt hơn kernel 5x5. |
| **6** | Quan trọng là phương pháp để làm, dữ liệu đánh giá và mô hình phân loại? | Đánh giá định lượng trên nhãn Ground Truth (Recall, Precision, F1 theo IoU) với **GT được chiếu qua homography** (§4). Phần **học máy (SVM / Random Forest) đã bỏ** theo góp ý buổi 3: trên PKU, ngưỡng vi sai đã đạt F1 ≈ 0,99 nên bộ phân loại không còn dư địa cải thiện, trong khi chi phí triển khai và giải thích tăng. Thay vào đó nhóm đo thêm trên **bộ dữ liệu khó hơn (VisA-PCB)** để chỉ ra giới hạn thật của phương pháp (§5). |

---

## 2. KẾT QUẢ THỰC NGHIỆM ĐỐI SÁNH

### 2.1. Đối sánh bộ dò đặc trưng: ORB vs. SIFT
Thực nghiệm trên toàn bộ **693 cặp ảnh màu** của PKU-Market-PCB, dùng chung một pipeline căn chỉnh (`module_preprocess.align_images_with_stats`), `max_features = 2000`. Mỗi ảnh test được nắn lệch giả lập ngẫu nhiên (±3°, ±40 px, ±3%) để đo đúng sai số của phép căn chỉnh; phát hiện lỗi được đo trên ảnh gốc đã căn chỉnh lại.

> **Điều kiện đo:** bảng này đã đo lại toàn bộ 693 cặp với **cấu hình chốt** (`floor 20 / open 2 / min_area 20`), cả ba bộ dò chạy trong cùng một lần, cùng máy, cùng tiến trình (`experiments/per_pair.csv`). Recall/Precision ở đây đo trong điều kiện ảnh test bị nắn lệch giả lập rồi căn lại, nên thấp hơn điều kiện gốc ở §4.2 (0,99729 / 0,98376).

| Bộ dò đặc trưng | Thời gian căn chỉnh (ms) | Keypoints | Matches | Inliers RANSAC (%) | Reprojection Error (px) | Corner Error trung vị / p95 (px) | Recall | Precision | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ORB** | **218.7** | 2000 | 1402 | 94.7 | 0.661 | 0.278 / 0.908 | 0.9865 | 0.9836 | 0.9850 |
| SIFT | 1322.6 | 1980 | 1458 | **98.2** | **0.085** | **0.035** / **0.086** | **0.9922** | **0.9837** | **0.9879** |
| AKAZE | 2917.3 | 2000 | 1514 | 96.9 | 0.096 | 0.049 / 0.097 | 0.9919 | **0.9837** | 0.9878 |

> **Nhận xét & Kết luận:**  
> - ORB nhanh gấp **6.0 lần** SIFT và **13.3 lần** AKAZE nhờ bộ mô tả nhị phân (Binary Descriptor) và khoảng cách Hamming, phù hợp yêu cầu thời gian thực của camera công nghiệp.  
> - SIFT và AKAZE chính xác hơn: sai số góc trung vị **0.035 px** (SIFT) và **0.049 px** (AKAZE) so với **0.278 px** của ORB; số cặp có sai số góc > 1 px là **0/693** (SIFT, AKAZE) so với **26/693** (ORB).  
> - Chất lượng phát hiện lỗi cuối cùng gần như tương đương (F1 0.9879 / 0.9878 / 0.9850) vì bước trừ vi sai có dung sai vị trí ±2 px.  
> - Cả ba bộ dò đều cho cùng một bộ 3 cặp **lệch sẵn** so với template (`06_spur_08` 47 px, `04_spurious_copper_11` 28 px, `06_spurious_copper_04` 7 px). Kiểm chứng bằng NCC sau warp: H của ORB khớp nội dung ảnh (0,996–0,999), nên đây là **dữ liệu bất thường**, không phải căn chỉnh sai. Thước đo corner cũ (so với `H_true_inv`) mới là cái sai; sau khi đổi mốc sang `H_pre @ H_true_inv`, 3 cặp này còn 0,23–0,53 px (`CODE_REVIEW.md` §6.2).  
> - **Chọn ORB làm mặc định** vì tốc độ nhanh nhất trong khi F1 chỉ thấp hơn 0.003; SIFT/AKAZE để dành cho chế độ "độ chính xác cao". AKAZE không có lợi thế tốc độ so với SIFT trên ảnh độ phân giải cao.  
> - Cấu hình AKAZE: `max_features` chỉ là **cắt bớt sau khi detect** (AKAZE không có tham số `nfeatures`). AKAZE cần `opencv-contrib-python`; cả ba bộ dò giờ nằm chung `experiments/per_pair.csv` (cùng một lần chạy) để so sánh công bằng.

---

### 2.2. Khảo sát tham số `max_features = 2000` 
Khảo sát ảnh hưởng của số lượng đặc trưng tối đa lên sai số căn chỉnh và thời gian thực thi trên **693 cặp ảnh** (mỗi giá trị chạy 1 lần/cặp; thời gian lấy trung vị để loại nhiễu hệ thống):

> **Điều kiện đo:** cùng cấu hình phát hiện cũ như §2.1 (chỉ khác `max_features`), nên cũng phải chạy lại cùng đợt.

![Biểu đồ khảo sát max_features](experiments/charts/max_features_study.png)

| `max_features` | Keypoints | Matches | Inliers | Reprojection (px) | Corner trung vị (px) | Corner p95 (px) | Số cặp > 1 px | Thời gian (ms) | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 500 | 500 | 351 | 268 | 0.657 | 0.410 | 1.236 | 64 | **90.7** | 0.9683 |
| 1000 | 1000 | 706 | 537 | 0.661 | 0.373 | 1.007 | 36 | 94.4 | 0.9718 |
| **2000 (đang dùng)** | 2000 | 1402 | 1063 | 0.657 | 0.280 | 0.936 | 30 | 107.4 | 0.9723 |
| 3000 | 2984 | 2079 | 1572 | 0.661 | 0.266 | 0.852 | 19 | 124.5 | 0.9725 |
| 5000 | 4847 | 3354 | 2530 | 0.659 | 0.243 | **0.815** | 20 | 174.2 | 0.9729 |
| 10000 | 9432 | 6403 | 4817 | 0.667 | **0.238** | 0.825 | **17** | 377.3 | **0.9750** |

* **Phân tích số liệu:**
  * Sai số tái chiếu gần như không đổi (~0.66 px) ở mọi mức, vì RANSAC đã lọc inlier trước khi tính. Chỉ số phản ánh đúng chất lượng căn chỉnh là **sai số góc** — giảm từ 0.410 px (500) xuống 0.238 px (10.000).
  * Từ 500 → 2000: sai số góc giảm mạnh (0.410 → 0.280), số cặp lỗi > 1 px giảm từ 64 xuống 30, thời gian chỉ tăng 17 ms.
  * Từ 3000 trở lên: lợi ích bão hòa (0.266 → 0.238 px, F1 +0.002) nhưng thời gian tăng 1.4–3.0 lần (124 → 377 ms).
  * Có 3 cặp ngoại lai giống nhau ở **mọi** mức (`06_spur_08` ~47 px, `04_spurious_copper_11` ~28 px), nên không thể sửa bằng cách tăng `max_features`; cần siết kiểm tra homography.
* **Kết luận:** Lựa chọn `max_features = 2000` — sai số góc 0.280 px (đạt chuẩn < 1.5 px), F1 0.9723, thời gian căn chỉnh 107 ms. Đây là điểm cân bằng Pareto: tăng lên 5000 chỉ cải thiện 0.037 px nhưng chậm hơn 1.6 lần; nếu ưu tiên độ chính xác có thể dùng 3000–5000.

---

### 2.3. Trực quan hóa kết quả căn chỉnh Homography
Để kiểm tra trực quan độ chính xác của quá trình nắn ảnh (Homography):

#### a. Đường nối các cặp đặc trưng (Feature Matching Lines)
*(Các cặp điểm khớp inlier giữa ảnh mẫu và ảnh kiểm tra — ORB, cặp `01_missing_hole_01`)*  
![Feature Matches](experiments/vis/01_missing_hole_01_ORB_matches.jpg)

#### b. Kiểm tra độ khít bằng ảnh bàn cờ (Checkerboard Composite)
*(Ghép xen kẽ các ô cờ giữa ảnh mẫu và ảnh kiểm tra đã nắn Homography. Nếu căn chỉnh chuẩn, các đường mạch sẽ nối liền liên tục qua ranh giới các ô cờ mà không bị gãy hoặc lệch)*  
![Checkerboard Alignment](experiments/vis/01_missing_hole_01_ORB_checkerboard.jpg)

---

### 2.4. Khảo sát kích thước Kernel làm mờ Gaussian (Blur)
Khảo sát trên **693 cặp ảnh**, mỗi cặp chạy 4 kernel trên ảnh gốc và 3 seed nhiễu Gaussian ($\sigma = 6.0$) để kết quả không phụ thuộc may rủi một lần sinh nhiễu.

* **Về mặt toán học (Tại sao không dùng kernel chẵn 6x6):**
  * Bộ lọc không gian (Spatial Filter) bắt buộc phải có kích thước **lẻ** ($3 \times 3, 5 \times 5$) để xác định duy nhất **tọa độ pixel tâm (Anchor Point)**: $\text{center} = (\lfloor k/2 \rfloor, \lfloor k/2 \rfloor)$.
  * Kernel chẵn như $6 \times 6$ không có pixel trung tâm: đo được ảnh bị **trôi 0.50 px** theo cả hai trục, tọa độ bbox lỗi lệch theo. OpenCV còn từ chối trực tiếp (`ksize` phải lẻ). Mức làm mờ của 6x6 ($\sigma = 1.25$) lại nằm giữa 5x5 và 7x7 nên không có lợi ích riêng.

* **Kết quả thực nghiệm:**

| Kernel | Recall±sd (gốc) | F1±sd (gốc) | Recall nét mảnh | F1±sd (nhiễu) | SNR (nhiễu) | Thời gian blur (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1x1 (không blur) | 0.950±0.168 | 0.967±0.118 | 0.940 | 0.948±0.147 | 1.71 | 3.89 |
| **3x3 (đang dùng)** | 0.967±0.144 | 0.975±0.106 | 0.964 | 0.980±0.102 | 2.89 | **3.07** |
| 5x5 | 0.970±0.142 | 0.976±0.106 | 0.966 | 0.981±0.101 | 3.15 | 3.80 |
| 7x7 | 0.967±0.149 | 0.975±0.110 | 0.964 | 0.982±0.101 | 3.31 | 4.59 |

* **Nhận xét:**
  * Không làm mờ (1x1) kém rõ rệt: F1 giảm còn 0.967 (gốc) / 0.948 (nhiễu), recall nét mảnh 0.940, SNR thấp → cần blur để triệt nhiễu hạt cảm biến và viền răng cưa trước khi trừ ảnh.
  * Về lý thuyết, 3x3 giữ **75%** tương phản nét rộng 2 px (5x5: 62%, 7x7: 50%) trong khi vẫn giảm nhiễu trắng còn 38% (5x5: 27%) — tức bảo toàn lỗi vi mô tốt hơn.
  * Thực nghiệm 3x3 / 5x5 / 7x7 chênh nhau chỉ 0.001–0.002 F1, nằm trong độ lệch chuẩn → **tương đương về thống kê**. 3x3 nhanh nhất (3.07 ms) và giữ nét mảnh tốt nhất về lý thuyết.
* **Kết luận:** Giữ **kernel $3 \times 3$** — cân bằng tốt nhất giữa khử nhiễu, bảo toàn khuyết tật vi mô và tốc độ; 5x5/7x7 không cải thiện chất lượng phát hiện nhưng chậm hơn và làm mờ lỗi nhỏ.

![So sánh Blur](experiments/charts/blur_comparison.png)

---

## 3. XỬ LÝ ẢNH MÀU CÔNG NGHIỆP & BÓC TÁCH ĐỐM LỖI

### 3.1. Sinh manifest cặp ảnh Template – Test từ PKU-Market-PCB
Bộ dữ liệu gốc lưu ảnh bo mạch sạch (`PCB_USED/`) và ảnh lỗi (`images/<Defect>/`) riêng biệt. Nhóm giữ **nguyên cấu trúc gốc** trong `data/PKU-Market-PCB/raw/` và chỉ sinh thêm manifest + nhãn, **không nhân bản ảnh** (tránh lặp template 693 lần và tránh phụ thuộc đường dẫn tuyệt đối).

Script `experiments/build_pairs.py` thực hiện:

1. Ghép `PCB_USED/<board>.JPG` với `images/<Defect>/<board>_<defect>_<n>.jpg` theo mã bo mạch.
2. Parse XML trong `Annotations/<Defect>/`, kiểm tra tên lớp, bbox nằm trong ảnh và kích thước test khớp template.
3. Ghi `data/PKU-Market-PCB/pairs_manifest.csv` (đường dẫn tương đối theo vị trí manifest).
4. Ghi `data/PKU-Market-PCB/labels/<pair_id>.txt` theo định dạng `x y w h class_id`.
5. Ghi `data/PKU-Market-PCB/classes.csv` (class_id khớp thứ tự 6 lỗi trong README).

| Lớp lỗi | class_id | Số cặp |
| :--- | :---: | :---: |
| Open_circuit | 1 | 116 |
| Short | 2 | 116 |
| Mouse_bite | 3 | 115 |
| Spur | 4 | 115 |
| Spurious_copper | 5 | 116 |
| Missing_hole | 6 | 115 |
| **Tổng** | | **693** |

* 10 bo mạch: `01, 04, 05, 06, 07, 08, 09, 10, 11, 12`.
* Tổng **2.953 bounding box**, mỗi ảnh 1–6 lỗi; không thiếu file ảnh/XML, không trùng `pair_id`.
* Kích thước ảnh test dao động từ `2240 × 1586` đến `3056 × 2530` tùy bo mạch.
* `main.py` và `experiments/exp_rgb2binary.py` dùng chung `dataset_utils.find_pairs()` để đọc manifest.

### 3.2. Kết quả khảo sát RGB → Binary (toàn bộ 693 cặp)
Chạy `py -3.14 experiments/exp_rgb2binary.py`, đo trung bình trên 693 cặp ảnh:

| Phương pháp | Thời gian (ms) | Otsu eta | Foreground (%) | Bảo toàn biên cạnh | IoU khi lệch sáng |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gray_otsu` (baseline) | **9.03** | 0.727 | 12.42 | 0.246 | 0.786 |
| `lab_b_otsu` (kênh b\*) | 20.54 | 0.768 | 67.60 | 0.285 | **0.934** |
| `lab_a_otsu` (kênh a\*) | 20.87 | **0.751** | 20.99 | 0.194 | 0.866 |
| `clahe_otsu` (CLAHE) | 17.12 | 0.638 | 17.55 | **0.356** | 0.870 |

*(Biểu đồ so sánh 4 chỉ số)*  
![So sánh các phương pháp RGB sang nhị phân](experiments/charts/rgb2binary_metrics.png)

*(Trực quan mask nhị phân của 3 cặp ảnh đầu tiên)*  
![Trực quan mask nhị phân](experiments/charts/rgb2binary_visual.png)

### 3.3. Nhận xét và lựa chọn phương pháp
* **`gray_otsu`** có thời gian nhanh nhất (9.03 ms) nhưng bảo toàn biên cạnh thấp nhất (0.246) và kém ổn định nhất khi ánh sáng lệch (IoU 0.786) — dễ sinh viền giả khi trừ vi sai.
* **`lab_b_otsu`** rất bền với lệch sáng (IoU 0.934) và có eta cao, nhưng tỷ lệ foreground 67.6% cho thấy mask bị "phình" gần như toàn bộ lớp đồng, không phù hợp để bóc tách đốm lỗi có kích thước nhỏ.
* **`lab_a_otsu`** có eta cao nhất nhưng bảo toàn biên cạnh kém (0.194) nên dễ bỏ sót cấu trúc đường mạch mảnh.
* **`clahe_otsu`** đạt **bảo toàn biên cạnh cao nhất (0.356, tăng 45% so với baseline)**, IoU lệch sáng 0.870 và thời gian 17.12 ms — vẫn dưới 20 ms/ảnh, đáp ứng yêu cầu thời gian thực. Otsu eta thấp hơn (0.638) là do CLAHE kéo giãn histogram cục bộ; chỉ số này không phản ánh chất lượng bóc tách cuối cùng.
* **Kết luận:** chọn **CLAHE (clipLimit = 2.0, tileGridSize = 8×8) + Gaussian 3×3 + Otsu** làm phương pháp thắng và tích hợp vào pipeline.

### 3.4. Tích hợp vào `module_preprocess.py` và kiểm chứng
* Bổ sung hàm `_gray_clahe()` (gray + CLAHE) và dùng trong `detect_difference()` trước bước làm mờ / trừ vi sai.
* `main.py` được bổ sung tham số dòng lệnh `--pair`, `--limit`, `--data-dir` để chạy nhanh một cặp hoặc một tập con.
* Kiểm chứng trên cặp `01_short_01` (lỗi Short): phát hiện **3/3 đốm lỗi**, thời gian **1.04 giây/cặp**, bounding box định vị đúng vị trí nhãn Ground Truth:

| Đối tượng | Ground Truth (xmin, ymin, xmax, ymax) | Pipeline phát hiện (x, y, w, h) |
| :---: | :--- | :--- |
| #1 | (538, 936, 608, 998) | (573, 961, 10, 13) |
| #2 | (763, 1136, 828, 1201) | (787, 1164, 15, 12) |
| #3 | (2300, 1101, 2355, 1143) | (2316, 1116, 12, 10) |
* **Kết quả bóc tách:** Toàn bộ đốm khuyết tật được khoanh vùng Bounding Box và cắt tự động vào thư mục `crops/`; ảnh kết quả lưu tại `results/result_<mã>.jpg`.

---

## 4. ĐÁNH GIÁ LẠI PHÁT HIỆN TRÊN PKU: GT CHIẾU QUA HOMOGRAPHY VÀ 8 CA SÓT

### 4.1. Vấn đề: hai hệ toạ độ khác nhau

`align_images_robust()` nắn ảnh **test** về hệ toạ độ **template** rồi mới trừ vi sai, nên bbox phát hiện nằm ở toạ độ template; trong khi nhãn Ground Truth (`labels/*.txt`) nằm ở toạ độ **ảnh test**. Với 690/693 cặp hai ảnh gần như trùng khít nên sai lệch không đáng kể, nhưng 3 cặp bị lệch sẵn 7 / 28 / 47 px (`NUMBERS_AUDIT.md` mục 3) làm phát hiện **đúng** vẫn bị tính là trượt.

Cách đo lại (D1, `experiments/exp_gt_projection.py`): chiếu GT từ ảnh test sang template bằng `H` (`H @ H_true` khi có nắn lệch giả lập), cắt theo biên template, rồi ghép với bbox phát hiện theo 4 tiêu chí. `evaluation.project_boxes()` được bổ sung cho việc này.

### 4.2. Kết quả trên 693 cặp × 2 điều kiện (cấu hình chốt `floor20_open2_single_area20`)

| Tiêu chí | Clean TP | Recall | Precision | Resample TP | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Chạm 5 px, GT **chưa** chiếu (cách đo cũ) | 2942 | 0.99627 | 0.98278 | 2938 | 0.99492 | 0.98219 |
| Chạm 5 px, GT chiếu qua `H` | 2945 | **0.99729** | **0.98376** | 2941 | **0.99594** | **0.98317** |
| Tâm blob nằm trong GT | 2945 | 0.99729 | 0.98376 | 2941 | 0.99594 | 0.98317 |
| IoU ≥ 0.1 (ghép 1-1) | 2072 | 0.70166 | 0.67316 | 2093 | 0.70877 | 0.67757 |
| IoU ≥ 0.5 (ghép 1-1) | 22 | 0.00745 | 0.00715 | 20 | 0.00677 | 0.00647 |

* Chiếu GT cứu đúng **3 GT** bị tính oan, cả 3 nằm ở cặp `06_spur_08` (cặp lệch sẵn 47 px) → phần "sót" do cách đo là có thật và đã định lượng được.
* Recall 0.99729 nghĩa là **8/2953 GT** còn sót; precision 0.98376 nghĩa là 50/3078 bbox là báo động giả.
* **Điểm yếu thật không phải recall mà là kích thước bbox:** tâm blob lệch trung vị **3.81 px** (p90 = 8.7 px) nhưng IoU trung vị chỉ **0.136** → định vị đúng chỗ, box chỉ khoanh phần lõi của vết vi sai. Vì vậy F1@IoU0.5 chỉ 0.00745, còn F1@IoU0.1 là 0.687. Đây là hạn chế đã biết, được nêu ở §6.

Recall theo lớp lỗi (clean, GT chiếu qua `H`) cho thấy vấn đề tập trung ở đúng một lớp:

| Lớp lỗi | Số GT | R (chạm 5 px) | R@IoU0.1 |
| :--- | :---: | :---: | :---: |
| Spurious_copper | 1006 | 0.9970 | **0.9712** |
| Missing_hole | 994 | 1.0000 | 0.7485 |
| Mouse_bite | 984 | 0.9990 | 0.8293 |
| Short | 982 | 1.0000 | **0.1405** |
| Spur | 976 | **0.9836** | 0.6393 |
| Open_circuit | 964 | 1.0000 | 0.8983 |

* **Spur** là lớp duy nhất có recall < 0.99 — khớp với 7/8 ca sót ở §4.3 đều là Spur.
* **Short** bắt được 100% nhưng IoU thấp nhất (0.14) vì vết chập là đường dài, mảnh: blob chỉ phủ một đoạn. Cùng một nguyên nhân "box chỉ khoanh lõi vi sai", nhưng mức độ phụ thuộc hình dạng lỗi.

### 4.3. 8 GT còn sót: nguyên nhân định lượng (D2)

Phễu số lượng trên điều kiện clean: **87 GT sót** với cấu hình cũ `floor30_open3` → **11 GT** với cấu hình chốt (đo thô, chưa chiếu GT) → **8 GT** sau khi chiếu GT qua `H` (0.27%). Trên resample: 102 → 15 → 12.

Chẩn đoán từng ca (`experiments/exp_detection_params.py --inspect`), đo trên vùng GT gốc — 8 cặp này không thuộc nhóm 3 cặp lệch sẵn nên GT gốc trùng với GT chiếu qua `H`:

| Cặp | Lớp | GT (w×h) | `diff_max` | Ngưỡng (= Otsu) | px vượt ngưỡng | Sau opening | Blob lớn nhất | Nút thắt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `01_spur_01` | Spur | 30×33 | 37 | 20 | 13 | 8 | **8** | `min_area` |
| `01_spur_02` | Spur | 38×43 | 38 | 20 | 20 | 17 | **17** | `min_area` |
| `01_spur_04` | Spur | 43×47 | 26 | 20 | 17 | 11 | **11** | `min_area` |
| `01_spur_05` | Spur | 51×40 | 47 | 21 | 12 | 8 | **8** | `min_area` |
| `01_spur_08` | Spur | 56×55 | 45 | 23 | 15 | 4 | **4** | `min_area` |
| `01_spur_12` | Spur | 44×46 | 65 | 22 | 16 | 13 | **13** | `min_area` |
| `12_spur_03` | Spur | 90×53 | 22 | 20 | 20 | 14 | **8** | `min_area` |
| `01_spurious_copper_13` | Spurious_copper | 137×55 | **23** | **23** | **0** | 0 | 0 | **Ngưỡng Otsu** |

* **7/8 ca**: vết lỗi *có* tín hiệu, nhưng sau opening blob lớn nhất chỉ **4–17 px** < `min_area = 20` nên bị lọc. Nguyên nhân gốc: Spur (gai đồng) là vết kim loại mảnh, opening 2×2 + ngưỡng toàn cục ăn mòn gần hết đốm.
* **1/8 ca** (`01_spurious_copper_13`): `diff_max = 23` đúng bằng ngưỡng Otsu → **không có pixel nào vượt ngưỡng**, mask rỗng. Đây là giới hạn của ngưỡng toàn cục, không phải của `min_area`.

### 4.4. Có tối ưu được không? Hai đòn bẩy và cái giá

**Đòn bẩy 1 — ngưỡng kép (hysteresis 0.5), giữ nguyên `min_area = 20`.** Trên đúng 8 cặp sót:

| Điều kiện | Cấu hình | Recall | Precision |
| :--- | :--- | :---: | :---: |
| Clean | `floor20_open2_single_area20` (đang dùng) | 0.68 | 0.947 |
| Clean | `floor20_open2_hyst0.5_area20` | **0.88** | **0.957** |
| Resample | `floor20_open2_single_area20` | 0.64 | 0.947 |
| Resample | `floor20_open2_hyst0.5_area20` | **0.92** | 0.885 |

Trên toàn 693 cặp (tiêu chí chạm 5 px, GT gốc — cùng thước đo của lần quét D2), hysteresis 0.5 cũng nhích F1 clean từ 0.98948 → 0.99021 với chi phí blob giả 0.0765 → 0.0794 blob/ảnh.

**Đòn bẩy 2 — hạ `min_area`.** Trần lý thuyết `floor0_open1_area1` cứu **24/25 GT** (recall 0.96) trên 8 cặp. Trên toàn 693 cặp, đo bằng đúng thước đo §4.2 (GT chiếu qua `H`, điều kiện clean):

| `min_area` | Bbox dự đoán | Recall | Precision | F1 | R@IoU0.1 | Blob giả/ảnh |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 20 (đang dùng) | 3078 | 0.9973 | 0.9838 | 0.9905 | 0.7017 | 0.07 |
| 5 | 3157 | 0.9993 | 0.9823 | **0.9907** | 0.7017 | 0.08 |
| 1 | 3194 | **0.9997** | 0.9818 | **0.9907** | 0.7017 | 0.08 |

Bảng này **khớp chính xác với chẩn đoán §4.3** — bằng chứng mạnh nhất cho kết luận "7 tối ưu được, 1 không":

| `min_area` | Số GT còn sót | Cặp còn sót |
| :---: | :---: | :--- |
| 20 | 8 | đúng 8 cặp trong bảng chẩn đoán |
| 5 | 2 | `01_spur_08` + `01_spurious_copper_13` |
| 1 | **1** | **chỉ còn `01_spurious_copper_13`** (ca bị ngưỡng Otsu) |

Nói cách khác: hạ `min_area` cứu **đúng 7/8** GT sót, còn lại đúng 1 GT mà ngưỡng diện tích không thể cứu. Cái giá: thêm 116 bbox (+3.8%) và precision giảm 0.9838 → 0.9818; F1 gần như không đổi (0.9905 → 0.9907).

**Kết luận:** 7/8 ca sót **tối ưu được** bằng 2 đòn bẩy độc lập (ngưỡng kép hoặc hạ `min_area`), nhưng cả hai đều đổi recall lấy precision và làm tăng blob giả — với ảnh resample thì lợi ích F1 không còn. 1/8 ca còn lại là **giới hạn của ngưỡng Otsu toàn cục**, chỉ giải quyết được bằng ngưỡng cục bộ/adaptive hoặc so sánh với ảnh tham chiếu chuẩn. Nhóm **giữ nguyên cấu hình chốt** để số liệu ổn định, và trình bày các biến thể như "điểm làm việc đo được" chứ không đổi mặc định.

---

## 5. ĐÁNH GIÁ TRÊN BỘ DỮ LIỆU KHÓ HƠN: VisA-PCB

### 5.1. Vì sao chọn VisA-PCB (và vì sao không dùng DeepPCB)

DeepPCB không phải bộ "khó hơn": ảnh **nhị phân 640×640**, đã căn sẵn, nền chỉ có đồng — dễ hơn PKU ở mọi trục. VisA-PCB (ECCV 2022, CC BY 4.0) là **bo mạch thật có linh kiện** (transistor, tụ, chip), nền cấu trúc, chụp nhiều tư thế → đúng nghĩa **domain shift**. 4 subset `pcb1`–`pcb4`, mỗi subset 100 ảnh lỗi + mask pixel-level.

**Định vị phạm vi:** VisA **không nằm trong phạm vi vận hành** của hệ thống (đề tài vẫn là bare PCB). Đây là bộ **đối chứng ngoài miền** theo yêu cầu thử nghiệm trên dữ liệu phức tạp hơn; nhóm **không tinh chỉnh tham số** trên VisA, chỉ chạy đúng cấu hình chốt của PKU rồi đo. Kết quả vì vậy phản ánh giới hạn thật của phương pháp khi đổi miền, không phải nỗ lực tối ưu trên VisA.

Cách cắm vào pipeline **không sửa code pipeline**: `experiments/build_visa_manifest.py` chọn 1 ảnh `Normal` làm template, mask → connected components → bbox, sinh `pairs_manifest.csv` + `labels/` đúng schema PKU. Quy ước đầy đủ ở `data/VisA/README.md`.

### 5.2. Kết quả 400 cặp (GT chiếu qua `H`, cùng thước đo §4)

| Subset | Cặp | GT | Bbox dự đoán | Căn chỉnh lỗi | R (chạm 5 px) | R (tâm blob) | R@IoU0.1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| pcb1 | 100 | 271 | 39.262 | 9 | 0.956 | 0.672 | 0.609 |
| pcb2 | 100 | 307 | 157.732 | 0 | 1.000 | 0.769 | 0.697 |
| pcb3 | 100 | 252 | 19.467 | 0 | 0.925 | 0.774 | 0.679 |
| pcb4 | 100 | 458 | 24.640 | 0 | 0.810 | 0.583 | 0.469 |
| **Tổng** | **400** | **1.288** | **241.101** | **9** | **0.908** | **0.683** | **0.594** |

| Tiêu chí | Recall | Precision |
| :--- | :---: | :---: |
| Chạm 5 px, GT chiếu `H` | 0.90839 | 0.03324 |
| Tâm blob nằm trong GT | 0.68323 | 0.02296 |
| IoU ≥ 0.1 (ghép 1-1) | 0.59394 | 0.00317 |
| IoU ≥ 0.5 (ghép 1-1) | 0.19332 | 0.00103 |

So với PKU (R = 0.99729, P = 0.98376): recall còn khá, **precision sụp từ 0.98 xuống 0.023** (trung bình **589 blob giả/ảnh**).

### 5.3. Điểm làm việc phải đổi theo miền

Quét `min_area` trên cùng thước đo (`experiments/exp_domain_scale.py`). Recall/Precision dưới đây là tiêu chí **tâm blob** (`recall_center`, khớp cột "R (tâm blob)" của §5.2) để mọi mức `min_area` so sánh được với nhau:

| `min_area` | PKU Recall | PKU Precision | VisA Recall | VisA Precision | VisA F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 20 | **0.9973** | **0.9838** | **0.6832** | 0.0230 | 0.0444 |
| 100 | 0.9397 | 0.9869 | 0.5287 | 0.0539 | 0.0978 |
| 500 | 0.4297 | 0.9930 | 0.3797 | 0.0985 | 0.1564 |

Trên PKU, đẩy `min_area` lên 2.000 làm recall về 0.0010 (chỉ còn 3 bbox). Trên VisA, quét thêm 700/1.000/1.500 cho thấy F1 đạt đỉnh ở `min_area = 700` (R 0.340 / P 0.108 / F1 0.164) rồi giảm — tức **ngay cả điểm làm việc tốt nhất, F1 của VisA cũng chỉ bằng 1/6 của PKU**. Bảng đầy đủ: `experiments/visa/domain_scale_summary_VisA.csv` và `experiments/domain_scale_summary_PKU-Market-PCB.csv`.

Hai miền **ngược chiều nhau**: nới `min_area` giết recall của PKU (lỗi chỉ vài chục px) nhưng lại là cách duy nhất kéo precision của VisA lên. Không tồn tại một ngưỡng dùng chung — đây chính là nội dung "phải hiệu chỉnh theo miền" của §6.

### 5.4. Vì sao VisA khó hơn — 3 bằng chứng định lượng

1. **Không phải lỗi căn chỉnh:** chỉ 9/400 cặp fail ORB (đều ở `pcb1`), `pcb2`–`pcb4` fail 0. Nhưng riêng `pcb2` sinh **1.577 blob/ảnh** với precision 0.0068 → đường mạch + linh kiện dày đặc làm vi sai toàn cục gần như khắp ảnh dù homography "thành công".
2. **Recall cao ở precision thấp là vô nghĩa:** `pcb2` có R = 1.000 chỉ vì mọi pixel đều bị đánh dấu. Vì vậy báo cáo này đọc kết quả VisA **theo precision/F1**, không theo recall đơn thuần.
3. **Có lớp lỗi nằm dưới ngưỡng toàn cục:** `pcb4` có **122/458 GT không chạm bất kỳ blob nào** (IoU trung vị 0.094) — lỗi kiểu sai/thiếu linh kiện tạo vi sai nhỏ hơn nhiễu nền, cùng cơ chế với ca `01_spurious_copper_13` ở §4.3 nhưng ở quy mô lớn hơn nhiều.

**Kết luận VisA:** phương pháp **chuyển được ở mức phát hiện** (bắt 90.8% vùng lỗi theo tiêu chí chạm) nhưng **không chuyển được ở mức phân biệt** (precision 0.023). Đây là kết quả khoa học, không phải lỗi cài đặt, và là căn cứ để nêu hướng phát triển ở §6.

### 5.5. Minh hoạ trực quan pipeline trên VisA

Bộ dựng ảnh `experiments/exp_visa_demo.py` chạy đúng pipeline mặc định trên 8 cặp đại diện (mỗi subset `pcb1`–`pcb4` một cặp dễ + một cặp khó, chọn từ CSV ở trên), xuất panel 2×4: template, test + GT, inlier ORB, bàn cờ, difference map, mask sau opening, bbox dự đoán vs GT, số liệu. Ảnh đã commit trong `experiments/visa_demo/`; notebook `experiments/notebooks/03_visa_demo.ipynb` chạy lại và giải thích từng ô.

Hình cho thấy trực tiếp 3 cơ chế đã nêu: (i) viền bo và bóng linh kiện bị tính là sai khác (panel 4–5), (ii) opening $2\times2$ không dọn được nhiễu hạt mịn của domain (panel 6), (iii) GT thật vẫn được chạm nhưng nằm giữa hàng trăm blob giả (panel 7). Ví dụ `pcb1_086` có 789 bbox cho 1 GT; `pcb4_014` có 548 bbox cho 7 GT nhưng chỉ 4 GT được chạm.

Một lưu ý kỹ thuật khi đọc lại kết quả: cột `align_ok` trong CSV chỉ ghi nhận `H` hợp lệ (hàm không raise), **không** đồng nghĩa đã vượt kiểm chứng NCC 0,90. Trong 8 cặp demo, 6 cặp `verified`; hai cặp `pcb1` có NCC 0,881/0,897 do template chỉ là một ảnh `Normal` cố định còn test là board/lần chụp khác (đúng giả định nêu ở §6). Bật fallback SIFT cho `pcb1_086` đưa NCC lên 0,914 và `verified = True` — minh chứng định lượng cho thiết kế "ORB mặc định, SIFT chỉ khi bị từ chối". Số liệu chính thức của toàn bộ 400 cặp vẫn lấy từ CSV trong `experiments/visa/`.

---

## 6. HẠN CHẾ VÀ HƯỚNG HOÀN THIỆN

1. **Kích thước bbox chưa khớp GT** (hạn chế lớn nhất, đã định lượng): tâm lệch 3.81 px nhưng IoU trung vị 0.136, F1@IoU0.5 = 0.007. Hướng: gộp các blob bị tách rời + nới bbox theo thống kê GT; phải hiệu chỉnh trên tập train để không "học nhãn".
2. **Ngưỡng Otsu toàn cục** là nút thắt của 1/8 ca sót trên PKU và của 122 GT không chạm blob trên `pcb4`: cần ngưỡng cục bộ (adaptive/Sauvola) hoặc so sánh với ảnh tham chiếu chuẩn thay vì một ngưỡng chung.
3. **Không có cơ chế lọc theo ngữ cảnh**: 589 blob giả/ảnh trên VisA cho thấy cần lọc theo cấu trúc (đường mạch, linh kiện) hoặc mô hình bất thường. **Phần học máy đã bỏ** theo góp ý buổi 3, nên hướng này nằm ngoài phạm vi đồ án.
4. **Template của VisA là 1 ảnh Normal cố định**: chưa đo độ nhạy khi đổi template — cần nêu rõ như một giả định, không phải kết quả.
5. **Tiêu chí "chạm 5 px" còn dễ dãi**: báo cáo dùng song song IoU (0.1 / 0.5) để không che điểm yếu.
6. **Không làm GUI** (đã loại khỏi phạm vi và mã nguồn); **phần học máy đã xoá hoàn toàn** khỏi mã nguồn. Buổi bảo vệ demo bằng `main.py` + notebook + số liệu trong repo.

