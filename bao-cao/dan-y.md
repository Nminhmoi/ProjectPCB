# Dàn ý và bảng nguồn số liệu

- Nguồn: `https://github.com/Nminhmoi/ProjectPCB`, commit `cb07821` (18/11/2026).
- Mọi số ở mục 2 được tính lại từ CSV, không chép từ `PROGRESS_REPORT.md`. Đường dẫn CSV tính từ `experiments/` trong repo, trừ khi ghi khác.
- Trạng thái: **dàn ý cũ** (lập trên commit `cb07821`, còn phần phân loại/giao diện). Báo cáo cuối cùng đã bỏ phân loại và giao diện, cập nhật theo `main`; xem `main.pdf` và `sections/`.

## 1. Dàn ý

Khoảng 30–35 trang, chưa kể bìa. Mã S, H trỏ tới bảng số liệu (mục 2) và hình (mục 3).

| File trong `sections/` | Nội dung | Số liệu, hình | Trang |
|---|---|---|---|
| `01-gioi-thieu` | Bài toán kiểm tra PCB trần; mục tiêu; phạm vi (6 loại lỗi, không dùng học sâu); đóng góp; bố cục | – | 2 |
| `02-co-so-ly-thuyet` | Không gian màu xám và Lab; CLAHE; lọc Gauss và lý do kernel lẻ; ORB, SIFT, AKAZE; homography và RANSAC; trừ ảnh; Otsu; hình thái học; mô-men Hu; SVM, Random Forest; công thức precision, recall, F1, IoU | S10 | 7–8 |
| `03-du-lieu` | PKU-Market-PCB: 10 bo, 693 cặp, 2.953 lỗi; dữ liệu **tổng hợp**; ghép cặp và chuẩn hoá nhãn; 3 cặp lệch sẵn | S1–S3 | 3 |
| `04-he-thong` | Sơ đồ pipeline; căn chỉnh và các lớp kiểm chứng (inlier, sai số tái chiếu, định thức, NCC); mask vùng hợp lệ; trừ vi sai có dung sai ±2 px; ngưỡng max(Otsu, 20); opening 2×2; tách đốm; 14 đặc trưng; giao diện | H1, H2, H3, H8 | 6–7 |
| `05-thuc-nghiem` | 5.1 Cách đo và tiêu chí; 5.2 Chuyển xám/nhị phân; 5.3 Bộ dò đặc trưng; 5.4 `max_features`; 5.5 Kernel Gauss; 5.6 Tham số phát hiện; 5.7 Kết quả theo lớp; 5.8 Phân loại | S4–S17, H4–H7 | 9–10 |
| `06-thao-luan` | IoU thấp; đốm giả; lớp `background`; dữ liệu tổng hợp; tham số chọn trên chính tập đánh giá; chia fold theo ảnh chứ không theo bo | S13, S14, S17 | 2–3 |
| `07-ket-luan` | Kết quả đạt được, chưa đạt được, hướng phát triển | – | 1 |
| `refs.bib` | 13 tài liệu ở mục 4 | – | 1 |
| Phụ lục | Lệnh tái lập thực nghiệm; phân công thành viên | – | 1 |

## 2. Bảng nguồn số liệu

### Dữ liệu

| Mã | Số liệu | Giá trị | Nguồn |
|---|---|---|---|
| S1 | Số cặp, số bo, số lỗi | 693 · 10 · 2.953 (1–6 lỗi mỗi ảnh) | `data/PKU-Market-PCB/pairs_manifest.csv` |
| S2 | Số cặp theo lớp | Open 116 · Short 116 · Spurious copper 116 · Missing hole 115 · Mouse bite 115 · Spur 115 | như S1, cột `class_name` |
| S2b | Số lỗi theo lớp | Open 482 · Short 491 · Spurious copper 503 · Missing hole 497 · Mouse bite 492 · Spur 488 | `data/PKU-Market-PCB/labels/*.txt` |
| S3 | Kích thước ảnh; hộp nhãn trung vị | 2240×2016 đến 3056×2464 (10 cỡ) · 64×63 px | manifest và labels |

### Chuyển xám/nhị phân: `rgb2binary_results.csv`, trung bình 693 cặp

| Mã | Phương pháp | Thời gian (ms) | Otsu η | Foreground (%) | Giữ biên | IoU khi lệch sáng |
|---|---|---|---|---|---|---|
| S4 | Xám | **9,03** | 0,727 | 12,42 | 0,246 | 0,786 |
| | Lab b\* | 20,54 | **0,768** | 67,60 | 0,285 | **0,934** |
| | Lab a\* | 20,87 | 0,751 | 20,99 | 0,194 | 0,866 |
| | CLAHE | 17,12 | 0,638 | 17,55 | **0,356** | 0,870 |

Đây là chỉ số gián tiếp: repo không có thí nghiệm đo F1 phát hiện khi bật và tắt CLAHE.

### Bộ dò đặc trưng: `per_pair.csv` và `akaze/per_pair.csv`

Nắn lệch giả lập ±3°, ±40 px, ±3%; `max_features` = 2000; tham số phát hiện **cũ** (sàn 30, opening 3).

| Mã | Bộ dò | Thời gian TB (ms) | Inlier (%) | Sai số tái chiếu (px) | Sai số góc trung vị / p95 (px) | Cặp > 1 px | F1 |
|---|---|---|---|---|---|---|---|
| S5 | ORB | **232,7** | 94,7 | 0,661 | 0,280 / 0,936 | 30 | 0,9723 |
| | SIFT | 1485,1 | **98,2** | **0,085** | **0,035 / 0,089** | **3** | 0,9752 |
| | AKAZE | 2065,9 | 96,9 | 0,096 | 0,049 / 0,099 | 4 | 0,9752 |

| Mã | Số liệu | Giá trị | Nguồn |
|---|---|---|---|
| S6 | Thời gian cả pipeline với ORB | trung bình 339,4 · trung vị 378,8 ms, chưa gồm NCC | `per_pair.csv`, cột `time_pipeline_ms` |
| S7 | NCC thấp nhất / trung vị, ảnh gốc | 0,9950 / 0,9998 | `detection_params_per_pair.csv`, cột `align_ncc` |
| S8 | Chi phí kiểm chứng NCC | khoảng 38 ms/cặp | chỉ có trong `CODE_REVIEW.md`, **không có CSV** |

### `max_features`: `max_features_results.csv`, tham số phát hiện cũ

| Mã | Giá trị | Góc trung vị (px) | Góc p95 (px) | Cặp > 1 px | Thời gian trung vị (ms) | F1 |
|---|---|---|---|---|---|---|
| S9 | 500 | 0,410 | 1,236 | 64 | 90,7 | 0,9683 |
| | 1000 | 0,373 | 1,007 | 36 | 94,4 | 0,9718 |
| | **2000** | 0,280 | 0,936 | 30 | 107,4 | 0,9723 |
| | 3000 | 0,266 | 0,852 | 19 | 124,5 | 0,9725 |
| | 5000 | 0,243 | 0,815 | 20 | 174,2 | 0,9729 |
| | 10000 | 0,238 | 0,825 | 17 | 377,3 | 0,9750 |

Bắt buộc dùng trung vị cho thời gian: có cặp mất 453 s ở mức 2000 và 888 s ở mức 10000 do máy bận. Thời gian ở S5 và S9 thuộc hai lần chạy khác nhau, không so chéo.

### Kernel Gauss: `blur_kernel_results.csv`, tham số phát hiện cũ

| Mã | Kernel | F1 ảnh gốc | F1 ảnh có nhiễu | SNR có nhiễu (trung vị) | Giữ tương phản nét 2 px | Nhiễu còn lại |
|---|---|---|---|---|---|---|
| S10 | 1×1 | 0,967 | 0,948 | 1,71 | 100% | 100% |
| | **3×3** | 0,975 | 0,980 | 2,89 | 75% | 38% |
| | 5×5 | 0,976 | 0,981 | 3,15 | 62% | 27% |
| | 7×7 | 0,975 | 0,982 | 3,31 | 50% | 20% |

Hai cột cuối là lý thuyết, tính từ hệ số kernel. Từ 3×3 đến 7×7, F1 gần như bằng nhau; lý do chọn 3×3 là giữ nét mảnh, không phải F1.

### Phát hiện lỗi, cấu hình chốt (sàn 20, opening 2, diện tích ≥ 20)

Nguồn: `detection_params_summary.csv`; theo lớp: `detection_params_per_pair.csv`. Khớp khi hai hộp chạm nhau, dung sai 5 px.

| Mã | Điều kiện | Precision | Recall | F1 | Đốm giả/ảnh | Cặp sót hết |
|---|---|---|---|---|---|---|
| S11 | Ảnh gốc | 0,9828 | 0,9963 | **0,9895** | 0,076 (53 đốm) | 0 |
| | Nắn lệch rồi căn lại | 0,9822 | 0,9949 | **0,9885** | 0,079 (55 đốm) | 0 |
| | Cấu hình cũ, ảnh gốc | 0,9824 | 0,9705 | 0,9764 | 0,076 | 3 |
| | Cấu hình cũ, nắn lệch | 0,9836 | 0,9655 | 0,9744 | 0,071 | 3 |

| Mã | Số liệu | Giá trị |
|---|---|---|
| S12 | F1 theo lớp, ảnh gốc | Missing hole 0,998 · Spurious copper 0,993 · Open 0,993 · Short 0,992 · Mouse bite 0,988 · Spur 0,973 |
| S13 | F1 theo IoU, ảnh gốc | IoU ≥ 0,3: **0,043** · IoU ≥ 0,5: **0,007** |
| S14 | KPI nhóm (recall ≥ 0,95 và ≤ 0,05 đốm giả/ảnh) | 0/60 cấu hình đạt; đốm giả thấp nhất 0,0707 |

### Phân loại

| Mã | Số liệu | Giá trị | Nguồn |
|---|---|---|---|
| S15 | Bộ dữ liệu | 3.078 đốm: 3.024 khớp nhãn, 54 `background` | `classifier_dataset.csv` |
| S16 | RF 60 cây, 6 lớp | macro F1 0,936 · accuracy 0,936 | `classify_results_6cls.csv` |
| S17 | RF 60 cây, 7 lớp | macro F1 0,796 · accuracy 0,920 · F1 `background` = 0 | `classify_results.csv` |
| S17b | SVM RBF tốt nhất (C = 100) | macro F1 0,690 (6 lớp) · 0,562 (7 lớp) — **xem V1** | hai file trên |
| S17c | Precision, recall từng lớp | tính lại từ ma trận nhầm lẫn, khớp báo cáo tiến độ | **chỉ có trong ảnh** `charts/confusion_matrix.png` |

## 3. Hình

| Mã | Hình | Nguồn | Tình trạng |
|---|---|---|---|
| H1 | Sơ đồ pipeline | vẽ bằng TikZ theo `main.py` | làm được |
| H2 | Đường nối đặc trưng ORB | `vis/01_missing_hole_01_ORB_matches.jpg` | có sẵn |
| H3 | Bàn cờ kiểm tra căn chỉnh | `vis/01_missing_hole_01_ORB_checkerboard.jpg` | có sẵn |
| H4 | Mask của 4 phương pháp | `charts/rgb2binary_visual.png` | có sẵn, cắt còn 1 hàng |
| H5 | `max_features`: sai số góc và thời gian | vẽ lại bằng pgfplots từ CSV | ảnh gốc 6 ô, chữ quá nhỏ trên A4 |
| H6 | Ảnh hưởng của kernel | `charts/blur_visual.png` | có sẵn |
| H7 | Ma trận nhầm lẫn 6 lớp | vẽ lại bằng LaTeX từ `charts/6cls/confusion_matrix.png` | làm được |
| H8 | Ảnh kết quả khoanh lỗi; ảnh giao diện | – | **thiếu**, repo không có |

## 4. Tài liệu tham khảo

Đã đối chiếu tên, tác giả, năm qua DOI hoặc arXiv, trừ mục cuối.

1. Huang, Wei. *A PCB Dataset for Defects Detection and Classification*. arXiv:1901.08204
2. Moganti và cộng sự. *Automatic PCB Inspection Algorithms: A Survey*. 1996. 10.1006/cviu.1996.0020
3. Ding và cộng sự. *TDD-net*. 2019. 10.1049/trit.2019.0019
4. Rublee và cộng sự. *ORB*. 2011. 10.1109/ICCV.2011.6126544
5. Lowe. *SIFT*. 2004. 10.1023/B:VISI.0000029664.99615.94
6. Alcantarilla và cộng sự. *AKAZE*. 2013. 10.5244/C.27.13
7. Fischler, Bolles. *RANSAC*. 1981. 10.1145/358669.358692
8. Otsu. 1979. 10.1109/TSMC.1979.4310076
9. Zuiderveld. *CLAHE*. 1994. 10.1016/B978-0-12-336156-1.50061-6
10. Hu. *Moment invariants*. 1962. 10.1109/TIT.1962.1057692
11. Cortes, Vapnik. *SVM*. 1995. 10.1007/BF00994018
12. Breiman. *Random Forests*. 2001. 10.1023/A:1010933404324
13. Gonzalez, Woods. *Digital Image Processing* — [CẦN BỔ SUNG: lần xuất bản nhóm đã dùng]

## 5. Vấn đề phát hiện khi đối chiếu

### Cần nhóm quyết định

- **V1. SVM bị đặt sai gamma, nên so sánh SVM với RF chưa công bằng.** `exp_classify.py`, hàm `build_configs`, tính gamma từ phương sai của dữ liệu **chưa** chuẩn hoá, trong khi SVM được huấn luyện trên dữ liệu **đã** chuẩn hoá. Gamma ra khoảng 3,2·10⁻⁶, còn cùng công thức trên dữ liệu đã chuẩn hoá cho khoảng 0,071.
- **V2. Phân loại chưa được nối vào chương trình.** `GUI/gui_app.py` import hàm `classify_defects`, nhưng `module_classification.py` chỉ có `classify`. Lỗi import bị bỏ qua nên giao diện không bao giờ hiện nhãn lỗi. `main.py` cũng không gọi phân loại.
- **V3. Fold chia theo ảnh, không theo bo.** Dữ liệu chỉ có 10 bo, nên ảnh cùng bo nằm ở cả tập huấn luyện lẫn kiểm tra. Kết quả 0,936 chưa chứng minh mô hình chạy tốt trên bo mới.

### Sẽ viết khác `PROGRESS_REPORT.md`

| Mục | Báo cáo tiến độ viết | Theo CSV hoặc code |
|---|---|---|
| 2.1, 2.2 | 3 cặp ngoại lai do homography quá lỏng | 3 cặp lệch sẵn 7, 28, 47 px; homography đúng |
| 2.2 | Kết luận ghi F1 = 0,9668 | 0,9723 |
| 2.4 | 3×3 nhanh nhất | chênh dưới 1,6 ms và có nhiễu đo; không dùng làm lý do |
| 3.3 | a\* có η cao nhất | b\* cao nhất (0,768) |
| 3.3 | Ảnh xám giữ biên kém nhất | a\* kém nhất (0,194) |
| 5.4 | Spur ↔ Short nhầm 28 + 14 | 28 + 29; số 14 là Spur → Spurious copper. Còn thiếu Open ↔ Mouse bite: 33 + 18 |
| 5.6 | Cấu hình chốt có F1 cao nhất lưới | hạng 25/60 trên ảnh gốc, 2/60 khi nắn lệch |

### README có nêu nhưng code không có

HSV, HOG, scikit-learn, tập DeepPCB. Báo cáo sẽ không nói đã dùng những phần này.

### Hạn chế sẽ nêu trong chương 6

- Lỗi trong tập PKU là lỗi tổng hợp, và 690/693 ảnh trùng khít ảnh mẫu (theo `CODE_REVIEW.md`, không có CSV), nên kết quả trên ảnh chụp thật có thể thấp hơn.
- Tham số được chọn trên chính 693 cặp dùng để báo cáo, không có tập kiểm tra riêng.
- S5, S9, S10 đo bằng tham số phát hiện cũ, không so trực tiếp với S11.

## 6. Còn thiếu

- [CẦN BỔ SUNG: cấu hình máy đã đo thời gian (CPU, RAM)]
- [CẦN BỔ SUNG: ảnh kết quả khoanh lỗi và ảnh chụp giao diện]
