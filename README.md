# HỆ THỐNG KIỂM TRA CHẤT LƯỢNG & PHÁT HIỆN LỖI BO MẠCH PCB (SURFACE DEFECT DETECTION)

---

## 1. MỤC TIÊU HỆ THỐNG
Xây dựng pipeline thị giác máy tính tự động so sánh cặp ảnh bo mạch in PCB: **Ảnh chuẩn (Template/Defect-free)** và **Ảnh kiểm tra (Test/Defective)** chụp từ camera công nghiệp nhằm:
1. **Phát hiện bất thường (Anomaly Detection):** Nhận diện có tồn tại sai khác/khuyết tật trên bề mặt bo mạch hay không.
2. **Định vị lỗi (Defect Localization):** Xác định chính xác tọa độ Bounding Box $[x, y, w, h]$ của từng vết lỗi bằng phương pháp trừ vi sai và hình thái học.
3. **Phân tích lỗi & giới hạn phương pháp (Error Analysis):** Đo lại recall với Ground Truth đã chiếu qua homography, xác định các lỗi còn sót mất ở giai đoạn nào (ngưỡng / opening / min_area), chỉ rõ phần nào tối ưu được bằng tham số và phần nào là giới hạn của phương pháp.
4. **Đánh giá thực nghiệm khoa học (Scientific Benchmarking):** Có đầy đủ số liệu thực nghiệm, chỉ số định lượng (Precision, Recall, F1-Score, IoU, Reprojection Error) và biểu đồ trực quan hóa để chứng minh cơ sở lựa chọn thuật toán/tham số.

---

## 2. GIỚI HẠN PHẠM VI DỰ ÁN

### Trong phạm vi (In-Scope):
* **Đối tượng kiểm tra:** Bo mạch in trần (**Bare PCB**) 2D phẳng, chưa hàn gắn linh kiện điện tử (không bao gồm IC, tụ, mối hàn PCBA).
* **Bộ dữ liệu chính:** **PKU-Market-PCB Dataset**
  * Ảnh màu thực tế chụp từ camera công nghiệp (độ phân giải cao, có góc xoay, lệch tịnh tiến, ánh sáng và phản xạ kim loại thực tế).
  * Đầy đủ nhãn Bounding Box và phân loại 6 loại lỗi.
* **Bộ dữ liệu đối chứng (khó hơn):** **VisA-PCB** — 4 subset `pcb1`–`pcb4`, 400 ảnh lỗi, bo mạch thật **có linh kiện** (transistor, tụ, chip) kèm mask pixel-level (ECCV 2022, CC BY 4.0). *Đã hoàn thành:* adapter `experiments/build_visa_manifest.py`, kết quả ở §5 báo cáo (Recall 0,908 / Precision 0,023 — precision sụp vì domain shift). DeepPCB không dùng vì **dễ hơn** PKU (ảnh nhị phân, đã căn sẵn, nền sạch).
  * **Định vị phạm vi:** VisA **không thuộc phạm vi vận hành** của hệ thống — hệ thống vẫn thiết kế cho bare PCB. VisA chỉ là **đối chứng ngoài miền (out-of-domain stress test)** nhằm đo giới hạn của phương pháp khi gặp bo có linh kiện. Mọi KPI và kết luận chính vẫn tính trên PKU; **không tinh chỉnh tham số trên VisA** (chỉ đánh giá).
* **6 nhóm khuyết tật mục tiêu (theo IPC-A-600):**
  1. Hở mạch (Open circuit)
  2. Chập mạch (Short circuit)
  3. Lỗ chuột gặm (Mousebite)
  4. Gai đồng (Spur)
  5. Đồng thừa / Thiếu đồng (Spurious copper)
  6. Lỗi lỗ khoan (Pin-hole / Missing hole)
* **Phương pháp kỹ thuật:** **Thị giác máy tính cổ điển (Classical CV)** với OpenCV: ORB + RANSAC homography, CLAHE, Gaussian, Otsu, morphology. Tuyệt đối **không sử dụng Deep Learning** (theo yêu cầu giảng viên để đảm bảo tính giải thích cao, gọn nhẹ và tối ưu thời gian xử lý thực tế).

### Ngoài phạm vi (Out-of-Scope):
* Không kiểm tra bo mạch đã hàn linh kiện (PCBA/SMT 3D).
* Không điều khiển cơ khí băng chuyền vật lý trong phạm vi đồ án.
* **Không phát triển giao diện Desktop (GUI):** đã loại khỏi phạm vi; buổi bảo vệ demo bằng `main.py` + notebook (`experiments/notebooks/`).

---

## 3. SƠ ĐỒ PIPELINE XỬ LÝ HỆ THỐNG

Pipeline xử lý ảnh màu end-to-end gồm chuỗi các bước tuần tự:

```text
[Ảnh Mẫu (Template - RGB)] ──┐
                             ├──► [1. Tiền xử lý ảnh màu & Khử phản quang]
[Ảnh Kiểm Tra (Test - RGB)] ──┘      (Gray + CLAHE — đã đối sánh, loại HSV/Lab)
                                                    │
                                                    ▼
                              [2. Trích xuất & Ghép đặc trưng (ORB / SIFT)]
                                                    │
                                                    ▼
                              [3. Trực quan hóa Khớp đặc trưng (Visual Matching Lines)]
                                                    │
                                                    ▼
                              [4. Ước lượng Homography (RANSAC) & Nắn ảnh]
                                                    │
                                                    ▼
                              [5. Trực quan hóa độ khít (Checkerboard / Alpha Blend)]
                                                    │
                                                    ▼
                              [6. Lọc mờ Gaussian (3x3) & Trừ vi sai đa ngưỡng]
                                                    │
                                                    ▼
                              [7. Nhị phân hóa Otsu & Khử nhiễu Morphology Opening]
                                                    │
                                                    ▼
                              [8. Dò biên Contours & Định vị Bounding Boxes]
                                                    │
                                                    ▼
                              [9. Cắt đốm lỗi (Crops) & Trực quan hóa kết quả]
                                                    │
                                                    ▼
                              [10. Xuất báo cáo & Đánh giá định lượng (demo bằng notebook)]
```

---

## 4. KẾ HOẠCH THỰC NGHIỆM ĐỐI SÁNH & CƠ SỞ KHOA HỌC (BENCHMARKING)

> **Đã chạy full 693 cặp:** xem bảng số liệu, nhận xét và roadmap tối ưu tại [`EXPERIMENT_REVIEW.md`](EXPERIMENT_REVIEW.md).

Nhóm xây dựng các kịch bản thực nghiệm định lượng để bảo vệ các quyết định kỹ thuật:

### 1. Đối sánh bộ dò đặc trưng: ORB vs. SIFT (vs. AKAZE)
* **Mục tiêu:** Chứng minh lý do chọn ORB thay vì SIFT bằng số liệu định lượng.
* **Chỉ số đo đạc:**
  * Thời gian trích xuất & ghép cặp (Latency - ms).
  * Số lượng điểm đặc trưng (Keypoints) và số cặp khớp hợp lệ (Valid Matches).
  * Tỷ lệ điểm khớp đúng RANSAC (Inlier Ratio % = $\frac{\text{Inliers}}{\text{Matches}}$).
  * Sai số tái chiếu (Reprojection Error tính bằng pixel qua phép chiếu ngược).
* **Luận điểm:** SIFT cho độ chính xác cao nhưng tốc độ chậm; ORB sử dụng descriptor nhị phân (Hamming distance) tính toán cực nhanh, phù hợp camera công nghiệp thời gian thực và là thuật toán mã nguồn mở tự do.

### 2. Khảo sát số lượng đặc trưng (`max_features = 2000`)
* **Mục tiêu:** Thể hiện bằng số liệu thực nghiệm tại sao 2000 là điểm cân bằng tốc độ/độ chính xác (Ablation Study).
* **Phương pháp:** Chạy trên toàn bộ 693 cặp, dải giá trị: `[500, 1000, 2000, 3000, 5000, 10000]`.
* **Biểu đồ cần xuất:** Đồ thị quan hệ giữa **sai số góc (corner error)**, **thời gian căn chỉnh** và **F1 phát hiện lỗi** theo trục $X$ (`max_features`) để chỉ ra điểm cân bằng Pareto tại 2000.

### 3. Phương pháp tiền xử lý ảnh màu công nghiệp $\rightarrow$ Ảnh nhị phân
* **Mục tiêu:** Giải quyết bài toán ảnh màu chụp từ camera công nghiệp bị bóng phản xạ từ bề mặt kim loại/vết hàn.
* **Đối sánh 3 phương pháp:**
  1. *Baseline:* RGB $\rightarrow$ Grayscale $\rightarrow$ Otsu thông thường (dễ bị nhiễu bóng kim loại).
  2. *Không gian màu HSV/Lab:* Tách kênh màu để phân tách đường đồng/mối hàn khỏi lớp phủ xanh (Solder Mask).
  3. *Thích nghi CLAHE:* Cân bằng sáng cục bộ thích nghi để triệt tiêu ảnh hưởng ánh sáng không đồng đều từ đèn chiếu camera.

### 4. Tối ưu kích thước Kernel làm mờ: Tại sao 3x3 mà không phải 5x5 hay 6x6?
* **Cơ sở toán học:** Kernel tích chập làm mờ bắt buộc phải có kích thước **lẻ** ($3 \times 3, 5 \times 5, 7 \times 7$) để đảm bảo có **tâm đối xứng (center pixel)** rõ ràng. Kích thước chẵn như $6 \times 6$ làm lệch tâm tọa độ và méo ảnh.
* **Thực nghiệm đối chứng $3 \times 3$ vs $5 \times 5$ vs $7 \times 7$:** Đường mạch PCB có độ rộng chi tiết rất nhỏ (micro-traces), các lỗi li ti như lỗ rỗ (pin-hole) hoặc gai đồng nhỏ chỉ rộng vài pixel. Trên 693 cặp, ba kernel cho F1 tương đương (chênh 0.001–0.002, trong độ lệch chuẩn) nhưng $3 \times 3$ giữ tương phản nét 2 px tốt nhất (75% so với 62%/50%) và nhanh nhất (3.07 ms).

### 5. Trực quan hóa căn chỉnh Homography
* Xuất ảnh nối cặp đặc trưng (`drawMatches`) với phân biệt Inlier (xanh lá) và Outlier (đỏ).
* Xuất ảnh bàn cờ (`checkerboard_blend`) và ảnh phủ mờ (`alpha_blend`) để người dùng nhìn thấy trực tiếp độ khớp chính xác sau khi nắn Homography.

### 6. Đo lại recall với Ground Truth chiếu qua Homography (D1) & phân tích lỗi sót (D2)
* **Vấn đề đo:** bbox phát hiện nằm ở tọa độ template sau warp, còn nhãn GT ở tọa độ ảnh test; 3 cặp lệch sẵn 7/28/47 px khiến phát hiện đúng bị tính là "trượt".
* **Cách đo:** chiếu GT test $\rightarrow$ template qua $H$ (và $H \cdot H_{true}$ khi resample), lấy bbox bao trục; đo song song 4 tiêu chí: chạm 5 px (cách cũ), tâm blob trong GT, IoU $\ge 0{,}1$, IoU $\ge 0{,}5$.
* **Kết quả (693 cặp):** recall chạm 5 px tăng 0,99627 $\rightarrow$ **0,99729** (clean) và 0,99492 $\rightarrow$ **0,99594** (resample); cả 3 GT thu hồi đều ở `06_spur_08` — chứng minh một phần "4% sót" là lỗi đo.
* **8 GT còn sót (0,27%):** 7 ca do `min_area = 20` lớn hơn đốm thật (4–17 px) — tối ưu được bằng tham số; 1 ca do vi sai lớn nhất đúng bằng ngưỡng Otsu — giới hạn của nhị phân hóa toàn cục.
* **Bằng chứng:** `experiments/gt_projection_per_gt.csv`, `experiments/gt_projection_summary.csv`, `experiments/exp_gt_projection.py`; chi tiết trong `PROGRESS_REPORT.md` §4.

---

## 5. PHÂN CHIA NHIỆM VỤ THÀNH VIÊN & LỊCH TRÌNH THEO DÕI TIẾN ĐỘ

Để vừa đảm bảo hoàn thiện hệ thống chạy thật (End-to-End), vừa có đủ số liệu thực nghiệm khoa học kịp **buổi báo cáo tiến độ cuối cùng và buổi bảo vệ trước Hội đồng (11/2026)**, công việc được phân công cụ thể và theo dõi theo mốc thời gian (Milestones) như sau:

### 👤 5.1. Phân công chi tiết theo Thành viên

#### 1. Nam Anh — Tiền xử lý, Căn chỉnh & Khảo sát Đặc trưng
* **Trách nhiệm Hệ thống:**
  * Xây dựng pipeline tiền xử lý ảnh màu trong `module_preprocess.py`: nạp ảnh màu, chuyển sang grayscale rồi áp dụng CLAHE cân bằng sáng (đã đối sánh với Grayscale, kênh Lab $a^*$, $b^*$).
  * Hoàn thiện căn chỉnh ảnh bằng ORB + homography/RANSAC, kiểm chứng hình học và NCC (`align_images_robust()`, `binarize_difference()`).
* **Trách nhiệm Thực nghiệm & Báo cáo:**
  * Viết `exp_feature_matching.py`: đối sánh định lượng **ORB vs SIFT vs AKAZE** (thời gian, inlier ratio, tái chiếu, sai số góc).
  * Viết `exp_max_features.py`: khảo sát 500 $\rightarrow$ 10.000 đặc trưng, chốt 2.000.
  * Viết `exp_blur_kernel.py`: khảo sát kernel Gauss ($1\times1$ đến $7\times7$).
  * Viết `exp_alignment_check.py` và `check_sift_fallback.py`: kiểm chứng căn chỉnh, ngưỡng NCC và nhánh dự phòng SIFT.

#### 2. Minh — Định vị khuyết tật & Phân tích lỗi
* **Trách nhiệm Hệ thống:**
  * Tinh chỉnh `module_detection.py`: trừ vi sai có dung sai vị trí, nhị phân hóa Otsu có mức sàn, phép mở lọc nhiễu, trích xuất hộp bao (`extract_bounding_boxes()`).
  * Bổ sung công cụ đo D1: `evaluation.project_boxes()` và `experiments/exp_gt_projection.py` — chiếu GT qua homography và đo recall/precision theo 4 tiêu chí.
* **Trách nhiệm Thực nghiệm & Báo cáo:**
  * Viết `exp_rgb2binary.py`: đối sánh Grayscale, kênh $b^*$, kênh $a^*$ và CLAHE.
  * Viết `exp_detection_params.py`: quét 60 cấu hình phát hiện, chẩn đoán 8 ca sót (D2).
  * Đo lại phát hiện với nhãn chiếu qua $\mathbf{H}$ trên PKU và đối chứng VisA-PCB không tinh chỉnh (`exp_gt_projection.py`, `exp_domain_scale.py`).

#### 3. Hinh — Trực quan hóa, Notebook & Đánh giá Chỉ số
* **Trách nhiệm Hệ thống:**
  * Xây dựng module trực quan hóa `module_visualization.py`:
    * `draw_feature_matches`: vẽ các đường nối điểm khớp đặc trưng.
    * `draw_homography_verification`: xuất ảnh bàn cờ (Checkerboard) và ảnh phủ mờ (Alpha Overlay) kiểm tra độ khít sau căn chỉnh.
    * `draw_results`: đóng khung hộp bao khuyết tật và thông tin phát hiện.
  * Xây dựng `evaluation.py`: đọc nhãn Ground Truth, tính **IoU, Precision, Recall, F1**, ghép hộp 1–1 và chiếu nhãn qua homography.
* **Trách nhiệm Thực nghiệm & Báo cáo:**
  * Xây dựng bộ notebook demo trong `experiments/notebooks/` (`pipeline_steps`, `feature_matching`, `rgb2binary`, `detection_params`, `02_error_analysis`, `03_visa_demo`).
  * Viết `exp_visa_demo.py`: dựng panel minh họa 8 cặp tiêu biểu trên manifest VisA-PCB.
  * Hỗ trợ cập nhật số liệu, hình ảnh vào báo cáo và `PROGRESS_REPORT.md`.

#### 4. Đức — Dữ liệu, Báo cáo & Tổng hợp số liệu
* **Trách nhiệm Hệ thống & Báo cáo:**
  * Cài đặt, kiểm tra dữ liệu PKU-Market-PCB và VisA-PCB trong `data/`.
  * Dựng manifest cặp ảnh bằng `experiments/build_pairs.py` (693 cặp PKU) và `experiments/build_visa_manifest.py` (400 cặp VisA-PCB).
  * Biên tập báo cáo LaTeX trong `bao-cao/` (nội dung các chương, định dạng, tài liệu tham khảo, build `main.pdf`).
  * Viết `bao-cao/scripts/tao_so_lieu.py`: sinh `data/so-lieu.tex` và các bảng `data/bang-*.tex` từ CSV thực nghiệm.
* **Trách nhiệm Thực nghiệm & Báo cáo:**
  * Tổng hợp, đối chiếu số liệu D1, D2, VisA và các bảng khảo sát giữa CSV trong `experiments/` với báo cáo.
  * Kiểm tra tính nhất quán của ký hiệu, hình vẽ, bảng và trích dẫn trước khi nộp.

---

### 📅 5.2. Lịch trình đã thực hiện (09/11 – 18/11) và các mốc còn lại

| Giai đoạn & Thời gian | Công việc cần hoàn thành | Phụ trách | Sản phẩm đầu ra (Deliverables) |
| :--- | :--- | :---: | :--- |
| **Giai đoạn 1: Nền tảng & Thực nghiệm cốt lõi**<br>*(Thứ 2 - Thứ 3: 09/11 - 10/11)* | - Đưa ảnh màu PKU-Market-PCB vào thư mục `data/`.<br>- Viết script benchmark **ORB vs SIFT vs AKAZE**.<br>- Khảo sát tham số **`max_features`** (500 $\rightarrow$ 10.000).<br>- Thử nghiệm kernel Gaussian Blur ($3 \times 3$ vs $5 \times 5$).<br>- Thử nghiệm chuyển RGB $\rightarrow$ Binary (Grayscale vs HSV vs CLAHE). | **Nam Anh**<br>**Minh** | - Script `exp_feature_matching.py` + Bảng số liệu.<br>- Biểu đồ `max_features_study.png` trong `experiments/charts/`.<br>- Điền kết quả vào Mục 2.1, 2.2, 2.4 của `PROGRESS_REPORT.md`. |
| **Giai đoạn 2: Trực quan hóa & Bóc tách đốm lỗi**<br>*(Thứ 4 - Thứ 6: 11/11 - 13/11)* | - Hoàn thiện hàm vẽ đường match và ảnh bàn cờ Checkerboard.<br>- Căn chỉnh Homography trơn tru trên ảnh màu PKU-Market-PCB.<br>- Bóc tách và cắt các đốm lỗi lưu vào thư mục `crops/`. | **Hinh**<br>**Nam Anh**<br>**Minh** | - Ảnh `feature_matches.jpg` & `checkerboard_alignment.jpg`.<br>- Thư mục `crops/` chứa các đốm lỗi đã cắt.<br>- Cập nhật Mục 2.3 của `PROGRESS_REPORT.md`. |
| **Giai đoạn 3: Đánh giá định lượng & Phân tích lỗi**<br>*(Thứ 7 - Thứ 3: 14/11 - 17/11)* | - Viết script `evaluation.py` đọc Ground Truth và tính IoU, Precision, Recall, F1-Score.<br>- Chạy đánh giá trên 693 cặp; chẩn đoán 8 ca sót theo giai đoạn. | **Minh**<br>**Hinh** | - Bảng IoU/Precision/Recall/F1 và biểu đồ so sánh.<br>- Danh sách 8 ca sót kèm nguyên nhân (D2). |
| **Giai đoạn 4: Tổng duyệt & Chuẩn bị thông**<br>*(Thứ 4: 18/11)* | - Rà soát toàn bộ file `PROGRESS_REPORT.md` (đảm bảo đầy đủ số liệu, ảnh biểu đồ, minh chứng trực quan).<br>- Test chạy luồng `main.py` và các notebook demo trên máy không phát sinh lỗi ngoại lệ. | **Cả nhóm** | - Báo cáo `PROGRESS_REPORT.md` hoàn thiện 100%.<br>- Hệ thống sẵn sàng chạy demo trực tiếp trước mặt Thầy. |

> **Sau 18/11:** D1 — đo lại recall với GT chiếu qua $H$ (đã xong: 0,99729 clean / 0,99594 resample); D2 — phân tích 8 ca sót (7 do `min_area`, 1 do ngưỡng Otsu); VisA-PCB — đánh giá trên bộ dữ liệu khó hơn (đã xong: R 0,908 / P 0,023, xem §5 báo cáo); B-lite — nới/gộp bbox để tăng F1@IoU (sau bảo vệ); tổng duyệt và bảo vệ.

---

## 6. CẤU TRÚC THƯ MỤC DỰ ÁN

```text
ProjectPCB/
├── README.md                   # Tài liệu tổng quan, kiến trúc và phân công nhiệm vụ
├── PROGRESS_REPORT.md          # Báo cáo tiến độ: số liệu thực nghiệm + phân tích lỗi
├── CODE_REVIEW.md              # Review code và kiểm chứng số liệu
├── EXPERIMENT_REVIEW.md        # Tổng hợp 693 cặp + roadmap tối ưu
├── NUMBERS_AUDIT.md            # Kiểm toán số liệu (đối chiếu báo cáo)
├── requirements.txt            # opencv-python, numpy, matplotlib + notebook deps
├── main.py                     # Luồng chạy kiểm tra hoàn chỉnh từ đầu đến cuối (CLI)
├── module_preprocess.py        # Tiền xử lý ảnh màu, CLAHE, ORB + Homography
├── module_detection.py         # Trừ vi sai, nhị phân hóa, bóc tách Bounding Box & cắt ảnh
├── module_visualization.py     # Vẽ match, checkerboard, kết quả
├── evaluation.py               # IoU, precision/recall/F1, chiếu GT qua H
├── dataset_utils.py            # Đọc manifest và nhãn Ground Truth
├── data/
│   ├── PKU-Market-PCB/         # Dataset chính (ảnh gốc trong raw/, không commit)
│   └── VisA/                   # Đối chứng ngoài miền (ảnh gốc không commit)
├── bao-cao/                    # Báo cáo LaTeX, số liệu sinh từ CSV, main.pdf
├── experiments/
│   ├── build_pairs.py          # Dựng manifest cặp ảnh PKU
│   ├── build_visa_manifest.py  # Dựng manifest cặp ảnh VisA-PCB
│   ├── exp_feature_matching.py # Đối sánh ORB vs SIFT vs AKAZE
│   ├── exp_max_features.py     # Khảo sát max_features (500 -> 10000)
│   ├── exp_blur_kernel.py      # Khảo sát kernel blur 1/3/5/7
│   ├── exp_rgb2binary.py       # Đối sánh Gray/HSV/Lab + CLAHE
│   ├── exp_detection_params.py # Lưới tham số phát hiện (60 cấu hình)
│   ├── exp_gt_projection.py    # D1: recall với GT chiếu qua H
│   ├── exp_domain_scale.py     # Quét min_area theo miền (PKU vs VisA)
│   ├── exp_visa_demo.py        # Panel trực quan pipeline trên VisA-PCB
│   ├── check_sift_fallback.py  # Kiểm chứng nhánh dự phòng SIFT
│   ├── verify_defaults.py      # Kiểm chứng cấu hình chốt
│   ├── visa_demo/              # Ảnh panel VisA + selection.csv (sinh bởi exp_visa_demo.py)
│   ├── notebooks/              # Notebook trình bày từng bước (kèm README)
│   └── charts/                 # Biểu đồ sinh tự động phục vụ báo cáo
└── tests/test_contracts.py     # Kiểm thử hợp đồng API
```

`crops/` và `results/` được sinh khi chạy nhưng không commit (đã gitignore).

---

## 7. TIÊU CHUẨN NGHIỆM THU

### Tiêu chuẩn Kỹ thuật (Hệ thống):
1. **Pipeline hoàn chỉnh:** Chạy trơn tru trên ảnh màu thực tế của PKU-Market-PCB từ khâu nạp ảnh $\rightarrow$ căn chỉnh $\rightarrow$ phát hiện $\rightarrow$ xuất kết quả.
2. **Căn chỉnh chính xác:** Sai số tái chiếu trung vị $< 1.5\text{ px}$, không bị lỗi bóng ma hay viền trắng khi trừ vi sai.
3. **Độ nhạy phát hiện:** $\text{Recall} \ge 95\%$ (KPI nhóm); thực tế đạt **99,7%** (clean) và **99,6%** (resample) với GT chiếu qua homography.
4. **Phân tích lỗi:** 100% GT còn sót phải được giải thích theo giai đoạn (ngưỡng / opening / min_area), kèm đánh giá khả năng tối ưu và giá phải trả.
5. **Demo trình bày:** Notebook chạy end-to-end trên dữ liệu thật, tái lập được đúng các hình/bảng trong báo cáo.

### Tiêu chuẩn Báo cáo & Phản biện (Khoa học):
1. **Bảng số liệu đối sánh ORB vs SIFT:** Có đầy đủ chỉ số về thời gian (ms), tỷ lệ inliers (%), sai số tái chiếu (px) để bảo vệ lý do chọn ORB.
2. **Biểu đồ chứng minh `max_features = 2000`:** Biểu đồ Pareto thể hiện điểm đánh đổi tối ưu giữa độ chính xác và tốc độ.
3. **Minh chứng toán học & thực nghiệm Blur:** Giải thích rõ lý do dùng kernel lẻ ($3 \times 3$ vs $5 \times 5$), chứng minh bảo toàn các khuyết tật vi mô.
4. **Trực quan hóa sinh động:** Đầy đủ ảnh minh họa đường nối feature matching và ảnh bàn cờ checkerboard chứng minh độ khít của Homography.
5. **Bảng số liệu định lượng:** Bảng đo IoU, Precision, Recall, F1 và phân bố lỗi sót trên tập dữ liệu chuẩn.
