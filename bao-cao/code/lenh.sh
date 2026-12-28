# --- Tiền xử lý và căn chỉnh ---
python experiments/exp_rgb2binary.py --output-dir experiments
python experiments/exp_feature_matching.py --detectors ORB SIFT AKAZE --output-dir experiments
python experiments/exp_max_features.py \
    --values 500 1000 2000 3000 5000 10000 --repeats 1 --output-dir experiments
python experiments/exp_blur_kernel.py --output-dir experiments

# --- Chốt tham số phát hiện và kiểm chứng mặc định ---
python experiments/exp_detection_params.py --output-dir experiments
python experiments/verify_defaults.py

# --- Đo lại phát hiện với nhãn chiếu qua homography (D1) ---
python experiments/exp_gt_projection.py --output-dir experiments
python experiments/exp_gt_projection.py --data-dir data/VisA --output-dir experiments/visa

# --- Chẩn đoán ca sót và các biến thể (D2) ---
# Xem lệnh chi tiết cho 8 cặp sót trong experiments/d2_missed/README.md
python experiments/exp_detection_params.py --pairs <danh sách 8 cặp> --inspect \
    --output-dir experiments/d2_missed

# --- Đối chứng ngoài miền VisA-PCB ---
python experiments/build_visa_manifest.py --visa-dir data/VisA --out-dir data/VisA
python experiments/exp_domain_scale.py --data-dir data/VisA --output-dir experiments/visa
python experiments/exp_domain_scale.py --data-dir data --output-dir experiments
python experiments/exp_visa_demo.py
python experiments/check_sift_fallback.py

# --- Demo ---
python main.py --data-dir data/PKU-Market-PCB --pair 01_spur_01 --visualize
python -m jupyter lab experiments/notebooks
