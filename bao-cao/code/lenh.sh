python experiments/exp_rgb2binary.py
python experiments/exp_feature_matching.py --output-dir experiments
python experiments/exp_feature_matching.py --detectors AKAZE \
    --visualize 0 --output-dir experiments/akaze
python experiments/exp_max_features.py \
    --values 500 1000 2000 3000 5000 10000 --repeats 1 --output-dir experiments
python experiments/exp_blur_kernel.py --output-dir experiments
python experiments/exp_detection_params.py --output-dir experiments
python experiments/verify_defaults.py
python experiments/build_classifier_dataset.py
python experiments/exp_classify.py
