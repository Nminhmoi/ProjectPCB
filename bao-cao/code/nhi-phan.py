def binarize_difference(diff, valid, border=8, threshold_floor=20, open_ksize=2):
    region = valid > 0
    sample = diff[region]
    otsu_val, _ = cv2.threshold(
        np.ascontiguousarray(sample).reshape(-1, 1), 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold_value = max(int(otsu_val), int(threshold_floor))

    _, diff_binary = cv2.threshold(diff, threshold_value, 255, cv2.THRESH_BINARY)
    diff_binary[~region] = 0
    diff_binary[:border, :] = 0
    diff_binary[-border:, :] = 0
    diff_binary[:, :border] = 0
    diff_binary[:, -border:] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_ksize, open_ksize))
    return cv2.morphologyEx(diff_binary, cv2.MORPH_OPEN, kernel)
