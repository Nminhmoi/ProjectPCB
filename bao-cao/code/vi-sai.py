def difference_map(img_template, img_test_aligned, blur_ksize=3):
    gray_template = _gray_clahe(img_template)
    gray_test = _gray_clahe(img_test_aligned)
    blur_template = gaussian_blur(gray_template, blur_ksize)
    blur_test = gaussian_blur(gray_test, blur_ksize)

    kernel = np.ones((5, 5), np.uint8)
    template_eroded = cv2.erode(blur_template, kernel)
    template_dilated = cv2.dilate(blur_template, kernel)

    test_brighter = cv2.subtract(blur_test, template_dilated)
    test_darker = cv2.subtract(template_eroded, blur_test)
    return cv2.max(test_brighter, test_darker)
