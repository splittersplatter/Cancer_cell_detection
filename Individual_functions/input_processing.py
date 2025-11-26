import cv2
import numpy as np

def img_process(img):
    img = cv2.imread(img, cv2.IMREAD_GRAYSCALE)

    # ----------------------------------------------------------
    # 2. STRONG BLUR (preserves boundaries, smooths interiors)
    # ----------------------------------------------------------
    blur = cv2.GaussianBlur(img, (11, 11), 0)

    # ----------------------------------------------------------
    # 3. Otsu threshold BUT SHIFTED LOWER
    # ----------------------------------------------------------
    # Otsu chooses a threshold, we subtract a small offset (15–30)
    otsu_val, otsu_bin = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    lower_val = max(0, otsu_val - 25)   # <-- shift threshold lower
    _, bin_low = cv2.threshold(blur, lower_val, 255, cv2.THRESH_BINARY)

    # Invert so cells = white
    inv = cv2.bitwise_not(bin_low)

    # ----------------------------------------------------------
    # 4. Remove tiny noise (light opening)
    # ----------------------------------------------------------
    kernel = np.ones((3,3), np.uint8)
    clean = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel, iterations=1)
    clean = cv2.bitwise_not(clean)

    return clean