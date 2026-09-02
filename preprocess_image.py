#preprocess_image.py
import cv2
import numpy as np

TARGET_WIDTH    = 2000
MAX_DESKEW_DEG  = 5.0
CLAHE_CLIP      = 2.5
CLAHE_TILE      = (8, 8)

_PROJ_ANGLE_STEP   = 0.25
_PROJ_SEARCH_RANGE = 5.0


def _normalise_resolution(gray: np.ndarray, target_width: int = TARGET_WIDTH) -> np.ndarray:
    h, w = gray.shape
    if w == target_width:
        return gray
    scale  = target_width / w
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    new_h  = round(h * scale)
    return cv2.resize(gray, (target_width, new_h), interpolation=interp)


def _normalise_contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    return clahe.apply(gray)


def _estimate_skew(gray: np.ndarray) -> float:
    scale   = min(1.0, 400.0 / gray.shape[1])
    small_h = round(gray.shape[0] * scale)
    small_w = round(gray.shape[1] * scale)
    small   = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    angles = np.arange(
        -_PROJ_SEARCH_RANGE,
        _PROJ_SEARCH_RANGE + _PROJ_ANGLE_STEP / 2,
        _PROJ_ANGLE_STEP,
    )
    best_angle    = 0.0
    best_variance = -1.0
    cx, cy        = small_w // 2, small_h // 2

    for angle in angles:
        M       = cv2.getRotationMatrix2D((cx, cy), float(angle), 1.0)
        rotated = cv2.warpAffine(
            binary, M, (small_w, small_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        row_sums = np.sum(rotated, axis=1).astype(np.float64)
        variance = float(np.var(row_sums))
        if variance > best_variance:
            best_variance = variance
            best_angle    = float(angle)

    return best_angle


def _deskew(gray: np.ndarray) -> np.ndarray:
    angle = _estimate_skew(gray)

    if abs(angle) > MAX_DESKEW_DEG:
        print(f"[PREPROCESS] Skew {angle:.2f}° exceeds limit — clamping to 0")
        angle = 0.0

    if abs(angle) >= 0.05:
        print(f"[PREPROCESS] Deskewing by {angle:.2f}°")
    else:
        print(f"[PREPROCESS] Deskew {angle:.2f}° (identity)")
        h, w   = gray.shape
        centre = (w // 2, h // 2)
        M      = cv2.getRotationMatrix2D(centre, 0.0, 1.0)
        return cv2.warpAffine(gray, M, (w, h),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)

    h, w  = gray.shape
    diag  = int(np.ceil(np.sqrt(h * h + w * w)))
    pad_h = (diag - h) // 2
    pad_w = (diag - w) // 2

    padded = cv2.copyMakeBorder(
        gray, pad_h, pad_h, pad_w, pad_w,
        cv2.BORDER_REPLICATE,
    )
    ph, pw = padded.shape
    centre = (pw // 2, ph // 2)
    M      = cv2.getRotationMatrix2D(centre, angle, 1.0)
    rotated = cv2.warpAffine(
        padded, M, (pw, ph),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    result = rotated[pad_h: pad_h + h, pad_w: pad_w + w]
    return result


def _binarise(gray: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _sharpen_binary(binary: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.erode(binary, k, iterations=1)


def _morphological_clean(binary: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)


def _is_dark_background(gray: np.ndarray) -> bool:
    return float(np.mean(gray)) < 127.0


def _sharpen_gray(gray: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(gray, -1, kernel)
    return sharpened


def preprocess_for_print(gray: np.ndarray) -> tuple:
    gray = _normalise_resolution(gray)
    if _is_dark_background(gray):
        gray = cv2.bitwise_not(gray)
    gray   = _normalise_contrast(gray)
    gray   = _sharpen_gray(gray)
    gray   = _deskew(gray)
    binary = _binarise(gray)
    binary = _sharpen_binary(binary)
    binary = _morphological_clean(binary)
    return binary, gray


def preprocess_image(frame: np.ndarray) -> dict:
    print("[PREPROCESS] Print pipeline")
    gray                   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    binary, gray_processed = preprocess_for_print(gray)
    return {
        "print":     binary,
        "gray_orig": gray_processed,
    }