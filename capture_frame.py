#capture_frame.py
import cv2
import time
import subprocess
import numpy as np

WEBCAM_URL         = 1
FRAME_RESIZE_WIDTH = 860
FLUSH_FRAMES       = 5
SETTLE_FRAMES      = 8
MIN_SHARPNESS      = 50.0
MOTION_THRESH      = 5.0
EXPOSURE_LO        = 60
EXPOSURE_HI        = 220
MIN_BRIGHT_MEAN    = 55.0
MULTI_FRAME_COUNT  = 5
MULTI_FRAME_DELAY  = 0.08
WEBCAM_FPS         = 30
_PREFERRED_RESOLUTIONS = [(1920, 1080), (1280, 720), (640, 480)]

_WARMUP_FRAMES     = 20
_WARMUP_MIN_BRIGHT = 50.0


def lock_camera_controls(device: str = "/dev/video0") -> None:
    try:
        for ctrl, val in [("auto_exposure", "3"), ("white_balance_automatic", "1")]:
            subprocess.run(
                ["v4l2-ctl", f"--device={device}", f"--set-ctrl={ctrl}={val}"],
                capture_output=True, timeout=3
            )
    except Exception:
        pass


def _parse_source(url):
    if isinstance(url, int):
        return url
    s = url.strip()
    return int(s) if s.isdigit() else s


def _open_cap(url_or_index, buffer_size: int = 2) -> cv2.VideoCapture:
    if isinstance(url_or_index, str):
        cap = cv2.VideoCapture(url_or_index)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
        return cap

    index = url_or_index
    cap   = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    cap.set(cv2.CAP_PROP_FOURCC,        cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FPS,           WEBCAM_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,    buffer_size)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
    cap.set(cv2.CAP_PROP_AUTOFOCUS,     1)

    for w, h in _PREFERRED_RESOLUTIONS:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if aw >= 640 and ah >= 480:
            print(f"[CAMERA] Resolution: {aw}x{ah}")
            break
    return cap


def _flush_buffer(cap, n):
    for _ in range(n):
        cap.grab()


def _laplacian_sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _mean_exposure(gray):
    return float(np.mean(gray))


def _inter_frame_diff(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    return float(np.mean(np.abs(ga.astype(np.float32) - gb.astype(np.float32))))


def _best_of_burst(cap):
    frames = []
    for _ in range(MULTI_FRAME_COUNT):
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
        time.sleep(MULTI_FRAME_DELAY)
    if not frames:
        return None
    return max(frames, key=lambda f: _laplacian_sharpness(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))


def _warmup_exposure(cap) -> None:
    print("[CAMERA] Waiting for auto-exposure to stabilise...")
    deadline = time.time() + 5.0
    stable_count = 0
    prev_bright  = 0.0

    for _ in range(_WARMUP_FRAMES):
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bright = float(np.mean(gray))
        delta  = abs(bright - prev_bright)

        if bright >= _WARMUP_MIN_BRIGHT and delta < 5.0:
            stable_count += 1
            if stable_count >= 4:
                print(f"[CAMERA] Exposure stable at brightness={bright:.1f}")
                return
        else:
            stable_count = 0

        prev_bright = bright
        if time.time() > deadline:
            break
        time.sleep(0.08)

    ret, frame = cap.read()
    if ret and frame is not None:
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bright = float(np.mean(gray))
        print(f"[CAMERA] Exposure warmup done (brightness={bright:.1f})")


def _detect_newspaper_roi(frame):
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w  = gray.shape

    blurred  = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    bright_frac = np.mean(thresh == 255)
    if bright_frac < 0.20 or bright_frac > 0.95:
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    frame_area = h * w
    best       = None
    best_score = 0

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if area < frame_area * 0.15 or area > frame_area * 0.96:
            continue
        aspect = cw / max(ch, 1)
        if aspect < 0.3 or aspect > 3.5:
            continue
        roi_gray    = gray[y:y+ch, x:x+cw]
        roi_bright  = float(np.mean(roi_gray))
        if roi_bright < _WARMUP_MIN_BRIGHT:
            continue
        score = area * roi_bright
        if score > best_score:
            best_score = score
            best       = (x, y, cw, ch)

    if best is None:
        return None

    x, y, cw, ch = best
    pad_x = int(cw * 0.01)
    pad_y = int(ch * 0.01)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + cw + pad_x)
    y2 = min(h, y + ch + pad_y)

    roi_w = x2 - x1
    roi_h = y2 - y1
    if roi_w < w * 0.25 or roi_h < h * 0.25:
        return None

    if x1 < w * 0.08 and x2 > w * 0.88 and y1 < h * 0.08 and y2 > h * 0.88:
        return None

    return (x1, y1, x2, y2)


def crop_to_content(frame):
    gray        = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_bright = float(np.mean(gray))

    if mean_bright < _WARMUP_MIN_BRIGHT:
        print(f"[CAMERA] Frame too dark (brightness={mean_bright:.1f}) — using full frame")
        return frame

    roi = _detect_newspaper_roi(frame)
    if roi is not None:
        x1, y1, x2, y2 = roi
        roi_w = x2 - x1
        roi_h = y2 - y1
        fh, fw = frame.shape[:2]
        if x1 < fw * 0.05 and x2 > fw * 0.85:
            pad_left = int(fw * 0.04)
            x1 = min(x1 + pad_left, fw // 2)
            print(f"[CAMERA] ROI clipped left edge — nudged x1 to {x1}")
        cropped = frame[y1:y2, x1:x2]
        print(f"[CAMERA] Auto-crop ROI: ({x1},{y1})-({x2},{y2}) from {fw}x{fh}")
        return cropped

    h, w = frame.shape[:2]
    left_strip = cv2.cvtColor(frame[:, :w//6], cv2.COLOR_BGR2GRAY)
    left_bright = float(np.mean(left_strip))
    right_strip = cv2.cvtColor(frame[:, w*5//6:], cv2.COLOR_BGR2GRAY)
    right_bright = float(np.mean(right_strip))

    if right_bright < 30:
        x1 = int(w * 0.03)
        x2 = int(w * 0.82)
    elif left_bright < 30:
        x1 = int(w * 0.18)
        x2 = int(w * 0.97)
    else:
        x1 = int(w * 0.06)
        x2 = int(w * 0.94)

    y1 = int(h * 0.04)
    y2 = int(h * 0.96)
    print(f"[CAMERA] Edge-aware crop: ({x1},{y1})-({x2},{y2})")
    return frame[y1:y2, x1:x2]


def open_stream(url, max_attempts: int = 10) -> cv2.VideoCapture:
    source = _parse_source(url)
    print(f"[CAMERA] Connecting to stream: {url}")
    for attempt in range(1, max_attempts + 1):
        try:
            cap = _open_cap(source)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    b = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
                    print(f"[CAMERA] Stream connected. Brightness={b:.1f}")
                    _warmup_exposure(cap)
                    return cap
            cap.release()
        except Exception:
            pass
        print(f"[CAMERA] Attempt {attempt}/{max_attempts} failed — retrying in 1s...")
        time.sleep(1.0)
    raise ConnectionError(f"[CAMERA] Could not connect after all attempts.")


def reconnect_stream(url, max_attempts: int = 10) -> cv2.VideoCapture:
    source = _parse_source(url)
    for attempt in range(1, max_attempts + 1):
        print(f"[CAMERA] Reconnecting... ({attempt}/{max_attempts})")
        try:
            cap = _open_cap(source)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print("[CAMERA] Reconnected.")
                    _warmup_exposure(cap)
                    return cap
            cap.release()
        except Exception:
            pass
        time.sleep(1.0)
    raise ConnectionError("[CAMERA] Could not reconnect.")


def resize_frame(frame, target_width=FRAME_RESIZE_WIDTH):
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / w
    return cv2.resize(frame, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def capture_frame(cap):
    ret, frame = cap.read()
    if not ret or frame is None:
        return None
    return frame


def capture_stable_frame(cap):
    _flush_buffer(cap, FLUSH_FRAMES)
    for _ in range(SETTLE_FRAMES):
        cap.read()

    prev_frame     = None
    still_deadline = time.time() + 10.0
    attempt        = 0
    best_so_far    = None
    best_sharpness = 0.0

    while time.time() < still_deadline:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.05)
            continue

        attempt  += 1
        gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        exposure  = _mean_exposure(gray)
        sharpness = _laplacian_sharpness(gray)

        if EXPOSURE_LO <= exposure <= EXPOSURE_HI and sharpness > best_sharpness:
            best_sharpness = sharpness
            best_so_far    = frame.copy()

        if not (EXPOSURE_LO <= exposure <= EXPOSURE_HI):
            print(f"[CAMERA] Settle {attempt}: exposure {exposure:.1f} out of range")
            prev_frame = frame
            time.sleep(0.05)
            continue

        if exposure < MIN_BRIGHT_MEAN:
            print(f"[CAMERA] Settle {attempt}: frame too dark ({exposure:.1f})")
            prev_frame = frame
            time.sleep(0.05)
            continue

        if prev_frame is not None:
            diff = _inter_frame_diff(prev_frame, frame)
            if diff > MOTION_THRESH:
                print(f"[CAMERA] Settle {attempt}: motion {diff:.1f} > {MOTION_THRESH}")
                prev_frame = frame
                time.sleep(0.05)
                continue

        if sharpness < MIN_SHARPNESS:
            print(f"[CAMERA] Settle {attempt}: sharpness {sharpness:.1f} < {MIN_SHARPNESS}")
            prev_frame = frame
            time.sleep(0.05)
            continue

        print(f"[CAMERA] Stable attempt {attempt}: sharpness={sharpness:.1f}, exposure={exposure:.1f}")
        best = _best_of_burst(cap)
        if best is not None:
            bg = cv2.cvtColor(best, cv2.COLOR_BGR2GRAY)
            best_bright = float(np.mean(bg))
            best_sharp  = _laplacian_sharpness(bg)
            print(f"[CAMERA] Burst best sharpness={best_sharp:.1f}, brightness={best_bright:.1f}")
            if best_bright >= MIN_BRIGHT_MEAN:
                return best

        prev_frame = frame
        time.sleep(0.05)
        continue

    if best_so_far is not None:
        bg = cv2.cvtColor(best_so_far, cv2.COLOR_BGR2GRAY)
        print(f"[CAMERA] Timeout — best frame sharpness={_laplacian_sharpness(bg):.1f}, "
              f"brightness={float(np.mean(bg)):.1f}")
        return best_so_far

    ret, frame = cap.read()
    return frame if ret and frame is not None else None