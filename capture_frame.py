#capture_frame.py
import cv2
import time
import subprocess
import numpy as np

WEBCAM_URL         = "http://10.58.64.116:8080/video"
FRAME_RESIZE_WIDTH = 860

FLUSH_FRAMES       = 8
SETTLE_FRAMES      = 15

MIN_SHARPNESS      = 80.0
MOTION_THRESH      = 4.0
EXPOSURE_LO        = 50
EXPOSURE_HI        = 220

MULTI_FRAME_COUNT  = 5
MULTI_FRAME_DELAY  = 0.06


def lock_camera_controls(device: str = "/dev/video0") -> None:
    controls = [
        ("auto_exposure",           "1"),
        ("exposure_time_absolute",  "200"),
        ("white_balance_automatic", "0"),
    ]
    try:
        for ctrl, val in controls:
            result = subprocess.run(
                ["v4l2-ctl", f"--device={device}", f"--set-ctrl={ctrl}={val}"],
                capture_output=True, timeout=3
            )
            if result.returncode == 0:
                print(f"[CAMERA] v4l2 locked: {ctrl}={val}")
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[CAMERA] v4l2 lock skipped: {e}")


def _parse_source(url: str):
    if isinstance(url, int):
        return url
    stripped = url.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def _open_cap(url_or_index, buffer_size: int = 1) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(url_or_index)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
    return cap


def _flush_buffer(cap: cv2.VideoCapture, n: int) -> None:
    for _ in range(n):
        cap.grab()


def _laplacian_sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _mean_exposure(gray: np.ndarray) -> float:
    return float(np.mean(gray))


def _inter_frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    return float(np.mean(np.abs(ga.astype(np.float32) - gb.astype(np.float32))))


def _best_of_burst(cap: cv2.VideoCapture) -> np.ndarray | None:
    frames = []
    for _ in range(MULTI_FRAME_COUNT):
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
        time.sleep(MULTI_FRAME_DELAY)
    if not frames:
        return None
    best = max(
        frames,
        key=lambda f: _laplacian_sharpness(
            cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        )
    )
    return best


def open_stream(url: str, max_attempts: int = 20) -> cv2.VideoCapture:
    source = _parse_source(url)
    print(f"[CAMERA] Connecting to stream: {url}")
    for attempt in range(1, max_attempts + 1):
        try:
            cap = _open_cap(source)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    print("[CAMERA] Stream connected successfully.")
                    return cap
            cap.release()
        except Exception:
            pass
        print(f"[CAMERA] Attempt {attempt}/{max_attempts} failed — retrying in 2 s…")
        time.sleep(2.0)
    raise ConnectionError(
        f"[CAMERA] Could not connect after all attempts.\n  → Verify: {url}"
    )


def reconnect_stream(url: str, max_attempts: int = 10) -> cv2.VideoCapture:
    source = _parse_source(url)
    for attempt in range(1, max_attempts + 1):
        print(f"[CAMERA] Reconnecting… ({attempt}/{max_attempts})")
        try:
            cap = _open_cap(source)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    print("[CAMERA] Reconnected successfully.")
                    return cap
            cap.release()
        except Exception:
            pass
        time.sleep(1.0)
    raise ConnectionError("[CAMERA] Could not reconnect after multiple attempts.")


def resize_frame(frame: np.ndarray, target_width: int = FRAME_RESIZE_WIDTH) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / w
    return cv2.resize(frame, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def capture_frame(cap: cv2.VideoCapture) -> np.ndarray | None:
    for _ in range(2):
        cap.grab()
    ret, frame = cap.retrieve()
    if not ret or frame is None:
        return None
    return frame


def capture_stable_frame(cap: cv2.VideoCapture) -> np.ndarray | None:
    """
    Deterministic capture — no document-detection gate.

    1. Flush stale buffer frames.
    2. Settle: drain SETTLE_FRAMES so AGC/AWB stabilise.
    3. Wait for motion to stop (inter-frame diff < MOTION_THRESH).
    4. Take a burst of MULTI_FRAME_COUNT frames, return the sharpest.

    Because there is no document-presence gate, this works whether the
    newspaper fills the entire frame or only part of it.
    The caller (main.py) is responsible for showing the live preview so
    the user can position the text before pressing C.
    """
    _flush_buffer(cap, FLUSH_FRAMES)

    for _ in range(SETTLE_FRAMES):
        cap.read()

    prev_frame = None
    still_deadline = time.time() + 8.0
    attempt = 0

    while time.time() < still_deadline:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.05)
            continue

        attempt += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        exposure = _mean_exposure(gray)

        if not (EXPOSURE_LO <= exposure <= EXPOSURE_HI):
            print(f"[CAMERA] Settle {attempt}: exposure {exposure:.1f} out of range — waiting")
            prev_frame = frame
            continue

        if prev_frame is not None:
            diff = _inter_frame_diff(prev_frame, frame)
            if diff > MOTION_THRESH:
                print(f"[CAMERA] Settle {attempt}: motion {diff:.1f} > {MOTION_THRESH} — waiting")
                prev_frame = frame
                continue

        sharpness = _laplacian_sharpness(gray)
        if sharpness < MIN_SHARPNESS:
            print(f"[CAMERA] Settle {attempt}: sharpness {sharpness:.1f} < {MIN_SHARPNESS} — waiting")
            prev_frame = frame
            continue

        print(f"[CAMERA] Stable on attempt {attempt}: sharpness={sharpness:.1f}, exposure={exposure:.1f}")
        best = _best_of_burst(cap)
        if best is not None:
            best_gray = cv2.cvtColor(best, cv2.COLOR_BGR2GRAY)
            print(f"[CAMERA] Burst best sharpness={_laplacian_sharpness(best_gray):.1f}")
            return best
        return frame

    print(f"[CAMERA] Motion/exposure did not settle in time — using last frame.")
    ret, frame = cap.read()
    if ret and frame is not None:
        return frame
    return None