import cv2
import time
import re
import threading

from capture_frame    import (open_stream, reconnect_stream,
                               capture_frame, capture_stable_frame,
                               resize_frame, lock_camera_controls,
                               crop_to_content)
from preprocess_image import preprocess_image
from extract_text     import extract_text, warmup_ocr_engine
from speak_text       import (speak_text, play_processing_cue,
                               process_tts_queue, shutdown_tts,
                               toggle_pause_resume, wait_until_done)
from gpio_buttons     import setup_gpio, cleanup_gpio

try:
    from normalize_text import normalize_for_speech
    _NORM_OK = True
except ImportError:
    _NORM_OK = False
    print("[APP] Warning: normalize_text.py not found — OCR text used as-is.")

WEBCAM_URL       = 1
PI_CAMERA_DEVICE = "/dev/video0"
CAPTURE_DELAY    = 1.5
WINDOW_NAME      = "TextVision  |  [C] Capture   [N] Next   [Q] Quit"

_gpio_capture_flag      = False
_gpio_capture_flag_lock = threading.Lock()


def _gpio_capture_cb():
    global _gpio_capture_flag
    with _gpio_capture_flag_lock:
        _gpio_capture_flag = True


def _gpio_pause_cb():
    toggle_pause_resume()


def window_was_closed(window_name: str) -> bool:
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except Exception:
        return True


def is_valid_text(text: str) -> bool:
    if not text or not text.strip():
        return False
    words = re.findall(r'[a-zA-Z]{4,}', text)
    return len(words) >= 4


def safe_release(cap):
    try:
        if cap is not None and cap.isOpened():
            cap.release()
    except Exception:
        pass


_worker_result = {"text": None, "done": False, "valid": False}
_worker_lock   = threading.Lock()


def ocr_worker(captured_frame, last_spoken_ref, on_done_cb=None):
    global _worker_result
    try:
        cropped   = crop_to_content(captured_frame)
        processed = preprocess_image(cropped)
        print("[OCR] Extracting text...")
        raw_text  = extract_text(processed)
        print(f"[OCR RAW]: {raw_text[:120]}{'...' if len(raw_text) > 120 else ''}")

        if not is_valid_text(raw_text):
            print("[OCR] No clear text found.")
            print("       -> Hold text CLOSER and FLAT to camera (30-40 cm)")
            print("       -> Ensure BRIGHT, even light — no shadows")
            speak_text("No clear text found. Please try again.")
            # Wait for that short TTS clip to finish before reconnecting
            wait_until_done()
            with _worker_lock:
                _worker_result = {"text": None, "done": True, "valid": False}
            if on_done_cb:
                on_done_cb(valid=False)
            return

        if _NORM_OK:
            tts_text = normalize_for_speech(raw_text)
        else:
            tts_text = raw_text

        print(f"[NORMALIZED]: {tts_text[:120]}{'...' if len(tts_text) > 120 else ''}")
        print(f"[OCR] Accepted:\n{'-'*40}\n{tts_text}\n{'-'*40}")

        normalized_key = " ".join(tts_text.split())
        if normalized_key == last_spoken_ref[0]:
            print("[APP] Same text as last capture — re-speaking anyway.")
        last_spoken_ref[0] = normalized_key

        speak_text(tts_text)

        # ── KEY FIX ──────────────────────────────────────────────────────────
        # Block here until TTS has finished playing the entire article.
        # Only then signal on_done_cb so the camera reconnects AFTER audio,
        # preventing the USB bus reset from crashing the audio stream.
        # ─────────────────────────────────────────────────────────────────────
        print("[APP] Reading complete — waiting for audio to finish...")
        wait_until_done()
        print("[APP] Audio finished — returning to live preview.")

        with _worker_lock:
            _worker_result = {"text": tts_text, "done": True, "valid": True}
        if on_done_cb:
            on_done_cb(valid=True)

    except Exception as e:
        print(f"[WORKER] Error: {e}")
        import traceback; traceback.print_exc()
        with _worker_lock:
            _worker_result = {"text": None, "done": True, "valid": False}
        if on_done_cb:
            on_done_cb(valid=False)


def main():
    global _gpio_capture_flag

    print("=" * 60)
    print("  TEXTVISION  v5.6  -  Deterministic OCR Reader")
    print("  Camera: USB Webcam | OCR: PaddleOCR | TTS: Piper")
    print("=" * 60)
    print("  [C / Button1]  Capture & read text")
    print("  [N]            Reconnect camera stream")
    print("  [Button2]      Pause / Resume speech")
    print("  [Q]            Quit")
    print("=" * 60)

    lock_camera_controls(PI_CAMERA_DEVICE)

    try:
        cap = open_stream(WEBCAM_URL)
    except ConnectionError as e:
        print(f"\n[APP] FATAL: {e}")
        return

    warmup_ocr_engine()
    setup_gpio(on_capture=_gpio_capture_cb, on_pause_resume=_gpio_pause_cb)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 860, 620)

    last_spoken_ref   = [""]
    last_capture_time = 0.0
    last_good_frame   = None
    stream_alive      = True
    worker_running    = False

    global _worker_result
    _worker_result = {"text": None, "done": False, "valid": False}

    def _on_ocr_done(valid):
        nonlocal stream_alive, cap
        # At this point wait_until_done() has already returned in ocr_worker,
        # so TTS is fully finished before we touch the camera/USB.
        try:
            cap = reconnect_stream(WEBCAM_URL)
            stream_alive = True
            print("[APP] Camera live — ready for next capture.")
        except ConnectionError as e:
            print(f"[APP] Auto-reconnect failed: {e}")

    try:
        while True:
            if window_was_closed(WINDOW_NAME):
                print("\n[APP] Window closed — quitting...")
                break

            with _worker_lock:
                if _worker_result["done"] and worker_running:
                    worker_running = False
                    _worker_result["done"] = False

            process_tts_queue()

            if stream_alive:
                frame = capture_frame(cap)
                if frame is not None:
                    last_good_frame = frame.copy()
                    preview = resize_frame(frame, target_width=860)
                    cv2.imshow(WINDOW_NAME, preview)
                else:
                    stream_alive = False
                    safe_release(cap); cap = None
                    if not worker_running:
                        print("[CAMERA] Stream paused.")
                        print("[APP] Press [N] when ready for next capture.")

            if not stream_alive and last_good_frame is not None:
                cv2.imshow(WINDOW_NAME, resize_frame(last_good_frame, target_width=860))

            key = cv2.waitKey(1) & 0xFF

            with _gpio_capture_flag_lock:
                gpio_triggered = _gpio_capture_flag
                if gpio_triggered:
                    _gpio_capture_flag = False

            if gpio_triggered:
                key = ord('c')

            if key in (ord('q'), ord('Q')):
                print("\n[APP] Quitting..."); break

            if key in (ord('n'), ord('N')):
                if worker_running:
                    print("[APP] Still processing — please wait..."); continue
                if stream_alive:
                    print("[APP] Camera already live — show text and press [C]."); continue
                print("\n[APP] Reconnecting camera stream...")
                last_spoken_ref[0] = ""
                print("[APP] Speech history cleared.")
                try:
                    cap = reconnect_stream(WEBCAM_URL)
                    stream_alive = True
                    print("[APP] Camera live! Show your text and press [C].")
                except ConnectionError as e:
                    print(f"[APP] {e}")

            if key in (ord('c'), ord('C')):
                now = time.time()
                if now - last_capture_time < CAPTURE_DELAY: continue
                if worker_running:
                    print("[APP] Still processing — please wait..."); continue
                if not stream_alive:
                    print("[APP] Camera is off. Press [N] first."); continue
                if last_good_frame is None:
                    print("[APP] No frame yet — wait for camera to load."); continue

                last_capture_time = now
                print("\n[APP] --- Capture triggered ---")
                play_processing_cue()

                print("[APP] Selecting best frame from stream...")
                stable_frame = capture_stable_frame(cap)

                stream_alive = False
                safe_release(cap); cap = None

                if stable_frame is None:
                    print("[APP] Could not capture a stable frame — try again.")
                    continue

                print("[CAMERA] Stream released — processing captured frame.")
                print("[APP] Processing in background — window stays responsive.")

                worker_running = True
                _worker_result = {"text": None, "done": False, "valid": False}

                t = threading.Thread(
                    target=ocr_worker,
                    args=(stable_frame, last_spoken_ref),
                    kwargs={"on_done_cb": _on_ocr_done},
                    daemon=True,
                )
                t.start()

    except KeyboardInterrupt:
        print("\n[APP] Interrupted.")
    finally:
        safe_release(cap)
        shutdown_tts()
        cleanup_gpio()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("[APP] Done. Goodbye!")


if __name__ == "__main__":
    main()