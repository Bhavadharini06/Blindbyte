import threading

try:
    from gpiozero import Button
    _GPIO_OK = True
except ImportError:
    _GPIO_OK = False
    print("[GPIO] gpiozero not available — buttons disabled.")

PIN_CAPTURE = 17
PIN_PAUSE   = 27

_btn_capture = None
_btn_pause   = None


def setup_gpio(on_capture, on_pause_resume):
    global _btn_capture, _btn_pause

    if not _GPIO_OK:
        return

    try:
        _btn_capture = Button(PIN_CAPTURE, pull_up=True, bounce_time=0.25)
        _btn_pause   = Button(PIN_PAUSE,   pull_up=True, bounce_time=0.25)

        _btn_capture.when_pressed = lambda: threading.Thread(
            target=on_capture, daemon=True).start()
        _btn_pause.when_pressed   = lambda: threading.Thread(
            target=on_pause_resume, daemon=True).start()

        print(f"[GPIO] Buttons armed — capture=BCM{PIN_CAPTURE}, pause=BCM{PIN_PAUSE}")
    except Exception as e:
        print(f"[GPIO] Setup failed: {e}")


def cleanup_gpio():
    if _btn_capture:
        _btn_capture.close()
    if _btn_pause:
        _btn_pause.close()