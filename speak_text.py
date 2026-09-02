import io
import math
import platform
import queue
import re
import struct
import subprocess
import threading
import time
import wave
import numpy as np

try:
    import sounddevice as sd
    _SD_OK = True
except ImportError:
    _SD_OK = False

try:
    import pyaudio
    _PA_OK = True
except ImportError:
    _PA_OK = False

try:
    from normalize_text import normalize_for_speech, get_tts_chunks
    _NORMALIZER_AVAILABLE = True
except ImportError:
    _NORMALIZER_AVAILABLE = False
    print("[TTS] Warning: normalize_text.py not found — raw text used as-is.")

PIPER_EXE   = "/usr/local/bin/piper"
PIPER_MODEL = "/home/shankaran/piper-models/en_US-lessac-medium.onnx"

SPEECH_RATE_SCALE       = 0.85
SILENCE_PRIMER_MS       = 400
INTER_PARA_PAUSE_MS     = 120
HEADLINE_LEAD_PAUSE_MS  = 500
HEADLINE_TRAIL_PAUSE_MS = 400

CUE_FREQ_1_HZ   = 440
CUE_FREQ_2_HZ   = 660
CUE_TONE_MS     = 120
CUE_GAP_MS      = 40
CUE_SAMPLE_RATE = 48000
CUE_AMPLITUDE   = 0.35

DEVICE_SAMPLE_RATE = 48000
PIPER_SAMPLE_RATE  = 22050

_IS_WINDOWS = platform.system() == "Windows"

_usb_dev = None

if _SD_OK:
    def _find_usb_output_device():
        # Prefer 'USB PnP Audio Device' (speaker) over USB camera mic
        for i, dev in enumerate(sd.query_devices()):
            if 'USB PnP' in dev['name'] and dev['max_output_channels'] > 0:
                return i
        # Fallback: any USB output
        for i, dev in enumerate(sd.query_devices()):
            if 'USB' in dev['name'] and dev['max_output_channels'] > 0:
                return i
        return None

    _usb_dev = _find_usb_output_device()
    if _usb_dev is not None:
        sd.default.device = (_usb_dev, _usb_dev)
        sd.default.samplerate = DEVICE_SAMPLE_RATE
        print(f"[TTS] Audio device #{_usb_dev}: {sd.query_devices(_usb_dev)['name']}")
    else:
        print("[TTS] Warning: no USB audio output found — using system default")

_playback_lock   = threading.Lock()
_playback_audio  = None
_playback_pos    = 0
_playback_paused = False
_playback_stream = None

# Event set when the TTS worker becomes idle (queue empty + playback done)
_tts_idle_event = threading.Event()
_tts_idle_event.set()   # starts idle


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio
    target_len = int(len(audio) * dst_rate / src_rate)
    return np.interp(
        np.linspace(0, len(audio) - 1, target_len),
        np.arange(len(audio)),
        audio
    ).astype(np.float32)


def _silence_array(duration_ms: int, sample_rate: int = DEVICE_SAMPLE_RATE) -> np.ndarray:
    n = int(sample_rate * duration_ms / 1000)
    return np.zeros(n, dtype=np.float32)


def _generate_silence_wav(duration_ms: int, sample_rate: int = DEVICE_SAMPLE_RATE) -> bytes:
    n_samples = int(sample_rate * duration_ms / 1000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_samples, *([0] * n_samples)))
    return buf.getvalue()


_SILENCE_WAV = _generate_silence_wav(SILENCE_PRIMER_MS)


def _play_silence() -> None:
    if _SD_OK:
        try:
            silence = _silence_array(SILENCE_PRIMER_MS)
            sd.play(silence, samplerate=DEVICE_SAMPLE_RATE, device=_usb_dev)
            sd.wait()
            return
        except Exception as e:
            print(f"[TTS] silence via sounddevice failed ({e}), using sleep fallback")
    time.sleep(SILENCE_PRIMER_MS / 1000.0)


def _make_tone(freq_hz: float, duration_ms: int,
               sample_rate: int = CUE_SAMPLE_RATE,
               amplitude: float = CUE_AMPLITUDE) -> np.ndarray:
    n = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000.0, n, endpoint=False)
    tone = amplitude * np.sin(2 * math.pi * freq_hz * t).astype(np.float32)
    fade_n = min(int(sample_rate * 0.005), n // 4)
    fade   = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    tone[:fade_n]  *= fade
    tone[-fade_n:] *= fade[::-1]
    return tone


_CUE_AUDIO = np.concatenate([
    _make_tone(CUE_FREQ_1_HZ, CUE_TONE_MS),
    _silence_array(CUE_GAP_MS),
    _make_tone(CUE_FREQ_2_HZ, CUE_TONE_MS),
])


def play_processing_cue() -> None:
    if _SD_OK:
        try:
            sd.play(_CUE_AUDIO, samplerate=CUE_SAMPLE_RATE,
                    device=_usb_dev, blocking=False)
            return
        except Exception as e:
            print(f"[TTS] processing cue via sounddevice failed: {e}")

    def _play():
        if _PA_OK:
            try:
                pcm = (_CUE_AUDIO * 32767).astype(np.int16).tobytes()
                pa  = pyaudio.PyAudio()
                st  = pa.open(format=pyaudio.paInt16, channels=1,
                              rate=CUE_SAMPLE_RATE, output=True)
                st.write(pcm)
                st.stop_stream(); st.close(); pa.terminate()
            except Exception:
                pass
    threading.Thread(target=_play, daemon=True).start()


def _piper_synthesize(text: str) -> tuple[np.ndarray, int]:
    cmd = [
        PIPER_EXE,
        "--model",            PIPER_MODEL,
        "--output_raw",
        "--sentence_silence", "0.15",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input          = text.encode("utf-8"),
            capture_output = True,
            timeout        = 30,
        )
    except FileNotFoundError:
        raise RuntimeError(
            f"[TTS] Piper not found at: {PIPER_EXE}\n"
            "  -> Verify PIPER_EXE path in speak_text.py"
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("[TTS] Piper timed out — text may be too long")

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"[TTS] Piper error (rc={proc.returncode}): {err}")

    raw_pcm = proc.stdout
    if not raw_pcm:
        raise RuntimeError("[TTS] Piper returned no audio data")

    audio_int16 = np.frombuffer(raw_pcm, dtype=np.int16)
    audio_f32   = audio_int16.astype(np.float32) / 32768.0
    return audio_f32, PIPER_SAMPLE_RATE


def _resample_speed(audio: np.ndarray, rate_scale: float) -> np.ndarray:
    if abs(rate_scale - 1.0) < 0.01:
        return audio
    original_len = len(audio)
    new_len      = int(original_len / rate_scale)
    old_indices  = np.linspace(0, original_len - 1, new_len)
    return np.interp(old_indices, np.arange(original_len), audio).astype(np.float32)


def _play_audio(audio: np.ndarray, sample_rate: int) -> None:
    global _playback_audio, _playback_pos, _playback_paused, _playback_stream

    audio = _resample(audio, sample_rate, DEVICE_SAMPLE_RATE)
    sample_rate = DEVICE_SAMPLE_RATE

    if not _SD_OK:
        if _PA_OK:
            try:
                pcm_bytes = (audio * 32767).astype(np.int16).tobytes()
                pa     = pyaudio.PyAudio()
                stream = pa.open(format=pyaudio.paInt16, channels=1,
                                 rate=sample_rate, output=True)
                chunk = 1024 * 4
                for i in range(0, len(pcm_bytes), chunk):
                    stream.write(pcm_bytes[i:i + chunk])
                stream.stop_stream(); stream.close(); pa.terminate()
            except Exception as e:
                print(f"[TTS] pyaudio playback failed ({e})")
        else:
            print("[TTS] No audio backend available.")
        return

    with _playback_lock:
        _playback_audio  = audio
        _playback_pos    = 0
        _playback_paused = False

    done_event = threading.Event()

    def _cb(outdata, frames, time_info, status):
        global _playback_pos, _playback_paused
        if _playback_paused:
            outdata[:] = 0
            return
        start = _playback_pos
        end   = start + frames
        chunk = _playback_audio[start:end]
        if len(chunk) < frames:
            outdata[:len(chunk), 0] = chunk
            outdata[len(chunk):, 0] = 0
            _playback_pos = len(_playback_audio)
            done_event.set()
        else:
            outdata[:, 0] = chunk
            _playback_pos = end

    max_retries = 5
    for attempt in range(max_retries):
        try:
            with _playback_lock:
                _playback_stream = sd.OutputStream(
                    samplerate=sample_rate, channels=1,
                    dtype='float32', callback=_cb,
                    device=_usb_dev
                )
            break
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[TTS] Audio device busy (attempt {attempt+1}/{max_retries}), retrying in 1s...")
                time.sleep(1.0)
            else:
                print(f"[TTS] Failed to open audio stream after {max_retries} attempts: {e}")
                return

    _playback_stream.start()
    done_event.wait()
    _playback_stream.stop()
    _playback_stream.close()

    with _playback_lock:
        _playback_stream = None
        _playback_audio  = None


def toggle_pause_resume() -> None:
    global _playback_paused
    with _playback_lock:
        if _playback_stream is None:
            return
        _playback_paused = not _playback_paused
        state = "PAUSED" if _playback_paused else "RESUMED"
        print(f"[TTS] {state} at sample {_playback_pos}")


def wait_until_done(timeout: float = 300.0) -> None:
    """Block until the TTS queue is empty and playback has finished.
    Call this before reconnecting the camera so ALSA is not disturbed."""
    _tts_idle_event.wait(timeout=timeout)


def _is_headline(text: str) -> bool:
    words = text.split()
    if not words:
        return False
    if len(words) > 8:
        return False
    if text.rstrip().endswith('.'):
        return False
    core_words = [w.strip("\"'.,;:!?()[]{}") for w in words]
    if all(w.isupper() for w in core_words if w):
        return True
    capital_count = sum(1 for w in core_words if w and w[0].isupper())
    if capital_count / max(len(core_words), 1) >= 0.6:
        lc_run = 0
        for w in words:
            if w and w[0].islower():
                lc_run += 1
                if lc_run > 2:
                    return False
            else:
                lc_run = 0
        return True
    return False


def _synthesize_all_chunks(
    paragraphs: list[str],
    sample_rate: int = DEVICE_SAMPLE_RATE,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    prev_was_headline = False

    for idx, text in enumerate(paragraphs):
        text = text.strip()
        if not text:
            continue

        headline = _is_headline(text)

        if idx == 0:
            parts.append(_silence_array(SILENCE_PRIMER_MS, sample_rate))
        elif headline:
            parts.append(_silence_array(HEADLINE_LEAD_PAUSE_MS, sample_rate))
        elif prev_was_headline:
            pass
        else:
            parts.append(_silence_array(INTER_PARA_PAUSE_MS, sample_rate))

        try:
            audio, sr = _piper_synthesize(text)
            audio     = _resample_speed(audio, SPEECH_RATE_SCALE)
            audio     = _resample(audio, sr, sample_rate)
            wc = len(text.split())
            print(f"[TTS] Synthesized: {wc} word(s) — {text[:80]!r}"
                  f"{'...' if len(text) > 80 else ''}")
            parts.append(audio)
        except RuntimeError as e:
            print(str(e))
            prev_was_headline = headline
            continue
        except Exception as e:
            print(f"[TTS] synthesize error: {e}")
            prev_was_headline = headline
            continue

        if headline:
            parts.append(_silence_array(HEADLINE_TRAIL_PAUSE_MS, sample_rate))

        prev_was_headline = headline

    if not parts:
        return np.zeros(0, dtype=np.float32)

    return np.concatenate(parts)


_prev_was_headline = False


def _speak_paragraph(text: str, is_first: bool) -> None:
    global _prev_was_headline
    text = text.strip()
    if not text:
        return
    headline = _is_headline(text)
    if is_first:
        _play_silence()
    elif headline:
        time.sleep(HEADLINE_LEAD_PAUSE_MS / 1000.0)
    elif _prev_was_headline:
        pass
    else:
        time.sleep(INTER_PARA_PAUSE_MS / 1000.0)
    try:
        audio, sr = _piper_synthesize(text)
        audio     = _resample_speed(audio, SPEECH_RATE_SCALE)
        _play_audio(audio, sr)
    except RuntimeError as e:
        print(str(e))
    except Exception as e:
        print(f"[TTS] speak error: {e}")
    if headline:
        time.sleep(HEADLINE_TRAIL_PAUSE_MS / 1000.0)
    _prev_was_headline = headline


_tts_queue : queue.Queue             = queue.Queue()
_tts_thread: threading.Thread | None = None


def _tts_worker() -> None:
    while True:
        # Signal idle while waiting for next item
        _tts_idle_event.set()
        item = _tts_queue.get()
        if item is None:
            _tts_idle_event.set()
            break

        # Mark busy as soon as we pick up work
        _tts_idle_event.clear()

        paragraphs = item
        if not paragraphs:
            continue
        print(f"[TTS] Synthesizing {len(paragraphs)} chunk(s)...")
        audio = _synthesize_all_chunks(paragraphs)
        if audio.size > 0:
            print("[TTS] Playing...")
            _play_audio(audio, DEVICE_SAMPLE_RATE)
            print("[TTS] Done.")

        # After playback, check if queue is empty before marking idle
        if _tts_queue.empty():
            _tts_idle_event.set()


def _ensure_tts_thread() -> None:
    global _tts_thread
    if _tts_thread is None or not _tts_thread.is_alive():
        _tts_thread = threading.Thread(target=_tts_worker, daemon=True)
        _tts_thread.start()


def speak_text(text: str) -> None:
    _ensure_tts_thread()
    if not text.strip():
        return

    if _NORMALIZER_AVAILABLE:
        paragraphs = get_tts_chunks(text)
    else:
        normalized = " ".join(text.split())
        paragraphs = [normalized] if normalized else []

    if not paragraphs:
        return

    # Mark busy before queuing so wait_until_done() never sees a false idle
    _tts_idle_event.clear()
    _tts_queue.put(paragraphs)


def process_tts_queue() -> None:
    pass


def shutdown_tts() -> None:
    global _tts_thread
    _tts_queue.put(None)
    if _tts_thread and _tts_thread.is_alive():
        _tts_thread.join(timeout=10)
    _tts_thread = None