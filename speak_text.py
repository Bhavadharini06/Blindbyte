#speak_text.py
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

PIPER_EXE   = r"C:\piper\piper.exe"
PIPER_MODEL = r"C:\Users\Bhavadharini\piper-models\en_US-lessac-medium.onnx"

SPEECH_RATE_SCALE       = 0.85

SILENCE_PRIMER_MS       = 400    
INTER_PARA_PAUSE_MS     = 120   
                                
HEADLINE_LEAD_PAUSE_MS  = 500    
HEADLINE_TRAIL_PAUSE_MS = 400    

CUE_FREQ_1_HZ   = 440    
CUE_FREQ_2_HZ   = 660   
CUE_TONE_MS     = 120   
CUE_GAP_MS      = 40    
CUE_SAMPLE_RATE = 22050
CUE_AMPLITUDE   = 0.35   

_IS_WINDOWS = platform.system() == "Windows"

def _silence_array(duration_ms: int, sample_rate: int = 22050) -> np.ndarray:
    """Return a float32 numpy array of zeros for the given duration."""
    n = int(sample_rate * duration_ms / 1000)
    return np.zeros(n, dtype=np.float32)

def _generate_silence_wav(duration_ms: int, sample_rate: int = 22050) -> bytes:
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
            sd.play(silence, samplerate=CUE_SAMPLE_RATE)
            sd.wait()
            return
        except Exception as e:
            print(f"[TTS] silence via sounddevice failed ({e}), using sleep fallback")
    time.sleep(SILENCE_PRIMER_MS / 1000.0)

def _make_tone(freq_hz: float, duration_ms: int,
               sample_rate: int = CUE_SAMPLE_RATE,
               amplitude: float = CUE_AMPLITUDE) -> np.ndarray:
    """Generate a sine-wave tone with a short fade-in/fade-out to avoid clicks."""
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
    """
    Play a short two-tone audio cue to signal that capture + OCR has started.
    Call this from main.py immediately after the capture is triggered,
    before launching the background OCR worker thread.
    Non-blocking if sounddevice is available (fires and returns).
    """
    if _SD_OK:
        try:
            sd.play(_CUE_AUDIO, samplerate=CUE_SAMPLE_RATE, blocking=False)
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
    """
    Call Piper as a subprocess: pipe plain text in, receive raw 16-bit PCM back.
    Returns (audio_array_float32, sample_rate).
    Raises RuntimeError on failure.
    """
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

    PIPER_SAMPLE_RATE = 22050
    audio_int16 = np.frombuffer(raw_pcm, dtype=np.int16)
    audio_f32   = audio_int16.astype(np.float32) / 32768.0
    return audio_f32, PIPER_SAMPLE_RATE

def _resample_speed(audio: np.ndarray, rate_scale: float) -> np.ndarray:
    """Linear resample to adjust playback speed without changing sample rate."""
    if abs(rate_scale - 1.0) < 0.01:
        return audio
    original_len = len(audio)
    new_len      = int(original_len / rate_scale)
    old_indices  = np.linspace(0, original_len - 1, new_len)
    return np.interp(old_indices, np.arange(original_len), audio).astype(np.float32)

def _play_audio(audio: np.ndarray, sample_rate: int) -> None:
    """Play float32 mono audio. Tries sounddevice first, then pyaudio."""
    if _SD_OK:
        try:
            sd.play(audio, samplerate=sample_rate)
            sd.wait()
            return
        except Exception as e:
            print(f"[TTS] sounddevice playback failed ({e}), trying pyaudio")
    if _PA_OK:
        try:
            pcm_bytes = (audio * 32767).astype(np.int16).tobytes()
            pa     = pyaudio.PyAudio()
            stream = pa.open(
                format   = pyaudio.paInt16,
                channels = 1,
                rate     = sample_rate,
                output   = True,
            )
            chunk = 1024 * 4
            for i in range(0, len(pcm_bytes), chunk):
                stream.write(pcm_bytes[i:i + chunk])
            stream.stop_stream()
            stream.close()
            pa.terminate()
            return
        except Exception as e:
            print(f"[TTS] pyaudio playback failed ({e})")
    print("[TTS] No audio backend available. Install sounddevice: pip install sounddevice")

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
    sample_rate: int = 22050,
) -> np.ndarray:
    """
    Synthesize every paragraph chunk via Piper, weave inter-chunk silences
    in as numpy zeros, and return a single concatenated float32 audio array.

    Timing inserted as sample-accurate silence (no time.sleep):
      • First chunk:    silence primer prepended
      • Heading chunk:  HEADLINE_LEAD_PAUSE_MS before + HEADLINE_TRAIL_PAUSE_MS after
      • Body → body:    INTER_PARA_PAUSE_MS between
      • Body after head: no extra lead (trail pause from heading covers it)

    This means there is ZERO scheduling gap between columns — the col-1 → col-2
    boundary is just INTER_PARA_PAUSE_MS of zeros (≈120 ms by default), woven
    seamlessly into the audio, so there is no 300 ms dead silence between columns.
    """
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
    """Legacy per-paragraph speaker — kept for API compatibility."""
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
        item = _tts_queue.get()
        if item is None:
            break
        paragraphs = item  
        if not paragraphs:
            continue
        print(f"[TTS] Synthesizing {len(paragraphs)} chunk(s)...")
        audio = _synthesize_all_chunks(paragraphs)
        if audio.size > 0:
            print("[TTS] Playing...")
            _play_audio(audio, 22050)
            print("[TTS] Done.")

def _ensure_tts_thread() -> None:
    global _tts_thread
    if _tts_thread is None or not _tts_thread.is_alive():
        _tts_thread = threading.Thread(target=_tts_worker, daemon=True)
        _tts_thread.start()

def speak_text(text: str) -> None:
    """
    Normalize text into TTS chunks, synthesize ALL chunks into a single
    gapless audio array, then play it.  Column paragraph boundaries are
    woven as short numpy-zero gaps (INTER_PARA_PAUSE_MS) — no time.sleep,
    no dead silence between columns.  Thread-safe; returns immediately.
    """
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
    _tts_queue.put(paragraphs)

def process_tts_queue() -> None:
    """No-op — kept for API compatibility with main.py."""
    pass

def shutdown_tts() -> None:
    global _tts_thread
    _tts_queue.put(None)
    if _tts_thread and _tts_thread.is_alive():
        _tts_thread.join(timeout=10)
    _tts_thread = None
