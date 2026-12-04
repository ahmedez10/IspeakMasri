import random
import sys
import io
import re
import wave
import json
import base64
import threading
import numpy as np
import torch
import librosa
from scipy.signal import lfilter
from pathlib import Path
import os
import tempfile
import shutil

# Force UTF-8 output so Arabic in print() doesn't crash Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

import gradio as gr
try:
    import spaces
except ImportError:
    class _SpacesFallback:
        @staticmethod
        def GPU(*args, **kwargs):
            return lambda fn: fn
    spaces = _SpacesFallback()

from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS

# ZeroGPU allocates CUDA only inside @spaces.GPU calls, never at import time.
DEVICE = "cpu"
MODEL = None
_MODEL_LOAD_ERROR = None
_MODEL_LOCK = threading.Lock()
_APP_DIR = Path(__file__).parent
DEFAULT_VOICE_PATH = _APP_DIR / "female_voice.wav"

def default_audio_path():
    return str(DEFAULT_VOICE_PATH) if DEFAULT_VOICE_PATH.exists() else None

def get_or_load_model():
    global MODEL, _MODEL_LOAD_ERROR, DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    if MODEL is None:
        if _MODEL_LOAD_ERROR is not None:
            raise RuntimeError(f"Model unavailable: {_MODEL_LOAD_ERROR}")
        ckpt_dir = _APP_DIR / "checkpoint"
        if ckpt_dir.exists():
            MODEL = ChatterboxMultilingualTTS.from_local(ckpt_dir, DEVICE)
        else:
            MODEL = ChatterboxMultilingualTTS.from_pretrained(DEVICE)
        for merged_name in (
            _APP_DIR / "checkpoint" / "t3_egyptian_merged.safetensors",
            _APP_DIR / "outputs" / "phase6_delivery" / "t3_egyptian_merged.safetensors",
        ):
            if merged_name.exists():
                from safetensors.torch import load_file
                MODEL.t3.load_state_dict(load_file(str(merged_name), device=DEVICE))
                break
    return MODEL

def set_seed(seed: int):
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)

def numpy_to_wav_bytes(sr: int, arr: np.ndarray) -> bytes:
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()

# =============================
# Audio reader (WAV, MP3, M4A, OGG, etc.)
# =============================
def load_audio_float(path: str, max_duration: float = 30.0) -> tuple:
    """
    Load any supported audio file as (sample_rate, float32 mono array),
    capped at max_duration seconds to bound RAM/CPU usage.
    """
    data, sr = librosa.load(path, sr=None, mono=True, duration=max_duration)
    return int(sr), data.astype(np.float32, copy=False)

# =============================
# Reference Audio Preprocessing
# =============================
def preprocess_reference_audio(path: str, target_sr: int = 24000, target_duration: float = 8.0) -> str:
    """
    Prepare reference audio for best voice cloning quality:
    1. Load (capped to 30 s) + anti-aliased resample to model SR (24 kHz)
    2. Find the most voiced segment — skips silence-heavy regions
    3. Trim to 8 s (model clips at 10 s anyway; cleaner is better)
    4. Normalize to -3 dBFS
    Returns path to a preprocessed temp WAV (caller must delete it).
    """
    try:
        sr, data = load_audio_float(path, max_duration=30.0)
        if len(data) == 0:
            return path

        if sr != target_sr:
            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr).astype(np.float32, copy=False)
            sr = target_sr

        target_samples = int(target_duration * sr)

        if len(data) <= target_samples:
            segment = data
        else:
            # Sliding-window search for the most voiced 8-second segment
            frame_size = int(sr * 0.025)   # 25 ms frames
            n_frames = len(data) // frame_size
            rms_per_frame = np.array([
                np.sqrt(np.mean(data[i * frame_size:(i + 1) * frame_size] ** 2))
                for i in range(n_frames)
            ])
            window_frames = min(int(target_duration * sr / frame_size), n_frames)
            best_start_frame = 0
            best_score = -1.0
            for i in range(n_frames - window_frames + 1):
                score = float(np.sum(rms_per_frame[i:i + window_frames]))
                if score > best_score:
                    best_score = score
                    best_start_frame = i
            start = best_start_frame * frame_size
            segment = data[start: start + target_samples]

        # Peak-normalize to -3 dBFS
        peak = np.max(np.abs(segment))
        if peak > 1e-6:
            segment = segment * (10 ** (-3.0 / 20.0) / peak)

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp.close()
        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((np.clip(segment, -1, 1) * 32767).astype(np.int16).tobytes())
        return tmp.name

    except Exception as e:
        print(f"preprocess_reference_audio failed ({e}), using raw path")
        return path

# =============================
# Text Chunking
# =============================
def split_into_chunks(text: str, max_chars: int = 120) -> list:
    """
    Split Arabic text into short sentence chunks for per-sentence generation.

    WHY THIS MATTERS:
    Chatterbox produces significantly better quality on short inputs (<120 chars)
    than on long single-shot generations. Long text causes:
    - Timing drift (speech gets too fast or too slow)
    - Quality degradation in the second half of the utterance
    - Repetition/looping artifacts near the end

    Splits on Arabic sentence-ending punctuation: . ! ? ؟
    Then sub-splits long chunks on ، (Arabic comma).
    Merges very short fragments to avoid generating 1-2 word clips.
    """
    # Primary split: sentence-ending punctuation
    parts = re.split(r"(?<=[.!?؟])\s+", text.strip())
    refined = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_chars:
            refined.append(part)
        else:
            # Secondary split on Arabic comma
            sub = re.split(r"،\s*", part)
            buf = ""
            for s in sub:
                s = s.strip()
                if not s:
                    continue
                if buf and len(buf) + len(s) + 2 > max_chars:
                    refined.append(buf)
                    buf = s
                else:
                    buf = (buf + "، " + s).strip() if buf else s
            if buf:
                refined.append(buf)

    # Merge very short trailing fragments into the previous chunk (preserving sentence punctuation)
    merged = []
    for chunk in refined:
        if merged and len(chunk) < 20 and len(merged[-1]) + len(chunk) + 1 <= max_chars:
            merged[-1] = merged[-1] + " " + chunk
        else:
            merged.append(chunk)

    return merged if merged else [text.strip()]


def crossfade_concat(chunks: list, sr: int, fade_ms: int = 25) -> np.ndarray:
    """Concatenate audio chunks with a short crossfade to avoid clicks at joins."""
    if not chunks:
        return np.array([], dtype=np.float32)
    if len(chunks) == 1:
        return chunks[0]

    fade_len = int(sr * fade_ms / 1000)
    result = chunks[0].copy()
    for nxt in chunks[1:]:
        if len(result) < fade_len or len(nxt) < fade_len:
            result = np.concatenate([result, nxt])
            continue
        fade_out = np.linspace(1.0, 0.0, fade_len)
        fade_in  = np.linspace(0.0, 1.0, fade_len)
        overlap  = result[-fade_len:] * fade_out + nxt[:fade_len] * fade_in
        result   = np.concatenate([result[:-fade_len], overlap, nxt[fade_len:]])
    return result

# =============================
# Audio Post-Processing
# =============================
def trim_silence(audio: np.ndarray, sr: int, threshold_db: float = -40.0,
                 min_silence_ms: int = 80, pad_ms: int = 30) -> np.ndarray:
    """Trim leading/trailing silence. Keeps a small pad to avoid clipped starts."""
    threshold  = 10 ** (threshold_db / 20.0)
    frame_len  = int(sr * 0.01)       # 10 ms frames
    min_frames = max(1, int(min_silence_ms / 10))
    pad_samples = int(sr * pad_ms / 1000)

    n_frames = len(audio) // frame_len
    if n_frames < 2:
        return audio

    rms = np.array([
        np.sqrt(np.mean(audio[i * frame_len:(i + 1) * frame_len] ** 2))
        for i in range(n_frames)
    ])

    start_frame = 0
    for i in range(n_frames - min_frames):
        if all(rms[i + j] > threshold for j in range(min(min_frames, 3))):
            start_frame = i
            break

    end_frame = n_frames
    for i in range(n_frames - 1, min_frames - 1, -1):
        if all(rms[i - j] > threshold for j in range(min(min_frames, 3))):
            end_frame = i + 1
            break

    start_sample = max(0, start_frame * frame_len - pad_samples)
    end_sample   = min(len(audio), end_frame * frame_len + pad_samples)
    trimmed = audio[start_sample:end_sample]

    return trimmed if len(trimmed) >= sr * 0.1 else audio


def normalize_volume(audio: np.ndarray, target_db: float = -3.0) -> np.ndarray:
    """Peak-normalize audio to target_db below 0 dBFS."""
    peak = np.max(np.abs(audio))
    if peak < 1e-6:
        return audio
    return audio * (10 ** (target_db / 20.0) / peak)


def highpass_filter(audio: np.ndarray, sr: int, cutoff_hz: float = 80.0) -> np.ndarray:
    """
    1st-order IIR high-pass filter via scipy.signal.lfilter.
    Removes sub-80 Hz DC/rumble that makes TTS output sound muddy.
    """
    if len(audio) < 2:
        return audio
    rc    = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt    = 1.0 / sr
    alpha = rc / (rc + dt)
    return lfilter([alpha, -alpha], [1.0, -alpha], audio).astype(np.float32, copy=False)


def postprocess_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """High-pass → trim silence → peak normalize."""
    audio = highpass_filter(audio, sr, cutoff_hz=80.0)
    audio = trim_silence(audio, sr)
    audio = normalize_volume(audio)
    return audio

# =============================
# Gender Detection
# =============================
def detect_voice_gender(audio_path: str) -> str:
    """
    Estimate gender from pitch (F0) using autocorrelation.
    Returns 'female', 'male', or 'unknown'.
    Female F0: ~160-300 Hz  |  Male F0: ~80-160 Hz
    """
    try:
        sr, data = load_audio_float(audio_path, max_duration=10.0)
        data = data[: sr * 5]
        rms = np.sqrt(np.mean(data ** 2))
        if rms < 1e-4:
            return "unknown"
        data = data / (rms + 1e-9)

        frame_len = int(sr * 0.05)
        hop = frame_len // 2
        f0_values = []
        min_lag = int(sr / 350)
        max_lag = int(sr / 70)

        for start in range(0, len(data) - frame_len, hop):
            frame = data[start: start + frame_len]
            corr = np.correlate(frame, frame, mode="full")
            corr = corr[len(corr) // 2:]
            if max_lag >= len(corr):
                continue
            segment = corr[min_lag: max_lag]
            if segment.size == 0:
                continue
            peak_idx = int(np.argmax(segment)) + min_lag
            if corr[0] > 0 and corr[peak_idx] / corr[0] > 0.3:
                f0_values.append(sr / peak_idx)

        if not f0_values:
            return "unknown"

        median_f0 = float(np.median(f0_values))
        print(f"Detected median F0: {median_f0:.1f} Hz")

        if median_f0 > 165:
            return "female"
        elif median_f0 < 155:
            return "male"
        else:
            return "unknown"

    except Exception as e:
        print(f"Gender detection failed: {e}")
        return "unknown"

# =============================
# Audio Quality Scoring
# =============================
def score_audio_quality(sr: int, audio: np.ndarray, text_len: int) -> dict:
    """
    Score generated audio on signal-level heuristics.
    Higher total = better. Used for Best-of-N selection.
    """
    scores = {}

    # 1. Silence ratio — Egyptian speech: ideal 15-30%
    frame_size   = int(sr * 0.025)
    rms_threshold = 0.015
    n_frames     = max(1, len(audio) // frame_size)
    silent_frames = sum(
        1 for i in range(n_frames)
        if np.sqrt(np.mean(audio[i * frame_size:(i + 1) * frame_size] ** 2)) < rms_threshold
    )
    sil = silent_frames / n_frames
    if 0.15 <= sil <= 0.30:
        scores["silence"] = 1.0
    elif sil > 0.50:
        scores["silence"] = max(0.0, 1.0 - (sil - 0.30) * 3.0)
    elif sil < 0.08:
        scores["silence"] = max(0.5, 1.0 - (0.08 - sil) * 5.0)
    else:
        scores["silence"] = 0.75  # marginal range

    # 2. Clipping
    clip_ratio = int(np.sum(np.abs(audio) > 0.95)) / max(1, len(audio))
    scores["clipping"] = max(0.0, 1.0 - clip_ratio * 1000)

    # 3. Duration sanity
    duration = len(audio) / sr
    exp_min  = text_len / 8.0
    exp_max  = text_len / 1.5
    if exp_min <= duration <= exp_max:
        scores["duration"] = 1.0
    elif duration < exp_min * 0.5 or duration > exp_max * 2:
        scores["duration"] = 0.2
    else:
        scores["duration"] = 0.6

    # 4. RMS smoothness (low CoV = natural pacing)
    window   = int(sr * 0.1)
    n_win    = max(1, len(audio) // window)
    rms_vals = [np.sqrt(np.mean(audio[i * window:(i + 1) * window] ** 2)) for i in range(n_win)]
    rms_arr  = np.array(rms_vals)
    if rms_arr.mean() > 0:
        cv = float(rms_arr.std() / rms_arr.mean())
        scores["smoothness"] = max(0.0, 1.0 - cv * 0.8)
    else:
        scores["smoothness"] = 0.0

    # 5. Spectral — ZCR proxy for speech vs. noise
    zcr_values = []
    for i in range(n_frames):
        frame = audio[i * frame_size:(i + 1) * frame_size]
        if len(frame) < 2:
            continue
        crossings = int(np.sum(np.abs(np.diff(np.sign(frame))) > 0))
        zcr_values.append(crossings / len(frame) * sr)
    if zcr_values:
        mzcr = float(np.median(zcr_values))
        if 500 < mzcr < 4000:
            scores["spectral"] = 1.0
        elif mzcr >= 4000:
            scores["spectral"] = max(0.0, 1.0 - (mzcr - 4000) / 8000)
        else:
            scores["spectral"] = 0.7
    else:
        scores["spectral"] = 0.5

    weights = {"silence": 0.30, "smoothness": 0.25, "duration": 0.20, "clipping": 0.15, "spectral": 0.10}
    scores["total"] = round(sum(scores[k] * weights[k] for k in weights), 4)
    return scores

def _cleanup(*paths):
    for p in paths:
        if p:
            try:
                os.unlink(p)
            except OSError:
                pass


def _generate_chunked(model, text: str, audio_path, gen_kwargs: dict) -> np.ndarray:
    """Split text into short chunks, generate each one, crossfade-concatenate."""
    chunks = split_into_chunks(text, max_chars=120)
    audio_chunks = []
    for i, chunk in enumerate(chunks):
        kw = dict(gen_kwargs)
        if i == 0 and audio_path:
            kw["audio_prompt_path"] = audio_path
        wav = model.generate(chunk, language_id="ar", **kw)
        audio_chunks.append(wav.squeeze(0).cpu().numpy())
    return crossfade_concat(audio_chunks, model.sr, fade_ms=25)


@spaces.GPU(duration=120)
def synthesize_gradio(
    text: str,
    ref_audio_path: str | None,
    exaggeration: float = 0.5,
    temperature: float = 0.7,
    cfg_weight: float = 0.5,
    seed: int = 0,
):
    """ZeroGPU-compatible Gradio synthesis handler."""
    text = (text or "").strip()
    if not text:
        raise gr.Error("اكتب نص مصري الأول.")
    if len(text) > 500:
        raise gr.Error("النص طويل شوية، الحد الأقصى 500 حرف.")

    try:
        from src.pipeline.text_normalizer import normalize_egyptian_text
        text = normalize_egyptian_text(text)
    except Exception:
        pass

    model = get_or_load_model()
    raw_path = ref_audio_path or default_audio_path()
    prep_tmp = None
    try:
        if raw_path:
            prep_tmp = preprocess_reference_audio(raw_path, target_sr=24000, target_duration=8.0)
            if prep_tmp == raw_path:
                prep_tmp = None
            audio_path = prep_tmp if prep_tmp else raw_path
        else:
            audio_path = None

        with _MODEL_LOCK:
            if int(seed) > 0:
                set_seed(int(seed))
            gen_kwargs = {
                "exaggeration": float(exaggeration),
                "temperature": float(temperature),
                "cfg_weight": float(cfg_weight),
                "repetition_penalty": 2.5,
                "min_p": 0.02,
            }
            wav_np = _generate_chunked(model, text, audio_path, gen_kwargs)
            wav_np = postprocess_audio(wav_np, model.sr)
            pcm = (np.clip(wav_np, -1.0, 1.0) * 32767).astype(np.int16)
            return model.sr, pcm
    finally:
        _cleanup(prep_tmp)


with gr.Blocks(title="IspeakMasri — أنا بتكلم مصري") as demo:
    gr.Markdown(
        "<div dir='rtl'><h1>أنا بتكلم مصري — IspeakMasri</h1>"
        "<p>تحويل النص المصري لصوت طبيعي واستنساخ الصوت باستخدام Chatterbox Multilingual على ZeroGPU.</p></div>"
    )
    with gr.Row():
        with gr.Column(scale=2):
            text_in = gr.Textbox(
                label="النص المصري",
                placeholder="اكتب هنا بالعامية المصرية... مثال: إزيك يا باشا؟ عامل إيه النهارده!",
                lines=4,
                rtl=True,
            )
            ref_in = gr.Audio(
                label="صوت مرجعي للاستنساخ (اختياري)",
                type="filepath",
                sources=["upload", "microphone"],
                value=default_audio_path(),
            )
            with gr.Accordion("إعدادات الصوت", open=False):
                exag_in = gr.Slider(0.1, 1.5, value=0.5, step=0.05, label="التعبير (Exaggeration)")
                temp_in = gr.Slider(0.1, 1.2, value=0.7, step=0.05, label="التنوّع (Temperature)")
                cfg_in = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="الالتزام بالنص (CFG Weight)")
                seed_in = gr.Number(value=0, precision=0, label="Seed (0 = عشوائي)")
            btn = gr.Button("حوّل النص لصوت", variant="primary")
        with gr.Column(scale=1):
            audio_out = gr.Audio(label="الصوت الناتج", type="numpy")

    btn.click(
        fn=synthesize_gradio,
        inputs=[text_in, ref_in, exag_in, temp_in, cfg_in, seed_in],
        outputs=[audio_out],
    )


if __name__ == "__main__":
    demo.queue().launch()
