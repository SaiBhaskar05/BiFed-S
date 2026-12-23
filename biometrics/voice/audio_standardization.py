"""Stage 1: Audio Standardization (exact port from Krishna Vamsi's VoiceModule).

Preserves:
  - Magic-byte format detection (WAV, FLAC, MP3, WebM/Opus, OGG, MP4/M4A)
  - Mono conversion & 16,000 Hz resampling
  - Duration check: 1.0s to 30.0s
  - DC offset removal + 40 Hz 2nd-order Butterworth highpass filter (sosfilt)
  - Silence checks: peak >= 0.015, RMS >= 0.003
  - Clipping ratio detection (>= 0.99)
  - Peak normalization to 0.95 & 16-bit PCM WAV output
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from biometrics.config import settings

log = logging.getLogger("bifeds.voice.std")

TARGET_SR = settings.voice_target_sr
MIN_DURATION_SECONDS = settings.voice_min_duration_sec
MAX_DURATION_SECONDS = settings.voice_max_duration_sec
MIN_PEAK_THRESHOLD = settings.voice_min_peak
MIN_RMS_THRESHOLD = settings.voice_min_rms
PEAK_NORM = settings.voice_peak_norm


@dataclass
class StandardizationResult:
    audio_path: str
    original_sample_rate: int
    processed_sample_rate: int
    original_channels: int
    duration_seconds: float
    file_size_bytes: int
    processing_time_ms: float
    format_detected: str
    raw_peak: float
    raw_rms: float
    clipping_ratio: float
    severe_clipping: bool


def standardize_audio(raw_audio_path: str, work_dir: Path, *, apply_highpass_and_norm: bool = True) -> StandardizationResult:
    """Standardize an audio file into clean 16 kHz mono 16-bit PCM WAV inside work_dir."""
    t0 = time.perf_counter()

    if not os.path.exists(raw_audio_path):
        raise FileNotFoundError(f"Audio file not found: {raw_audio_path}")

    file_size = os.path.getsize(raw_audio_path)
    if file_size == 0:
        raise ValueError("Audio file is 0 bytes. Please record or upload a valid audio sample.")

    work_dir.mkdir(parents=True, exist_ok=True)
    audio_fmt = _detect_format(raw_audio_path)
    audio, original_sr = _load_audio(raw_audio_path, audio_fmt, work_dir)

    if audio is None or len(audio) == 0:
        raise ValueError("Decoded audio contains no samples.")

    original_channels = 1 if audio.ndim == 1 else int(audio.shape[1])
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)

    if not np.all(np.isfinite(audio)):
        raise ValueError("Decoded audio contains NaN or Inf values.")

    if original_sr != TARGET_SR:
        audio = _resample(audio, original_sr, TARGET_SR)

    duration_seconds = len(audio) / TARGET_SR
    if duration_seconds < MIN_DURATION_SECONDS:
        raise ValueError(
            f"Audio recording is too short ({duration_seconds:.2f}s). "
            f"Minimum required duration is {MIN_DURATION_SECONDS:.1f}s."
        )
    if duration_seconds > MAX_DURATION_SECONDS:
        raise ValueError(
            f"Audio recording exceeds the {MAX_DURATION_SECONDS:.0f}s maximum ({duration_seconds:.1f}s)."
        )

    raw_peak = float(np.max(np.abs(audio)))
    raw_rms = float(np.sqrt(np.mean(audio ** 2)))
    clipping_ratio = float(np.mean(np.abs(audio) >= 0.99))

    if apply_highpass_and_norm:
        # Remove DC bias
        audio = audio - np.mean(audio)
        # 40 Hz 2nd-order Butterworth highpass filter (eliminates mic turn-on pops)
        try:
            import scipy.signal
            sos = scipy.signal.butter(2, 40, "hp", fs=TARGET_SR, output="sos")
            audio = scipy.signal.sosfilt(sos, audio).astype(np.float32)
        except Exception as e:
            log.debug("Highpass filtering skipped: %s", e)

        raw_peak = float(np.max(np.abs(audio)))
        raw_rms = float(np.sqrt(np.mean(audio ** 2)))
        clipping_ratio = float(np.mean(np.abs(audio) >= 0.99))

        if raw_peak < MIN_PEAK_THRESHOLD or raw_rms < MIN_RMS_THRESHOLD:
            raise ValueError(
                f"No detectable voice signal or near-silent audio "
                f"(peak={raw_peak:.4f}, rms={raw_rms:.4f})."
            )

        if raw_peak > 0:
            audio = (audio / raw_peak * PEAK_NORM).astype(np.float32)
    else:
        # Raw FL-aligned profile: still guard against completely silent/empty recordings
        if raw_peak < 1e-4 or raw_rms < 1e-5:
            raise ValueError("Audio recording is silent.")

    out_path = _write_wav(audio, TARGET_SR, work_dir)
    proc_ms = (time.perf_counter() - t0) * 1000
    print(
        f"[AUDIO_STD] fmt={audio_fmt} orig_sr={original_sr} ch={original_channels} "
        f"dur={duration_seconds:.2f}s raw_peak={raw_peak:.4f} raw_rms={raw_rms:.4f} "
        f"clip={clipping_ratio:.4f} size={file_size}B",
        flush=True,
    )

    return StandardizationResult(
        audio_path=out_path,
        original_sample_rate=int(original_sr),
        processed_sample_rate=TARGET_SR,
        original_channels=original_channels,
        duration_seconds=round(duration_seconds, 3),
        file_size_bytes=file_size,
        processing_time_ms=round(proc_ms, 2),
        format_detected=audio_fmt,
        raw_peak=round(raw_peak, 5),
        raw_rms=round(raw_rms, 5),
        clipping_ratio=round(clipping_ratio, 4),
        severe_clipping=clipping_ratio > 0.20,
    )


def _detect_format(path: str) -> str:
    try:
        with open(path, "rb") as f:
            header = f.read(16)
        if header[:4] == b"RIFF":
            return "wav"
        if header[:4] == b"fLaC":
            return "flac"
        if header[:3] == b"ID3" or (len(header) >= 2 and header[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
            return "mp3"
        if header[:4] == b"\x1a\x45\xdf\xa3":
            return "webm"
        if header[:4] == b"OggS":
            return "ogg"
        if len(header) >= 8 and header[4:8] in (b"ftyp", b"moov", b"mdat"):
            return "mp4"
    except Exception:
        pass
    ext = Path(path).suffix.lower().lstrip(".")
    return ext if ext else "unknown"


def _load_audio(path: str, fmt: str, work_dir: Path) -> Tuple[np.ndarray, int]:
    try:
        import soundfile as sf  # type: ignore
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        return audio, int(sr)
    except Exception:
        pass

    # Fallback stdlib wave for standard PCM WAV when soundfile isn't installed
    if fmt == "wav":
        try:
            with wave.open(path, "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if n_ch > 1:
                    arr = arr.reshape(-1, n_ch)
                return arr, int(sr)
            if sw == 4:
                arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
                if n_ch > 1:
                    arr = arr.reshape(-1, n_ch)
                return arr, int(sr)
        except Exception:
            pass

    return _load_via_ffmpeg(path, work_dir)


def _find_ffmpeg() -> Optional[str]:
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except ImportError:
        pass
    return None


def _load_via_ffmpeg(path: str, work_dir: Path) -> Tuple[np.ndarray, int]:
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        raise RuntimeError(
            "Cannot decode audio format: ffmpeg not found and soundfile unavailable."
        )
    tmp_wav = str(work_dir / f"decode_{uuid.uuid4().hex[:8]}.wav")
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-y", "-i", path, "-ac", "1", "-ar", str(TARGET_SR), "-f", "wav", tmp_wav],
            capture_output=True,
            timeout=30,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace")[-400:]
            raise RuntimeError(f"ffmpeg decode failed: {err}")
        return _load_audio(tmp_wav, "wav", work_dir)
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    try:
        import scipy.signal
        gcd = int(np.gcd(src_sr, dst_sr))
        return scipy.signal.resample_poly(audio, dst_sr // gcd, src_sr // gcd).astype(np.float32)
    except ImportError:
        n_out = int(len(audio) * dst_sr / src_sr)
        idx = np.linspace(0, len(audio) - 1, n_out)
        return np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)


def read_wav_float32(path: str) -> Tuple[np.ndarray, int]:
    """Read PCM WAV as float32 numpy array (soundfile preferred, wave fallback)."""
    try:
        import soundfile as sf  # type: ignore
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        return audio.astype(np.float32), int(sr)
    except ImportError:
        with wave.open(path, "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw != 2:
            raise RuntimeError("Install soundfile to read non-16-bit WAV audio.")
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch)
        return arr, int(sr)


def write_wav_pcm16(path: str, audio: np.ndarray, sr: int) -> None:
    try:
        import soundfile as sf  # type: ignore
        sf.write(path, audio.astype(np.float32), sr, subtype="PCM_16")
        return
    except ImportError:
        pcm = np.clip(audio, -1.0, 1.0)
        pcm_int16 = (pcm * 32767.0).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_int16.tobytes())


def _write_wav(audio: np.ndarray, sr: int, work_dir: Path) -> str:
    out_path = str(work_dir / f"std_{uuid.uuid4().hex[:8]}_16k.wav")
    write_wav_pcm16(out_path, audio, sr)
    return out_path
