"""Dual-path orchestrator for BiFed-S voice authentication.

PATH A — Anti-Spoofing (runs on ORIGINAL decoded 16 kHz waveform, BEFORE enhancement):
  Raw bytes -> decode & resample once -> adaptive audio quality check
            -> modular VoiceAntiSpoofProvider (default: Tamarillo/voice-deepfake-guard-base INT8 ONNX)

PATH B — Speaker Recognition (runs only after quality & anti-spoofing pass):
  Original waveform -> standardize (DC + 40 Hz HPF + peak norm 0.95)
                    -> DeepFilterNet3 enhancement (profile-governed)
                    -> Silero VAD (speech duration check)
                    -> ECAPA-TDNN (192-d L2-normalized embedding)
                    -> 1:1 cosine similarity

Strictly separates audio quality failures from spoof detection:
  INVALID_AUDIO | TOO_SHORT | TOO_LONG | LOW_VOLUME | EXCESSIVE_NOISE |
  INSUFFICIENT_SPEECH | SPOOF_DETECTED | MODEL_UNAVAILABLE | ERROR | OK
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from biometrics.config import settings
from biometrics.embeddings import (
    PREPROC_VOICE_FL_RAW_16K_V1,
    PREPROC_VOICE_KRISHNA_ENHANCED_VAD_V1,
    PREPROC_VOICE_KRISHNA_STD_VAD_V1,
)
from .aasist import AASISTAdapter
from .anti_spoof.aasist_baseline import AASISTBaselineProvider
from .anti_spoof.base import AntiSpoofResult, VoiceAntiSpoofProvider
from .anti_spoof.deepfake_guard import DeepfakeGuardProvider
from .audio_quality import AudioQualityReport, analyze_audio_quality
from .audio_standardization import StandardizationResult, _detect_format, _load_audio, _resample, write_wav_pcm16
from .deepfilternet import DeepFilterNet3Adapter
from .ecapa_provider import ECAPAEmbeddingProvider
from .silero_vad import SileroVADAdapter

log = logging.getLogger("bifeds.voice.pipeline")


class VoiceStageStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    MODEL_UNAVAILABLE = "model_unavailable"


@dataclass
class VoicePipelineResult:
    ok: bool
    status: str
    message: str
    preprocessing_profile: str
    user_message: str = ""
    quality_status: str = "OK"
    quality_report: Optional[AudioQualityReport] = None
    standardization: Optional[StandardizationResult] = None
    antispoof_model: Optional[str] = None
    antispoof_version: Optional[str] = None
    antispoof_threshold: Optional[float] = None
    antispoof_result: Optional[AntiSpoofResult] = None
    aasist_prediction: Optional[str] = None  # backward-compat alias for UI/tests
    bona_fide_prob: Optional[float] = None
    spoof_prob: Optional[float] = None
    voice_liveness_passed: Optional[bool] = None
    df_enhanced: bool = False
    vad_speech_duration_sec: Optional[float] = None
    vad_silence_removed_sec: Optional[float] = None
    vad_speech_ratio: Optional[float] = None
    embedding: Optional[np.ndarray] = None
    native_similarity: Optional[float] = None
    native_threshold: float = settings.native_voice_threshold
    native_matched: Optional[bool] = None
    stages: List[Dict[str, Any]] = field(default_factory=list)
    total_time_ms: float = 0.0

    def to_public_dict(self) -> Dict[str, Any]:
        """Serialize diagnostic metadata without ever exposing raw embedding vectors."""
        return {
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
            "user_message": self.user_message or self.message,
            "quality_status": self.quality_status,
            "quality_report": self.quality_report.to_dict() if self.quality_report else None,
            "preprocessing_profile": self.preprocessing_profile,
            "antispoof_model": self.antispoof_model,
            "antispoof_version": self.antispoof_version,
            "antispoof_threshold": round(self.antispoof_threshold, 4) if self.antispoof_threshold is not None else None,
            "antispoof": self.antispoof_result.to_public_dict() if self.antispoof_result else None,
            "aasist_prediction": self.aasist_prediction,
            "bona_fide_prob": round(self.bona_fide_prob, 4) if self.bona_fide_prob is not None else None,
            "spoof_prob": round(self.spoof_prob, 4) if self.spoof_prob is not None else None,
            "voice_liveness_passed": self.voice_liveness_passed,
            "df_enhanced": self.df_enhanced,
            "vad_speech_duration_sec": round(self.vad_speech_duration_sec, 3) if self.vad_speech_duration_sec is not None else None,
            "vad_silence_removed_sec": round(self.vad_silence_removed_sec, 3) if self.vad_silence_removed_sec is not None else None,
            "vad_speech_ratio": round(self.vad_speech_ratio, 3) if self.vad_speech_ratio is not None else None,
            "embedding_extracted": self.embedding is not None,
            "embedding_dim": int(self.embedding.shape[0]) if self.embedding is not None else None,
            "native_similarity": round(self.native_similarity, 4) if self.native_similarity is not None else None,
            "native_threshold": self.native_threshold,
            "native_matched": self.native_matched,
            "stages": self.stages,
            "total_time_ms": round(self.total_time_ms, 2),
        }


class VoicePipeline:
    """Thread-safe coordinator for dual-path voice anti-spoofing + speaker recognition.

    Loads ONLY the active operational anti-spoofing provider during normal authentication
    (default: Tamarillo/voice-deepfake-guard-base INT8 ONNX). AASIST remains strictly an
    optional baseline comparison provider.
    """

    def __init__(
        self,
        aasist: Optional[AASISTAdapter] = None,
        deepfilter: Optional[DeepFilterNet3Adapter] = None,
        vad: Optional[SileroVADAdapter] = None,
        ecapa: Optional[ECAPAEmbeddingProvider] = None,
        antispoof: Optional[VoiceAntiSpoofProvider] = None,
        provider_name: Optional[str] = None,
    ) -> None:
        self.provider_name = (provider_name or settings.voice_antispoof_provider).lower()
        self.aasist = aasist or AASISTAdapter()
        self._deepfake_guard = DeepfakeGuardProvider()
        self._aasist_baseline = AASISTBaselineProvider(self.aasist)

        if antispoof is not None:
            self.antispoof: VoiceAntiSpoofProvider = antispoof
        elif self.provider_name == "aasist_baseline":
            self.antispoof = self._aasist_baseline
        else:
            self.antispoof = self._deepfake_guard
            self.provider_name = "deepfake_guard_base"

        self.deepfilter = deepfilter or DeepFilterNet3Adapter()
        self.vad = vad or SileroVADAdapter()
        self.ecapa = ecapa or ECAPAEmbeddingProvider()

    def _resolve_provider(self, override: Optional[str]) -> tuple[str, VoiceAntiSpoofProvider]:
        if override is None:
            return self.provider_name, self.antispoof
        name = override.lower()
        if name == "aasist_baseline":
            return "aasist_baseline", self._aasist_baseline
        if name == "deepfake_guard_base":
            return "deepfake_guard_base", self._deepfake_guard
        return self.provider_name, self.antispoof

    def try_load_available(self) -> Dict[str, Any]:
        # Load ONLY the single active anti-spoof provider (never both in normal runtime!)
        self.antispoof.load()
        self.deepfilter.load()
        self.vad.load()
        self.ecapa.load()
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        pad_st = self.antispoof.health_check()
        ecapa_st = self.ecapa.get_status()
        ecapa_files = False
        try:
            ecapa_files = bool(ecapa_st.get("savedir") and any(Path(ecapa_st["savedir"]).iterdir()))
        except Exception:
            pass
        weights_installed = bool(pad_st.get("weight_file_found") and ecapa_files)
        return {
            "active_antispoof_provider": self.provider_name,
            "antispoof": pad_st,
            "aasist": pad_st,  # backward-compat key for existing status consumers
            "aasist_baseline": self._aasist_baseline.health_check(),
            "deepfilternet": self.deepfilter.get_status(),
            "silero_vad": self.vad.get_status(),
            "ecapa": ecapa_st,
            "active_preprocessing_profile": settings.voice_preprocessing_profile,
            "native_voice_threshold": settings.native_voice_threshold,
            "all_core_ready": bool(pad_st.get("available")) and self.ecapa.is_available,
            "weights_installed": weights_installed,
            "all_enhanced_ready": (
                bool(pad_st.get("available"))
                and self.deepfilter.is_available
                and self.vad.is_available
                and self.ecapa.is_available
            ),
        }

    def run(
        self,
        raw_audio_bytes: bytes,
        filename: str,
        *,
        reference_embedding: Optional[np.ndarray] = None,
        preprocessing_profile: Optional[str] = None,
        require_aasist: Optional[bool] = None,
        enforce_aasist: bool = True,
        skip_aasist: bool = False,
        antispoof_provider: Optional[str] = None,
        native_threshold: Optional[float] = None,
    ) -> VoicePipelineResult:
        t_total = time.perf_counter()
        profile = preprocessing_profile or settings.voice_preprocessing_profile
        must_run_pad = settings.require_aasist_for_auth if require_aasist is None else require_aasist
        thresh = settings.native_voice_threshold if native_threshold is None else float(native_threshold)
        pad_name, pad_provider = self._resolve_provider(antispoof_provider)

        work_dir = Path(tempfile.mkdtemp(prefix="bifeds_voice_", dir=str(settings.temp_audio_dir)))
        stages: List[Dict[str, Any]] = []
        raw_path = work_dir / (Path(filename or "upload.wav").name or "upload.wav")

        try:
            if not raw_audio_bytes:
                return VoicePipelineResult(
                    ok=False, status="INVALID_AUDIO",
                    message="Audio file is empty.",
                    user_message="Could not read microphone audio. Please try again.",
                    quality_status="INVALID_AUDIO",
                    preprocessing_profile=profile, native_threshold=thresh, stages=stages,
                    total_time_ms=(time.perf_counter() - t_total) * 1000,
                )

            raw_path.write_bytes(raw_audio_bytes)

            # ── Stage 1: Single Decode + Resample + Adaptive Quality Diagnostics ──
            t1 = time.perf_counter()
            try:
                fmt = _detect_format(str(raw_path))
                audio, orig_sr = _load_audio(str(raw_path), fmt, work_dir)
                if audio is None or len(audio) == 0:
                    raise ValueError("Decoded audio contains no samples.")
                orig_channels = 1 if audio.ndim == 1 else int(audio.shape[1])
                if audio.ndim == 2:
                    audio = np.mean(audio, axis=1)
                raw_wav = audio.astype(np.float32)
                if orig_sr != settings.voice_target_sr:
                    raw_wav = _resample(raw_wav, orig_sr, settings.voice_target_sr)
            except Exception as e:
                stages.append({"stage": 1, "name": "Decode & Quality", "status": "failed", "error": str(e)})
                return VoicePipelineResult(
                    ok=False, status="INVALID_AUDIO",
                    message=f"Audio decode failed: {e}",
                    user_message="Could not read microphone audio. Please try again.",
                    quality_status="INVALID_AUDIO",
                    preprocessing_profile=profile, native_threshold=thresh, stages=stages,
                    total_time_ms=(time.perf_counter() - t_total) * 1000,
                )

            q = analyze_audio_quality(
                raw_wav,
                sr=settings.voice_target_sr,
                min_duration_sec=settings.voice_min_duration_sec,
                max_duration_sec=settings.voice_max_duration_sec,
                min_peak=settings.voice_min_peak,
                min_rms=settings.voice_min_rms,
                min_snr_db=settings.voice_min_snr_db,
            )
            std_ms = (time.perf_counter() - t1) * 1000.0
            stages.append({
                "stage": 1,
                "name": "Decode & Quality",
                "status": VoiceStageStatus.COMPLETED.value if q.ok else VoiceStageStatus.FAILED.value,
                "time_ms": round(std_ms, 2),
                "quality_status": q.status,
                "duration_sec": round(q.duration_sec, 2),
                "snr_db": round(q.estimated_snr_db, 1),
                "rms": round(q.rms, 4),
            })
            print(
                f"[VOICE_QUALITY] status={q.status} fmt={fmt} sr={orig_sr} ch={orig_channels} "
                f"dur={q.duration_sec:.2f}s peak={q.peak:.4f} rms={q.rms:.4f} "
                f"noise_floor={q.noise_floor_rms:.4f} snr={q.estimated_snr_db:.1f}dB",
                flush=True,
            )

            if not q.ok:
                return VoicePipelineResult(
                    ok=False,
                    status=q.status,
                    message=q.admin_detail,
                    user_message=q.user_message,
                    quality_status=q.status,
                    quality_report=q,
                    preprocessing_profile=profile,
                    native_threshold=thresh,
                    stages=stages,
                    total_time_ms=(time.perf_counter() - t_total) * 1000,
                )

            # ── PATH A: Voice Anti-Spoofing (runs on ORIGINAL raw 16 kHz waveform!) ──
            pad_res: Optional[AntiSpoofResult] = None
            bona_prob: Optional[float] = None
            spoof_prob: Optional[float] = None
            pred_label: Optional[str] = None
            liveness_passed: Optional[bool] = None

            if skip_aasist:
                stages.append({
                    "stage": 2,
                    "name": f"Voice Anti-Spoofing ({pad_name})",
                    "status": VoiceStageStatus.SKIPPED.value,
                    "reason": "Skipped by configuration.",
                })
            else:
                pad_res = pad_provider.predict(raw_wav, settings.voice_target_sr, audio_quality_status=q.status)
                if pad_res.decision == "MODEL_UNAVAILABLE":
                    stages.append({
                        "stage": 2,
                        "name": f"Voice Anti-Spoofing ({pad_name})",
                        "status": VoiceStageStatus.MODEL_UNAVAILABLE.value,
                        "error": pad_res.failure_reason,
                    })
                    if must_run_pad:
                        return VoicePipelineResult(
                            ok=False,
                            status="MODEL_UNAVAILABLE",
                            message=f"Voice anti-spoofing ({pad_name}) unavailable: {pad_res.failure_reason}",
                            user_message="Voice verification is temporarily unavailable.",
                            quality_status=q.status,
                            quality_report=q,
                            antispoof_model=pad_res.model_name,
                            antispoof_version=pad_res.model_version,
                            antispoof_result=pad_res,
                            voice_liveness_passed=None,
                            preprocessing_profile=profile,
                            native_threshold=thresh,
                            stages=stages,
                            total_time_ms=(time.perf_counter() - t_total) * 1000,
                        )
                elif pad_res.decision == "PROCESSING_ERROR":
                    stages.append({
                        "stage": 2,
                        "name": f"Voice Anti-Spoofing ({pad_name})",
                        "status": "failed",
                        "error": pad_res.failure_reason,
                    })
                    return VoicePipelineResult(
                        ok=False,
                        status="ERROR",
                        message=f"Anti-spoofing error: {pad_res.failure_reason}",
                        user_message="Could not verify your voice. Please try again.",
                        quality_status=q.status,
                        quality_report=q,
                        antispoof_model=pad_res.model_name,
                        antispoof_version=pad_res.model_version,
                        antispoof_result=pad_res,
                        voice_liveness_passed=False,
                        preprocessing_profile=profile,
                        native_threshold=thresh,
                        stages=stages,
                        total_time_ms=(time.perf_counter() - t_total) * 1000,
                    )
                else:
                    bona_prob = pad_res.genuine_score
                    spoof_prob = pad_res.synthetic_score
                    liveness_passed = pad_res.is_genuine
                    pred_label = "bona_fide" if pad_res.is_genuine else "spoof"
                    stages.append({
                        "stage": 2,
                        "name": f"Voice Anti-Spoofing ({pad_name})",
                        "status": VoiceStageStatus.COMPLETED.value,
                        "time_ms": round(pad_res.latency_ms, 2),
                        "prediction": pred_label,
                        "bona_fide_prob": round(bona_prob, 4) if bona_prob is not None else None,
                        "spoof_prob": round(spoof_prob, 4) if spoof_prob is not None else None,
                        "threshold": pad_res.applied_threshold,
                    })
                    if not pad_res.is_genuine:
                        if enforce_aasist:
                            return VoicePipelineResult(
                                ok=False,
                                status="SPOOF_DETECTED",
                                message=f"Voice flagged as synthetic/spoof by {pad_res.model_name}.",
                                user_message="Voice check did not pass. Please speak naturally into the microphone.",
                                quality_status=q.status,
                                quality_report=q,
                                antispoof_model=pad_res.model_name,
                                antispoof_version=pad_res.model_version,
                                antispoof_threshold=pad_res.applied_threshold,
                                antispoof_result=pad_res,
                                aasist_prediction=pred_label,
                                bona_fide_prob=bona_prob,
                                spoof_prob=spoof_prob,
                                voice_liveness_passed=False,
                                preprocessing_profile=profile,
                                native_threshold=thresh,
                                stages=stages,
                                total_time_ms=(time.perf_counter() - t_total) * 1000,
                            )
                        stages[-1]["eval_override"] = True

            # ── PATH B: Speaker Recognition (Standardize -> DF3 -> Silero VAD -> ECAPA-TDNN) ──
            spk_wav = raw_wav - float(np.mean(raw_wav))
            if profile != PREPROC_VOICE_FL_RAW_16K_V1:
                try:
                    import scipy.signal
                    sos = scipy.signal.butter(2, 40, "hp", fs=settings.voice_target_sr, output="sos")
                    spk_wav = scipy.signal.sosfilt(sos, spk_wav).astype(np.float32)
                except Exception:
                    pass
                pk = float(np.max(np.abs(spk_wav)))
                if pk > 0:
                    spk_wav = (spk_wav / pk * settings.voice_peak_norm).astype(np.float32)

            std_wav_path = str(work_dir / "spk_std_16k.wav")
            write_wav_pcm16(std_wav_path, spk_wav, settings.voice_target_sr)
            active_audio = std_wav_path
            std_res = StandardizationResult(
                audio_path=std_wav_path,
                original_sample_rate=int(orig_sr),
                processed_sample_rate=settings.voice_target_sr,
                original_channels=orig_channels,
                duration_seconds=round(q.duration_sec, 3),
                file_size_bytes=len(raw_audio_bytes),
                processing_time_ms=round(std_ms, 2),
                format_detected=fmt,
                raw_peak=round(q.peak, 5),
                raw_rms=round(q.rms, 5),
                clipping_ratio=round(q.clipping_ratio, 4),
                severe_clipping=q.clipping_ratio > 0.20,
            )

            # Stage 3: DeepFilterNet3 (strictly on speaker-recognition branch only!)
            df_enhanced = False
            use_df = profile == PREPROC_VOICE_KRISHNA_ENHANCED_VAD_V1
            if use_df:
                if self.deepfilter.is_available or self.deepfilter.load():
                    try:
                        enh_path = str(work_dir / "enhanced_16k.wav")
                        _, df_ms = self.deepfilter.enhance(active_audio, enh_path)
                        active_audio = enh_path
                        df_enhanced = True
                        stages.append({
                            "stage": 3,
                            "name": "DeepFilterNet3 Enhancement",
                            "status": VoiceStageStatus.COMPLETED.value,
                            "time_ms": round(df_ms, 2),
                        })
                    except Exception as e:
                        stages.append({"stage": 3, "name": "DeepFilterNet3 Enhancement", "status": "failed", "error": str(e)})
                        if settings.require_deepfilternet_for_profile:
                            return VoicePipelineResult(
                                ok=False, status="ERROR",
                                message=f"DeepFilterNet3 failed: {e}",
                                user_message="Could not process audio. Please try again.",
                                quality_status=q.status, quality_report=q,
                                standardization=std_res,
                                preprocessing_profile=profile, native_threshold=thresh, stages=stages,
                                total_time_ms=(time.perf_counter() - t_total) * 1000,
                            )
                else:
                    stages.append({
                        "stage": 3,
                        "name": "DeepFilterNet3 Enhancement",
                        "status": VoiceStageStatus.MODEL_UNAVAILABLE.value,
                        "error": self.deepfilter.get_status()["error"],
                    })
            else:
                stages.append({
                    "stage": 3,
                    "name": "DeepFilterNet3 Enhancement",
                    "status": VoiceStageStatus.SKIPPED.value,
                    "reason": f"Not part of profile '{profile}'",
                })

            # Stage 4: Silero VAD
            vad_speech_dur: Optional[float] = None
            vad_sil_rem: Optional[float] = None
            vad_ratio: Optional[float] = None
            use_vad = profile in (PREPROC_VOICE_KRISHNA_ENHANCED_VAD_V1, PREPROC_VOICE_KRISHNA_STD_VAD_V1)
            if use_vad:
                if self.vad.is_available or self.vad.load():
                    try:
                        has_speech, orig_d, speech_d, sil_d, vad_ms = self.vad.process(active_audio)
                        vad_speech_dur, vad_sil_rem = speech_d, sil_d
                        vad_ratio = (speech_d / orig_d) if orig_d > 0 else 0.0
                        stages.append({
                            "stage": 4,
                            "name": "Silero VAD",
                            "status": VoiceStageStatus.COMPLETED.value,
                            "time_ms": round(vad_ms, 2),
                            "speech_duration_sec": round(speech_d, 3),
                            "silence_removed_sec": round(sil_d, 3),
                        })
                        if not has_speech:
                            return VoicePipelineResult(
                                ok=False,
                                status="INSUFFICIENT_SPEECH",
                                message=f"Insufficient active speech ({speech_d:.2f}s < {settings.voice_min_speech_sec:.1f}s).",
                                user_message="Could not hear enough speech. Please speak naturally for 3–5 seconds.",
                                quality_status="INSUFFICIENT_SPEECH",
                                quality_report=q,
                                standardization=std_res,
                                antispoof_model=pad_res.model_name if pad_res else None,
                                antispoof_version=pad_res.model_version if pad_res else None,
                                antispoof_threshold=pad_res.applied_threshold if pad_res else None,
                                antispoof_result=pad_res,
                                aasist_prediction=pred_label,
                                bona_fide_prob=bona_prob,
                                spoof_prob=spoof_prob,
                                voice_liveness_passed=liveness_passed,
                                df_enhanced=df_enhanced,
                                vad_speech_duration_sec=vad_speech_dur,
                                vad_silence_removed_sec=vad_sil_rem,
                                vad_speech_ratio=vad_ratio,
                                preprocessing_profile=profile,
                                native_threshold=thresh,
                                stages=stages,
                                total_time_ms=(time.perf_counter() - t_total) * 1000,
                            )
                    except Exception as e:
                        stages.append({"stage": 4, "name": "Silero VAD", "status": "failed", "error": str(e)})
                        return VoicePipelineResult(
                            ok=False, status="ERROR",
                            message=f"Silero VAD failed: {e}",
                            user_message="Could not process audio. Please try again.",
                            quality_status=q.status, quality_report=q,
                            standardization=std_res,
                            preprocessing_profile=profile, native_threshold=thresh, stages=stages,
                            total_time_ms=(time.perf_counter() - t_total) * 1000,
                        )
                else:
                    stages.append({
                        "stage": 4,
                        "name": "Silero VAD",
                        "status": VoiceStageStatus.MODEL_UNAVAILABLE.value,
                        "error": self.vad.get_status()["error"],
                    })

            # Stage 5: ECAPA-TDNN Embedding (preserved 192-d L2-normalized extraction)
            if not (self.ecapa.is_available or self.ecapa.load()):
                stages.append({
                    "stage": 5,
                    "name": "ECAPA-TDNN Embedding",
                    "status": VoiceStageStatus.MODEL_UNAVAILABLE.value,
                    "error": self.ecapa.get_status()["error"],
                })
                return VoicePipelineResult(
                    ok=False, status="MODEL_UNAVAILABLE",
                    message="ECAPA-TDNN speaker recognition model is unavailable.",
                    user_message="Voice verification is temporarily unavailable.",
                    quality_status=q.status, quality_report=q,
                    standardization=std_res,
                    antispoof_model=pad_res.model_name if pad_res else None,
                    antispoof_version=pad_res.model_version if pad_res else None,
                    antispoof_result=pad_res,
                    voice_liveness_passed=liveness_passed,
                    preprocessing_profile=profile, native_threshold=thresh, stages=stages,
                    total_time_ms=(time.perf_counter() - t_total) * 1000,
                )

            try:
                emb, ecapa_ms = self.ecapa.extract_embedding(active_audio)
            except Exception as e:
                stages.append({"stage": 5, "name": "ECAPA-TDNN Embedding", "status": "failed", "error": str(e)})
                return VoicePipelineResult(
                    ok=False, status="ERROR",
                    message=f"ECAPA-TDNN extraction failed: {e}",
                    user_message="Could not verify your voice. Please try again.",
                    quality_status=q.status, quality_report=q,
                    standardization=std_res,
                    preprocessing_profile=profile, native_threshold=thresh, stages=stages,
                    total_time_ms=(time.perf_counter() - t_total) * 1000,
                )

            native_sim: Optional[float] = None
            native_matched: Optional[bool] = None
            if reference_embedding is not None:
                native_sim = self.ecapa.compute_similarity(emb, reference_embedding)
                native_matched = native_sim >= thresh

            stages.append({
                "stage": 5,
                "name": "ECAPA-TDNN Embedding",
                "status": VoiceStageStatus.COMPLETED.value,
                "time_ms": round(ecapa_ms, 2),
                "embedding_dim": 192,
                "native_similarity": round(native_sim, 4) if native_sim is not None else None,
            })

            effective_profile = profile
            if use_df and not df_enhanced:
                effective_profile = PREPROC_VOICE_KRISHNA_STD_VAD_V1

            return VoicePipelineResult(
                ok=True,
                status="OK",
                message="Voice pipeline completed.",
                user_message="Verification completed.",
                quality_status=q.status,
                quality_report=q,
                standardization=std_res,
                antispoof_model=pad_res.model_name if pad_res else None,
                antispoof_version=pad_res.model_version if pad_res else None,
                antispoof_threshold=pad_res.applied_threshold if pad_res else None,
                antispoof_result=pad_res,
                aasist_prediction=pred_label,
                bona_fide_prob=bona_prob,
                spoof_prob=spoof_prob,
                voice_liveness_passed=liveness_passed,
                df_enhanced=df_enhanced,
                vad_speech_duration_sec=vad_speech_dur,
                vad_silence_removed_sec=vad_sil_rem,
                vad_speech_ratio=vad_ratio,
                embedding=emb,
                native_similarity=native_sim,
                native_threshold=thresh,
                native_matched=native_matched,
                preprocessing_profile=effective_profile,
                stages=stages,
                total_time_ms=(time.perf_counter() - t_total) * 1000,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
