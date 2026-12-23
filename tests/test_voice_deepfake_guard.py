"""Tests for Tamarillo/voice-deepfake-guard-base INT8 ONNX, audio quality, and dual-path pipeline."""
from __future__ import annotations

import io
import wave
import unittest
from pathlib import Path

import numpy as np

from biometrics.voice.anti_spoof.base import AntiSpoofResult
from biometrics.voice.anti_spoof.calibration import compute_pad_metrics, select_validation_threshold
from biometrics.voice.anti_spoof.deepfake_guard import DeepfakeGuardProvider
from biometrics.voice.audio_quality import analyze_audio_quality
from biometrics.voice.pipeline import VoicePipeline


def _make_wav(samples: np.ndarray, sr: int = 16000) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class TestAudioQualityDiagnostics(unittest.TestCase):
    def test_separates_failure_categories(self):
        self.assertEqual(analyze_audio_quality(np.array([], dtype=np.float32)).status, "INVALID_AUDIO")
        short_wav = np.sin(np.linspace(0, 100, 8000, dtype=np.float32)) * 0.2
        self.assertEqual(analyze_audio_quality(short_wav).status, "TOO_SHORT")

        quiet_wav = np.sin(np.linspace(0, 400, 32000, dtype=np.float32)) * 0.0005
        q_quiet = analyze_audio_quality(quiet_wav)
        self.assertEqual(q_quiet.status, "LOW_VOLUME")
        self.assertNotIn("RMS", q_quiet.user_message)

        # Simulated classroom/fan noise + clear speech bursts should PASS
        rng = np.random.default_rng(7)
        t = np.linspace(0, 3.0, 48000, endpoint=False, dtype=np.float32)
        env = ((np.sin(2 * np.pi * 1.5 * t) > 0).astype(np.float32))
        speech = env * (0.18 * np.sin(2 * np.pi * 180 * t) + 0.08 * np.sin(2 * np.pi * 360 * t))
        fan_noise = 0.012 * rng.standard_normal(len(t)).astype(np.float32)
        q_noisy = analyze_audio_quality(speech + fan_noise)
        self.assertTrue(q_noisy.ok, q_noisy.admin_detail)
        self.assertGreater(q_noisy.estimated_snr_db, 3.0)


class TestDeepfakeGuardProvider(unittest.TestCase):
    def test_missing_model_fails_safely(self):
        p = DeepfakeGuardProvider(model_dir=Path("d:/fed/nonexistent_pad_dir"))
        self.assertFalse(p.load())
        r = p.predict(np.zeros(32000, dtype=np.float32), 16000)
        self.assertEqual(r.decision, "MODEL_UNAVAILABLE")

    def test_loaded_model_contract_and_inference(self):
        p = DeepfakeGuardProvider()
        self.assertTrue(p.onnx_path.is_file(), "Downloaded model_quantized.onnx missing")
        self.assertTrue(p.load())
        meta = p.get_metadata()
        self.assertEqual(meta["id2label"]["0"], "fake")
        self.assertEqual(meta["id2label"]["1"], "real")
        self.assertAlmostEqual(meta["temperature"], 0.9314, places=4)

        t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
        wav = (0.25 * np.sin(2 * np.pi * 200 * t) + 0.1 * np.sin(2 * np.pi * 400 * t)).astype(np.float32)
        r = p.predict(wav, 16000)
        self.assertIn(r.decision, ("GENUINE", "SPOOF_DETECTED"))
        self.assertAlmostEqual(r.genuine_score + r.synthetic_score, 1.0, places=3)
        self.assertGreater(r.latency_ms, 0.0)
        p.unload()
        self.assertFalse(p.is_available)


class TestPADCalibration(unittest.TestCase):
    def test_apcer_bpcer_eer_auc(self):
        gen = [0.85, 0.91, 0.78, 0.95, 0.62, 0.88]
        spf = [0.05, 0.12, 0.25, 0.18, 0.55, 0.08]
        m = compute_pad_metrics(gen, spf, threshold=0.50)
        self.assertEqual(m["bpcer"], 0.0)
        self.assertAlmostEqual(m["apcer"], 1 / 6, places=4)
        self.assertGreater(m["roc_auc"], 0.95)
        thr, m_cal = select_validation_threshold(gen, spf, max_apcer=0.05)
        self.assertLessEqual(m_cal["apcer"], 0.05)
        self.assertGreater(thr, 0.50)


class TestDualPathPipelineSeparation(unittest.TestCase):
    def test_quality_failure_never_reported_as_spoof(self):
        pipe = VoicePipeline(antispoof=DeepfakeGuardProvider(model_dir=Path("d:/fed/nonexistent_pad_dir")))
        quiet_bytes = _make_wav(np.zeros(32000, dtype=np.float32))
        res = pipe.run(quiet_bytes, "quiet.wav", require_aasist=True, enforce_aasist=True)
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "LOW_VOLUME")
        self.assertNotEqual(res.status, "SPOOF_DETECTED")

    def test_unavailable_pad_blocks_auth(self):
        pipe = VoicePipeline(antispoof=DeepfakeGuardProvider(model_dir=Path("d:/fed/nonexistent_pad_dir")))
        t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
        env = (np.sin(2 * np.pi * 2.0 * t) > 0).astype(np.float32)
        good_bytes = _make_wav(env * 0.25 * np.sin(2 * np.pi * 200 * t))
        res = pipe.run(good_bytes, "ok.wav", require_aasist=True, enforce_aasist=True)
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "MODEL_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
