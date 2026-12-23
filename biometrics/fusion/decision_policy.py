"""Operational admission policy kept strictly separate from the mathematical fusion formula."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .fusion_service import FusionResult


class DecisionPolicy(str, Enum):
    REFERENCE_FUSION = "REFERENCE_FUSION"
    STRICT_MULTIMODAL = "STRICT_MULTIMODAL"


@dataclass(frozen=True)
class AdmissionDecision:
    authenticated: bool
    policy: str
    reason: str
    evaluation_only: bool = False


class AdmissionPolicyEvaluator:
    """Enforces mandatory quality, liveness, identity binding, and policy gates."""

    @staticmethod
    def evaluate(
        *,
        policy: str,
        face_quality_passed: bool,
        voice_quality_passed: bool,
        face_liveness_passed: bool,
        voice_liveness_passed: bool,
        same_candidate_identity: bool,
        employee_active: bool,
        enrollment_complete: bool,
        model_compatible: bool,
        fusion_result: Optional[FusionResult],
        production_admission_enabled: bool = False,
        enforce_voice_liveness: bool = True,
        strict_face_min_cosine: Optional[float] = None,
        strict_voice_min_cosine: Optional[float] = None,
    ) -> AdmissionDecision:
        pol = (policy or DecisionPolicy.REFERENCE_FUSION.value).upper()
        eval_only = not production_admission_enabled

        if not employee_active:
            return AdmissionDecision(False, pol, "employee_inactive", eval_only)
        if not enrollment_complete:
            return AdmissionDecision(False, pol, "incomplete_enrollment", eval_only)
        if not same_candidate_identity:
            return AdmissionDecision(False, pol, "identity_changed", eval_only)
        if not face_quality_passed:
            return AdmissionDecision(False, pol, "face_quality_failed", eval_only)
        if not voice_quality_passed:
            return AdmissionDecision(False, pol, "voice_quality_failed", eval_only)
        if not face_liveness_passed:
            return AdmissionDecision(False, pol, "face_spoof_detected", eval_only)
        if enforce_voice_liveness and not voice_liveness_passed:
            return AdmissionDecision(False, pol, "voice_spoof_detected", eval_only)
        if not model_compatible or fusion_result is None:
            return AdmissionDecision(False, pol, "model_incompatible_or_unavailable", eval_only)

        # Verify finite scores
        for v in (
            fusion_result.face_cosine,
            fusion_result.voice_cosine,
            fusion_result.face_normalized,
            fusion_result.voice_normalized,
            fusion_result.fused_score,
        ):
            if not math.isfinite(v):
                return AdmissionDecision(False, pol, "invalid_non_finite_score", eval_only)

        if not fusion_result.model_genuine:
            return AdmissionDecision(False, pol, "fused_score_below_threshold", eval_only)

        if pol == DecisionPolicy.STRICT_MULTIMODAL.value:
            if strict_face_min_cosine is None or strict_voice_min_cosine is None:
                return AdmissionDecision(
                    False, pol, "strict_policy_thresholds_not_configured", eval_only
                )
            if fusion_result.face_cosine < float(strict_face_min_cosine):
                return AdmissionDecision(False, pol, "strict_face_gate_failed", eval_only)
            if fusion_result.voice_cosine < float(strict_voice_min_cosine):
                return AdmissionDecision(False, pol, "strict_voice_gate_failed", eval_only)
        elif pol != DecisionPolicy.REFERENCE_FUSION.value:
            return AdmissionDecision(False, pol, f"unknown_policy:{pol}", eval_only)

        return AdmissionDecision(True, pol, "ok", eval_only)
