"""
core/response_analyzer.py
─────────────────────────
Response pattern analyzer for VisionTrack.

Extends basic response capture with:
  - latency distribution analysis
  - hesitation index (bimodal RT detection)
  - consistency index (monotonicity of accuracy vs difficulty)
  - response profile classification
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from test_engine.response_logic import Response


@dataclass
class LatencyProfile:
    mean_ms:       float = 0.0
    median_ms:     float = 0.0
    std_ms:        float = 0.0
    p25_ms:        float = 0.0
    p75_ms:        float = 0.0
    cv:            float = 0.0   # coefficient of variation (std / mean)
    hesitation_index: float = 0.0  # 0–1; fraction of responses with RT > 2× median


@dataclass
class ConsistencyProfile:
    monotonicity_score: float = 0.0   # 0–100; accuracy drops as blur increases
    inversion_count:    int   = 0     # times accuracy went UP as blur increased
    early_accuracy:     float = 0.0   # accuracy on first half of trials
    late_accuracy:      float = 0.0   # accuracy on second half of trials
    accuracy_trend:     str   = "stable"  # improving / degrading / stable


@dataclass
class ResponseProfile:
    latency:      LatencyProfile     = field(default_factory=LatencyProfile)
    consistency:  ConsistencyProfile = field(default_factory=ConsistencyProfile)
    profile_label: str               = "undetermined"
    reliability_score: float         = 0.0   # 0–100


class ResponseAnalyzer:
    """
    Derives structured behavioral metrics from a list of Response objects.
    Used by the confidence scorer and session logger.
    """

    def analyze(self, responses: List[Response]) -> ResponseProfile:
        if not responses:
            return ResponseProfile()

        profile = ResponseProfile()
        profile.latency     = self._analyze_latency(responses)
        profile.consistency = self._analyze_consistency(responses)
        profile.reliability_score = self._compute_reliability(
            profile.latency, profile.consistency
        )
        profile.profile_label = self._label(
            profile.latency, profile.consistency, profile.reliability_score
        )
        return profile

    # ── Latency ───────────────────────────────────────────────────────────────

    def _analyze_latency(self, responses: List[Response]) -> LatencyProfile:
        rts = np.array([r.response_time_ms for r in responses])
        lp  = LatencyProfile(
            mean_ms   = float(np.mean(rts)),
            median_ms = float(np.median(rts)),
            std_ms    = float(np.std(rts)),
            p25_ms    = float(np.percentile(rts, 25)),
            p75_ms    = float(np.percentile(rts, 75)),
        )
        lp.cv = lp.std_ms / (lp.mean_ms + 1e-6)

        # Hesitation index: fraction of responses with RT > 2× median
        threshold = lp.median_ms * 2.0
        lp.hesitation_index = float(np.mean(rts > threshold))
        return lp

    # ── Consistency ───────────────────────────────────────────────────────────

    def _analyze_consistency(self, responses: List[Response]) -> ConsistencyProfile:
        # Sort by blur level to test monotonicity
        sorted_r  = sorted(responses, key=lambda r: r.optotype.blur_level)
        corrects  = [int(r.correct) for r in sorted_r]
        n         = len(corrects)

        cp = ConsistencyProfile()

        # Count inversions (correct after incorrect at higher blur = inversion)
        inversions = 0
        for i in range(n - 1):
            if not corrects[i] and corrects[i + 1]:
                inversions += 1
        cp.inversion_count    = inversions
        cp.monotonicity_score = max(0.0, 100.0 * (1.0 - inversions / (n + 1e-6)))

        # Early vs late accuracy
        mid = n // 2
        cp.early_accuracy = float(np.mean(corrects[:mid])) * 100 if mid > 0 else 0.0
        cp.late_accuracy  = float(np.mean(corrects[mid:])) * 100 if n - mid > 0 else 0.0

        delta = cp.late_accuracy - cp.early_accuracy
        if delta > 10:
            cp.accuracy_trend = "improving"
        elif delta < -10:
            cp.accuracy_trend = "degrading"
        else:
            cp.accuracy_trend = "stable"

        return cp

    # ── Reliability ───────────────────────────────────────────────────────────

    def _compute_reliability(
        self, lp: LatencyProfile, cp: ConsistencyProfile
    ) -> float:
        # Fast random clicking penalty
        if lp.mean_ms < 600:
            rt_score = (lp.mean_ms / 600.0) * 40.0
        elif lp.cv > 1.2:
            rt_score = 60.0   # very erratic timing
        else:
            rt_score = min(100.0, 70.0 + (1.0 - lp.hesitation_index) * 30.0)

        consistency_score = cp.monotonicity_score

        reliability = rt_score * 0.45 + consistency_score * 0.55
        return float(np.clip(reliability, 0.0, 100.0))

    def _label(
        self,
        lp: LatencyProfile,
        cp: ConsistencyProfile,
        reliability: float,
    ) -> str:
        if reliability >= 80:
            return "reliable"
        if reliability >= 60:
            if lp.hesitation_index > 0.3:
                return "hesitant_but_consistent"
            return "moderately_reliable"
        if lp.mean_ms < 700:
            return "possibly_random"
        if cp.inversion_count > len([]) // 2:
            return "inconsistent"
        return "low_reliability"
