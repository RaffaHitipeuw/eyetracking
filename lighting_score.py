"""
quality/lighting_score.py
─────────────────────────
Dedicated lighting quality analyzer for VisionTrack.

Computes a structured lighting score from raw frame luminance,
including uniformity analysis, contrast estimation, and
temporal stability across frames.
"""

import numpy as np
from dataclasses import dataclass, field
from collections import deque
from typing import Tuple, List


# ── Thresholds ────────────────────────────────────────────────────────────────
LUMA_LOW          = 60.0    # px value — too dark
LUMA_HIGH         = 210.0   # px value — overexposed
LUMA_IDEAL_LOW    = 90.0
LUMA_IDEAL_HIGH   = 175.0
UNIFORMITY_MIN    = 0.60    # 0–1; lower = severe vignette / shadow
FLICKER_THRESHOLD = 8.0     # max acceptable std of brightness across frames


@dataclass
class LightingMetrics:
    mean_luminance: float       = 0.0   # 0–255
    std_luminance: float        = 0.0   # spatial variation (uniformity proxy)
    uniformity_index: float     = 0.0   # 0–1 (higher = more uniform)
    temporal_stability: float   = 0.0   # 0–100 (flicker resistance)
    lighting_score: float       = 0.0   # 0–100 composite
    condition: str              = "unknown"
    recommendation: str         = ""
    is_acceptable: bool         = False


class LightingScorer:
    """
    Analyzes per-frame and temporal lighting quality.
    Maintains a rolling history for flicker/temporal stability estimation.
    """

    HISTORY_LEN = 20

    def __init__(self):
        self._luma_history: deque = deque(maxlen=self.HISTORY_LEN)

    def score(self, gray_frame: np.ndarray) -> LightingMetrics:
        """
        Parameters
        ----------
        gray_frame : np.ndarray
            Single-channel (grayscale) frame of any size.

        Returns
        -------
        LightingMetrics
        """
        h, w = gray_frame.shape[:2]
        m = LightingMetrics()

        # ── 1. Mean & spatial std ─────────────────────────────────────────
        m.mean_luminance = float(np.mean(gray_frame))
        m.std_luminance  = float(np.std(gray_frame))

        # ── 2. Uniformity: compare center patch vs frame mean ────────────
        cy, cx = h // 2, w // 2
        ph, pw  = h // 4, w // 4
        center_patch = gray_frame[cy - ph : cy + ph, cx - pw : cx + pw]
        center_mean  = float(np.mean(center_patch))
        uniformity   = 1.0 - abs(center_mean - m.mean_luminance) / (m.mean_luminance + 1e-6)
        m.uniformity_index = float(np.clip(uniformity, 0.0, 1.0))

        # ── 3. Temporal stability (flicker) ──────────────────────────────
        self._luma_history.append(m.mean_luminance)
        if len(self._luma_history) >= 5:
            flicker_std = float(np.std(self._luma_history))
            m.temporal_stability = float(np.clip(
                100.0 - (flicker_std / FLICKER_THRESHOLD) * 100.0, 0.0, 100.0
            ))
        else:
            m.temporal_stability = 50.0   # not enough history yet

        # ── 4. Composite score ───────────────────────────────────────────
        luma_score = self._luma_to_score(m.mean_luminance)
        uniformity_score = m.uniformity_index * 100.0

        m.lighting_score = (
            luma_score          * 0.50 +
            uniformity_score    * 0.25 +
            m.temporal_stability * 0.25
        )
        m.lighting_score = float(np.clip(m.lighting_score, 0.0, 100.0))

        # ── 5. Condition label & recommendation ──────────────────────────
        m.condition, m.recommendation, m.is_acceptable = \
            self._classify(m.mean_luminance, m.uniformity_index, m.temporal_stability)

        return m

    # ── helpers ───────────────────────────────────────────────────────────────

    def _luma_to_score(self, luma: float) -> float:
        if luma < LUMA_LOW:
            return (luma / LUMA_LOW) * 40.0
        elif luma > LUMA_HIGH:
            return max(0.0, 100.0 - (luma - LUMA_HIGH) * 1.5)
        elif LUMA_IDEAL_LOW <= luma <= LUMA_IDEAL_HIGH:
            return 100.0
        elif luma < LUMA_IDEAL_LOW:
            t = (luma - LUMA_LOW) / (LUMA_IDEAL_LOW - LUMA_LOW)
            return 40.0 + t * 60.0
        else:  # luma > LUMA_IDEAL_HIGH
            t = (LUMA_HIGH - luma) / (LUMA_HIGH - LUMA_IDEAL_HIGH)
            return 40.0 + t * 60.0

    def _classify(self, luma: float, uniformity: float,
                  stability: float) -> Tuple[str, str, bool]:
        if luma < LUMA_LOW:
            return "too_dark", "Move to a brighter area or turn on a lamp", False
        if luma > LUMA_HIGH:
            return "overexposed", "Reduce direct light or close nearby window blinds", False
        if uniformity < UNIFORMITY_MIN:
            return "uneven", "Avoid strong side-lighting; use diffused frontal light", False
        if stability < 40.0:
            return "flickering", "Avoid fluorescent lighting; use a stable LED source", False
        if LUMA_IDEAL_LOW <= luma <= LUMA_IDEAL_HIGH:
            return "optimal", "", True
        return "acceptable", "Lighting is usable but could be improved", True

    def reset(self):
        self._luma_history.clear()
