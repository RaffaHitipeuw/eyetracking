"""
quality/iris_visibility.py
──────────────────────────
Iris visibility and tracking confidence analyzer for VisionTrack.

Evaluates the quality of iris landmark detection:
  - per-eye visibility (openness ratio)
  - iris centering within the eye bounding box
  - gaze deviation symmetry
  - tracking_confidence: rolling reliability estimate
"""

import numpy as np
from dataclasses import dataclass
from collections import deque
from typing import Tuple, Optional


# ── Thresholds ────────────────────────────────────────────────────────────────
MIN_OPENNESS_RATIO   = 0.12   # below → likely squinting or partially closed
IDEAL_GAZE_X_CENTER  = 0.50   # ideal iris horizontal center within eye box
IDEAL_GAZE_Y_CENTER  = 0.45
GAZE_TOLERANCE_X     = 0.28
GAZE_TOLERANCE_Y     = 0.30


@dataclass
class IrisVisibilityMetrics:
    # Per-eye openness (0–1)
    left_openness:  float = 0.0
    right_openness: float = 0.0

    # Gaze ratios (0–1 within eye bbox)
    left_gaze_x:  float = 0.5
    left_gaze_y:  float = 0.5
    right_gaze_x: float = 0.5
    right_gaze_y: float = 0.5

    # Derived
    avg_openness:       float = 0.0   # 0–1
    left_centered:      bool  = False
    right_centered:     bool  = False
    gaze_symmetry:      float = 0.0   # 0–100; how well both irises agree
    iris_visibility:    float = 0.0   # 0–100 composite openness quality
    tracking_confidence: float = 0.0  # 0–100 rolling reliability
    both_visible:       bool  = False
    feedback:           str   = ""


class IrisVisibilityAnalyzer:
    """
    Tracks iris visibility and gaze confidence across frames.
    """

    HISTORY_LEN = 25

    def __init__(self):
        self._conf_history: deque = deque(maxlen=self.HISTORY_LEN)

    def update(
        self,
        left_openness:  float, right_openness:  float,
        left_gaze_x:    float, left_gaze_y:     float,
        right_gaze_x:   float, right_gaze_y:    float,
        face_detected:  bool
    ) -> IrisVisibilityMetrics:

        m = IrisVisibilityMetrics(
            left_openness  = left_openness,
            right_openness = right_openness,
            left_gaze_x    = left_gaze_x,
            left_gaze_y    = left_gaze_y,
            right_gaze_x   = right_gaze_x,
            right_gaze_y   = right_gaze_y,
        )

        if not face_detected:
            self._conf_history.append(0.0)
            m.feedback = "No face detected — move into frame"
            return m

        # ── Openness ─────────────────────────────────────────────────────
        m.avg_openness = (left_openness + right_openness) / 2.0
        m.both_visible = (
            left_openness  >= MIN_OPENNESS_RATIO and
            right_openness >= MIN_OPENNESS_RATIO
        )

        # Openness → 0–100 score
        openness_score = float(np.clip(
            (m.avg_openness - MIN_OPENNESS_RATIO) /
            (0.40 - MIN_OPENNESS_RATIO) * 100.0,
            0.0, 100.0
        ))

        # ── Centering ────────────────────────────────────────────────────
        m.left_centered  = (abs(left_gaze_x  - IDEAL_GAZE_X_CENTER) <= GAZE_TOLERANCE_X and
                            abs(left_gaze_y  - IDEAL_GAZE_Y_CENTER) <= GAZE_TOLERANCE_Y)
        m.right_centered = (abs(right_gaze_x - IDEAL_GAZE_X_CENTER) <= GAZE_TOLERANCE_X and
                            abs(right_gaze_y - IDEAL_GAZE_Y_CENTER) <= GAZE_TOLERANCE_Y)

        centering_score = (int(m.left_centered) + int(m.right_centered)) / 2.0 * 100.0

        # ── Gaze symmetry (both eyes agree) ──────────────────────────────
        delta_x = abs(left_gaze_x - right_gaze_x)
        delta_y = abs(left_gaze_y - right_gaze_y)
        symmetry = float(np.clip(1.0 - (delta_x + delta_y) * 2.5, 0.0, 1.0))
        m.gaze_symmetry = symmetry * 100.0

        # ── Iris visibility composite ─────────────────────────────────────
        m.iris_visibility = float(np.clip(
            openness_score * 0.50 +
            centering_score * 0.30 +
            m.gaze_symmetry * 0.20,
            0.0, 100.0
        ))

        # ── Tracking confidence (rolling) ─────────────────────────────────
        frame_conf = m.iris_visibility if m.both_visible else 0.0
        self._conf_history.append(frame_conf)
        m.tracking_confidence = float(np.mean(self._conf_history))

        # ── Feedback ──────────────────────────────────────────────────────
        m.feedback = self._feedback(m)
        return m

    def _feedback(self, m: IrisVisibilityMetrics) -> str:
        if not m.both_visible:
            low = "left" if m.left_openness < MIN_OPENNESS_RATIO else "right"
            return f"Open {low} eye wider or look straight ahead"
        if not m.left_centered or not m.right_centered:
            return "Look directly at the center of your screen"
        if m.gaze_symmetry < 50:
            return "Both eyes should face the same direction"
        return "Eye tracking: good"

    def reset(self):
        self._conf_history.clear()
