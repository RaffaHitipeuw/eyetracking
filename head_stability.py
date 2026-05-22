"""
quality/head_stability.py
─────────────────────────
Head pose stability analyzer for VisionTrack.

Tracks yaw / pitch / roll history and derives:
  - instantaneous pose deviation
  - temporal stability score
  - alignment quality (centering toward camera axis)
"""

import numpy as np
from dataclasses import dataclass
from collections import deque
from typing import Optional, Tuple


# ── Acceptable pose bounds ────────────────────────────────────────────────────
MAX_YAW_DEG    = 18.0
MAX_PITCH_DEG  = 18.0
MAX_ROLL_DEG   = 12.0
STABILITY_WINDOW = 20   # frames


@dataclass
class HeadStabilityMetrics:
    yaw_deg: float          = 0.0
    pitch_deg: float        = 0.0
    roll_deg: float         = 0.0

    yaw_stable: bool        = False
    pitch_stable: bool      = False
    roll_stable: bool       = False

    pose_deviation: float   = 0.0    # 0–1 composite angular deviation
    temporal_std: float     = 0.0    # rolling std of combined angles
    stability_score: float  = 0.0    # 0–100
    alignment_score: float  = 0.0    # 0–100 (how centered)

    motion_score: float     = 0.0    # 0–100 (invert of movement)
    is_stable: bool         = False
    feedback: str           = ""


class HeadStabilityAnalyzer:
    """
    Maintains a rolling window of head pose measurements and
    produces structured stability metrics.
    """

    def __init__(self, window: int = STABILITY_WINDOW):
        self._window = window
        self._yaw_hist:   deque = deque(maxlen=window)
        self._pitch_hist: deque = deque(maxlen=window)
        self._roll_hist:  deque = deque(maxlen=window)

    def update(self, yaw: float, pitch: float, roll: float) -> HeadStabilityMetrics:
        m = HeadStabilityMetrics(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)

        self._yaw_hist.append(yaw)
        self._pitch_hist.append(pitch)
        self._roll_hist.append(roll)

        # ── Instantaneous bounds check ────────────────────────────────────
        m.yaw_stable   = abs(yaw)   <= MAX_YAW_DEG
        m.pitch_stable = abs(pitch) <= MAX_PITCH_DEG
        m.roll_stable  = abs(roll)  <= MAX_ROLL_DEG

        # ── Pose deviation (0 = perfect center) ──────────────────────────
        yaw_dev   = abs(yaw)   / MAX_YAW_DEG
        pitch_dev = abs(pitch) / MAX_PITCH_DEG
        roll_dev  = abs(roll)  / MAX_ROLL_DEG
        m.pose_deviation = float(np.clip(
            (yaw_dev * 0.45 + pitch_dev * 0.35 + roll_dev * 0.20), 0.0, 1.0
        ))

        # ── Temporal stability ────────────────────────────────────────────
        if len(self._yaw_hist) >= 5:
            std_yaw   = float(np.std(self._yaw_hist))
            std_pitch = float(np.std(self._pitch_hist))
            std_roll  = float(np.std(self._roll_hist))
            combined_std = std_yaw * 0.45 + std_pitch * 0.35 + std_roll * 0.20
            m.temporal_std = combined_std
            m.stability_score = float(np.clip(100.0 - combined_std * 6.0, 0.0, 100.0))
        else:
            m.temporal_std    = 0.0
            m.stability_score = 50.0

        # ── Alignment (centering) ─────────────────────────────────────────
        m.alignment_score = float(np.clip(
            (1.0 - m.pose_deviation) * 100.0, 0.0, 100.0
        ))

        # ── Motion score (composite) ──────────────────────────────────────
        m.motion_score = float(np.clip(
            m.stability_score * 0.60 + m.alignment_score * 0.40, 0.0, 100.0
        ))

        # ── Overall stability gate ────────────────────────────────────────
        m.is_stable = (
            m.yaw_stable and m.pitch_stable and m.roll_stable
            and m.stability_score >= 55.0
        )

        # ── Actionable feedback ───────────────────────────────────────────
        m.feedback = self._feedback(yaw, pitch, roll, m.stability_score)
        return m

    def _feedback(self, yaw: float, pitch: float, roll: float, stab: float) -> str:
        if abs(yaw) > MAX_YAW_DEG:
            return f"Turn face {'left' if yaw > 0 else 'right'} slightly toward camera"
        if abs(pitch) > MAX_PITCH_DEG:
            return f"Tilt head {'up' if pitch < 0 else 'down'} slightly"
        if abs(roll) > MAX_ROLL_DEG:
            return "Keep head upright — avoid tilting sideways"
        if stab < 55.0:
            return "Hold still — waiting for stable head position"
        return "Head position: good"

    def get_motion_score(self) -> float:
        """Latest motion_score, or 0 if no data."""
        if not self._yaw_hist:
            return 0.0
        std = float(np.std(self._yaw_hist) + np.std(self._pitch_hist))
        return float(np.clip(100.0 - std * 5.0, 0.0, 100.0))

    def reset(self):
        self._yaw_hist.clear()
        self._pitch_hist.clear()
        self._roll_hist.clear()
