"""
core/gaze_estimator.py
──────────────────────
Gaze estimation and fixation quality module for VisionTrack.

Derives higher-level gaze metrics from raw iris tracking data:
  - fixation stability (saccade / micro-tremor filtering)
  - gaze deviation from screen center
  - dominant gaze direction classification
  - vergence proxy (convergence estimate from both eyes)
"""

import numpy as np
from dataclasses import dataclass
from collections import deque
from typing import Tuple, Optional


@dataclass
class GazeEstimate:
    # Screen-normalised gaze point (0–1 each axis)
    gaze_x: float = 0.5
    gaze_y: float = 0.5

    # Deviation from screen center (0 = centered, 1 = edge)
    deviation: float = 0.0

    # Fixation classification
    fixation_stable: bool  = False
    fixation_score:  float = 0.0    # 0–100

    # Dominant direction
    dominant_direction: str = "center"  # center / left / right / up / down

    # Vergence proxy
    vergence_angle_deg: Optional[float] = None

    # Velocity (saccade detection proxy)
    gaze_velocity: float = 0.0   # normalised units/frame


class GazeEstimator:
    """
    Converts raw iris gaze ratios into calibrated gaze estimates
    with fixation stability analysis.
    """

    WINDOW = 20
    FIXATION_VELOCITY_THRESH = 0.018   # normalised units/frame
    DIRECTION_MARGIN         = 0.15    # how far from center before classifying direction

    def __init__(self):
        self._gaze_hist: deque = deque(maxlen=self.WINDOW)
        self._velocity_hist: deque = deque(maxlen=self.WINDOW)
        self._prev_gaze: Optional[Tuple[float, float]] = None

    def update(
        self,
        left_gaze_x:  float, left_gaze_y:  float,
        right_gaze_x: float, right_gaze_y: float,
    ) -> GazeEstimate:
        est = GazeEstimate()

        # Average of both eyes
        raw_x = (left_gaze_x + right_gaze_x) / 2.0
        raw_y = (left_gaze_y + right_gaze_y) / 2.0
        self._gaze_hist.append((raw_x, raw_y))

        # Smoothed gaze (rolling mean)
        arr = np.array(self._gaze_hist)
        est.gaze_x = float(np.mean(arr[:, 0]))
        est.gaze_y = float(np.mean(arr[:, 1]))

        # Deviation from center
        est.deviation = float(np.sqrt(
            (est.gaze_x - 0.5) ** 2 + (est.gaze_y - 0.5) ** 2
        ) * np.sqrt(2))   # normalised 0–1

        # Gaze velocity
        if self._prev_gaze is not None:
            dx = raw_x - self._prev_gaze[0]
            dy = raw_y - self._prev_gaze[1]
            vel = float(np.sqrt(dx ** 2 + dy ** 2))
        else:
            vel = 0.0
        self._prev_gaze = (raw_x, raw_y)
        self._velocity_hist.append(vel)
        est.gaze_velocity = float(np.mean(self._velocity_hist))

        # Fixation stability
        if len(self._gaze_hist) >= 5:
            recent = np.array(list(self._gaze_hist)[-10:])
            spatial_std = float(np.mean([np.std(recent[:, 0]), np.std(recent[:, 1])]))
            est.fixation_score  = float(np.clip(100.0 - spatial_std * 800.0, 0.0, 100.0))
            est.fixation_stable = (
                spatial_std < 0.035 and
                est.gaze_velocity < self.FIXATION_VELOCITY_THRESH
            )
        else:
            est.fixation_score  = 50.0
            est.fixation_stable = False

        # Direction classification
        est.dominant_direction = self._classify_direction(est.gaze_x, est.gaze_y)

        # Vergence proxy (horizontal divergence between eyes)
        h_diff = abs(left_gaze_x - right_gaze_x)
        est.vergence_angle_deg = round(h_diff * 12.0, 2)   # rough approximation

        return est

    def _classify_direction(self, x: float, y: float) -> str:
        m = self.DIRECTION_MARGIN
        if abs(x - 0.5) < m and abs(y - 0.5) < m:
            return "center"
        if x < 0.5 - m:
            return "left"
        if x > 0.5 + m:
            return "right"
        if y < 0.5 - m:
            return "up"
        return "down"

    def get_deviation_history(self):
        """Return list of (gaze_x, gaze_y) tuples for plotting."""
        return list(self._gaze_hist)

    def reset(self):
        self._gaze_hist.clear()
        self._velocity_hist.clear()
        self._prev_gaze = None
