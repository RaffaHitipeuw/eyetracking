"""
quality/session_quality.py
──────────────────────────
Session-level quality aggregator for VisionTrack.

Combines per-frame quality signals into a rolling session-wide
quality report with named subscores and a calibration_quality composite.

Confidence formula
──────────────────
calibration_quality = (
    tracking_confidence * 0.35 +
    lighting_score      * 0.20 +
    motion_score        * 0.25 +
    iris_visibility     * 0.20
)
"""

import numpy as np
from dataclasses import dataclass, field
from collections import deque
from typing import List, Optional


# ── Published formula weights (referenced in docs/confidence_scoring.md) ─────
WEIGHTS = {
    "tracking_confidence": 0.35,
    "lighting_score":      0.20,
    "motion_score":        0.25,
    "iris_visibility":     0.20,
}


@dataclass
class SessionQualitySnapshot:
    """Snapshot of all quality subscores at a single point in time."""
    frame_index:          int   = 0
    lighting_score:       float = 0.0   # 0–100
    tracking_confidence:  float = 0.0   # 0–100
    motion_score:         float = 0.0   # 0–100
    iris_visibility:      float = 0.0   # 0–100
    calibration_quality:  float = 0.0   # 0–100  (weighted composite)
    quality_grade:        str   = "poor"  # poor / fair / good / excellent


@dataclass
class SessionQualityReport:
    """Aggregated quality report across all collected snapshots."""
    n_frames:             int         = 0
    mean_lighting:        float       = 0.0
    mean_tracking:        float       = 0.0
    mean_motion:          float       = 0.0
    mean_iris:            float       = 0.0
    mean_calibration:     float       = 0.0
    std_calibration:      float       = 0.0
    min_calibration:      float       = 0.0
    max_calibration:      float       = 0.0
    quality_grade:        str         = "poor"
    degradation_events:   int         = 0   # frames where quality dropped >15 pts
    snapshots:            List[SessionQualitySnapshot] = field(default_factory=list)


class SessionQualityManager:
    """
    Ingests per-frame quality signals and maintains a comprehensive
    rolling quality record for the entire session.
    """

    HISTORY_LEN          = 120   # ~4 seconds at 30 fps
    DEGRADATION_THRESHOLD = 15.0  # point drop triggering a degradation event

    def __init__(self):
        self._snapshots: List[SessionQualitySnapshot] = []
        self._calib_history: deque = deque(maxlen=self.HISTORY_LEN)
        self._frame_idx: int = 0
        self._last_calib: Optional[float] = None

    def update(
        self,
        lighting_score:      float,
        tracking_confidence: float,
        motion_score:        float,
        iris_visibility:     float,
    ) -> SessionQualitySnapshot:
        """
        Ingest one frame's worth of quality signals.
        Returns the current snapshot.
        """
        calib = self._compute_calibration_quality(
            lighting_score, tracking_confidence, motion_score, iris_visibility
        )
        self._calib_history.append(calib)

        snap = SessionQualitySnapshot(
            frame_index          = self._frame_idx,
            lighting_score       = round(lighting_score, 1),
            tracking_confidence  = round(tracking_confidence, 1),
            motion_score         = round(motion_score, 1),
            iris_visibility      = round(iris_visibility, 1),
            calibration_quality  = round(calib, 1),
            quality_grade        = self._grade(calib),
        )
        self._snapshots.append(snap)
        self._last_calib = calib
        self._frame_idx += 1
        return snap

    def get_report(self) -> SessionQualityReport:
        """Aggregate all snapshots into a session-wide report."""
        if not self._snapshots:
            return SessionQualityReport()

        r = SessionQualityReport(n_frames=len(self._snapshots))
        r.mean_lighting   = float(np.mean([s.lighting_score      for s in self._snapshots]))
        r.mean_tracking   = float(np.mean([s.tracking_confidence for s in self._snapshots]))
        r.mean_motion     = float(np.mean([s.motion_score        for s in self._snapshots]))
        r.mean_iris       = float(np.mean([s.iris_visibility      for s in self._snapshots]))

        calib_vals = [s.calibration_quality for s in self._snapshots]
        r.mean_calibration = float(np.mean(calib_vals))
        r.std_calibration  = float(np.std(calib_vals))
        r.min_calibration  = float(np.min(calib_vals))
        r.max_calibration  = float(np.max(calib_vals))
        r.quality_grade    = self._grade(r.mean_calibration)
        r.degradation_events = self._count_degradations()
        r.snapshots        = self._snapshots.copy()
        return r

    def get_current_calibration_quality(self) -> float:
        """Latest calibration_quality score (0–100)."""
        return self._last_calib if self._last_calib is not None else 0.0

    def get_rolling_calibration_quality(self) -> float:
        """Rolling mean over recent frames."""
        if not self._calib_history:
            return 0.0
        return float(np.mean(self._calib_history))

    # ── helpers ───────────────────────────────────────────────────────────────

    def _compute_calibration_quality(
        self, lighting: float, tracking: float, motion: float, iris: float
    ) -> float:
        raw = (
            tracking * WEIGHTS["tracking_confidence"] +
            lighting * WEIGHTS["lighting_score"]      +
            motion   * WEIGHTS["motion_score"]        +
            iris     * WEIGHTS["iris_visibility"]
        )
        return float(np.clip(raw, 0.0, 100.0))

    def _grade(self, score: float) -> str:
        if score >= 80:
            return "excellent"
        if score >= 65:
            return "good"
        if score >= 45:
            return "fair"
        return "poor"

    def _count_degradations(self) -> int:
        if len(self._snapshots) < 2:
            return 0
        scores = [s.calibration_quality for s in self._snapshots]
        count = 0
        for i in range(1, len(scores)):
            if scores[i - 1] - scores[i] > self.DEGRADATION_THRESHOLD:
                count += 1
        return count

    def reset(self):
        self._snapshots.clear()
        self._calib_history.clear()
        self._frame_idx  = 0
        self._last_calib = None
