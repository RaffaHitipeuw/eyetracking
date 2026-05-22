"""
core/fatigue_detector.py
────────────────────────
Visual fatigue detection module for VisionTrack.

Monitors behavioral signals across the session and raises a fatigue
flag when multiple indicators converge. This is a heuristic system —
it does not constitute a clinical assessment of visual fatigue.

Signals monitored
─────────────────
1. Blink rate increase      — elevated blinking often accompanies eye strain
2. Tracking quality drop    — sustained degradation in iris tracking stability
3. Response time drift      — systematic slowing of reaction time across trials
4. Gaze deviation increase  — difficulty maintaining fixation

Fatigue is flagged when ≥ 2 signals exceed their respective thresholds.
"""

import numpy as np
from dataclasses import dataclass, field
from collections import deque
from typing import List, Optional


# ── Signal thresholds ─────────────────────────────────────────────────────────
BLINK_BASELINE_WINDOW   = 30     # frames to establish blink baseline
BLINK_SPIKE_FACTOR      = 1.6    # blink rate must rise 60% above baseline
TRACKING_DROP_THRESHOLD = 15.0   # points of tracking_confidence drop
RT_DRIFT_THRESHOLD      = 1.4    # response times must increase ≥40% vs early trials
GAZE_DEV_THRESHOLD      = 0.12   # normalised gaze deviation increase


@dataclass
class FatigueSignal:
    name:         str
    triggered:    bool
    magnitude:    float     # how far past threshold (0 = not triggered)
    description:  str


@dataclass
class FatigueReport:
    fatigue_flag:         bool              = False
    n_signals_triggered:  int               = 0
    overall_fatigue_score: float            = 0.0   # 0–100
    signals:              List[FatigueSignal] = field(default_factory=list)
    recommendation:       str               = ""


class FatigueDetector:
    """
    Maintains rolling buffers of behavioral signals and raises a
    fatigue flag when convergent indicators are observed.
    """

    HISTORY_LEN    = 60    # frames
    MIN_RT_SAMPLES = 4     # minimum trials before RT drift can be assessed

    def __init__(self):
        # Blink tracking
        self._blink_times:     deque = deque(maxlen=self.HISTORY_LEN * 2)
        self._blink_rate_hist: deque = deque(maxlen=self.HISTORY_LEN)

        # Tracking confidence
        self._tracking_hist:   deque = deque(maxlen=self.HISTORY_LEN)

        # Response times (per trial, chronological)
        self._rt_history:      List[float] = []

        # Gaze deviation
        self._gaze_dev_hist:   deque = deque(maxlen=self.HISTORY_LEN)

        self._frame_count: int = 0

    # ── Public update methods ─────────────────────────────────────────────────

    def update_frame(
        self,
        blink_detected:      bool,
        tracking_confidence: float,
        gaze_deviation:      float,
    ) -> None:
        """Call once per camera frame."""
        self._frame_count += 1

        if blink_detected:
            self._blink_times.append(self._frame_count)

        # Approximate blinks-per-30-frames as a rate proxy
        recent_blinks = sum(
            1 for t in self._blink_times
            if self._frame_count - t <= 30
        )
        self._blink_rate_hist.append(recent_blinks)
        self._tracking_hist.append(tracking_confidence)
        self._gaze_dev_hist.append(gaze_deviation)

    def log_response_time(self, rt_ms: float) -> None:
        """Call after each test trial response."""
        self._rt_history.append(rt_ms)

    def evaluate(self) -> FatigueReport:
        """Evaluate all signals and return a FatigueReport."""
        signals: List[FatigueSignal] = []

        signals.append(self._check_blink_rate())
        signals.append(self._check_tracking_drop())
        signals.append(self._check_rt_drift())
        signals.append(self._check_gaze_deviation())

        n_triggered = sum(1 for s in signals if s.triggered)
        magnitudes  = [s.magnitude for s in signals if s.triggered]
        fatigue_score = min(100.0, float(np.mean(magnitudes) * 100) if magnitudes else 0.0)

        fatigue_flag = n_triggered >= 2

        rec = ""
        if fatigue_flag:
            rec = ("Visual fatigue indicators detected. "
                   "Consider taking a 5–10 minute break before continuing.")
        elif n_triggered == 1:
            rec = "Early fatigue signal present. Proceed, but rest if discomfort arises."

        return FatigueReport(
            fatigue_flag          = fatigue_flag,
            n_signals_triggered   = n_triggered,
            overall_fatigue_score = round(fatigue_score, 1),
            signals               = signals,
            recommendation        = rec,
        )

    # ── Signal checkers ───────────────────────────────────────────────────────

    def _check_blink_rate(self) -> FatigueSignal:
        if len(self._blink_rate_hist) < BLINK_BASELINE_WINDOW:
            return FatigueSignal("blink_rate", False, 0.0,
                                 "Insufficient data for blink baseline")

        arr     = list(self._blink_rate_hist)
        baseline = float(np.mean(arr[:BLINK_BASELINE_WINDOW // 2]) + 1e-6)
        recent   = float(np.mean(arr[-BLINK_BASELINE_WINDOW // 4:]))
        ratio    = recent / baseline
        triggered = ratio >= BLINK_SPIKE_FACTOR
        magnitude = max(0.0, (ratio - 1.0) / (BLINK_SPIKE_FACTOR - 1.0))

        return FatigueSignal(
            name        = "blink_rate",
            triggered   = triggered,
            magnitude   = round(min(magnitude, 1.0), 3),
            description = f"Blink rate {ratio:.1f}× baseline"
                          if triggered else "Blink rate normal",
        )

    def _check_tracking_drop(self) -> FatigueSignal:
        if len(self._tracking_hist) < 20:
            return FatigueSignal("tracking_drop", False, 0.0,
                                 "Insufficient tracking history")

        arr    = list(self._tracking_hist)
        early  = float(np.mean(arr[:len(arr) // 3]))
        recent = float(np.mean(arr[-len(arr) // 4:]))
        drop   = early - recent
        triggered = drop >= TRACKING_DROP_THRESHOLD
        magnitude = max(0.0, drop / (TRACKING_DROP_THRESHOLD * 2))

        return FatigueSignal(
            name        = "tracking_drop",
            triggered   = triggered,
            magnitude   = round(min(magnitude, 1.0), 3),
            description = f"Tracking confidence dropped {drop:.1f} pts"
                          if triggered else "Tracking confidence stable",
        )

    def _check_rt_drift(self) -> FatigueSignal:
        if len(self._rt_history) < self.MIN_RT_SAMPLES:
            return FatigueSignal("rt_drift", False, 0.0,
                                 "Insufficient trial data for RT drift")

        rts    = self._rt_history
        n      = len(rts)
        early  = float(np.mean(rts[:max(1, n // 3)]) + 1e-6)
        late   = float(np.mean(rts[-(max(1, n // 3)):]))
        ratio  = late / early
        triggered = ratio >= RT_DRIFT_THRESHOLD
        magnitude = max(0.0, (ratio - 1.0) / (RT_DRIFT_THRESHOLD - 1.0))

        return FatigueSignal(
            name        = "rt_drift",
            triggered   = triggered,
            magnitude   = round(min(magnitude, 1.0), 3),
            description = f"Response time increased {ratio:.1f}× vs early trials"
                          if triggered else "Response time stable",
        )

    def _check_gaze_deviation(self) -> FatigueSignal:
        if len(self._gaze_dev_hist) < 20:
            return FatigueSignal("gaze_deviation", False, 0.0,
                                 "Insufficient gaze history")

        arr    = list(self._gaze_dev_hist)
        early  = float(np.mean(arr[:len(arr) // 3]) + 1e-6)
        recent = float(np.mean(arr[-len(arr) // 4:]))
        ratio  = recent / early
        increase = ratio - 1.0
        triggered = increase >= GAZE_DEV_THRESHOLD
        magnitude = max(0.0, increase / (GAZE_DEV_THRESHOLD * 3))

        return FatigueSignal(
            name        = "gaze_deviation",
            triggered   = triggered,
            magnitude   = round(min(magnitude, 1.0), 3),
            description = f"Gaze deviation increased {increase*100:.0f}% vs baseline"
                          if triggered else "Gaze deviation stable",
        )

    def reset(self):
        self._blink_times.clear()
        self._blink_rate_hist.clear()
        self._tracking_hist.clear()
        self._rt_history.clear()
        self._gaze_dev_hist.clear()
        self._frame_count = 0
