"""
core/session_logger.py
──────────────────────
Behavioral metrics session logger for VisionTrack.

Persists to:
  data/sessions/<YYYY-MM-DD>_<NNN>.json   full session record
  data/sessions/metrics.csv               append-only aggregate row
  data/sessions/reports/<id>_report.txt   human-readable summary
"""

import json
import csv
import os
import time
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from pathlib import Path


SESSION_DIR  = Path("data/sessions")
METRICS_CSV  = SESSION_DIR / "metrics.csv"
REPORTS_DIR  = SESSION_DIR / "reports"

CSV_HEADER = [
    "session_id", "timestamp", "eye_tested",
    "n_trials", "accuracy_pct",
    "mean_rt_ms", "std_rt_ms",
    "blink_frequency", "avg_gaze_deviation",
    "mean_lighting_score", "mean_tracking_confidence",
    "mean_motion_score", "calibration_quality",
    "confidence_score", "confidence_grade",
    "estimated_sphere", "condition", "severity",
]


@dataclass
class BlinkEvent:
    timestamp_s: float
    duration_ms: float


@dataclass
class GazeDeviation:
    timestamp_s:  float
    deviation_px: float


@dataclass
class TrialLog:
    trial_index:      int
    symbol:           str
    size_scale:       float
    blur_level:       float
    user_answer:      str
    correct:          bool
    response_time_ms: float
    timestamp_s:      float


@dataclass
class SessionRecord:
    session_id:           str         = ""
    start_time:           str         = ""
    end_time:             str         = ""
    duration_s:           float       = 0.0
    eye_tested:           str         = "both"

    # Behavioral
    trials:               List[TrialLog]      = field(default_factory=list)
    blink_events:         List[BlinkEvent]    = field(default_factory=list)
    gaze_deviations:      List[GazeDeviation] = field(default_factory=list)

    # Aggregate quality
    mean_lighting_score:       float = 0.0
    mean_tracking_confidence:  float = 0.0
    mean_motion_score:         float = 0.0
    calibration_quality:       float = 0.0

    # Result
    estimated_sphere:     Optional[float] = None
    condition:            str             = ""
    severity:             str             = ""
    confidence_score:     float           = 0.0
    confidence_grade:     str             = ""

    # Derived
    n_trials:             int   = 0
    accuracy_pct:         float = 0.0
    mean_rt_ms:           float = 0.0
    std_rt_ms:            float = 0.0
    blink_frequency:      float = 0.0   # blinks / minute
    avg_gaze_deviation:   float = 0.0   # px


class SessionLogger:
    """
    Records behavioral metrics throughout a VisionTrack session
    and persists results to disk on finalize().
    """

    def __init__(self, eye_tested: str = "both"):
        self._record = SessionRecord(eye_tested=eye_tested)
        self._session_id = self._make_id()
        self._record.session_id = self._session_id
        self._record.start_time = datetime.now().isoformat(timespec="seconds")
        self._start_ts = time.time()

        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Log methods ───────────────────────────────────────────────────────────

    def log_trial(
        self,
        trial_index:      int,
        symbol:           str,
        size_scale:       float,
        blur_level:       float,
        user_answer:      str,
        correct:          bool,
        response_time_ms: float,
    ):
        self._record.trials.append(TrialLog(
            trial_index      = trial_index,
            symbol           = symbol,
            size_scale       = size_scale,
            blur_level       = blur_level,
            user_answer      = user_answer,
            correct          = correct,
            response_time_ms = response_time_ms,
            timestamp_s      = time.time() - self._start_ts,
        ))

    def log_blink(self, duration_ms: float):
        self._record.blink_events.append(BlinkEvent(
            timestamp_s  = time.time() - self._start_ts,
            duration_ms  = duration_ms,
        ))

    def log_gaze_deviation(self, deviation_px: float):
        self._record.gaze_deviations.append(GazeDeviation(
            timestamp_s  = time.time() - self._start_ts,
            deviation_px = deviation_px,
        ))

    def set_quality_metrics(
        self,
        mean_lighting:      float,
        mean_tracking:      float,
        mean_motion:        float,
        calibration_quality: float,
    ):
        self._record.mean_lighting_score      = mean_lighting
        self._record.mean_tracking_confidence = mean_tracking
        self._record.mean_motion_score        = mean_motion
        self._record.calibration_quality      = calibration_quality

    def set_result(
        self,
        estimated_sphere: Optional[float],
        condition:        str,
        severity:         str,
        confidence_score: float,
        confidence_grade: str,
    ):
        self._record.estimated_sphere = estimated_sphere
        self._record.condition        = condition
        self._record.severity         = severity
        self._record.confidence_score = confidence_score
        self._record.confidence_grade = confidence_grade

    # ── Finalize ──────────────────────────────────────────────────────────────

    def finalize(self) -> str:
        """Compute aggregates, persist JSON + CSV + report. Returns session_id."""
        import numpy as np

        self._record.end_time   = datetime.now().isoformat(timespec="seconds")
        self._record.duration_s = round(time.time() - self._start_ts, 2)

        trials = self._record.trials
        if trials:
            self._record.n_trials    = len(trials)
            self._record.accuracy_pct = sum(t.correct for t in trials) / len(trials) * 100
            rts = [t.response_time_ms for t in trials]
            self._record.mean_rt_ms  = round(float(np.mean(rts)), 1)
            self._record.std_rt_ms   = round(float(np.std(rts)), 1)

        if self._record.duration_s > 0 and self._record.blink_events:
            self._record.blink_frequency = round(
                len(self._record.blink_events) / (self._record.duration_s / 60.0), 2
            )

        if self._record.gaze_deviations:
            self._record.avg_gaze_deviation = round(float(np.mean(
                [g.deviation_px for g in self._record.gaze_deviations]
            )), 2)

        self._write_json()
        self._append_csv()
        self._write_report()

        return self._session_id

    # ── Private ───────────────────────────────────────────────────────────────

    def _make_id(self) -> str:
        date_str = datetime.now().strftime("%Y-%m-%d")
        existing = sorted(SESSION_DIR.glob(f"{date_str}_*.json"))
        idx = len(existing) + 1
        return f"{date_str}_{idx:03d}"

    def _write_json(self):
        path = SESSION_DIR / f"{self._session_id}.json"
        data = {
            **{k: v for k, v in asdict(self._record).items()
               if k not in ("trials", "blink_events", "gaze_deviations")},
            "trials":          [asdict(t) for t in self._record.trials],
            "blink_events":    [asdict(b) for b in self._record.blink_events],
            "gaze_deviations": [asdict(g) for g in self._record.gaze_deviations],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

    def _append_csv(self):
        write_header = not METRICS_CSV.exists()
        with open(METRICS_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
            if write_header:
                writer.writeheader()
            r = self._record
            writer.writerow({
                "session_id":              r.session_id,
                "timestamp":               r.start_time,
                "eye_tested":              r.eye_tested,
                "n_trials":                r.n_trials,
                "accuracy_pct":            round(r.accuracy_pct, 1),
                "mean_rt_ms":              r.mean_rt_ms,
                "std_rt_ms":               r.std_rt_ms,
                "blink_frequency":         r.blink_frequency,
                "avg_gaze_deviation":      r.avg_gaze_deviation,
                "mean_lighting_score":     round(r.mean_lighting_score, 1),
                "mean_tracking_confidence": round(r.mean_tracking_confidence, 1),
                "mean_motion_score":       round(r.mean_motion_score, 1),
                "calibration_quality":     round(r.calibration_quality, 1),
                "confidence_score":        round(r.confidence_score, 1),
                "confidence_grade":        r.confidence_grade,
                "estimated_sphere":        r.estimated_sphere,
                "condition":               r.condition,
                "severity":                r.severity,
            })

    def _write_report(self):
        path = REPORTS_DIR / f"{self._session_id}_report.txt"
        r = self._record
        lines = [
            "=" * 60,
            f"  VisionTrack Session Report",
            f"  Session ID : {r.session_id}",
            f"  Date/Time  : {r.start_time}",
            f"  Duration   : {r.duration_s:.1f}s",
            "=" * 60,
            "",
            "QUALITY METRICS",
            f"  Lighting Score         : {r.mean_lighting_score:.1f}/100",
            f"  Tracking Confidence    : {r.mean_tracking_confidence:.1f}/100",
            f"  Motion Score           : {r.mean_motion_score:.1f}/100",
            f"  Calibration Quality    : {r.calibration_quality:.1f}/100",
            "",
            "TEST PERFORMANCE",
            f"  Trials                 : {r.n_trials}",
            f"  Accuracy               : {r.accuracy_pct:.1f}%",
            f"  Mean Response Time     : {r.mean_rt_ms:.1f} ms",
            f"  RT Std Dev             : {r.std_rt_ms:.1f} ms",
            f"  Blink Frequency        : {r.blink_frequency:.2f} blinks/min",
            f"  Avg Gaze Deviation     : {r.avg_gaze_deviation:.1f} px",
            "",
            "SCREENING RESULT",
            f"  Condition              : {r.condition}",
            f"  Estimated Sphere       : {r.estimated_sphere:+.2f} D" if r.estimated_sphere else "  Estimated Sphere : N/A",
            f"  Severity               : {r.severity}",
            f"  Confidence Score       : {r.confidence_score:.1f}/100 ({r.confidence_grade})",
            "",
            "DISCLAIMER",
            "  Not a medical diagnosis. Consult a licensed eye care",
            "  professional for clinical refraction testing.",
            "=" * 60,
        ]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
