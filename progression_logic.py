"""
adaptive/progression_logic.py
─────────────────────────────
Session progression logic for VisionTrack adaptive testing.

Controls:
  - when to advance / repeat / terminate a test phase
  - per-eye sequencing (right → left → binocular)
  - early stopping criteria (convergence or max trials)
  - integration with DifficultyManager
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from adaptive.difficulty_manager import DifficultyManager


# ── Stopping criteria ──────────────────────────────────────────────────────────
MAX_TRIALS_PER_PHASE  = 20    # hard cap
MIN_TRIALS_FOR_RESULT = 6     # minimum before any result is valid
MIN_REVERSALS         = 6     # staircase convergence target


@dataclass
class PhaseRecord:
    eye:              str
    n_trials:         int   = 0
    n_correct:        int   = 0
    threshold_level:  Optional[float] = None
    converged:        bool  = False
    stopped_early:    bool  = False
    stop_reason:      str   = ""


@dataclass
class ProgressionState:
    current_phase:    int              = 0
    phases:           List[str]        = field(default_factory=list)  # ["right","left","both"]
    phase_records:    List[PhaseRecord] = field(default_factory=list)
    session_complete: bool             = False
    current_eye:      str              = "both"


class ProgressionController:
    """
    Manages multi-phase adaptive testing (one phase per eye).

    Typical flow
    ────────────
    pc = ProgressionController(phases=["right", "left", "both"])
    pc.start()

    while not pc.is_done():
        size, blur = pc.get_next_params()
        # ... show trial ...
        pc.record_response(correct)

    summary = pc.get_phase_summary()
    """

    def __init__(
        self,
        phases: Optional[List[str]] = None,
        max_trials: int = MAX_TRIALS_PER_PHASE,
    ):
        self._phases     = phases or ["both"]
        self._max_trials = max_trials
        self._state      = ProgressionState(phases=self._phases)
        self._dm         = DifficultyManager()
        self._active_record: Optional[PhaseRecord] = None

    def start(self, initial_difficulty: int = 2):
        """Begin the first phase."""
        self._state.current_phase = 0
        self._state.session_complete = False
        self._state.phase_records = []
        self._start_phase(initial_difficulty)

    def _start_phase(self, initial_difficulty: int = 2):
        phase_idx = self._state.current_phase
        if phase_idx >= len(self._phases):
            self._state.session_complete = True
            return

        eye = self._phases[phase_idx]
        self._state.current_eye = eye
        self._active_record = PhaseRecord(eye=eye)
        self._state.phase_records.append(self._active_record)
        self._dm.start(initial_level=initial_difficulty)

    def get_next_params(self) -> Tuple[float, float]:
        """Return (size, blur) for the next trial."""
        return self._dm.get_current_params()

    def record_response(self, correct: bool) -> Tuple[float, float]:
        """
        Record trial outcome. Returns (size, blur) for next trial.
        Automatically advances phase when stopping criteria are met.
        """
        if self._active_record is None or self._state.session_complete:
            return self._dm.get_current_params()

        rec = self._active_record
        rec.n_trials  += 1
        rec.n_correct += int(correct)

        next_size, next_blur = self._dm.update(correct)

        # Check stopping criteria
        converged   = self._dm.is_converged(min_reversals=MIN_REVERSALS)
        max_reached = rec.n_trials >= self._max_trials
        enough_data = rec.n_trials >= MIN_TRIALS_FOR_RESULT

        if converged and enough_data:
            self._finalize_phase(reason="converged")
        elif max_reached:
            self._finalize_phase(reason="max_trials")

        return next_size, next_blur

    def _finalize_phase(self, reason: str):
        rec = self._active_record
        if rec is None:
            return
        rec.converged       = reason == "converged"
        rec.stopped_early   = reason != "converged"
        rec.stop_reason     = reason
        rec.threshold_level = self._dm.get_threshold_estimate()

        # Advance to next phase
        self._state.current_phase += 1
        if self._state.current_phase >= len(self._phases):
            self._state.session_complete = True
        else:
            # Start next phase at estimated threshold (warm start)
            warm_start = int(rec.threshold_level) if rec.threshold_level else 2
            self._start_phase(initial_difficulty=warm_start)

    def advance_phase_manually(self):
        """Allow UI to manually advance (e.g. user skips remaining trials)."""
        if not self._state.session_complete:
            self._finalize_phase(reason="manual_skip")

    def is_done(self) -> bool:
        return self._state.session_complete

    def get_current_eye(self) -> str:
        return self._state.current_eye

    def get_phase_summary(self) -> List[PhaseRecord]:
        return self._state.phase_records

    def get_state(self) -> ProgressionState:
        return self._state
