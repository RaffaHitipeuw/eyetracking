"""
adaptive/difficulty_manager.py
──────────────────────────────
Adaptive difficulty manager for VisionTrack.

Implements a 1-up / 1-down staircase-like procedure that adjusts
optotype size and blur based on response accuracy:

  Correct response  → difficulty increases (smaller size, more blur)
  Incorrect response → difficulty decreases (larger size, less blur)

This produces an adaptive threshold estimate rather than a fixed
linear sequence, making the test more efficient and personalised.

References
──────────
Inspired by psychophysical staircase methods (Levitt, 1971) adapted
for a webcam-based, software-rendered context.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ── Difficulty grid ────────────────────────────────────────────────────────────
SIZE_STEPS  = [8.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.25, 1.0]
BLUR_STEPS  = [0.0, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

MAX_LEVEL   = len(SIZE_STEPS) - 1
MIN_LEVEL   = 0

# Staircase parameters
N_CORRECT_UP   = 2   # consecutive correct responses before stepping up
N_WRONG_DOWN   = 1   # incorrect responses before stepping down


@dataclass
class DifficultyState:
    current_level:   int   = 2       # start at an easy-ish level
    current_size:    float = 5.0
    current_blur:    float = 0.1
    n_reversals:     int   = 0       # direction changes (threshold indicator)
    consecutive_correct: int = 0
    consecutive_wrong:   int = 0
    threshold_estimate:  Optional[float] = None
    history:             List[Tuple[int, bool]] = field(default_factory=list)


class DifficultyManager:
    """
    Staircase-based adaptive difficulty controller.

    Usage
    -----
    dm = DifficultyManager()
    dm.start(initial_level=2)

    # After each response:
    size, blur = dm.update(correct=True)
    # → next optotype parameters

    dm.get_threshold_estimate() → estimated threshold level
    """

    def __init__(self):
        self._state = DifficultyState()
        self._last_direction: Optional[str] = None   # "up" | "down"

    def start(self, initial_level: int = 2) -> Tuple[float, float]:
        """Initialise the staircase. Returns (size, blur) for first trial."""
        level = int(np.clip(initial_level, MIN_LEVEL, MAX_LEVEL))
        self._state = DifficultyState(
            current_level = level,
            current_size  = SIZE_STEPS[level],
            current_blur  = BLUR_STEPS[level],
        )
        self._last_direction = None
        return self._state.current_size, self._state.current_blur

    def update(self, correct: bool) -> Tuple[float, float]:
        """
        Ingest a trial result and return (size, blur) for the next trial.
        """
        s = self._state
        s.history.append((s.current_level, correct))

        if correct:
            s.consecutive_correct += 1
            s.consecutive_wrong    = 0
            if s.consecutive_correct >= N_CORRECT_UP:
                self._step(direction="up")
                s.consecutive_correct = 0
        else:
            s.consecutive_wrong    += 1
            s.consecutive_correct   = 0
            if s.consecutive_wrong >= N_WRONG_DOWN:
                self._step(direction="down")
                s.consecutive_wrong = 0

        return s.current_size, s.current_blur

    def _step(self, direction: str):
        s = self._state

        # Reversal detection
        if self._last_direction and self._last_direction != direction:
            s.n_reversals += 1

        self._last_direction = direction

        if direction == "up":
            s.current_level = min(s.current_level + 1, MAX_LEVEL)
        else:
            s.current_level = max(s.current_level - 1, MIN_LEVEL)

        s.current_size = SIZE_STEPS[s.current_level]
        s.current_blur = BLUR_STEPS[s.current_level]

        # Update threshold estimate after ≥4 reversals
        if s.n_reversals >= 4:
            s.threshold_estimate = self._estimate_threshold()

    def _estimate_threshold(self) -> float:
        """
        Threshold = mean level at reversal points (standard staircase method).
        """
        levels = [s._state.current_level]   # placeholder
        # Walk history to find reversals
        history = self._state.history
        if len(history) < 4:
            return float(self._state.current_level)

        reversal_levels = []
        prev_correct = None
        for level, correct in history:
            if prev_correct is not None and correct != prev_correct:
                reversal_levels.append(level)
            prev_correct = correct

        if reversal_levels:
            return float(np.mean(reversal_levels[-6:]))   # use last 6 reversals
        return float(self._state.current_level)

    def get_current_params(self) -> Tuple[float, float]:
        """Return current (size, blur)."""
        return self._state.current_size, self._state.current_blur

    def get_threshold_estimate(self) -> Optional[float]:
        """Estimated threshold level (None if insufficient reversals)."""
        return self._state.threshold_estimate

    def get_state(self) -> DifficultyState:
        return self._state

    def get_n_reversals(self) -> int:
        return self._state.n_reversals

    def is_converged(self, min_reversals: int = 6) -> bool:
        """Returns True when threshold estimate is stable."""
        return self._state.n_reversals >= min_reversals
