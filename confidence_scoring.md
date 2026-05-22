# VisionTrack – Confidence Scoring

## Motivation

A screening result without an associated reliability estimate is of limited value.
VisionTrack computes a **Confidence Score** (0–100) that reflects how much trust
to place in the estimated condition, given the quality of data collected during
the session.

A low confidence score does not invalidate the result, but indicates the estimate
carries higher uncertainty and should be interpreted with greater caution.

---

## Formula

```
confidence_score = (
    tracking_stability    * 0.35 +
    lighting_score        * 0.20 +
    response_consistency  * 0.30 +
    calibration_quality   * 0.15
)
```

All components are normalised to 0–100 before weighting.

---

## Components

### 1. Tracking Stability (weight: 0.35)

Derived from `quality/iris_visibility.py` → `tracking_confidence`.

Measures the rolling reliability of iris landmark detection across the session:

```
tracking_confidence = rolling_mean(iris_visibility, window=25)

iris_visibility = (
    openness_score     * 0.50 +
    centering_score    * 0.30 +
    gaze_symmetry      * 0.20
)
```

**Why highest weight?** Tracking quality directly determines the fidelity of
every downstream measurement. If the system cannot reliably detect iris position,
all derived metrics are suspect.

---

### 2. Lighting Score (weight: 0.20)

Derived from `quality/lighting_score.py`.

```
lighting_score = (
    luma_score          * 0.50 +
    uniformity_score    * 0.25 +
    temporal_stability  * 0.25
)
```

Lighting affects both MediaPipe detection accuracy and optotype visibility.
Poor lighting can cause artificial performance degradation unrelated to actual
visual acuity.

---

### 3. Response Consistency (weight: 0.30)

Derived from `scoring/confidence.py` and `core/response_analyzer.py`.

Measures whether the user's response pattern is internally consistent:

- **Monotonicity score**: accuracy should decrease as blur/size increases.
  Non-monotonic patterns (correct at blur 0.7, wrong at blur 0.2) reduce
  confidence in the result.
- **Response time plausibility**: mean RT < 600 ms is flagged as possible
  random clicking. Coefficient of variation (CV) rewards natural timing variation.
- **Hesitation index**: fraction of responses with RT > 2× median; elevated
  hesitation at hard levels is expected, but uniformly high hesitation may
  indicate guessing.

```
response_consistency = (
    rt_score           * 0.45 +
    monotonicity_score * 0.55
)
```

---

### 4. Calibration Quality (weight: 0.15)

Derived from `quality/session_quality.py`.

```
calibration_quality = (
    tracking_confidence * 0.35 +
    lighting_score      * 0.20 +
    motion_score        * 0.25 +
    iris_visibility     * 0.20
)
```

This is the pre-test environment quality score. It enters the final confidence
formula at a lower weight because it is a snapshot (not per-trial) and the
session may have conditions that differ from calibration.

---

## Grade Thresholds

| Score | Grade | Interpretation |
|---|---|---|
| ≥ 75 | 🟢 High | Estimate is reasonably reliable |
| 50–74 | 🟡 Moderate | Estimate is indicative; conditions were suboptimal |
| < 50 | 🔴 Low | Estimate has high uncertainty; repeat recommended |

---

## Session Summary Output

```
Session Summary
───────────────────────────────────────
Tracking Stability    :  91%      ✓
Lighting Score        :  87%      ✓
Response Consistency  :  High     ✓
Calibration Quality   :  Good     ✓
───────────────────────────────────────
Confidence Score      :  83.4 / 100
Confidence Grade      :  🟢 High
```

---

## Important Caveat

The confidence score reflects **data quality**, not **diagnostic certainty**.
A high confidence score means the measurement conditions were good.
It does not mean the estimated condition is medically accurate.

All results require professional clinical confirmation.
