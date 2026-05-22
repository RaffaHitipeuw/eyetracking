# VisionTrack – Calibration Methodology

## Purpose

Calibration ensures that environmental and physical conditions meet minimum quality
thresholds before any vision test data is collected. Poor calibration conditions
directly inflate false-positive or false-negative estimates from the screening engine.

---

## Calibration Pipeline

```
Camera Frame
    │
    ▼
┌──────────────────────────────────┐
│ Face Detection (MediaPipe)       │
│  → face_detected: bool           │
│  → face_bbox: (x, y, w, h)      │
└──────────────┬───────────────────┘
               │
    ┌──────────┴────────────┐
    │                       │
    ▼                       ▼
Lighting Check         Head Alignment
(quality/              (quality/
 lighting_score.py)     head_stability.py)
    │                       │
    ▼                       ▼
Distance Check         Iris Visibility
(core/                 (quality/
 quality_checker.py)    iris_visibility.py)
    │                       │
    └──────────┬────────────┘
               ▼
    Session Quality Manager
    (quality/session_quality.py)
    calibration_quality = weighted composite
               │
               ▼
    Calibration Gate
    30 consecutive frames with overall_ok = True
```

---

## Calibration Checks

### 1. Lighting

| Parameter | Threshold | Action if Failed |
|---|---|---|
| Mean luminance | 60–210 px | Adjust room lighting |
| Uniformity index | ≥ 0.60 | Avoid side/back lighting |
| Temporal stability | ≥ 40/100 | Avoid fluorescent flicker |

### 2. Head Alignment

| Parameter | Threshold |
|---|---|
| Yaw deviation | ≤ 18° |
| Pitch deviation | ≤ 18° |
| Roll deviation | ≤ 12° |
| Temporal stability score | ≥ 55/100 |

Pose is estimated from facial landmark geometry using the nose tip, eye corners,
and chin, without explicit 3D model fitting. Accuracy is ±5° under controlled conditions.

### 3. Face Distance

Estimated from face bounding box height as a fraction of frame height:

| Ratio | Distance Estimate | Status |
|---|---|---|
| < 0.20 | Too far | ❌ |
| 0.20 – 0.55 | Appropriate (~50–80 cm) | ✅ |
| > 0.55 | Too close | ❌ |

Note: This is a proxy. True distance requires known face metrics or depth sensing.

### 4. Iris Visibility

| Parameter | Threshold |
|---|---|
| Eye openness ratio (per eye) | ≥ 0.12 |
| Gaze centering | Within ±0.28 of screen center (horizontal) |
| Gaze symmetry | Both eyes must agree within tolerance |

---

## Calibration Gate Logic

```python
# Pseudocode
good_frames = 0
REQUIRED    = 30

while not done:
    report = quality_checker.check(frame, landmarks)
    if report.overall_ok:
        good_frames += 1
    else:
        good_frames = max(0, good_frames - 2)   # soft reset

    if good_frames >= REQUIRED:
        calibration = PASSED
    if elapsed > TIMEOUT (30s):
        calibration = FAILED
```

The soft-reset (−2 for bad frame) prevents a single noisy frame from restarting
the entire count while still penalising sustained poor conditions.

---

## Calibration Output

After passing, the system records:

```json
{
  "passed": true,
  "avg_lighting_score": 94.2,
  "avg_head_score": 88.1,
  "avg_distance_score": 91.7,
  "avg_overall_score": 91.3,
  "baseline_brightness": 128.4,
  "elapsed_seconds": 4.2
}
```

These values feed into the final confidence scoring as the `calibration_quality` component.

---

## Calibration Status Display

The UI presents a live checklist during calibration:

```
Calibration Status
──────────────────
✓ Face detected
✓ Stable lighting          [94/100]
✓ Proper distance          [91/100]
✓ Eye visibility           [88/100]
✓ Head alignment           [88/100]
━━━━━━━━━━━━━━━━━━━━━━━━━━ 87% complete
```

---

## Known Limitations

- Head pose is estimated geometrically, not from a fitted 3D model.
- Distance estimation is a bounding box proxy and varies with face size.
- The 30-frame gate (~1 s at 30 fps) may be insufficient for low-fps cameras.
- Calibration conditions may drift during the test itself; only the pre-test
  snapshot is used as the calibration baseline.
