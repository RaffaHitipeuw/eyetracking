# 👁️ VisionTrack

**Webcam-based preliminary vision screening system**

> ⚠️ VisionTrack is a research prototype and screening aid.
> It is **not a medical device** and does not replace clinical eye examination.

---

## Overview

VisionTrack is a Python-based vision screening application that uses a standard
webcam to perform a preliminary assessment of refractive error. It combines
computer vision (MediaPipe FaceMesh), adaptive psychophysical testing, and
behavioral signal analysis to produce an estimated screening result with an
associated confidence score.

The system is designed to be:
- **Transparent** — every metric has a documented formula
- **Cautious** — confidence scoring communicates data quality explicitly
- **Extensible** — modular architecture separates tracking, testing, and scoring

---

## Features

| Feature | Description |
|---|---|
| **Structured Calibration** | Multi-check gate: lighting, distance, head pose, iris visibility |
| **Adaptive Testing** | Staircase procedure adapts difficulty to user performance |
| **Quality Metrics Layer** | Per-frame lighting, head stability, iris visibility, and session quality scores |
| **Behavioral Logging** | Response latency, blink frequency, gaze deviation logged per session |
| **Visual Fatigue Detection** | Heuristic flag based on blink rate, RT drift, and tracking degradation |
| **Confidence Scoring** | Weighted 0–100 composite; graded High / Moderate / Low |
| **Session Persistence** | JSON session records + append-only metrics.csv + text reports |
| **Response Analysis** | Latency distribution, hesitation index, consistency profiling |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Webcam Input  (core/camera.py)                             │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  FaceMesh Detection  (core/face_mesh.py)                    │
│  MediaPipe iris landmarks · head pose · eye openness        │
└────────────────────────┬────────────────────────────────────┘
                         │
            ┌────────────┴────────────┐
            │                         │
            ▼                         ▼
┌───────────────────┐     ┌───────────────────────────────┐
│  Gaze Estimator   │     │  Quality Metrics Layer         │
│  (core/           │     │  quality/lighting_score.py     │
│   gaze_estimator) │     │  quality/head_stability.py     │
└────────┬──────────┘     │  quality/iris_visibility.py    │
         │                │  quality/session_quality.py    │
         │                └───────────────┬───────────────┘
         │                                │
         └─────────────┬──────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  Calibration Gate  (core/calibration.py)                    │
│  30 consecutive frames · lighting · distance · pose · iris  │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  Adaptive Visual Assessment Engine                          │
│  adaptive/difficulty_manager.py   (staircase procedure)     │
│  adaptive/progression_logic.py    (phase control)           │
│  test_engine/symbols.py           (optotype rendering)      │
│  test_engine/visual_test.py       (session orchestration)   │
└────────────────────────┬────────────────────────────────────┘
                         │
            ┌────────────┴────────────┐
            │                         │
            ▼                         ▼
┌───────────────────┐     ┌───────────────────────────────┐
│  Response         │     │  Fatigue Detector              │
│  Analyzer         │     │  (core/fatigue_detector.py)   │
│  (core/           │     │  blink rate · RT drift         │
│   response_       │     │  tracking drop · gaze dev      │
│   analyzer.py)    │     └───────────────────────────────┘
└────────┬──────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│  Estimation Engine  (core/estimator.py)                     │
│  Rule-based sphere estimation · blur threshold analysis     │
│  Myopia / astigmatism flag · severity classification        │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  Confidence Scoring  (scoring/confidence.py)                │
│  tracking_stability·0.35 + lighting·0.20 +                 │
│  response_consistency·0.30 + calibration_quality·0.15       │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  Session Logger  (core/session_logger.py)                   │
│  data/sessions/<date>_<id>.json · metrics.csv · report.txt  │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  Streamlit UI  (app.py · ui/pages.py · ui/charts.py)        │
│  Landing · Calibrate · Setup · Test · Results               │
└─────────────────────────────────────────────────────────────┘
```

---

## Methodology

### Optotype Presentation

Optotypes (Snellen letters or directional symbols) are rendered via OpenCV on a
neutral gray background. Two parameters vary across test levels:

- **Size scale** — 1.0 (20/20 equivalent) → 8.0 (severe impairment range)
- **Blur level** — 0.0 (sharp) → 0.8 (heavily blurred, Gaussian kernel)

### Adaptive Staircase

The default test uses a 1-up/1-down staircase: two consecutive correct responses
increase difficulty; one incorrect response decreases it. The threshold estimate
is taken as the mean of the last six reversal points, a standard psychophysical
approach (Levitt, 1971).

### Sphere Estimation

The smallest optotype size answered correctly is mapped to an estimated spherical
equivalent via a lookup table derived from Snellen chart equivalents. A correction
term (±1.5 D max) is applied based on the blur threshold to account for
contrast sensitivity effects.

### Confidence Score Formula

```
confidence = (
    tracking_stability    × 0.35 +
    lighting_score        × 0.20 +
    response_consistency  × 0.30 +
    calibration_quality   × 0.15
)
```

See `docs/confidence_scoring.md` for full component derivations.

---

## Pipeline (Simplified)

```
Webcam Frame
  → Face & Iris Detection
  → Quality Check (lighting / pose / distance / iris)
  → Calibration Gate (30 consecutive good frames)
  → Adaptive Test (staircase, per eye)
  → Response Analysis (latency, consistency, fatigue)
  → Sphere Estimation (rule-based lookup)
  → Confidence Scoring (weighted composite)
  → Session Log (JSON + CSV + text report)
  → Result Display (condition + confidence + recommendations)
```

---

## Installation

```bash
git clone https://github.com/yourname/vision-track.git
cd vision-track
pip install -r requirements.txt
streamlit run app.py
```

**Requirements**: Python 3.10+, webcam, well-lit environment

---

## Stack

| Layer | Library |
|---|---|
| Computer Vision | OpenCV 4.9, MediaPipe 0.10 |
| Numerics | NumPy 1.26, SciPy 1.13 |
| Data | Pandas 2.2 |
| UI | Streamlit 1.35 |
| Visualisation | Matplotlib 3.9 |

No external ML models. No cloud services. Fully offline.

---

## Session Output

```
data/sessions/
├── 2026-06-01_001.json       # full session record
├── 2026-06-01_002.json
├── metrics.csv               # append-only aggregate
└── reports/
    ├── 2026-06-01_001_report.txt
    └── 2026-06-01_002_report.txt
```

Logged per session: response latency (mean, std, p25/p75), blink frequency,
gaze deviation, per-trial correctness, quality subscores, estimated condition,
confidence score.

---

## Limitations

- Not intended for medical diagnosis or prescription generation
- Optotype sizes are approximate — not calibrated to screen DPI
- Viewing distance is estimated from face geometry, not measured directly
- Sensitive to lighting conditions and webcam quality
- Requires stable head positioning throughout the test
- Single-session estimates have low statistical power (4–20 trials)
- Does not assess: presbyopia, colour vision, contrast sensitivity, visual fields

See `docs/limitations.md` for a complete limitations analysis.

---

## Documentation

| Document | Description |
|---|---|
| `docs/methodology.md` | Estimation and scoring methodology |
| `docs/architecture.md` | Component design and data flow |
| `docs/calibration.md` | Calibration phase specification |
| `docs/confidence_scoring.md` | Confidence formula and component derivations |
| `docs/limitations.md` | Scope, constraints, and known issues |
| `docs/future_work.md` | Research directions and engineering backlog |

---

## Future Work

Active research directions include binocular estimation, depth-based distance
measurement, ML-based fatigue classification, astigmatism screening via
orientation-specific gratings, and clinical validation.
See `docs/future_work.md` for the full roadmap.

---

## Disclaimer

VisionTrack is an experimental research prototype. Results are preliminary
screening estimates with no clinical validity established. Always consult a
licensed optometrist or ophthalmologist for a comprehensive eye examination.
