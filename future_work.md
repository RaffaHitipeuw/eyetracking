# VisionTrack – Future Work

This document outlines research directions and engineering improvements
that would extend VisionTrack from a proof-of-concept screening tool
toward a more robust preliminary assessment system.

---

## 1. Binocular Vision Estimation

**Current state**: Left/right eyes are tested independently using monocular
optotypes. The system does not model binocular interaction.

**Proposed extension**:
- Implement vergence tracking from bilateral iris convergence estimates.
- Detect anisometropia (significant inter-eye refractive difference) by
  comparing per-eye threshold estimates from the adaptive staircase.
- Model binocular summation: binocular acuity typically exceeds monocular
  acuity by 0.05–0.10 logMAR units.

**Research dependency**: Requires validation against clinical binocular
refraction data; existing vergence proxy in `core/gaze_estimator.py` provides
a starting point.

---

## 2. Depth Estimation for Standardised Distance

**Current state**: Viewing distance is approximated from face bounding box
size — a noisy proxy that varies with face geometry and camera angle.

**Proposed extension**:
- Integrate a monocular depth estimation model (e.g. MiDaS, Depth Anything)
  to produce a metric distance estimate.
- Use the measured distance to dynamically rescale optotype pixel size to
  achieve true angular subtense targets (e.g. 5 arcmin for 20/20 equivalent).
- Alternatively: require user to measure and enter their screen size and
  sitting distance for manual calibration (simpler, no ML dependency).

---

## 3. ML-Based Fatigue Classification

**Current state**: `core/fatigue_detector.py` uses threshold-based heuristics
(blink rate, RT drift, tracking drop, gaze deviation) with a 2-of-4 voting rule.

**Proposed extension**:
- Train a binary classifier (e.g. lightweight LSTM or gradient-boosted tree)
  on time-series of the four fatigue signals.
- Collect labelled data via participant self-report during longer screening
  sessions ("rate your current eye strain 1–5").
- Target metrics: precision ≥ 0.75, recall ≥ 0.70 at 5-minute resolution.

---

## 4. Astigmatism Screening

**Current state**: Astigmatism is flagged heuristically based on response
consistency across blur levels — a very weak signal.

**Proposed extension**:
- Implement orientation-specific optotype testing: present radial grating
  patches at 8 orientations (0°, 22.5°, 45°, …, 157.5°).
- Record contrast threshold at each orientation; asymmetric threshold
  elevation across orientations is a proxy for astigmatic axis and magnitude.
- Validate against clinical Jackson cross-cylinder measurements.

---

## 5. Mobile Optimisation

**Current state**: The system runs in a Streamlit desktop browser tab.
Camera frame latency and UI rerender cycles limit effective frame rate.

**Proposed extension**:
- Port the MediaPipe pipeline to a native mobile app (iOS/Android) using
  MediaPipe Tasks API, eliminating browser-level overhead.
- Use device-native camera API for 60 fps capture.
- Render optotypes using platform-native graphics (Metal/Vulkan) for
  pixel-accurate size control tied to measured screen DPI.

---

## 6. Longitudinal Tracking

**Current state**: Sessions are logged independently to JSON/CSV with no
inter-session analysis.

**Proposed extension**:
- Assign persistent anonymous user IDs.
- Track threshold estimate over time: detect progression of myopia
  (increasing estimated sphere across sessions).
- Implement change-point detection on the metrics.csv time series.
- Add a session comparison view to the Streamlit UI.

---

## 7. Clinical Validation Study

**Current state**: The estimation engine is rule-based with parameters
derived from published Snellen chart equivalents. It has not been
validated against clinical refraction data.

**Proposed extension**:
- Recruit N ≥ 100 participants across refractive error range −6D to +3D.
- Collect VisionTrack estimates and compare to gold-standard subjective
  refraction (by licensed optometrist).
- Report: Pearson r, Bland-Altman limits of agreement, sensitivity and
  specificity for myopia detection at −0.50D threshold.
- Use results to recalibrate the size→sphere lookup table and blur
  threshold correction factor.

---

## 8. Colour Vision Screening Extension

**Current state**: Not implemented.

**Proposed extension**:
- Present Ishihara-style pseudoisochromatic plates rendered in software.
- Use webcam response capture (keyboard or on-screen) for number/pattern
  identification.
- Classify: normal / red-green deficiency (deutan / protan) / blue-yellow
  deficiency (tritan).
- Limitation: monitor colour calibration is a hard prerequisite; not
  feasible without sRGB-calibrated display.

---

## Engineering Backlog

| Priority | Item |
|---|---|
| High | Replace `@st.cache_resource` camera with proper lifecycle management |
| High | Add per-session export button (PDF report download) |
| Medium | CI/CD pipeline for regression testing on synthetic response sequences |
| Medium | Dockerise the application for reproducible deployment |
| Low | Replace rule-based estimator with a trained ordinal regression model |
| Low | Internationalisation (optotype localisation for non-Latin scripts) |
