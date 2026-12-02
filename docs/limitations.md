# Limitations

This document consolidates the limitations of the current ThermoShield
implementation in one place. Some of these also appear in the README
and in docs/testing_and_evaluation.md; this file is the authoritative
list.

## Data

**All data is synthetic.** Every frame the classifier has ever been
tested on comes from the deterministic random generators in
src/thermoshield/data_generation.py. No real MLX90640 recordings are
in the repository.

Real thermal camera data would exhibit:

- Fixed-pattern noise: some pixels have slightly different calibration
  than their neighbours, producing a stable but non-uniform baseline.
- Calibration drift: pixel readings drift over time and temperature.
  The MLX90640 has an internal temperature sensor and requires
  re-calibration for accurate absolute readings.
- Emissivity variation: different surfaces emit thermal radiation at
  different efficiencies. A metal object reflects more than it emits,
  making its apparent thermal signature context-dependent.
- Non-Gaussian ambient distributions: real rooms have cold walls, warm
  windows, warm ceiling lights. The generator models a uniform Gaussian
  background.

The 0.990 macro F1 reported in docs/testing_and_evaluation.md is
measured on synthetic data. Real-world precision and recall on actual
sensor data would be lower. How much lower depends on which of the
above effects dominates in a given deployment.

## Hardware

**No hardware integration.** The repository contains no ESP32
firmware, no MLX90640 driver, no OLED driver, no wireless stack. The
original concept was a wearable device; this repository is the software
classifier that would run on such a device, tested against synthetic
data, not deployed to hardware.

## Machine learning

**No trained model.** The classifier is a rule-based system with five
thresholds. There is no neural network or trained classifier, and no real-world
dataset or accuracy figure based on real sensor data. The repository
does include synthetic frames for controlled testing and evaluation. Claims in the original
README (removed in commit 723cc2b) about "AI-powered" or "trained AI
classifier" were aspirational and inaccurate. The current README does
not contain such claims.

## Ambient range

**Evaluated only in 18-26 C.** The evaluation harness generates scenes
at 18, 20, 22, 24, and 26 C. Outside this range, the classifier's
behaviour is untested. Industrial or outdoor scenes might be
significantly hotter or colder than the calibration range.

At very cold ambient (< 15 C), the absolute baseline's cold band
[15, 21] C would sit above the ambient and classify the entire
background as a cold spot. Background-aware detection would help here,
but only if the body-region rule (pixel >= ambient + 6 C) also holds.

At very warm ambient (> 30 C), the baseline's body threshold (28 C)
would sit below the ambient and classify the entire background as a
body region. Again, background-aware detection would help.

## Spatial realism

**Regions are rectangular blocks.** The generator places body and cold
regions as compact rectangles (Stage 5). Real thermal signatures of
human beings are roughly ellipsoidal — a torso, head, and limbs do not
have straight edges. Real cold objects are more varied still.

Rectangular regions are a simplification that preserves the key
property being tested (spatial coherence) without modelling the full
shape distribution. Performance on real contours depends on how
different those contours are from rectangles, which is not measured
here.

## Compute cost

**The median filter is ~100x slower than baseline.** At 31 ms per
frame on a 2015 MacBook Air, the median filter uses roughly 100x the
compute of the baseline classifier (0.27 ms). On an ESP32-S3 at
240 MHz, filtering would be significantly slower than the baseline,
probably not real-time for continuous video.

The median filter is implemented as a nested Python loop for
readability. A vectorised version using numpy's sliding_window_view
would produce identical output ~50x faster. This is a documented
optimisation opportunity, not a fundamental design choice.

## Threshold-vs-noise sensitivity

**At intermediate ambient temperatures, background noise can push
pixels into the cold band.** With sigma = 0.5 C ambient noise and the
baseline's absolute cold band [15, 21] C, a 22 C background has about
2% of pixels below 21 C due to noise alone. For 768-pixel frames, 2%
is ~15 pixels — more than MIN_COLD_PIXELS = 8. This can cause false
anomalies on person-only frames.

The median filter removes most of these isolated noise pixels, which
is why filter+bg achieves 0.99 F1 while bg-aware alone (no filter)
achieves only 0.556. This is a real measured result, not a theoretical
concern.

## Background-aware alone is insufficient

**Background-aware detection without the median filter performs
worse than the baseline on the current dataset.** This is a surprising
result: bg-aware alone reaches 0.556 F1, while baseline reaches 0.663.
The reason is that bg-aware fixes the edges of the ambient range but
introduces new noise-induced false positives in the middle. Only when
combined with the median filter does the improvement materialize.

This is an honest finding that emerged from measurement. It is
documented as a real result rather than hidden or rationalised.

## Small cold regions after filtering

**The filter shrinks small cold regions.** A cold region of 10-15
pixels, after passing through a 3x3 median filter, has its border
pixels softened toward ambient temperature. A 10-pixel cold region
may have only 6-7 pixels still in the cold band — below
MIN_COLD_PIXELS = 8. The anomaly goes undetected.

This is the source of all three errors in the filter+bg evaluation
(3 anomaly frames out of 300 classified as PERSON). It is the exact
trade-off that filtering makes: it removes isolated noise at the cost
of shrinking the smallest real features.

A future version could lower MIN_COLD_PIXELS when filtering is
enabled, at the cost of slightly more false positives. Not done in the
current version.

## No calibration

**The thresholds are not calibrated to a specific sensor.** MLX90640
units have factory calibration but also exhibit unit-to-unit variation.
The thresholds in this project are chosen for typical indoor scenes
and validated on synthetic data, not fitted to a specific physical
camera.

Real deployment would require measuring the actual noise characteristics
of the specific sensor, tuning thresholds to the target ambient range,
and possibly using the sensor's internal temperature reading as a
background reference instead of the median of the frame.

## Known code-level quirks

**CLEAR confidence is always 100.** In classify_frame_with_confidence,
the CLEAR case returns confidence = 100 regardless of how close the
frame was to triggering a person or anomaly label. This is documented
in docs/detection_methodology.md and is a candidate for future
improvement.

**No temporal tracking.** Each frame is classified independently. A
stateful variant was designed and rejected during Stage 4 analysis:
the per-frame median background estimate is stable enough (standard
error < 0.03 C for 768 pixels) that cross-frame smoothing adds no
measurable benefit in this simulation context.

## Summary

The classifier demonstrates a working, measurable, explainable
thermal-anomaly detection pipeline on synthetic data. It does NOT
demonstrate:

- Real-world detection accuracy
- Hardware deployment readiness
- Robustness to real sensor noise, drift, or emissivity effects
- Performance outside the 18-26 C ambient range
- State-of-the-art accuracy compared to a trained ML model

What it DOES demonstrate:

- A clean, inspectable algorithm that a reviewer can read end-to-end
- A tested software implementation (66 tests across 6 suites)
- A quantitatively-measured improvement over the baseline
  (0.663 baseline -> 0.990 filter+bg on 300 frames)
- Honest documentation of where the approach fails and why

That is the appropriate scope for a software-simulation portfolio
project.
