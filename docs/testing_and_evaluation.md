# Testing and Evaluation

This document describes the test suite and the evaluation harness for
ThermoShield, reports the results of running both, and discusses
interpretation and limitations.

## Test suite inventory

66 automated tests across six suites. The original target environment was
Python 3.9.6 on macOS (numpy 2.0.2, matplotlib 3.9.4). All six suites also
pass in the automated Python 3.9, 3.11, and 3.12 CI matrix.

| Suite | File | Tests | What it covers |
|---|---|---|---|
| Baseline detection | scripts/run_tests.py | 8 | Empty / person / cold-spot scenarios with deterministic frames |
| Configurable thresholds | scripts/run_config_tests.py | 7 | Custom configs, validation, invalid inputs rejected |
| Median filter | scripts/run_filtering_tests.py | 8 | Isolated-noise removal, region preservation, false-positive fix |
| Background-aware | scripts/run_background_tests.py | 8 | Cross-ambient behaviour, delta thresholds, cold-room fix |
| Input validation | scripts/run_validation_tests.py | 15 | Type, shape, length, non-finite rejection |
| Generator coherence | scripts/run_generator_tests.py | 20 | Compact regions, parameterised ambient, classifier agreement |

Run all six in sequence:

    cd scripts
    python3 run_tests.py
    python3 run_config_tests.py
    python3 run_filtering_tests.py
    python3 run_background_tests.py
    python3 run_validation_tests.py
    python3 run_generator_tests.py

## Continuous integration

The package installation and all six automated test suites are run in
GitHub Actions on Python 3.9, 3.11, and 3.12. All three matrix jobs
passed in [workflow run #2](https://github.com/michellesayi69/thermoshield-software/actions/runs/46914478331).
This is software regression evidence only; it does not validate real
MLX90640 sensor performance.

## Evaluation methodology

The harness scripts/run_evaluation.py generates a labelled synthetic
dataset of 300 frames:

- 5 ambient temperatures: 18, 20, 22, 24, 26 C
- 3 scene types: CLEAR, PERSON, THERMAL ANOMALY
- 20 replicates per cell

Total: 5 x 3 x 20 = 300 frames. Seeds are deterministic per cell
(ambient*1000 + scene_index*100 + replicate), so the exact dataset is
fully reproducible.

Each frame is classified by four DetectionConfig variants:

| Config | Description | Compute cost |
|---|---|---|
| baseline | Default thresholds, no filter, no bg-awareness | Minimum |
| filter | Median filter then default thresholds | Medium |
| bg-aware | Delta thresholds relative to per-frame median background | Minimum |
| filter+bg | Median filter then delta thresholds | High |

Macro-averaged precision, recall and F1 are computed across the three
classes. Macro averaging treats all classes equally, so a classifier
that never predicts a rare class is penalised.

## Results

Run on 2026-11-30. Total wall clock: 20.76 s.

### Summary

| Config | Macro Precision | Macro Recall | Macro F1 | Mean frame (ms) |
|---|---|---|---|---|
| baseline | 0.667 | 0.667 | 0.663 | 0.274 |
| filter | 0.733 | 0.733 | 0.733 | 31.390 |
| bg-aware | 0.500 | 0.667 | 0.556 | 0.397 |
| **filter+bg** | **0.990** | **0.990** | **0.990** | 36.394 |

### Per-class metrics (filter+bg)

| Class | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| CLEAR | 1.000 | 1.000 | 1.000 | 100 | 0 | 0 |
| PERSON | 0.971 | 1.000 | 0.985 | 100 | 3 | 0 |
| THERMAL ANOMALY | 1.000 | 0.970 | 0.985 | 97 | 0 | 3 |

### Confusion matrix (filter+bg)

| True \\ Pred | CLEAR | PERSON | THERMAL ANOMALY |
|---|---|---|---|
| CLEAR | 100 | 0 | 0 |
| PERSON | 0 | 100 | 0 |
| THERMAL ANOMALY | 0 | 3 | 97 |

Three misclassifications out of 300, all anomaly->person. Every CLEAR
and PERSON frame is classified correctly.

## Interpretation

### The headline result

Filtering plus background-aware detection achieves 0.990 macro F1 on
the 300-frame synthetic dataset. Three errors in 300, all explainable
(see below). This is the pipeline that works.

### The median filter is the single biggest improvement

Filter alone reaches 0.733 F1 (from 0.663 baseline), a gain of +0.070
for roughly 115x the compute cost. Filtering removes isolated noise
pixels that were pushing background temperatures across the cold-band
boundary — the exact threshold-vs-noise sensitivity flagged when the
parameterised generator was introduced.

### Background-aware alone is worse than baseline

This contradicts the intuition that motivated its implementation and
is worth understanding rather than hiding.

Background-aware detection reaches only 0.556 F1 — lower than baseline.
The reason is a subtle boundary interaction:

- At 22 C ambient, bg-aware is calibrated to reproduce baseline exactly.
- At the edges of the range (18 C and 26 C), bg-aware does what it was
  designed for: it correctly detects anomalies the baseline misses.
- At intermediate ambients (24 C, 26 C), noise on the background
  (sigma = 0.5 C) pushes about 2 percent of background pixels inside
  the cold-delta band, producing false positives the baseline avoids
  because its absolute cold band is entirely outside the noisy
  background.

In other words: baseline's absolute thresholds happen to be well-suited
to the middle of the ambient range and only fail at the edges.
Bg-aware fixes the edges but introduces a noise sensitivity in the
middle. Without filtering, the two are roughly matched — the gain at
the edges is cancelled by new errors in the middle.

### The filter unlocks the bg-aware gain

Combined, the filter eliminates the noise-induced false positives that
bg-aware alone suffers from, and bg-aware then delivers the anomaly
detection at extreme ambients that baseline misses. The combination is
dramatically better than either alone. Neither component alone
accomplishes what the two together accomplish.

### The remaining three errors are explainable

All three errors are anomaly frames classified as PERSON. The generator
places cold regions ranging from 10 to 30 pixels in size. After the
3x3 median filter, a 10-pixel cold region can shrink below
MIN_COLD_PIXELS = 8 and the anomaly goes undetected. This is the exact
trade-off that filtering makes: it removes isolated noise at the cost
of shrinking the smallest real features. A future version could lower
MIN_COLD_PIXELS when filtering is enabled, at the cost of slightly more
false positives.

## Performance

| Config | Frame time (ms) | Theoretical max FPS |
|---|---|---|
| baseline | 0.274 | 3650 |
| filter | 31.39 | 32 |
| bg-aware | 0.397 | 2520 |
| filter+bg | 36.39 | 27 |

The median filter is implemented as a nested Python loop over the
768-pixel grid. At 31 ms per frame it is roughly 100x the cost of
baseline. On the recorded 2015 MacBook Air environment this is acceptable
for an offline simulation.

These Python timings must not be extrapolated to the ESP32-S3. This
repository contains no embedded C++ implementation of the detector, and
its runtime on the target microcontroller is therefore unknown. A port
and direct board profiling would be required before making any
real-time or power-efficiency claim.

A vectorised median filter (for example, numpy sliding-window operations,
or a running-median algorithm in an embedded implementation) could improve
performance, but that optimisation has not been implemented or measured
in this version.

## Limitations of this evaluation

- Synthetic data. All 300 frames are synthetic. Real MLX90640 recordings
  would exhibit fixed-pattern noise, calibration drift, emissivity
  variation, and non-Gaussian ambient distributions. Precision and
  recall on real data would be lower than the numbers above.
- Narrow ambient range. 18 to 26 C covers indoor room temperature only.
  Outdoor or industrial scenarios would stress the classifier beyond
  the range tested here.
- Compact rectangular regions. Real thermal signatures are not perfect
  rectangles. Performance on real body contours depends on how much the
  real shape differs from the generator's model.
- Balanced dataset. Each class has exactly 100 frames. In real use,
  CLEAR frames would dominate heavily, and precision on PERSON and
  THERMAL ANOMALY would depend on the prior probability.
- 0.990 F1 is suspiciously high. A perfect pipeline with only three
  explainable errors on perfectly clean synthetic data is not evidence
  of real-world readiness. It is evidence that the classifier pipeline
  is internally consistent and the data model is coherent.
- Single-ambient calibration. The delta thresholds were calibrated at
  22 C. They are not tuned per ambient. A more principled calibration
  would fit them to the actual distribution of scenes.

## What this evaluation supports in a portfolio context

The strongest, most defensible claims this evaluation supports:

1. The classifier pipeline is internally consistent: 0.990 macro F1 on
   synthetic data with only explainable errors.
2. The median filter provides measurable improvement (0.663 to 0.733 F1
   alone; 0.556 to 0.990 with bg-aware).
3. Background-aware detection is needed at extreme ambients but
   insufficient alone due to noise sensitivity — a real, subtle
   finding that emerged from measurement rather than design.
4. The compute cost of filtering is a known, documented limitation with
   a clear future optimisation path.

## Reproducing

    cd ~/Desktop/ThermoShield_Software
    python3 scripts/run_evaluation.py

Expected runtime: 20-25 seconds on a 2015 MacBook Air. Writes
results/evaluation_report.md with the same numbers above (deterministic
given the fixed seeds).
