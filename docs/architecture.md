# Architecture

This document describes how ThermoShield is structured: the source
package, the entry-point scripts, and the data flow from synthetic
frame generation through to the evaluation report.

## High-level data flow

    Synthetic frame generation
             |
             v
    Input validation (validate_frame)
             |
             v
    Optional median filter (median_filter)
             |
             v
    Optional background estimation (estimate_background)
             |
             v
    Threshold classification (classify_frame)
             |
             v
    Label (CLEAR / PERSON / THERMAL ANOMALY)

Each stage is an independent module in src/thermoshield/. The scripts
in scripts/ are thin entry points that compose these stages for
specific purposes: generating data, running tests, running the demo,
or running the evaluation harness.

## Package layout

    src/thermoshield/
        __init__.py           Public API re-exports
        configuration.py      Thresholds, frame geometry, DetectionConfig
        validation.py         validate_frame (input validation)
        detection.py          classify_frame, classify_frame_with_confidence
        filtering.py          median_filter
        background.py         estimate_background
        data_generation.py    generate_clear, generate_person, generate_anomaly, seed_rng
        visualization.py      save_heatmap

    scripts/
        generate_data.py         Batch generation of synthetic thermal frames
        demo_display.py          Interactive demo (heatmap + result banner)
        run_tests.py             Baseline detection tests (8)
        run_config_tests.py      DetectionConfig tests (7)
        run_filtering_tests.py   Median filter tests (8)
        run_background_tests.py  Background-aware tests (8)
        run_validation_tests.py  Input validation tests (15)
        run_generator_tests.py   Generator coherence tests (20)
        run_evaluation.py        Evaluation harness (4 configs x 300 frames)

## Module responsibilities

### configuration.py

Defines the five absolute thresholds (BODY_TEMP_MIN, COLD_SPOT_MIN,
COLD_SPOT_MAX, MIN_BODY_PIXELS, MIN_COLD_PIXELS) plus frame geometry
(FRAME_WIDTH=32, FRAME_HEIGHT=24, FRAME_SIZE=768). Also defines
DetectionConfig, a frozen dataclass that parameterises all of these
plus three additional fields added by Stage 4: median_filter (bool),
background_aware (bool), and three delta thresholds for
background-aware mode. DetectionConfig validates its own construction;
invalid combinations raise ValueError.

### validation.py

One function: validate_frame. Enforces that the input is a 1-D
numeric array of exactly 768 finite values. Called at the top of both
classify_frame and classify_frame_with_confidence, before any
filtering, background estimation, or threshold logic.

### detection.py

The classifier itself. Private helper _count_pixels does the counting
loop against the thresholds; classify_frame returns a label;
classify_frame_with_confidence returns (label, confidence score).
Both accept an optional DetectionConfig. Two modes:
- Absolute mode (default): counts against BODY_TEMP_MIN etc directly
- Background-aware mode: computes deltas relative to the per-frame
  median, then counts against body_delta_min etc.

### filtering.py

One function: median_filter(frame, size=3). Returns a new array of
the same length with each pixel replaced by the median of its 3x3
neighborhood. Edge padding replicates border values. Implementation
is a nested Python loop. No scipy dependency.

### background.py

One function: estimate_background(frame). Returns float median of
all 768 pixel values. Used by background-aware detection.

### data_generation.py

Four public functions: seed_rng, generate_clear, generate_person,
generate_anomaly. All three generators accept ambient=22.0 by default.
Body pixels are placed at absolute 33 C; cold pixels at
(ambient - COLD_DELTA) C. Body and cold regions are compact
rectangles, not scattered pixels.

### visualization.py

One function: save_heatmap(frame, path, dpi=100). Renders a frame as
a 32x24 image with matplotlib's inferno colormap. Used by demo_display.py.

## Dependency graph

Internal dependencies (import direction):

    configuration  <-  validation
    configuration  <-  filtering
    configuration  <-  detection
    configuration  <-  data_generation
    configuration  <-  visualization
    background     <-  detection
    filtering      <-  detection
    validation     <-  detection

External runtime dependencies: numpy, matplotlib. No scipy, no
scikit-learn, no torch or tensorflow. Minimal and appropriate for a
software simulation.

## Where the algorithm lives

A reader who wants to understand the classifier should read, in order:

1. configuration.py (the thresholds)
2. detection.py (the counting and decision logic)

That is the entire algorithm. Everything else is infrastructure.

## Testing structure

Six test suites, one per module (plus one for the generator). Each is
a standalone script that sys.path-inserts src/, imports the package,
and calls an assertion-based test runner. No pytest dependency. Scripts
exit 0 on success, non-zero on any failure. This is chosen deliberately
for reproducibility on the target environment (Python 3.9.6, macOS, no
virtualenv required).

## Evaluation flow

scripts/run_evaluation.py composes everything:

1. build_dataset() calls the generators to produce 300 labelled
   frames (5 ambients x 3 scenes x 20 replicates).
2. evaluate() calls classify_frame on each frame under a given
   DetectionConfig, timing each call.
3. compute_metrics() compares predictions against ground-truth labels
   to produce precision, recall, and F1 per class.
4. Results are printed and written to results/evaluation_report.md.

The harness is self-contained and has no dependency on the six test
suites. Conversely, each test suite is self-contained and does not
require the harness.

## Installation

setup.py declares a src-layout package with package_dir={"": "src"}.
Editable install with pip install -e . makes thermoshield importable
from any directory. The scripts in scripts/ also sys.path-insert src/
so they work without installation.
