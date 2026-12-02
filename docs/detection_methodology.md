# Detection Methodology

This document describes how the classifier works: the rules, the
arithmetic, the edge cases, and the design decisions behind each.

## Baseline: the absolute threshold classifier

The classifier assigns one of three labels to a frame based on two
integer counts:

    body_pixels = count of pixels with temperature >= BODY_TEMP_MIN
    cold_pixels = count of pixels with temperature in [COLD_SPOT_MIN, COLD_SPOT_MAX]

The decision tree:

    if body_pixels >= MIN_BODY_PIXELS and cold_pixels >= MIN_COLD_PIXELS:
        THERMAL ANOMALY
    elif body_pixels >= MIN_BODY_PIXELS:
        PERSON
    else:
        CLEAR

The five thresholds (from configuration.py):

| Constant | Value | Meaning |
|---|---|---|
| BODY_TEMP_MIN | 28.0 C | Minimum for a pixel to count as "body" |
| COLD_SPOT_MIN | 15.0 C | Lower bound of the "cold" band |
| COLD_SPOT_MAX | 21.0 C | Upper bound of the "cold" band |
| MIN_BODY_PIXELS | 50 | Minimum body-pixel count for "person present" |
| MIN_COLD_PIXELS | 8 | Minimum cold-pixel count for "anomaly" |

Values are chosen for indoor scenes around 22 C. At 22 C, human skin
(~33 C) is 11 C above ambient; cold objects (metal canteen, cold drink
can) are 5-10 C below ambient. The body threshold (28 C) is set at
6 C above ambient; the cold band [15, 21] C is set below ambient.

## Configurable thresholds (DetectionConfig)

The five constants above are the default field values of
DetectionConfig:

    DetectionConfig(
        body_temp_min=28.0,
        cold_spot_min=15.0,
        cold_spot_max=21.0,
        min_body_pixels=50,
        min_cold_pixels=8,
        median_filter=False,
        background_aware=False,
        body_delta_min=6.0,
        cold_delta_max=-1.0,
        cold_delta_min=-7.0,
    )

Passing a custom DetectionConfig to classify_frame lets you compare
threshold strategies side-by-side without editing the algorithm. The
default DetectionConfig() is byte-identical in behaviour to the
baseline fixed-threshold classifier.

## Median filter mode

Setting median_filter=True causes the classifier to filter the frame
through a 3x3 median filter before counting.

Why median and not mean: a mean filter blurs isolated extremes into
neighbours, spreading the very noise it was meant to remove. A median
filter replaces each pixel with the median of its 9-pixel neighborhood.
An isolated hot or cold pixel surrounded by ambient pixels is discarded
entirely; a contiguous region of hot pixels is preserved (its interior
stays hot; only the border softens by one pixel).

Cost: at 768 pixels the nested-Python median filter is ~31 ms per
frame. That is ~100x baseline (0.27 ms). A numpy sliding_window_view
implementation would give identical output significantly faster. The
current implementation prioritises readability and correct behaviour
over speed.

## Background-aware mode

Setting background_aware=True causes the classifier to compute a
per-frame background estimate and apply delta thresholds instead of
absolute thresholds.

Background estimate: median of all 768 pixel values. With typical
body regions of 80-120 pixels (10-15% of frame), the median sits in
the background rather than being pulled toward body temperature.

Delta thresholds (defaults):

    body_delta_min  = 6.0    # pixel >= background + 6 C to count as body
    cold_delta_max  = -1.0   # pixel <= background - 1 C to count as cold (upper bound)
    cold_delta_min  = -7.0   # pixel >= background - 7 C to count as cold (lower bound)

At 22 C ambient, these reproduce the absolute baseline exactly:
22 + 6 = 28 (BODY_TEMP_MIN), 22 - 1 = 21 (COLD_SPOT_MAX),
22 - 7 = 15 (COLD_SPOT_MIN).

At 18 C ambient, the deltas give: 18 + 6 = 24, 18 - 1 = 17,
18 - 7 = 11. The 18 C background sits above the 17 C upper cold-delta
limit, so it is not counted as cold. The baseline's absolute cold band
[15, 21] C, by contrast, would count the 18 C background as cold.
That is the failure mode background-aware detection is designed to fix.

## The confidence formula (and its quirks)

classify_frame_with_confidence returns (label, confidence) where
confidence is a 0-100 heuristic score, not a calibrated probability.
The formula:

    THERMAL ANOMALY:  min(100, 70 + (cold_pixels - MIN_COLD_PIXELS) * 2)
    PERSON:           min(100, 70 + (body_pixels - MIN_BODY_PIXELS))
    CLEAR:            100

The CLEAR confidence of 100 is worth flagging: CLEAR is returned when
neither count exceeds its minimum, but the formula does not care how
far below the minimum the counts were. A frame with 49 body pixels
and 0 cold pixels gets the same 100% confidence as a frame with
0 body pixels. Both are correct (both frames ARE clear), but the
confidence value does not distinguish between "just barely below
threshold" and "nowhere near threshold."

This is documented but not fixed. It is a known limitation. Fixing it
requires deciding what "confidence" means for CLEAR, which is a design
question about the intended user experience rather than an algorithmic
problem.

## Edge cases handled explicitly

- Empty frame / wrong length: validate_frame rejects with ValueError
- None input: rejected with TypeError
- Non-numeric elements: rejected with TypeError from numpy conversion
- 2-D arrays: rejected with ValueError
- NaN or inf pixels: rejected with ValueError naming the offending index
- Invalid config: DetectionConfig validates at construction
  (cold_min >= cold_max, etc.)

## What is deliberately not done

- No trained model, no neural network, no ML. The classifier is a
  pure rule-based system.
- No temporal tracking across frames. Each frame is classified
  independently. A stateful variant was designed and rejected (see
  README "Design decisions").
- No calibration per sensor. The thresholds are chosen for typical
  indoor scenes but are not fitted to any specific MLX90640 unit.
- No object recognition. The classifier returns a label describing a
  thermal pattern, not an object identity. THERMAL ANOMALY can be
  caused by a cold drink can, a metal canteen, an ice cube, or any
  other object cooler than its surroundings.

## Reproducing the algorithm

Everything described in this document is visible in two files:

- src/thermoshield/configuration.py (thresholds and config dataclass)
- src/thermoshield/detection.py (counting and decision logic)

There is no hidden state, no learned weights, no configuration file
read at import. Running the test suite confirms the behaviour
described here.
