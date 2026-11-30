"""Tests for the data generator (Stage 5, sub-steps 1 and 2).

Sub-step 1 (2d43907): compact regions instead of scattered pixels.
Sub-step 2: parameterised ambient temperature. Body stays at absolute
33 C; cold region tracks ambient at (ambient - 2) C.

Tests 1-12: coherence. Tests 13-20: parameterised ambient.

The generator should produce compact contiguous regions for body and
cold areas, not scattered individual pixels. Coherence is verified by
counting 4-connected components: a compact rectangle is 1 component,
scattered pixels would be ~N components where N is the pixel count.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from thermoshield import (
    classify_frame,
    seed_rng,
    generate_clear,
    generate_person,
    generate_anomaly,
    DetectionConfig,
    BODY_TEMP_MIN,
    COLD_SPOT_MIN,
    COLD_SPOT_MAX,
    MIN_BODY_PIXELS,
    MIN_COLD_PIXELS,
    FRAME_SIZE,
    FRAME_WIDTH,
    FRAME_HEIGHT,
)


def count_4conn_components(mask):
    """Count 4-connected components in a 2D boolean mask."""
    visited = np.zeros_like(mask, dtype=bool)
    count = 0
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not visited[y, x]:
                count += 1
                stack = [(y, x)]
                while stack:
                    cy, cx = stack.pop()
                    if visited[cy, cx]:
                        continue
                    visited[cy, cx] = True
                    for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                        ny, nx = cy+dy, cx+dx
                        if 0 <= ny < h and 0 <= nx < w:
                            if mask[ny, nx] and not visited[ny, nx]:
                                stack.append((ny, nx))
    return count


def largest_component_size(mask):
    """Return the size of the largest 4-connected component in a mask."""
    visited = np.zeros_like(mask, dtype=bool)
    largest = 0
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not visited[y, x]:
                stack = [(y, x)]
                size = 0
                while stack:
                    cy, cx = stack.pop()
                    if visited[cy, cx]:
                        continue
                    visited[cy, cx] = True
                    size += 1
                    for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                        ny, nx = cy+dy, cx+dx
                        if 0 <= ny < h and 0 <= nx < w:
                            if mask[ny, nx] and not visited[ny, nx]:
                                stack.append((ny, nx))
                if size > largest:
                    largest = size
    return largest


def body_mask(frame):
    return frame.reshape(FRAME_HEIGHT, FRAME_WIDTH) >= BODY_TEMP_MIN


def cold_mask(frame):
    grid = frame.reshape(FRAME_HEIGHT, FRAME_WIDTH)
    return (grid >= COLD_SPOT_MIN) & (grid <= COLD_SPOT_MAX)


results = []

# 1. generate_clear: no body pixels.
seed_rng(1)
clear = generate_clear()
results.append((
    "1. generate_clear: no body pixels",
    "PASS" if not body_mask(clear).any() else "FAIL",
))

# 2. generate_clear: length 768.
results.append((
    "2. generate_clear: length 768",
    "PASS" if clear.size == FRAME_SIZE else f"FAIL ({clear.size})",
))

# 3. generate_person: exactly 1 connected body component (20 seeds).
coherent = True
for s in range(20):
    seed_rng(s)
    n = count_4conn_components(body_mask(generate_person()))
    if n != 1:
        coherent = False
        break
results.append((
    "3. generate_person: body = 1 component (20 seeds)",
    "PASS" if coherent else f"FAIL (seed {s} had {n} components)",
))

# 4. generate_person: at least MIN_BODY_PIXELS body pixels (20 seeds).
ok = True
for s in range(20):
    seed_rng(s)
    if body_mask(generate_person()).sum() < MIN_BODY_PIXELS:
        ok = False
        break
results.append((
    "4. generate_person: >= MIN_BODY_PIXELS (20 seeds)",
    "PASS" if ok else "FAIL",
))

# 5. generate_anomaly: exactly 1 connected body component (20 seeds).
coherent = True
for s in range(20):
    seed_rng(s)
    n = count_4conn_components(body_mask(generate_anomaly()))
    if n != 1:
        coherent = False
        break
results.append((
    "5. generate_anomaly: body = 1 component (20 seeds)",
    "PASS" if coherent else f"FAIL (seed {s} had {n} components)",
))

# 6. generate_anomaly: largest cold component >= MIN_COLD_PIXELS (20 seeds).
ok = True
for s in range(20):
    seed_rng(s)
    if largest_component_size(cold_mask(generate_anomaly())) < MIN_COLD_PIXELS:
        ok = False
        break
results.append((
    "6. generate_anomaly: largest cold component >= MIN_COLD_PIXELS",
    "PASS" if ok else "FAIL",
))

# 7. Regression: old scattered style has many components.
np.random.seed(0)
scattered = np.full(FRAME_SIZE, 22.0)
for i in np.random.choice(FRAME_SIZE, 100, replace=False):
    scattered[i] = 33.0
n_components = count_4conn_components(body_mask(scattered))
results.append((
    "7. regression: scattered frame != 1 component",
    "PASS" if n_components > 5 else f"FAIL ({n_components} components)",
))

# 8. Determinism: same seed -> identical frame.
seed_rng(42); a = generate_person().copy()
seed_rng(42); b = generate_person().copy()
results.append((
    "8. same seed -> identical frame",
    "PASS" if np.array_equal(a, b) else "FAIL",
))

# 9. Different seeds -> different frames.
seed_rng(1); c1 = generate_person().copy()
seed_rng(2); c2 = generate_person().copy()
results.append((
    "9. different seeds -> different frames",
    "PASS" if not np.array_equal(c1, c2) else "FAIL",
))

# 10-12. classify() returns non-CLEAR for person/anomaly, CLEAR for clear.
# Note: person may be PERSON or THERMAL ANOMALY; ambient noise can push
# a few background pixels into the cold band. This is a known noise-vs-
# threshold sensitivity for Stage 6 evaluation, not a coherence issue.
def _classifications_all(fn, expected_not_clear, seeds=20):
    for s in range(seeds):
        seed_rng(s)
        label = classify_frame(fn())
        if expected_not_clear and label == "CLEAR":
            return f"FAIL (seed {s})"
        if not expected_not_clear and label != "CLEAR":
            return f"FAIL (seed {s}, label={label})"
    return "PASS"

results.append(("10. classify(generate_clear) == CLEAR (20 seeds)",
                _classifications_all(generate_clear, False)))
results.append(("11. classify(generate_person) != CLEAR (20 seeds)",
                _classifications_all(generate_person, True)))
results.append(("12. classify(generate_anomaly) != CLEAR (20 seeds)",
                _classifications_all(generate_anomaly, True)))

# 13-20. Parameterised ambient temperature (Stage 5, sub-step 2).

# 13. Default ambient is 22.0 (no behavioral change from previous version).
seed_rng(42); frame_default = generate_clear()
seed_rng(42); frame_explicit = generate_clear(ambient=22.0)
results.append((
    "13. default ambient is 22.0",
    "PASS" if np.array_equal(frame_default, frame_explicit) else "FAIL",
))

# 14. Body pixels stay at absolute 33 C when ambient=18 C.
seed_rng(1)
body_18 = generate_person(ambient=18.0)
px_18 = body_18[body_18 >= 31.0]
mean_body_18 = float(px_18.mean()) if len(px_18) > 0 else 0.0
results.append((
    "14. body at 33 C when ambient=18 C",
    "PASS" if 31.0 <= mean_body_18 <= 35.0 else f"FAIL (mean={mean_body_18:.2f})",
))

# 15. Body pixels stay at absolute 33 C when ambient=28 C.
seed_rng(1)
body_28 = generate_person(ambient=28.0)
px_28 = body_28[body_28 >= 31.0]
mean_body_28 = float(px_28.mean()) if len(px_28) > 0 else 0.0
results.append((
    "15. body at 33 C when ambient=28 C",
    "PASS" if 31.0 <= mean_body_28 <= 35.0 else f"FAIL (mean={mean_body_28:.2f})",
))

# 16. Anomaly cold region at ~16 C when ambient=18 C (delta of 2).
seed_rng(1)
anom_18 = generate_anomaly(ambient=18.0)
# At ambient 18 C, background is 18+-0.5, so pixels below 16 are almost
# certainly from the cold region (placed at 16+-0.8). Count them.
cold_count_18 = int(np.sum(anom_18 < 16.0))
results.append((
    "16. anomaly has cold pixels < 16 C when ambient=18 C",
    "PASS" if cold_count_18 >= 3 else f"FAIL (count={cold_count_18})",
))

# 17. At 26 C ambient: cold at 24 C is outside baseline's [15,21] band
#     but inside bg-aware delta range. Baseline=PERSON, bg=ANOMALY.
seed_rng(1)
anom_26 = generate_anomaly(ambient=26.0)
label_bl = classify_frame(anom_26)
label_bg = classify_frame(anom_26, config=DetectionConfig(background_aware=True))
results.append((
    "17. at 26 C: baseline=PERSON, bg-aware=ANOMALY",
    "PASS" if label_bl == "PERSON" and label_bg == "THERMAL ANOMALY"
    else f"FAIL (baseline={label_bl}, bg={label_bg})",
))

# 18. At 18 C ambient: both classifiers agree on THERMAL ANOMALY.
seed_rng(1)
anom_18b = generate_anomaly(ambient=18.0)
label_bl = classify_frame(anom_18b)
label_bg = classify_frame(anom_18b, config=DetectionConfig(background_aware=True))
results.append((
    "18. at 18 C: both classifiers = ANOMALY",
    "PASS" if label_bl == "THERMAL ANOMALY" and label_bg == "THERMAL ANOMALY"
    else f"FAIL (baseline={label_bl}, bg={label_bg})",
))

# 19. At 22 C default: baseline still detects anomaly (no regression).
seed_rng(1)
anom_22 = generate_anomaly()
results.append((
    "19. at 22 C: baseline = ANOMALY",
    "PASS" if classify_frame(anom_22) == "THERMAL ANOMALY" else "FAIL",
))

# 20. At 18 C ambient on a noise-free person frame: baseline misfires;
#     bg-aware = PERSON. With realistic noise (sigma=0.5), ~2% of the
#     background falls below 17 C, which exceeds MIN_COLD_PIXELS=8, so
#     bg-aware can also misfire — this is the threshold-vs-noise
#     sensitivity flagged in commit 2d43907 for Stage 6 evaluation.
person_18_clean = np.full(FRAME_SIZE, 18.0)
person_18_clean[:100] = 33.0
label_bl = classify_frame(person_18_clean)
label_bg = classify_frame(person_18_clean, config=DetectionConfig(background_aware=True))
results.append((
    "20. at 18 C, noise-free person: bg-aware = PERSON",
    "PASS" if label_bl == "THERMAL ANOMALY" and label_bg == "PERSON"
    else f"FAIL (baseline={label_bl}, bg={label_bg})",
))

print("=" * 72)
print("THERMOSHIELD - GENERATOR TESTS (Stage 5, sub-steps 1+2)")
print("=" * 72)
passed = 0
for name, status in results:
    print(f"{name:54} | {status}")
    if status == "PASS":
        passed += 1
print("=" * 72)
print(f"Passed: {passed} / {len(results)}")
print("=" * 72)
sys.exit(0 if passed == len(results) else 1)
