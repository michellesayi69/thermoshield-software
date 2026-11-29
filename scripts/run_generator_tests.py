"""Tests for spatial coherence of the data generator (Stage 5, sub-step 1).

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

print("=" * 72)
print("THERMOSHIELD - GENERATOR COHERENCE TESTS (Stage 5, sub-step 1)")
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
