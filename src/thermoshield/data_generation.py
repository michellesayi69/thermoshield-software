"""Synthetic thermal frame generation.

All frames are synthetic — they are NOT real MLX90640 sensor data. The
generator is deterministic when seeded and exists only to provide
controlled inputs for testing the detection algorithm and producing
demo images. See README, Limitations.

Stage 5, sub-step 1: body and cold regions are now placed as
spatially coherent rectangular blocks rather than as scattered
individual pixels. This matches (a) the compact test frames in
scripts/run_tests.py, and (b) what a real MLX90640 would observe — a
person's thermal signature is a contiguous warm region, not a uniform
scatter of hot pixels.

The previous scattered-pixel generator had a real consequence: the
3x3 median filter (Stage 4, sub-step 2) removes isolated noise
pixels, so filtered detection on the generated data was operating on
a scene with no coherent features. Coherent placement closes that
inconsistency.

Stage 5, sub-step 2: all three public generate functions accept an
ambient temperature parameter (default 22.0 C). Body regions remain
at an absolute 33 C (human skin temperature is thermoregulated);
cold regions are placed at (ambient - COLD_DELTA), modelling an
object cooler than its surroundings rather than an object at a fixed
absolute cold temperature. The default call signature is unchanged.
"""

import numpy as np

from .configuration import FRAME_SIZE, FRAME_WIDTH, FRAME_HEIGHT

__all__ = [
    "generate_clear",
    "generate_person",
    "generate_anomaly",
    "seed_rng",
]

DEFAULT_SEED = 42

AMBIENT_MEAN = 22.0
AMBIENT_STD = 0.5
BODY_MEAN = 33.0
BODY_STD = 0.8
COLD_DELTA = 2.0  # cold region is placed at (ambient - COLD_DELTA) C
COLD_STD = 0.8

BODY_PIXELS_RANGE = (80, 120)
COLD_PIXELS_RANGE = (10, 30)


def seed_rng(seed=DEFAULT_SEED):
    """Seed the global numpy RNG so generated frames are reproducible."""
    np.random.seed(seed)


def _place_compact_region(frame, pixel_count, center_temp, std):
    """Place a compact rectangular region of pixels in the frame.

    The rectangle is sized to be as square as possible while covering
    at least pixel_count cells, and is placed at a uniformly random
    valid position within the (FRAME_HEIGHT, FRAME_WIDTH) grid. Cells
    within the rectangle are set to samples from N(center_temp, std).

    Args:
        frame: 1-D numpy array of length FRAME_SIZE (modified in place)
        pixel_count: target number of pixels in the region (>= 1)
        center_temp: mean temperature of the region (Celsius)
        std: standard deviation of the region (Celsius)

    Returns:
        The modified frame (same object as input).
    """
    if pixel_count <= 0:
        return frame

    h = max(1, int(np.ceil(np.sqrt(pixel_count))))
    h = min(h, FRAME_HEIGHT)
    w = max(1, int(np.ceil(pixel_count / h)))
    w = min(w, FRAME_WIDTH)
    # If clamping reduced the area below pixel_count, expand:
    while h * w < pixel_count:
        if w < FRAME_WIDTH:
            w += 1
        elif h < FRAME_HEIGHT:
            h += 1
        else:
            break  # cannot fit (should not occur for our sizes)

    top = np.random.randint(0, FRAME_HEIGHT - h + 1)
    left = np.random.randint(0, FRAME_WIDTH - w + 1)

    grid = frame.reshape(FRAME_HEIGHT, FRAME_WIDTH)
    grid[top:top + h, left:left + w] = np.random.normal(
        center_temp, std, (h, w)
    )
    return frame


def generate_clear(ambient=AMBIENT_MEAN):
    """Synthetic empty scene: all pixels near ambient (default 22 C)."""
    return np.random.normal(ambient, AMBIENT_STD, FRAME_SIZE)


def generate_person(ambient=AMBIENT_MEAN):
    """Synthetic scene: ambient background plus a compact warm 'body' region.

    Body pixels are placed at BODY_MEAN (33 C) regardless of ambient,
    since human skin temperature is thermoregulated and does not
    track room temperature.
    """
    frame = generate_clear(ambient=ambient)
    body_size = np.random.randint(*BODY_PIXELS_RANGE)
    return _place_compact_region(frame, body_size, BODY_MEAN, BODY_STD)


def generate_anomaly(ambient=AMBIENT_MEAN):
    """Synthetic scene: person-like frame plus a compact cold region.

    The cold region is placed at (ambient - COLD_DELTA) C, modelling
    an object cooler than its surroundings. It is placed at an
    independent random position, so it may overlap the body region
    (cold object inside a person's thermal footprint) or be adjacent
    (cold object at side). Both are valid scene configurations the
    classifier must handle.

    At the default ambient of 22 C, the cold region is at ~20 C —
    identical to the previous absolute-temperature behaviour.
    """
    frame = generate_person(ambient=ambient)
    cold_size = np.random.randint(*COLD_PIXELS_RANGE)
    return _place_compact_region(frame, cold_size, ambient - COLD_DELTA, COLD_STD)
