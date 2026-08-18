"""
generate_sem_dataset_v3.py

Standalone SEM synthetic dataset generator.

IMPORTANT:
- The original DRAM pattern generator is embedded below as
  create_base_image(), based directly on the attached base generator.
- The user's current gen2.py is NOT imported/executed, so its old
  broken SEM-pair code cannot run.
- The base pattern geometry is kept intact.
- The new code adds independent SEM/acquisition/distortion noise.
- Three difficulty levels (Easy / Medium / High).
- The number of pairs PER LEVEL is supplied to image_generation().
- Output:
      data/
          reference/
          search/
          metadata.json
          ground_truth.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# ============================================================
# ORIGINAL BASE IMAGE
# ============================================================

def create_base_image():
    """
    Create the clean 1000x1000 DRAM search image.

    This is the pattern-generation portion of the attached
    generator, kept separate from the new SEM dataset code.
    """

    SEED = 1234
    rng = np.random.default_rng(SEED)

    W = 1000
    H = 1000

    # ============================================================
    # BASE INTENSITIES
    # ============================================================

    # Overall grey plate
    OUTSIDE_BG = 92

    # Light graph-paper lines
    GRAPH_LINE_VAL = 118
    GRAPH_LINE_WIDTH = 1

    GRAPH_GRID_X = 32
    GRAPH_GRID_Y = 32

    # Grainy black squares
    BLOCK_BG = 22

    # Bright internal lines
    LINE_VAL = 195

    # Bright contact circles
    CIRCLE_VAL = 238


    # ============================================================
    # EXPOSURE
    # ============================================================

    EXPOSURE = 1.15


    # ============================================================
    # GRAIN
    # ============================================================

    # Background grain
    OUTSIDE_GRAIN = 6.0

    # Grain inside black squares
    BLOCK_GRAIN = 7.0

    # Grain on bright lines
    LINE_GRAIN = 9.0

    # Grain on circles
    CIRCLE_GRAIN = 2.5

    # Overall grain
    #
    # Previous = 3.0
    # New = 3.45
    #
    # This is approximately 15% stronger.
    GLOBAL_GRAIN = 3.45


    # ============================================================
    # LARGE SQUARE LAYOUT
    # ============================================================

    ROWS = 4
    COLS = 4

    STREET = 28
    MARGIN = 22


    usable_w = (
        W
        - 2 * MARGIN
        - (COLS - 1) * STREET
    )

    usable_h = (
        H
        - 2 * MARGIN
        - (ROWS - 1) * STREET
    )


    # Large blocks are square
    BLOCK_SIZE = min(
        usable_w // COLS,
        usable_h // ROWS
    )


    # ============================================================
    # NOMINAL VERTICAL PITCH PER SQUARE
    #
    # Horizontal pitch is always 1.35 × vertical pitch.
    # ============================================================

    VERTICAL_PITCHES = [
        [18, 13, 21, 16],
        [16, 20, 12, 18],
        [21, 14, 17, 12],
        [15, 19, 13, 17],
    ]


    # ============================================================
    # LINE DENSITY
    #
    # Smaller value = more frequent lines.
    # ============================================================

    LINE_DENSITY_FACTOR = 0.72


    # ============================================================
    # SPACING VARIATION BETWEEN SQUARES
    #
    # IMPORTANT:
    #
    # There is NO line-by-line random spacing.
    #
    # Each square gets ONE spacing multiplier.
    #
    # Therefore:
    #
    # Square A:
    #     |----|----|----|----|
    #
    # Square B:
    #     |-----|-----|-----|-----|
    #
    # Square C:
    #     |---|---|---|---|
    #
    # Within each square the spacing is perfectly regular.
    # ============================================================

    SQUARE_SPACING_VARIATION = 0.08


    # ============================================================
    # CIRCLE RENDERING
    #
    # Supersampling prevents circles becoming "+" shapes.
    # ============================================================

    CIRCLE_SCALE = 4


    # ============================================================
    # STEP 1
    # GREY BACKGROUND
    # ============================================================

    search = np.full(
        (H, W),
        OUTSIDE_BG,
        dtype=np.float32
    )


    # ============================================================
    # BACKGROUND GRAIN
    # ============================================================

    search += rng.normal(
        0,
        OUTSIDE_GRAIN,
        (H, W)
    ).astype(np.float32)


    # ============================================================
    # STEP 2
    # LIGHT GRAPH PAPER
    # ============================================================

    graph_mask = np.zeros(
        (H, W),
        dtype=np.float32
    )


    # Vertical graph lines
    for x in range(
        0,
        W,
        GRAPH_GRID_X
    ):

        graph_mask[
            :,
            x:x + GRAPH_LINE_WIDTH
        ] = 1.0


    # Horizontal graph lines
    for y in range(
        0,
        H,
        GRAPH_GRID_Y
    ):

        graph_mask[
            y:y + GRAPH_LINE_WIDTH,
            :
        ] = 1.0


    # Slight softening
    graph_img = Image.fromarray(
        (
            graph_mask * 255
        ).astype(np.uint8)
    )

    graph_img = graph_img.filter(
        ImageFilter.GaussianBlur(
            radius=0.25
        )
    )

    graph_mask = (
        np.asarray(
            graph_img,
            dtype=np.float32
        )
        / 255.0
    )


    # Apply light graph paper
    search += (
        graph_mask
        * (
            GRAPH_LINE_VAL
            - OUTSIDE_BG
        )
    )


    # ============================================================
    # STEP 3
    # DEFINE LARGE SQUARES
    # ============================================================

    blocks = []


    for row in range(ROWS):

        for col in range(COLS):

            x = (
                MARGIN
                + col * (
                    BLOCK_SIZE
                    + STREET
                )
            )

            y = (
                MARGIN
                + row * (
                    BLOCK_SIZE
                    + STREET
                )
            )

            blocks.append(
                {
                    "row": row,
                    "col": col,
                    "x": x,
                    "y": y,
                    "size": BLOCK_SIZE,
                    "pitch_y": VERTICAL_PITCHES[row][col],
                }
            )


    # ============================================================
    # STEP 4
    # GRAINY BLACK SQUARE
    # ============================================================

    def make_grainy_block(size):

        # Fine grain
        fine = rng.normal(
            0,
            BLOCK_GRAIN,
            (size, size)
        ).astype(np.float32)


        # Very weak low-frequency variation
        small_h = max(
            8,
            size // 50
        )

        small_w = max(
            8,
            size // 50
        )


        coarse = rng.normal(
            0,
            0.35,
            (small_h, small_w)
        ).astype(np.float32)


        coarse_img = Image.fromarray(
            np.clip(
                128 + coarse * 20,
                0,
                255
            ).astype(np.uint8)
        )


        coarse_img = coarse_img.resize(
            (size, size),
            Image.Resampling.BICUBIC
        )


        coarse = np.asarray(
            coarse_img,
            dtype=np.float32
        )

        coarse -= coarse.mean()


        block = (
            BLOCK_BG
            + fine
            + coarse * 0.25
        )


        return np.clip(
            block,
            5,
            45
        )


    # ============================================================
    # STEP 5
    # PLACE BLACK SQUARES
    #
    # Graph paper is completely removed inside the squares.
    # ============================================================

    for block in blocks:

        x = block["x"]
        y = block["y"]
        size = block["size"]


        grainy_block = make_grainy_block(
            size
        )


        search[
            y:y + size,
            x:x + size
        ] = grainy_block


    # ============================================================
    # STEP 6
    # LINE LAYER
    # ============================================================

    line_layer = np.zeros(
        (H, W),
        dtype=np.float32
    )


    # ============================================================
    # HIGH-RES CIRCLE LAYER
    # ============================================================

    circle_layer_hi = Image.new(
        "L",
        (
            W * CIRCLE_SCALE,
            H * CIRCLE_SCALE
        ),
        0
    )

    circle_draw_hi = ImageDraw.Draw(
        circle_layer_hi
    )


    # ============================================================
    # STEP 7
    # DRAW PATTERN
    # ============================================================

    for block in blocks:

        x = block["x"]
        y = block["y"]

        size = block["size"]

        original_pitch_y = block["pitch_y"]


        # --------------------------------------------------------
        # Nominal vertical pitch
        # --------------------------------------------------------

        pitch_y = (
            original_pitch_y
            * LINE_DENSITY_FACTOR
        )


        # --------------------------------------------------------
        # Horizontal pitch
        #
        # H : V = 1.35 : 1
        # --------------------------------------------------------

        pitch_x = (
            pitch_y * 1.35
        )


        # ========================================================
        # ONE SPACING FACTOR FOR THIS ENTIRE SQUARE
        #
        # This is the important part:
        #
        # No random change between individual lines.
        # ========================================================

        square_spacing_factor = rng.uniform(
            1.0 - SQUARE_SPACING_VARIATION,
            1.0 + SQUARE_SPACING_VARIATION
        )


        pitch_y_square = (
            pitch_y
            * square_spacing_factor
        )

        pitch_x_square = (
            pitch_x
            * square_spacing_factor
        )


        # --------------------------------------------------------
        # Pattern starting phase
        # --------------------------------------------------------

        phase_x = rng.uniform(
            0,
            pitch_x_square
        )

        phase_y = rng.uniform(
            0,
            pitch_y_square
        )


        # ========================================================
        # REGULAR X POSITIONS
        # ========================================================

        xs = np.arange(
            x + phase_x,
            x + size,
            pitch_x_square
        )


        # ========================================================
        # REGULAR Y POSITIONS
        # ========================================================

        ys = np.arange(
            y + phase_y,
            y + size,
            pitch_y_square
        )


        # ========================================================
        # LINE WIDTH
        # ========================================================

        vertical_width = max(
            2,
            int(
                pitch_x_square * 0.20
            )
        )

        horizontal_width = max(
            2,
            int(
                pitch_y_square * 0.20
            )
        )


        # ========================================================
        # VERTICAL LINES
        # ========================================================

        for xx in xs:

            xx = int(
                round(xx)
            )


            x0 = max(
                x,
                xx - vertical_width // 2
            )

            x1 = min(
                x + size,
                xx + vertical_width // 2 + 1
            )


            line_layer[
                y:y + size,
                x0:x1
            ] = LINE_VAL


        # ========================================================
        # HORIZONTAL LINES
        # ========================================================

        for yy in ys:

            yy = int(
                round(yy)
            )


            y0 = max(
                y,
                yy - horizontal_width // 2
            )

            y1 = min(
                y + size,
                yy + horizontal_width // 2 + 1
            )


            line_layer[
                y0:y1,
                x:x + size
            ] = LINE_VAL


        # ========================================================
        # CIRCLES
        #
        # Alternating intersections.
        #
        # They are actual circles, not plus signs.
        # ========================================================

        intersection_width = min(
            vertical_width,
            horizontal_width
        )


        # Circle radius
        radius = max(
            2,
            int(
                intersection_width * 0.85
            )
        )


        for iy, yy in enumerate(ys):

            for ix, xx in enumerate(xs):

                # Alternating intersections
                if (
                    (ix + iy) % 2
                    != 0
                ):
                    continue


                cx = int(
                    round(xx)
                )

                cy = int(
                    round(yy)
                )


                # Convert to high-resolution coordinates
                cx_hi = (
                    cx
                    * CIRCLE_SCALE
                )

                cy_hi = (
                    cy
                    * CIRCLE_SCALE
                )

                radius_hi = (
                    radius
                    * CIRCLE_SCALE
                )


                # TRUE FILLED CIRCLE
                circle_draw_hi.ellipse(
                    [
                        cx_hi - radius_hi,
                        cy_hi - radius_hi,
                        cx_hi + radius_hi,
                        cy_hi + radius_hi
                    ],
                    fill=255
                )


    # ============================================================
    # STEP 8
    # DOWNSAMPLE CIRCLES
    # ============================================================

    circle_layer = circle_layer_hi.resize(
        (W, H),
        Image.Resampling.LANCZOS
    )


    # ============================================================
    # STEP 9
    # INTERNAL LINE COMPOSITING
    # ============================================================

    line_img = Image.fromarray(
        np.clip(
            line_layer,
            0,
            255
        ).astype(np.uint8)
    )


    # Slight optical softening
    line_img = line_img.filter(
        ImageFilter.GaussianBlur(
            radius=0.30
        )
    )


    line_values = np.asarray(
        line_img,
        dtype=np.float32
    )


    line_mask = (
        line_values / 255.0
    )


    # Only inside black squares
    square_mask = (
        search < 60
    ).astype(np.float32)


    line_mask *= square_mask


    # ============================================================
    # BRIGHT LINES
    # ============================================================

    search = (
        search
        * (1.0 - line_mask)
        +
        LINE_VAL
        * line_mask
    )


    # ============================================================
    # GRAIN ON LINES
    #
    # Bright lines remain straight.
    # Grain affects intensity only.
    # ============================================================

    line_noise = rng.normal(
        0,
        LINE_GRAIN,
        (H, W)
    ).astype(np.float32)


    line_noise_img = Image.fromarray(
        np.clip(
            128 + line_noise * 5,
            0,
            255
        ).astype(np.uint8)
    )


    line_noise_img = line_noise_img.filter(
        ImageFilter.GaussianBlur(
            radius=0.20
        )
    )


    line_noise = (
        np.asarray(
            line_noise_img,
            dtype=np.float32
        )
        - 128
    ) / 5.0


    search += (
        line_noise
        * line_mask
    )


    # ============================================================
    # STEP 10
    # BRIGHT CIRCLES
    # ============================================================

    circle_values = np.asarray(
        circle_layer,
        dtype=np.float32
    )


    circle_mask = (
        circle_values / 255.0
    )


    # Only inside black squares
    circle_mask *= square_mask


    search = (
        search
        * (1.0 - circle_mask)
        +
        CIRCLE_VAL
        * circle_mask
    )


    # Circle grain
    circle_noise = rng.normal(
        0,
        CIRCLE_GRAIN,
        (H, W)
    ).astype(np.float32)


    search += (
        circle_noise
        * circle_mask
    )


    # ============================================================
    # STEP 11
    # LARGE SQUARE EDGE BRIGHTENING
    # ============================================================

    edge_mask = np.zeros(
        (H, W),
        dtype=np.float32
    )


    for block in blocks:

        x = block["x"]
        y = block["y"]
        size = block["size"]


        # Top
        edge_mask[
            y:y + 2,
            x:x + size
        ] = 1


        # Bottom
        edge_mask[
            y + size - 2:y + size,
            x:x + size
        ] = 1


        # Left
        edge_mask[
            y:y + size,
            x:x + 2
        ] = 1


        # Right
        edge_mask[
            y:y + size,
            x + size - 2:x + size
        ] = 1


    edge_img = Image.fromarray(
        (
            edge_mask * 255
        ).astype(np.uint8)
    )


    edge_img = edge_img.filter(
        ImageFilter.GaussianBlur(
            radius=1.0
        )
    )


    edge_soft = (
        np.asarray(
            edge_img,
            dtype=np.float32
        )
        / 255.0
    )


    search += (
        edge_soft * 3.0
    )


    # ============================================================
    # STEP 12
    # OVERALL IMAGE GRAIN
    #
    # 15% MORE THAN THE PREVIOUS VERSION
    #
    # This is applied AFTER all structures have been created,
    # so the entire image receives additional grain:
    #
    #   background
    #   graph paper
    #   black squares
    #   lines
    #   circles
    #
    # It does NOT move or distort any geometry.
    # ============================================================

    overall_noise = rng.normal(
        0,
        GLOBAL_GRAIN,
        (H, W)
    ).astype(np.float32)


    # Slight smoothing prevents harsh salt-and-pepper noise
    noise_img = Image.fromarray(
        np.clip(
            128 + overall_noise * 6,
            0,
            255
        ).astype(np.uint8)
    )


    noise_img = noise_img.filter(
        ImageFilter.GaussianBlur(
            radius=0.18
        )
    )


    overall_noise = (
        np.asarray(
            noise_img,
            dtype=np.float32
        )
        - 128
    ) / 6.0


    # Apply to ENTIRE image
    search += overall_noise


    # ============================================================
    # STEP 13
    # EXPOSURE
    # ============================================================

    search = (
        search
        * EXPOSURE
    )


    # ============================================================
    # FINAL CLIP
    # ============================================================

    search = np.clip(
        search,
        0,
        255
    ).astype(np.uint8)


    # ============================================================
    # SAVE
    # ============================================================

    search_img = Image.fromarray(
        search
    )

    return search_img


# ============================================================
# DATASET CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"
SEARCH_DIR = DATA_DIR / "search"

MASTER_SEED = 987654

NUM_LEVELS = 3
PAIRS_PER_LEVEL = 10
TOTAL_PAIRS = 30

REF_MIN_SIZE = 180
REF_MAX_SIZE = 300


# ============================================================
# BASIC HELPERS
# ============================================================

def lerp(a, b, t):
    return a + (b - a) * t


def uniform_between(rng, a, b):
    """
    Sample uniformly between two bounds.
    The caller may provide bounds in either order; this is useful
    for difficulty schedules where the nominal value decreases
    as difficulty increases.
    """
    lo = min(float(a), float(b))
    hi = max(float(a), float(b))
    return float(rng.uniform(lo, hi))


def randint_between(rng, a, b):
    return int(rng.integers(a, b + 1))


def as_float(image):
    return np.asarray(
        image.convert("L"),
        dtype=np.float32
    )


def to_image(arr):
    arr = np.nan_to_num(
        arr,
        nan=0.0,
        posinf=255.0,
        neginf=0.0
    )

    return Image.fromarray(
        np.clip(
            arr,
            0,
            255
        ).astype(np.uint8),
        mode="L"
    )


# ============================================================
# SUBTLE EASY / MEDIUM / HIGH PARAMETER RANGES
# ============================================================

LEVEL_SPECS = {
    "Easy": {
        "overall_noise_strength": (0.01, 0.01),
        "beam_spot_size_nm": (1, 3),
        "pattern_collapse_threshold_nm": (1, 3),
        "reference_dose": (4500, 5000),
        "search_dose": (1700, 2000),
        "search_raster_drift_px": (0, 0.3),
        "search_row_jitter_px": (0, 0.15),
        "linewidth_cd_bias_nm": (-1, 1),
        "corner_rounding_px": (0, 0.5),
        "beam_astigmatism_ratio": (0.95, 1.05),
        "barrel_pincushion_distortion": (-0.01, 0.01),
        "vignette_strength": (0, 0.05),
        "gamma": (0.95, 1.05),
        "charging_streaks_per_100_rows": (0, 0.02),
        "charging_streak_intensity": (0, 0.2),
        "speckle_noise_sigma": (0, 0.03),
        "salt_and_pepper_probability": (0, 0.001),
        "p_reference_crop_straddles_boundary": (0.15, 0.15),
        "array_block_mat_size_nm": (3000, 3000),
        "separator_strip_width_nm": (600, 600),
        "heavy_drift": (0, 0.05),
    },

    "Medium": {
        "overall_noise_strength": (0.04, 0.04),
        "beam_spot_size_nm": (2, 6),
        "pattern_collapse_threshold_nm": (2, 6),
        "reference_dose": (3500, 4500),
        "search_dose": (1100, 1700),
        "search_raster_drift_px": (0.2, 0.8),
        "search_row_jitter_px": (0.1, 0.4),
        "linewidth_cd_bias_nm": (-2, 2),
        "corner_rounding_px": (0.3, 1.2),
        "beam_astigmatism_ratio": (0.9, 1.1),
        "barrel_pincushion_distortion": (-0.025, 0.025),
        "vignette_strength": (0.02, 0.12),
        "gamma": (0.9, 1.15),
        "charging_streaks_per_100_rows": (0.01, 0.06),
        "charging_streak_intensity": (0.1, 0.5),
        "speckle_noise_sigma": (0.02, 0.08),
        "salt_and_pepper_probability": (0, 0.003),
        "p_reference_crop_straddles_boundary": (0.15, 0.15),
        "array_block_mat_size_nm": (3000, 3000),
        "separator_strip_width_nm": (600, 600),
        "heavy_drift": (0.03, 0.15),
    },

    "High": {
        "overall_noise_strength": (0.09, 0.09),
        "beam_spot_size_nm": (4, 10),
        "pattern_collapse_threshold_nm": (4, 10),
        "reference_dose": (2500, 4000),
        "search_dose": (600, 1300),
        "search_raster_drift_px": (0.5, 1.5),
        "search_row_jitter_px": (0.3, 0.8),
        "linewidth_cd_bias_nm": (-4, 4),
        "corner_rounding_px": (0.8, 2.5),
        "beam_astigmatism_ratio": (0.8, 1.25),
        "barrel_pincushion_distortion": (-0.05, 0.05),
        "vignette_strength": (0.08, 0.2),
        "gamma": (0.8, 1.3),
        "charging_streaks_per_100_rows": (0.03, 0.12),
        "charging_streak_intensity": (0.3, 1.0),
        "speckle_noise_sigma": (0.05, 0.16),
        "salt_and_pepper_probability": (0.001, 0.008),
        "p_reference_crop_straddles_boundary": (0.15, 0.15),
        "array_block_mat_size_nm": (3000, 3000),
        "separator_strip_width_nm": (600, 600),
        "heavy_drift": (0.1, 0.3),
    },
}

LEVEL_ORDER = ["Easy", "Medium", "High"]


def sample_range(rng, bounds):
    lo, hi = bounds
    if lo == hi:
        return float(lo)
    return float(rng.uniform(lo, hi))


def sample_level_parameters(level_name, rng):
    spec = LEVEL_SPECS[level_name]

    params = {
        key: sample_range(rng, bounds)
        for key, bounds in spec.items()
    }

    params["level"] = LEVEL_ORDER.index(level_name) + 1
    params["difficulty"] = level_name

    return params


def validate_parameters(params):
    level = params["difficulty"]
    spec = LEVEL_SPECS[level]

    for key, (lo, hi) in spec.items():
        value = params[key]
        if not (lo <= value <= hi):
            raise AssertionError(
                f"{level}: {key}={value} outside "
                f"[{lo}, {hi}]"
            )


# ============================================================
# ANISOTROPIC BEAM BLUR
# ============================================================

def gaussian_blur_anisotropic(
    image,
    sigma_x,
    sigma_y
):
    arr = as_float(image)

    def kernel(sigma):
        if sigma <= 0.05:
            return np.array(
                [1.0],
                dtype=np.float32
            )

        radius = max(
            1,
            int(
                math.ceil(
                    3.0 * sigma
                )
            )
        )

        x = np.arange(
            -radius,
            radius + 1,
            dtype=np.float32
        )

        k = np.exp(
            -(x * x)
            / (2.0 * sigma * sigma)
        )

        k /= k.sum()

        return k.astype(
            np.float32
        )

    kx = kernel(sigma_x)
    ky = kernel(sigma_y)

    px = len(kx) // 2

    padded = np.pad(
        arr,
        (
            (0, 0),
            (px, px)
        ),
        mode="reflect"
    )

    tmp = np.empty_like(arr)

    for y in range(arr.shape[0]):
        tmp[y] = np.convolve(
            padded[y],
            kx,
            mode="valid"
        )

    py = len(ky) // 2

    padded = np.pad(
        tmp,
        (
            (py, py),
            (0, 0)
        ),
        mode="reflect"
    )

    out = np.empty_like(arr)

    for x in range(arr.shape[1]):
        out[:, x] = np.convolve(
            padded[:, x],
            ky,
            mode="valid"
        )

    return to_image(out)


# ============================================================
# MORPHOLOGY
# ============================================================

def max_filter(image, radius):
    radius = int(
        round(
            max(
                0,
                radius
            )
        )
    )

    if radius <= 0:
        return image

    return image.filter(
        ImageFilter.MaxFilter(
            2 * radius + 1
        )
    )


def min_filter(image, radius):
    radius = int(
        round(
            max(
                0,
                radius
            )
        )
    )

    if radius <= 0:
        return image

    return image.filter(
        ImageFilter.MinFilter(
            2 * radius + 1
        )
    )


# ============================================================
# PATTERN COLLAPSE
# ============================================================

def apply_pattern_collapse(
    image,
    threshold_nm
):
    if threshold_nm <= 1:
        return image

    arr = as_float(image)

    mask = (
        arr >= 150
    ).astype(
        np.uint8
    ) * 255

    radius = int(
        np.clip(
            threshold_nm / 5.0,
            0,
            4
        )
    )

    if radius <= 0:
        return image

    m = Image.fromarray(
        mask,
        mode="L"
    )

    # Narrow bright gaps merge.
    m = min_filter(
        max_filter(
            m,
            radius
        ),
        radius
    )

    mask2 = (
        np.asarray(
            m,
            dtype=np.float32
        )
        / 255.0
    )

    strength = np.clip(
        (threshold_nm - 1.0) / 19.0,
        0,
        1
    )

    target = np.maximum(
        arr,
        195.0
    )

    out = (
        arr
        * (
            1.0
            - 0.30 * strength * mask2
        )
        +
        target
        * (
            0.30 * strength * mask2
        )
    )

    return to_image(out)


# ============================================================
# CD BIAS
# ============================================================

def apply_cd_bias(
    image,
    bias_nm
):
    radius = int(
        np.clip(
            round(
                abs(bias_nm) / 3.0
            ),
            0,
            4
        )
    )

    if radius <= 0:
        return image

    arr = as_float(image)

    mask = (
        arr >= 150
    ).astype(
        np.uint8
    ) * 255

    m = Image.fromarray(
        mask,
        mode="L"
    )

    if bias_nm > 0:
        changed = max_filter(
            m,
            radius
        )
    else:
        changed = min_filter(
            m,
            radius
        )

    a = (
        np.asarray(
            m,
            dtype=np.float32
        ) / 255.0
    )

    b = (
        np.asarray(
            changed,
            dtype=np.float32
        ) / 255.0
    )

    if bias_nm > 0:
        add = np.clip(
            b - a,
            0,
            1
        )

        arr += (
            add
            * (
                195.0
                - arr
            )
        )

    else:
        remove = np.clip(
            a - b,
            0,
            1
        )

        arr = np.where(
            remove > 0,
            np.minimum(
                arr,
                70.0
            ),
            arr
        )

    return to_image(arr)


# ============================================================
# CORNER ROUNDING
# ============================================================

def apply_corner_rounding(
    image,
    radius_px
):
    if radius_px <= 0.05:
        return image

    arr = as_float(image)

    blurred = as_float(
        image.filter(
            ImageFilter.GaussianBlur(
                radius=float(
                    np.clip(
                        radius_px / 2.5,
                        0.05,
                        2.5
                    )
                )
            )
        )
    )

    amount = np.clip(
        radius_px / 6.0,
        0,
        1
    )

    return to_image(
        arr
        * (
            1.0
            - 0.65 * amount
        )
        +
        blurred
        * (
            0.65 * amount
        )
    )


# ============================================================
# RADIAL DISTORTION
# ============================================================

def apply_radial_distortion(
    image,
    k
):
    if abs(k) < 1e-6:
        return image

    arr = as_float(image)

    h, w = arr.shape

    yy, xx = np.indices(
        (h, w),
        dtype=np.float32
    )

    cx = (
        w - 1
    ) / 2.0

    cy = (
        h - 1
    ) / 2.0

    x = (
        xx - cx
    ) / cx

    y = (
        yy - cy
    ) / cy

    r2 = (
        x * x
        + y * y
    )

    factor = (
        1.0
        + k * r2
    )

    src_x = (
        x * factor
        * cx
        + cx
    )

    src_y = (
        y * factor
        * cy
        + cy
    )

    x0 = np.floor(
        src_x
    ).astype(
        np.int32
    )

    y0 = np.floor(
        src_y
    ).astype(
        np.int32
    )

    x1 = x0 + 1
    y1 = y0 + 1

    valid = (
        (x0 >= 0)
        &
        (x1 < w)
        &
        (y0 >= 0)
        &
        (y1 < h)
    )

    fx = (
        src_x - x0
    )

    fy = (
        src_y - y0
    )

    out = np.zeros_like(
        arr
    )

    v00 = np.zeros_like(arr)
    v01 = np.zeros_like(arr)
    v10 = np.zeros_like(arr)
    v11 = np.zeros_like(arr)

    v00[valid] = arr[
        y0[valid],
        x0[valid]
    ]

    v01[valid] = arr[
        y0[valid],
        x1[valid]
    ]

    v10[valid] = arr[
        y1[valid],
        x0[valid]
    ]

    v11[valid] = arr[
        y1[valid],
        x1[valid]
    ]

    out = (
        (1.0 - fx)
        * (1.0 - fy)
        * v00
        +
        fx
        * (1.0 - fy)
        * v01
        +
        (1.0 - fx)
        * fy
        * v10
        +
        fx
        * fy
        * v11
    )

    # Fill out-of-bounds with nearest edge values instead of
    # introducing artificial black borders.
    invalid = ~valid

    if np.any(invalid):
        clamped_x = np.clip(
            np.rint(src_x).astype(
                np.int32
            ),
            0,
            w - 1
        )

        clamped_y = np.clip(
            np.rint(src_y).astype(
                np.int32
            ),
            0,
            h - 1
        )

        out[invalid] = arr[
            clamped_y[invalid],
            clamped_x[invalid]
        ]

    return to_image(out)


# ============================================================
# VIGNETTE
# ============================================================

def apply_vignette(
    image,
    strength
):
    if strength <= 0:
        return image

    arr = as_float(image)

    h, w = arr.shape

    yy, xx = np.indices(
        (h, w),
        dtype=np.float32
    )

    cx = (
        w - 1
    ) / 2.0

    cy = (
        h - 1
    ) / 2.0

    nx = (
        xx - cx
    ) / cx

    ny = (
        yy - cy
    ) / cy

    r2 = np.clip(
        nx * nx
        + ny * ny,
        0,
        2
    )

    factor = np.clip(
        1.0
        - strength * r2,
        0.20,
        1.0
    )

    return to_image(
        arr * factor
    )


# ============================================================
# GAMMA
# ============================================================

def apply_gamma(
    image,
    gamma
):
    arr = as_float(image)

    x = np.clip(
        arr / 255.0,
        0,
        1
    )

    return to_image(
        np.power(
            x,
            gamma
        ) * 255.0
    )


# ============================================================
# CHARGING STREAKS
# ============================================================

def apply_charging_streaks(
    image,
    streaks_per_100_rows,
    intensity,
    rng
):
    arr = as_float(image)

    h, w = arr.shape

    expected = (
        h
        / 100.0
        * streaks_per_100_rows
    )

    n = int(
        rng.poisson(
            expected
        )
    )

    for _ in range(n):

        y = int(
            rng.integers(
                0,
                h
            )
        )

        thickness = int(
            rng.integers(
                1,
                4
            )
        )

        strength = uniform_between(
            rng,
            -intensity,
            intensity
        )

        profile = rng.normal(
            0,
            1,
            w
        ).astype(
            np.float32
        )

        # Long smooth scan-line modulation.
        profile = np.convolve(
            profile,
            np.ones(
                25,
                dtype=np.float32
            ) / 25.0,
            mode="same"
        )

        std = float(
            profile.std()
        )

        if std > 1e-6:
            profile /= std

        for yy in range(
            max(
                0,
                y - thickness
            ),
            min(
                h,
                y + thickness + 1
            )
        ):
            arr[yy] += (
                strength
                * profile
            )

    return to_image(arr)


# ============================================================
# SPECKLE
# ============================================================

def apply_speckle(
    image,
    sigma,
    rng
):
    if sigma <= 0:
        return image

    arr = as_float(image)

    mult = rng.normal(
        1.0,
        sigma,
        arr.shape
    ).astype(
        np.float32
    )

    return to_image(
        arr * mult
    )


# ============================================================
# SALT / PEPPER
# ============================================================

def apply_salt_pepper(
    image,
    probability,
    rng
):
    if probability <= 0:
        return image

    arr = as_float(image)

    u = rng.random(
        arr.shape
    )

    salt = (
        u < probability / 2.0
    )

    pepper = (
        (u >= probability / 2.0)
        &
        (u < probability)
    )

    arr[salt] = 255
    arr[pepper] = 0

    return to_image(arr)


# ============================================================
# DOSE / SENSOR NOISE
# ============================================================

def apply_dose_noise(
    image,
    dose,
    rng
):
    """
    Higher dose = lower stochastic noise.
    """

    arr = as_float(image)

    dose = max(
        float(dose),
        1.0
    )

    normalized = np.clip(
        arr / 255.0,
        0,
        1
    )

    counts_scale = np.clip(
        dose / 10.0,
        2.0,
        500.0
    )

    expected = (
        normalized
        * counts_scale
        + 0.5
    )

    counts = rng.poisson(
        expected
    ).astype(
        np.float32
    )

    shot = (
        counts - expected
    ) / counts_scale * 255.0

    read_sigma = (
        0.45
        +
        6.0
        /
        math.sqrt(
            dose / 20.0
            + 1.0
        )
    )

    read = rng.normal(
        0,
        read_sigma,
        arr.shape
    ).astype(
        np.float32
    )

    return to_image(
        arr
        + shot
        + read
    )


# ============================================================
# SEARCH RASTER DRIFT + ROW JITTER
# ============================================================

def apply_scan_distortion(
    image,
    raster_drift,
    row_jitter,
    heavy_drift,
    rng
):
    """
    Smooth SEM raster deformation.

    IMPORTANT:
    This is deliberately NOT implemented as a simple global shift.

    The scan displacement is:
      - slowly varying along Y,
      - locally sheared across X,
      - perturbed by correlated row jitter,
      - bounded by the requested drift magnitude.

    This produces scan-like warping while preserving the underlying
    feature correspondence.
    """
    arr = as_float(image)

    h, w = arr.shape

    yy, xx = np.indices(
        (h, w),
        dtype=np.float32
    )

    # Generate smooth control points for the scan trajectory.
    n_ctrl = max(
        8,
        min(
            32,
            h // 32
        )
    )

    ctrl_y = np.linspace(
        0,
        h - 1,
        n_ctrl
    )

    # Heavy drift is an additional smooth component.
    ctrl_x = rng.normal(
        0,
        max(
            raster_drift,
            0.001
        ),
        n_ctrl
    )

    # Cumulative physical scan drift.
    ctrl_x = np.cumsum(
        ctrl_x
    )

    if np.max(np.abs(ctrl_x)) > 1e-6:
        ctrl_x *= (
            raster_drift
            /
            np.max(np.abs(ctrl_x))
        )

    smooth_drift = np.interp(
        np.arange(h),
        ctrl_y,
        ctrl_x
    )

    # Correlated row jitter, not independent white displacement.
    raw_jitter = rng.normal(
        0,
        max(
            row_jitter,
            0.001
        ),
        h
    )

    kernel_size = max(
        5,
        int(
            round(
                7
                + 18
                * heavy_drift
            )
        )
    )

    kernel = np.ones(
        kernel_size,
        dtype=np.float32
    )

    kernel /= kernel.sum()

    correlated_jitter = np.convolve(
        raw_jitter,
        kernel,
        mode="same"
    )

    # X-dependent shear. The top/bottom of the field can drift
    # slightly differently, which is closer to raster shear.
    y_norm = (
        np.arange(h, dtype=np.float32)
        /
        max(
            h - 1,
            1
        )
        - 0.5
    )

    shear_strength = (
        0.20
        * raster_drift
        * (
            0.25
            + heavy_drift
        )
    )

    total_row_shift = (
        smooth_drift
        +
        correlated_jitter
    )

    out = np.empty_like(
        arr
    )

    x = np.arange(
        w,
        dtype=np.float32
    )

    for y in range(h):

        shear = (
            shear_strength
            * y_norm[y]
            * (
                x / max(
                    w - 1,
                    1
                )
                - 0.5
            )
            * 2.0
        )

        displacement = (
            total_row_shift[y]
            + shear
        )

        src_x = (
            x
            - displacement
        )

        out[y] = np.interp(
            src_x,
            x,
            arr[y],
            left=float(arr[y, 0]),
            right=float(arr[y, -1])
        )

    return to_image(out)




# ============================================================
# ROTATION / SCALE
# ============================================================

def apply_rotation_scale(
    image,
    rng,
    difficulty
):
    max_angle = lerp(
        0.10,
        1.5,
        difficulty
    )

    angle = uniform_between(
        rng,
        -max_angle,
        max_angle
    )

    scale_delta = lerp(
        0.001,
        0.018,
        difficulty
    )

    scale = uniform_between(
        rng,
        1.0 - scale_delta,
        1.0 + scale_delta
    )

    w, h = image.size

    scaled = image.resize(
        (
            max(
                1,
                int(
                    round(
                        w * scale
                    )
                )
            ),
            max(
                1,
                int(
                    round(
                        h * scale
                    )
                )
            )
        ),
        Image.Resampling.BICUBIC
    )

    fill = int(
        np.median(
            np.asarray(
                image
            )
        )
    )

    rotated = scaled.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=fill
    )

    canvas = Image.new(
        "L",
        (w, h),
        fill
    )

    rw, rh = rotated.size

    canvas.paste(
        rotated,
        (
            int(
                round(
                    (w - rw) / 2
                )
            ),
            int(
                round(
                    (h - rh) / 2
                )
            )
        )
    )

    return (
        canvas,
        angle,
        scale
    )


def apply_translation(
    image,
    dx,
    dy
):
    fill = int(
        np.median(
            np.asarray(
                image
            )
        )
    )

    out = Image.new(
        "L",
        image.size,
        fill
    )

    out.paste(
        image,
        (
            int(
                round(dx)
            ),
            int(
                round(dy)
            )
        )
    )

    return out


# ============================================================
# REFERENCE CROP / BOUNDARY METADATA
# ============================================================

def choose_reference_crop(
    base_image,
    params,
    rng
):
    w, h = base_image.size

    size = randint_between(
        rng,
        REF_MIN_SIZE,
        REF_MAX_SIZE
    )

    p = params[
        "p_reference_crop_straddles_boundary"
    ]

    straddles = (
        rng.random()
        < p
    )

    if straddles:

        # There is no physical nm coordinate system in the
        # supplied base image. We therefore use the requested
        # MAT/separator ratio to select a reproducible synthetic
        # boundary location for crop metadata.
        mat = params[
            "array_block_mat_size_nm"
        ]

        sep = params[
            "separator_strip_width_nm"
        ]

        ratio = sep / (
            mat + sep
        )

        bx = int(
            round(
                (
                    0.20
                    + 0.60 * ratio
                )
                * w
            )
        )

        x0 = (
            bx
            - int(
                uniform_between(
                    rng,
                    0.25,
                    0.75
                )
                * size
            )
        )

        x0 = int(
            np.clip(
                x0,
                0,
                w - size
            )
        )

    else:

        x0 = int(
            rng.integers(
                0,
                w - size + 1
            )
        )

    y0 = int(
        rng.integers(
            0,
            h - size + 1
        )
    )

    return (
        x0,
        y0,
        size,
        bool(straddles)
    )


# ============================================================
# GROUND TRUTH
# ============================================================

def transformed_bbox(
    crop,
    image_size,
    angle,
    scale,
    dx,
    dy
):
    x0, y0, size, _ = crop

    w, h = image_size

    cx = (
        w - 1
    ) / 2.0

    cy = (
        h - 1
    ) / 2.0

    theta = math.radians(
        angle
    )

    c = math.cos(
        theta
    )

    s = math.sin(
        theta
    )

    corners = [
        (x0, y0),
        (x0 + size, y0),
        (x0, y0 + size),
        (x0 + size, y0 + size)
    ]

    points = []

    for x, y in corners:

        sx = (
            x - cx
        ) * scale + cx

        sy = (
            y - cy
        ) * scale + cy

        rx = (
            c * (sx - cx)
            - s * (sy - cy)
            + cx
            + dx
        )

        ry = (
            s * (sx - cx)
            + c * (sy - cy)
            + cy
            + dy
        )

        points.append(
            (
                rx,
                ry
            )
        )

    xs = [
        p[0]
        for p in points
    ]

    ys = [
        p[1]
        for p in points
    ]

    return [
        float(min(xs)),
        float(min(ys)),
        float(max(xs)),
        float(max(ys))
    ]


# ============================================================
# REFERENCE CAPTURE
# ============================================================

def make_reference(
    clean,
    params,
    rng
):
    """
    Cleaner physical SEM reference capture.

    Reference receives the same physical family of effects, but with
    substantially reduced acquisition/distortion strength.
    """
    image = clean

    strength = params["overall_noise_strength"]

    beam = np.clip(
        params["beam_spot_size_nm"] / 10.0,
        0.08,
        0.65
    )

    ast = params["beam_astigmatism_ratio"]

    image = gaussian_blur_anisotropic(
        image,
        beam * math.sqrt(ast),
        beam / math.sqrt(ast)
    )

    image = apply_pattern_collapse(
        image,
        params["pattern_collapse_threshold_nm"] * 0.10
    )

    image = apply_cd_bias(
        image,
        params["linewidth_cd_bias_nm"] * 0.12
    )

    image = apply_corner_rounding(
        image,
        params["corner_rounding_px"] * 0.15
    )

    image = apply_radial_distortion(
        image,
        params["barrel_pincushion_distortion"] * 0.12
    )

    image = apply_vignette(
        image,
        params["vignette_strength"] * 0.12
    )

    gamma = 1.0 + (
        params["gamma"] - 1.0
    ) * 0.10

    image = apply_gamma(
        image,
        np.clip(gamma, 0.94, 1.06)
    )

    image = apply_dose_noise(
        image,
        params["reference_dose"],
        rng
    )

    image = apply_speckle(
        image,
        params["speckle_noise_sigma"] * 0.20,
        rng
    )

    image = apply_salt_pepper(
        image,
        params["salt_and_pepper_probability"] * 0.05,
        rng
    )

    arr = as_float(image)

    texture = rng.normal(
        0,
        0.30 + 1.5 * strength,
        arr.shape
    ).astype(np.float32)

    texture_img = to_image(
        texture + 128.0
    ).filter(
        ImageFilter.GaussianBlur(
            radius=0.25
        )
    )

    arr += (
        as_float(texture_img)
        - 128.0
    )

    return to_image(
        np.clip(
            arr,
            5.0,
            250.0
        )
    )




# ============================================================
# SEARCH CAPTURE
# ============================================================

def make_search(
    clean,
    params,
    rng
):
    """
    Subtle SEM search capture.

    The requested parameter values control the physical effects, while
    overall_noise_strength acts as a conservative global gain. This keeps
    Easy/Medium/High visibly different without allowing a single sampled
    parameter to destroy the underlying pattern.
    """
    image = clean

    strength = params["overall_noise_strength"]

    # Beam blur is deliberately conservative. The nm value controls
    # relative blur, but the actual pixel-domain radius is capped.
    beam = np.clip(
        params["beam_spot_size_nm"] / 7.5,
        0.10,
        1.35
    )

    ast = params["beam_astigmatism_ratio"]

    image = gaussian_blur_anisotropic(
        image,
        beam * math.sqrt(ast),
        beam / math.sqrt(ast)
    )

    # Pattern-collapse is kept weak: this models sub-resolution
    # narrowing/merging without deleting the actual DRAM structure.
    image = apply_pattern_collapse(
        image,
        params["pattern_collapse_threshold_nm"]
        * (0.28 + 0.25 * strength)
    )

    image = apply_cd_bias(
        image,
        params["linewidth_cd_bias_nm"]
        * (0.35 + 0.45 * strength)
    )

    image = apply_corner_rounding(
        image,
        params["corner_rounding_px"]
        * (0.45 + 0.45 * strength)
    )

    image = apply_radial_distortion(
        image,
        params["barrel_pincushion_distortion"]
        * (0.65 + 0.30 * strength)
    )

    image = apply_vignette(
        image,
        params["vignette_strength"]
        * (0.70 + 0.25 * strength)
    )

    # Keep gamma close to the sampled value, but prevent pathological
    # contrast changes from overwhelming the pattern.
    gamma = 1.0 + (
        params["gamma"] - 1.0
    ) * (0.65 + 0.30 * strength)

    image = apply_gamma(
        image,
        np.clip(gamma, 0.82, 1.22)
    )

    # Small smooth scan drift/shear, never a large global translation.
    image = apply_scan_distortion(
        image,
        params["search_raster_drift_px"],
        params["search_row_jitter_px"],
        params["heavy_drift"],
        rng
    )

    # Charging is kept sparse and low-amplitude.
    image = apply_charging_streaks(
        image,
        params["charging_streaks_per_100_rows"],
        params["charging_streak_intensity"]
        * (0.65 + 0.35 * strength),
        rng
    )

    # Multiplicative SEM texture across the WHOLE image.
    image = apply_speckle(
        image,
        params["speckle_noise_sigma"],
        rng
    )

    # Very sparse detector impulse noise.
    image = apply_salt_pepper(
        image,
        params["salt_and_pepper_probability"],
        rng
    )

    # Dose-dependent acquisition noise. Search dose is always lower
    # than reference dose, so the search capture is noisier.
    image = apply_dose_noise(
        image,
        params["search_dose"],
        rng
    )

    # Add a tiny full-field detector texture. This is intentionally
    # subtle and exists even outside the wafer pattern.
    arr = as_float(image)

    texture_sigma = (
        0.45
        + 5.5 * strength
    )

    texture = rng.normal(
        0,
        texture_sigma,
        arr.shape
    ).astype(np.float32)

    # Very weak spatial correlation makes this SEM-like rather than
    # pure one-pixel static.
    texture_img = to_image(
        texture + 128.0
    ).filter(
        ImageFilter.GaussianBlur(
            radius=0.28
        )
    )

    arr += (
        as_float(texture_img)
        - 128.0
    )

    # Preserve dynamic range and avoid black/white clipping.
    return to_image(
        np.clip(
            arr,
            4.0,
            251.0
        )
    )


# ============================================================
# CLEAN SANITY-CHECK CAPTURE
# ============================================================

def make_clean_sem_image(
    clean,
    rng
):
    """
    Almost-clean SEM reference.

    It is deliberately not a binary mask: high-dose detector noise,
    tiny beam blur and low-amplitude full-field texture remain.
    """
    image = gaussian_blur_anisotropic(
        clean,
        0.12,
        0.13
    )

    image = apply_dose_noise(
        image,
        5000.0,
        rng
    )

    arr = as_float(image)

    texture = rng.normal(
        0,
        0.45,
        arr.shape
    ).astype(np.float32)

    texture_img = to_image(
        texture + 128.0
    ).filter(
        ImageFilter.GaussianBlur(
            radius=0.30
        )
    )

    arr += (
        as_float(texture_img)
        - 128.0
    )

    return to_image(
        np.clip(
            arr,
            6.0,
            249.0
        )
    )




# ============================================================
# CLEAN SANITY-CHECK CAPTURE
# ============================================================

def make_clean_sem_image(
    clean,
    rng
):
    """
    Realistic clean SEM-style capture.

    Almost no acquisition/distortion corruption, but retains:
      - tiny beam blur,
      - high-dose shot/read noise,
      - subtle detector texture.
    """
    image = gaussian_blur_anisotropic(
        clean,
        0.20,
        0.21
    )

    image = apply_dose_noise(
        image,
        5000.0,
        rng
    )

    arr = as_float(image)

    # Subtle correlated detector texture.
    texture = rng.normal(
        0,
        0.75,
        arr.shape
    ).astype(
        np.float32
    )

    texture_img = to_image(
        texture + 128
    ).filter(
        ImageFilter.GaussianBlur(
            radius=0.45
        )
    )

    texture_arr = (
        as_float(texture_img)
        - 128.0
    )

    arr += (
        0.35
        * texture_arr
    )

    return to_image(arr)




# ============================================================
# MAIN
# ============================================================

def image_generation(
    pairs_per_level,
    master_seed=987654,
    output_dir="data",
    generate_clean_images=True,
    clean_image_count=3
):
    """
    Generate a reproducible synthetic SEM dataset.

    Parameters
    ----------
    pairs_per_level : int
        Number of image pairs generated for EACH difficulty level.
        For example, 10 -> 10 Easy + 10 Medium + 10 High = 30 pairs.

    master_seed : int, default=987654
        Master seed controlling all pair/image/geometry seeds.
        Reusing the same seed and inputs reproduces the same dataset.

    output_dir : str or Path, default="data"
        Directory in which reference/, search/, metadata.json and
        ground_truth.json are written.

    generate_clean_images : bool, default=True
        Whether to generate the clean sanity-check reference images.

    clean_image_count : int, default=3
        Number of clean sanity-check images.

    Returns
    -------
    dict
        Dataset metadata containing records, seeds and ground truth.
    """

    pairs_per_level = int(pairs_per_level)
    if pairs_per_level <= 0:
        raise ValueError("pairs_per_level must be > 0")

    clean_image_count = int(clean_image_count)
    if clean_image_count < 0:
        raise ValueError("clean_image_count must be >= 0")

    output_dir = Path(output_dir)
    DATA_DIR = output_dir
    REFERENCE_DIR = DATA_DIR / "reference"
    SEARCH_DIR = DATA_DIR / "search"


    print()
    print("=" * 78)
    print("SEM DATASET GENERATOR — EASY / MEDIUM / HIGH")
    print("=" * 78)

    base_image = create_base_image().convert("L")

    print(
        "Base image:",
        base_image.size
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REFERENCE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    SEARCH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    master_rng = np.random.default_rng(
        MASTER_SEED
    )

    records = []
    used_seeds = set()

    pair_number = 0

    # --------------------------------------------------------
    # Three progressively degraded levels.
    # Generate 10 pairs per level = 30 noisy pairs.
    # --------------------------------------------------------

    for level_name in LEVEL_ORDER:

        print()
        print(
            "-" * 78
        )
        print(
            f"GENERATING {level_name.upper()} LEVEL"
        )
        print(
            "-" * 78
        )

        for within_level in range(1, pairs_per_level + 1):

            pair_number += 1

            pair_seed = int(
                master_rng.integers(
                    1,
                    2**63 - 1
                )
            )

            while pair_seed in used_seeds:
                pair_seed = int(
                    master_rng.integers(
                        1,
                        2**63 - 1
                    )
                )

            used_seeds.add(pair_seed)

            pair_rng = np.random.default_rng(
                pair_seed
            )

            params = sample_level_parameters(
                level_name,
                pair_rng
            )

            validate_parameters(
                params
            )

            # Independent physical captures.
            reference_seed = int(
                master_rng.integers(
                    1,
                    2**63 - 1
                )
            )

            while reference_seed in used_seeds:
                reference_seed = int(
                    master_rng.integers(
                        1,
                        2**63 - 1
                    )
                )

            used_seeds.add(
                reference_seed
            )

            search_seed = int(
                master_rng.integers(
                    1,
                    2**63 - 1
                )
            )

            while search_seed in used_seeds:
                search_seed = int(
                    master_rng.integers(
                        1,
                        2**63 - 1
                    )
                )

            used_seeds.add(
                search_seed
            )

            geometry_seed = int(
                master_rng.integers(
                    1,
                    2**63 - 1
                )
            )

            while geometry_seed in used_seeds:
                geometry_seed = int(
                    master_rng.integers(
                        1,
                        2**63 - 1
                    )
                )

            used_seeds.add(
                geometry_seed
            )

            reference_rng = np.random.default_rng(
                reference_seed
            )

            search_rng = np.random.default_rng(
                search_seed
            )

            geometry_rng = np.random.default_rng(
                geometry_seed
            )

            # ------------------------------------------------
            # Reference crop.
            # ------------------------------------------------

            crop = choose_reference_crop(
                base_image,
                params,
                geometry_rng
            )

            x0, y0, size, straddles = crop

            reference_clean = base_image.crop(
                (
                    x0,
                    y0,
                    x0 + size,
                    y0 + size
                )
            )

            # ------------------------------------------------
            # Reference capture.
            # ------------------------------------------------

            reference = make_reference(
                reference_clean,
                params,
                reference_rng
            )

            # ------------------------------------------------
            # Search geometry.
            # ------------------------------------------------

            (
                search_geom,
                angle,
                scale
            ) = apply_rotation_scale(
                base_image,
                geometry_rng,
                LEVEL_ORDER.index(
                    level_name
                ) / 2.0
            )

            max_translation = {
                "Easy": 0.25,
                "Medium": 1.5,
                "High": 3.0
            }[level_name]

            dx = uniform_between(
                geometry_rng,
                -max_translation,
                max_translation
            )

            dy = uniform_between(
                geometry_rng,
                -max_translation,
                max_translation
            )

            search_geom = apply_translation(
                search_geom,
                dx,
                dy
            )

            # ------------------------------------------------
            # Search capture.
            # ------------------------------------------------

            search = make_search(
                search_geom,
                params,
                search_rng
            )

            # ------------------------------------------------
            # Ground truth.
            # ------------------------------------------------

            bbox = transformed_bbox(
                crop,
                base_image.size,
                angle,
                scale,
                dx,
                dy
            )

            center = [
                float(
                    (
                        bbox[0] + bbox[2]
                    ) / 2.0
                ),
                float(
                    (
                        bbox[1] + bbox[3]
                    ) / 2.0
                )
            ]

            pair_id = (
                f"pair_{pair_number:03d}"
            )

            reference_name = (
                f"{pair_id}_{level_name.lower()}_"
                "reference.png"
            )

            search_name = (
                f"{pair_id}_{level_name.lower()}_"
                "search.png"
            )

            reference_path = (
                REFERENCE_DIR
                / reference_name
            )

            search_path = (
                SEARCH_DIR
                / search_name
            )

            reference.save(
                reference_path
            )

            search.save(
                search_path
            )

            records.append(
                {
                    "pair_id": pair_id,
                    "difficulty": level_name,
                    "pair_number_within_level": within_level,

                    "reference_file":
                        str(
                            reference_path.relative_to(
                                DATA_DIR
                            )
                        ),

                    "search_file":
                        str(
                            search_path.relative_to(
                                DATA_DIR
                            )
                        ),

                    "seeds": {
                        "pair":
                            pair_seed,
                        "reference_sensor":
                            reference_seed,
                        "search_sensor":
                            search_seed,
                        "geometry":
                            geometry_seed
                    },

                    "ground_truth": {
                        "reference_bbox_in_base":
                            [
                                int(x0),
                                int(y0),
                                int(x0 + size),
                                int(y0 + size)
                            ],

                        "reference_bbox_in_search":
                            bbox,

                        "reference_center_in_search":
                            center,

                        "rotation_degrees":
                            float(angle),

                        "scale":
                            float(scale),

                        "translation_xy":
                            [
                                float(dx),
                                float(dy)
                            ],

                        "reference_crop_straddles_boundary":
                            bool(straddles)
                    },

                    # Exact sampled values used for THIS PAIR.
                    "sampled_parameters":
                        params,

                    "target_overall_noise_strength":
                        float(
                            params["overall_noise_strength"]
                        )
                }
            )

            print(
                f"[{pair_number:02d}/{3 * pairs_per_level}] "
                f"{level_name:6s} "
                f"pair {within_level:02d}/{pairs_per_level} | "
                f"beam={params['beam_spot_size_nm']:.2f} nm | "
                f"collapse={params['pattern_collapse_threshold_nm']:.2f} nm | "
                f"refDose={params['reference_dose']:.0f} | "
                f"searchDose={params['search_dose']:.0f} | "
                f"drift={params['heavy_drift']:.3f}"
            )

    # --------------------------------------------------------
    # 3 clean sanity-check images.
    # --------------------------------------------------------

    clean_records = []

    if generate_clean_images:

        print()
        print(
            "-" * 78
        )
        print(
            "GENERATING CLEAN SANITY-CHECK IMAGES"
        )
        print(
            "-" * 78
        )

        for i in range(1, clean_image_count + 1):

            clean_seed = int(
                master_rng.integers(
                    1,
                    2**63 - 1
                )
            )

            while clean_seed in used_seeds:
                clean_seed = int(
                    master_rng.integers(
                        1,
                        2**63 - 1
                    )
                )

            used_seeds.add(
                clean_seed
            )

            clean_rng = np.random.default_rng(
                clean_seed
            )

            clean_img = make_clean_sem_image(
                base_image,
                clean_rng
            )

            clean_name = (
                f"clean_{i:02d}.png"
            )

            # Clean sanity checks live in reference/.
            clean_path = (
                REFERENCE_DIR
                / clean_name
            )

            clean_img.save(
                clean_path
            )

            clean_records.append(
                {
                    "file":
                        str(
                            clean_path.relative_to(
                                DATA_DIR
                            )
                        ),

                    "seed":
                        clean_seed,

                    "parameters": {
                        "reference_dose":
                            5000,

                        "search_dose":
                            None,

                        "heavy_drift":
                            0,

                        "search_raster_drift_px":
                            0,

                        "search_row_jitter_px":
                            0,

                        "linewidth_cd_bias_nm":
                            0,

                        "corner_rounding_px":
                            0,

                        "barrel_pincushion_distortion":
                            0,

                        "vignette_strength":
                            0.0,

                        "gamma":
                            1.0,

                        "charging_streaks_per_100_rows":
                            0,

                        "charging_streak_intensity":
                            0,

                        "speckle_noise_sigma":
                            "very_low",

                        "salt_and_pepper_probability":
                            0
                    }
                }
            )

            print(
                f"clean_{i:02d}.png | seed={clean_seed}"
            )

    # --------------------------------------------------------
    # Metadata.
    # --------------------------------------------------------

    metadata = {
        "dataset": {
            "noisy_pairs":
                len(records),

            "noisy_images":
                len(records) * 2,

            "clean_images":
                len(clean_records),

            "total_images":
                len(records) * 2
                + len(clean_records),

            "levels":
                LEVEL_ORDER,

            "target_overall_noise_strength": {
                "Easy": 0.01,
                "Medium": 0.04,
                "High": 0.09
            },

            "pairs_per_level":
                pairs_per_level,

            "master_seed":
                MASTER_SEED
        },

        "folders": {
            "reference":
                "reference",

            "search":
                "search"
        },

        "critical_rules": [
            "Each image has a unique seed.",
            "Reference and search use independent sensor RNGs.",
            "Parameters are randomly sampled within exact requested level ranges.",
            "No parameter is automatically set to its level maximum.",
            "Search receives stronger acquisition corruption than reference.",
            "Heavy drift is smooth spatial scan drift/shear, not global translation.",
            "Ground truth is computed from known crop geometry and search transform.",
            "Clean images retain subtle SEM texture."
        ],

        "level_specs":
            LEVEL_SPECS,

        "pairs":
            records,

        "clean_images":
            clean_records
    }

    metadata_path = (
        DATA_DIR
        / "metadata.json"
    )

    ground_truth_path = (
        DATA_DIR
        / "ground_truth.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2
        )

    with open(
        ground_truth_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            records,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # Hard validation.
    # --------------------------------------------------------

    reference_files = list(
        REFERENCE_DIR.glob(
            "*.png"
        )
    )

    search_files = list(
        SEARCH_DIR.glob(
            "*.png"
        )
    )

    assert len(records) == 3 * pairs_per_level
    assert len(clean_records) == (clean_image_count if generate_clean_images else 0)

    for level_name in LEVEL_ORDER:
        assert sum(
            r["difficulty"] == level_name
            for r in records
        ) == pairs_per_level

    # Every sampled parameter is checked against the user's ranges.
    for r in records:
        validate_parameters(
            r["sampled_parameters"]
        )

    all_image_seeds = []

    for r in records:
        all_image_seeds.extend(
            [
                r["seeds"]["reference_sensor"],
                r["seeds"]["search_sensor"]
            ]
        )

    all_image_seeds.extend(
        x["seed"]
        for x in clean_records
    )

    assert len(
        all_image_seeds
    ) == len(
        set(all_image_seeds)
    )

    # Pair sensor seeds are never shared.
    for r in records:
        assert (
            r["seeds"]["reference_sensor"]
            !=
            r["seeds"]["search_sensor"]
        )

    print()
    print("=" * 78)
    print("DATASET COMPLETE + VALIDATED")
    print("=" * 78)
    print(f"Easy noisy pairs     : {pairs_per_level}")
    print(f"Medium noisy pairs   : {pairs_per_level}")
    print(f"High noisy pairs     : {pairs_per_level}")
    print(f"Total noisy pairs    : {3 * pairs_per_level}")
    print(f"Noisy images         : {len(records) * 2}")
    print(f"Clean sanity images  : {len(clean_records)}")
    print(f"TOTAL IMAGES         : {len(records) * 2 + len(clean_records)}")
    print()
    print("Unique image seeds   :", len(all_image_seeds))
    print("Output               :", DATA_DIR.resolve())
    print("=" * 78)

    return metadata


if __name__ == "__main__":
    # Change ONLY this value to control the dataset size.
    # Example: 10 -> 10 Easy + 10 Medium + 10 High = 30 pairs.
    PAIRS_PER_LEVEL = 10

    image_generation(
        pairs_per_level=PAIRS_PER_LEVEL,
        master_seed=987654,
        output_dir="data",
        generate_clean_images=True,
        clean_image_count=3
    )
