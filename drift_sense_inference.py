
"""
DRIFT-SENSE INFERENCE / DATASET DEMO
====================================

This file provides three modes:

1. DATA GENERATION ONLY
   - Ask for pairs per difficulty level.
   - Generate:
       Easy   -> N pairs
       Medium -> N pairs
       High   -> N pairs
   - Print the exact output directory.
   - Create a ZIP of the generated dataset.

2. GENERATE + PREDICT
   - Ask for pairs per difficulty level.
   - Generate the dataset.
   - Pass every generated reference/search pair through the exported CNN pipeline.
   - Compare predicted center against the generator's ground-truth center.
   - Save results.csv and prediction_visualizations/.
   - Create a ZIP of the generated dataset + predictions.

3. USER-PROVIDED IMAGES
   - Ask for a reference image path.
   - Ask for a search image path.
   - Run the complete inference pipeline:
         ZNCC -> candidate peaks -> ECC refinement -> CNN scoring
   - Report the predicted reference center in the search image.
   - Save a visualization with the predicted center.

IMPORTANT FILE LAYOUT
---------------------
Put this file and the generator file in the same folder:

    drift_sense_inference.py
    sem_dataset_generator_reproducible.py
    drift_sense_candidate_cnn.ts

The exported TorchScript CNN is expected to be the model produced by the
training notebook. It expects:
    [N, 2, 64, 64]
where channel 0 = reference/template patch
      channel 1 = candidate search crop

The generator's output path is ALWAYS printed. For example:

    generated_datasets/run_20260818_183000/

Inside it:
    reference/
    search/
    metadata.json
    ground_truth.json

The generator itself accepts output_dir, so inference can explicitly control
where the dataset is written.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------
# Generator import
# ---------------------------------------------------------------------
try:
    from sem_dataset_generator_reproducible import image_generation
except ImportError as exc:
    raise ImportError(
        "Could not import sem_dataset_generator_reproducible.py.\n"
        "Keep sem_dataset_generator_reproducible.py in the same folder "
        "as this inference file."
    ) from exc

# ---------------------------------------------------------------------
# Optional PyTorch import
# ---------------------------------------------------------------------
try:
    import torch
except ImportError:
    torch = None


# =====================================================================
# CONFIGURATION
# =====================================================================

HERE = Path(__file__).resolve().parent

MODEL_PATH = HERE / "drift_sense_candidate_cnn.ts"

# All generated datasets are placed below this folder.
GENERATED_DATASETS_DIR = HERE / "generated_datasets"

# CNN preprocessing from the training notebook.
CNN_INPUT_SIZE = 64

# Coarse template-matching settings from the training notebook.
ROTATION_SEARCH_DEG = 2.0
ROTATION_STEP_DEG = 0.5
SCALE_RANGE = (0.97, 1.03)
SCALE_STEPS = 5
DOWNSCALE_FOR_SPEED = 2

# Candidate settings.
REL_THRESH = 0.85
TOP_K_REFINE = 5

# ECC settings.
ECC_MAX_ITERS = 5000
ECC_EPS = 1e-6
ECC_MOTION = cv2.MOTION_EUCLIDEAN
ECC_MAX_DISPLACEMENT_PX = 20.0
ECC_MIN_CC = 0.5


# =====================================================================
# GENERAL UTILITIES
# =====================================================================

def require_torch():
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for model inference. Install PyTorch first."
        )


def load_gray(path: str | Path) -> np.ndarray:
    """Load an image as uint8 grayscale."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"Could not read image: {path}")

    return img


def make_run_directory() -> Path:
    """
    Create a unique output directory for one inference/data-generation run.
    """
    GENERATED_DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = GENERATED_DATASETS_DIR / f"run_{stamp}"

    counter = 1
    original = run_dir

    while run_dir.exists():
        run_dir = GENERATED_DATASETS_DIR / f"{original.name}_{counter:02d}"
        counter += 1

    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def zip_directory(directory: Path) -> Path:
    """
    Zip a generated dataset/result directory.

    Returns the .zip path.
    """
    directory = directory.resolve()
    archive_base = directory.parent / directory.name
    zip_path = Path(
        shutil.make_archive(
            str(archive_base),
            "zip",
            root_dir=str(directory.parent),
            base_dir=directory.name,
        )
    )
    return zip_path


# =====================================================================
# TEMPLATE MATCHING
# =====================================================================

def rotate_scale_template(
    template: np.ndarray,
    angle_deg: float,
    scale: float,
) -> np.ndarray:
    """
    Same rotation/scale operation used by the trained pipeline.
    """
    h, w = template.shape
    center = (w / 2, h / 2)

    M = cv2.getRotationMatrix2D(center, angle_deg, scale)

    pad = int(0.15 * max(h, w))

    M[0, 2] += pad
    M[1, 2] += pad

    out = cv2.warpAffine(
        template,
        M,
        (w + 2 * pad, h + 2 * pad),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Crop back to original size.
    out = out[pad:pad + h, pad:pad + w]

    return out


def zncc_match(
    search_img: np.ndarray,
    template_img: np.ndarray,
) -> np.ndarray:
    return cv2.matchTemplate(
        search_img,
        template_img,
        cv2.TM_CCOEFF_NORMED,
    )


def multi_transform_zncc(
    search_img: np.ndarray,
    ref_img: np.ndarray,
    rot_range_deg: float = ROTATION_SEARCH_DEG,
    rot_step_deg: float = ROTATION_STEP_DEG,
    scale_range: tuple[float, float] = SCALE_RANGE,
    scale_steps: int = SCALE_STEPS,
    downscale_for_speed: int = DOWNSCALE_FOR_SPEED,
):
    """
    Coarse multi-rotation / multi-scale ZNCC search.
    """
    angles = np.arange(
        -rot_range_deg,
        rot_range_deg + 1e-6,
        rot_step_deg,
    )

    scales = np.linspace(
        scale_range[0],
        scale_range[1],
        scale_steps,
    )

    ds = max(1, int(downscale_for_speed))

    small_search = cv2.resize(
        search_img,
        (
            search_img.shape[1] // ds,
            search_img.shape[0] // ds,
        ),
    )

    small_ref = cv2.resize(
        ref_img,
        (
            ref_img.shape[1] // ds,
            ref_img.shape[0] // ds,
        ),
    )

    best_score = -1.0
    best_angle = 0.0
    best_scale = 1.0

    for angle in angles:
        for scale in scales:
            templ = rotate_scale_template(
                small_ref,
                angle,
                scale,
            )

            if (
                templ.shape[0] >= small_search.shape[0]
                or templ.shape[1] >= small_search.shape[1]
            ):
                continue

            result = zncc_match(
                small_search,
                templ,
            )

            score = float(result.max())

            if score > best_score:
                best_score = score
                best_angle = float(angle)
                best_scale = float(scale)

    templ_full = rotate_scale_template(
        ref_img,
        best_angle,
        best_scale,
    )

    if (
        templ_full.shape[0] >= search_img.shape[0]
        or templ_full.shape[1] >= search_img.shape[1]
    ):
        templ_full = ref_img

    full_result = zncc_match(
        search_img,
        templ_full,
    )

    return (
        full_result,
        templ_full,
        best_angle,
        best_scale,
    )


def find_candidate_peaks(
    corr_map: np.ndarray,
    template_shape: tuple[int, int],
    rel_thresh: float = REL_THRESH,
    nms_radius: int | None = None,
):
    """
    Extract several strong ZNCC peaks instead of trusting only one peak.
    """
    th, tw = template_shape

    if nms_radius is None:
        nms_radius = max(th, tw) // 2

    global_max = float(corr_map.max())

    # Handle pathological maps defensively.
    if not np.isfinite(global_max):
        return []

    thresh = rel_thresh * global_max

    ys, xs = np.where(corr_map >= thresh)

    if len(ys) == 0:
        return []

    scores = corr_map[ys, xs]

    order = np.argsort(-scores)

    ys = ys[order]
    xs = xs[order]
    scores = scores[order]

    kept = []

    for y, x, s in zip(ys, xs, scores):
        if all(
            (ky - y) ** 2 + (kx - x) ** 2 >= nms_radius ** 2
            for ky, kx, _ in kept
        ):
            kept.append(
                (
                    int(y),
                    int(x),
                    float(s),
                )
            )

    return [
        {
            "top_left": (x, y),
            "center_x": x + tw / 2.0,
            "center_y": y + th / 2.0,
            "score": float(s),
        }
        for y, x, s in kept
    ]


# =====================================================================
# ECC REFINEMENT
# =====================================================================

def ecc_refine(
    template_img: np.ndarray,
    search_img: np.ndarray,
    top_left_xy: tuple[int, int],
    motion=ECC_MOTION,
    max_iters: int = ECC_MAX_ITERS,
    eps: float = ECC_EPS,
    max_disp_px: float = ECC_MAX_DISPLACEMENT_PX,
    min_cc: float = ECC_MIN_CC,
):
    """
    Refine a coarse candidate using cv2.findTransformECC.

    Returns None if ECC should not be trusted.
    """
    th, tw = template_img.shape

    x0 = int(round(top_left_xy[0]))
    y0 = int(round(top_left_xy[1]))

    x1 = x0 + tw
    y1 = y0 + th

    if (
        x0 < 0
        or y0 < 0
        or x1 > search_img.shape[1]
        or y1 > search_img.shape[0]
    ):
        return None

    crop = search_img[y0:y1, x0:x1]

    if crop.shape != template_img.shape:
        return None

    t = template_img.astype(np.float32)
    c = crop.astype(np.float32)

    t_range = float(t.max() - t.min())
    c_range = float(c.max() - c.min())

    if t_range < 1e-3 or c_range < 1e-3:
        return None

    t = (t - t.min()) / t_range
    c = (c - c.min()) / c_range

    warp = np.eye(
        2,
        3,
        dtype=np.float32,
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        max_iters,
        eps,
    )

    try:
        cc, warp = cv2.findTransformECC(
            t,
            c,
            warp,
            motion,
            criteria,
            None,
            1,
        )
    except cv2.error:
        return None

    cc = float(cc)

    if not np.isfinite(cc):
        return None

    if cc < min_cc:
        return None

    # Translation component of the Euclidean warp.
    dx = float(warp[0, 2])
    dy = float(warp[1, 2])

    displacement = math.hypot(dx, dy)

    if displacement > max_disp_px:
        return None

    # The crop was taken at (x0, y0).
    # ECC gives the displacement of the template within that crop.
    center_x = x0 + tw / 2.0 + dx
    center_y = y0 + th / 2.0 + dy

    return {
        "center_x": float(center_x),
        "center_y": float(center_y),
        "ecc_score": cc,
        "ecc_dx": dx,
        "ecc_dy": dy,
    }


# =====================================================================
# EXPORTED CNN
# =====================================================================

def load_exported_cnn(
    model_path: str | Path = MODEL_PATH,
):
    """
    Load the TorchScript model exported by the training notebook.
    """
    require_torch()

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            "\nExported CNN was not found.\n"
            f"Expected:\n    {model_path}\n\n"
            "Run the training notebook's FINAL MODEL EXPORT cell first, "
            "then place drift_sense_candidate_cnn.ts beside this file."
        )

    model = torch.jit.load(
        str(model_path),
        map_location="cpu",
    )

    model.eval()

    return model


def to_tensor_patch(
    patch: np.ndarray,
    size: int = CNN_INPUT_SIZE,
) -> np.ndarray:
    """
    EXACT preprocessing used by CandidateDataset:
        resize -> float32 -> divide by 255
    """
    resized = cv2.resize(
        patch,
        (size, size),
        interpolation=cv2.INTER_LINEAR,
    )

    arr = resized.astype(
        np.float32
    ) / 255.0

    return arr


def score_candidate_with_exported_cnn(
    template_patch: np.ndarray,
    crop_patch: np.ndarray,
    model,
) -> float:
    """
    Score one reference/candidate pair using the exported CNN.
    """
    t = to_tensor_patch(
        template_patch,
        CNN_INPUT_SIZE,
    )

    c = to_tensor_patch(
        crop_patch,
        CNN_INPUT_SIZE,
    )

    x = np.stack(
        [t, c],
        axis=0,
    ).astype(
        np.float32
    )

    x = torch.from_numpy(
        x
    ).unsqueeze(
        0
    )

    with torch.no_grad():
        logit = model(x).reshape(-1)[0]
        probability = torch.sigmoid(logit).item()

    return float(probability)


# =====================================================================
# FULL CNN LOCALIZER
# =====================================================================

def localize_with_exported_cnn(
    ref_img: np.ndarray,
    search_img: np.ndarray,
    model,
    rel_thresh: float = REL_THRESH,
    top_k_refine: int = TOP_K_REFINE,
):
    """
    Complete trained-model inference:

        reference
             |
             v
        ZNCC search
             |
             v
       candidate peaks
             |
             v
        ECC refinement
             |
             v
       CNN candidate scoring
             |
             v
      highest CNN score
             |
             v
       predicted center
    """
    start = time.perf_counter()

    (
        corr_map,
        templ_used,
        best_angle,
        best_scale,
    ) = multi_transform_zncc(
        search_img,
        ref_img,
    )

    peaks = find_candidate_peaks(
        corr_map,
        templ_used.shape,
        rel_thresh=rel_thresh,
    )

    if len(peaks) == 0:
        _, max_val, _, max_loc = cv2.minMaxLoc(
            corr_map
        )

        th, tw = templ_used.shape

        peaks = [
            {
                "top_left": max_loc,
                "center_x": max_loc[0] + tw / 2.0,
                "center_y": max_loc[1] + th / 2.0,
                "score": float(max_val),
            }
        ]

    top_peaks = sorted(
        peaks,
        key=lambda p: -p["score"],
    )[:top_k_refine]

    th, tw = templ_used.shape

    candidates = []

    for candidate_index, p in enumerate(top_peaks):
        x0, y0 = p["top_left"]

        x1 = x0 + tw
        y1 = y0 + th

        if (
            x0 < 0
            or y0 < 0
            or x1 > search_img.shape[1]
            or y1 > search_img.shape[0]
        ):
            continue

        crop = search_img[
            y0:y1,
            x0:x1,
        ]

        if crop.shape != templ_used.shape:
            continue

        ecc = ecc_refine(
            templ_used,
            search_img,
            p["top_left"],
        )

        if ecc is None:
            center_x = p["center_x"]
            center_y = p["center_y"]
            ecc_score = None
            refined = False
        else:
            center_x = ecc["center_x"]
            center_y = ecc["center_y"]
            ecc_score = ecc["ecc_score"]
            refined = True

        cnn_score = score_candidate_with_exported_cnn(
            templ_used,
            crop,
            model,
        )

        candidates.append(
            {
                "candidate_index": candidate_index,
                "coarse_x": float(p["center_x"]),
                "coarse_y": float(p["center_y"]),
                "coarse_zncc": float(p["score"]),
                "center_x": float(center_x),
                "center_y": float(center_y),
                "ecc_score": ecc_score,
                "refined": refined,
                "cnn_score": float(cnn_score),
            }
        )

    if not candidates:
        raise RuntimeError(
            "No usable candidate was produced by template matching."
        )

    # CNN is the final discriminator.
    best = max(
        candidates,
        key=lambda x: x["cnn_score"],
    )

    elapsed = time.perf_counter() - start

    return {
        "predicted_x": best["center_x"],
        "predicted_y": best["center_y"],
        "cnn_score": best["cnn_score"],
        "was_refined": best["refined"],
        "matched_angle_deg": best_angle,
        "matched_scale": best_scale,
        "template_shape": tuple(templ_used.shape),
        "num_candidate_peaks": len(peaks),
        "num_candidates_scored": len(candidates),
        "compute_time_sec": elapsed,
        "candidates": candidates,
    }


# =====================================================================
# VISUALIZATION
# =====================================================================

def save_prediction_visualization(
    search_img: np.ndarray,
    predicted_x: float,
    predicted_y: float,
    template_shape: tuple[int, int] | None,
    output_path: str | Path,
    ground_truth: tuple[float, float] | None = None,
):
    """
    Save a visualization of the predicted center.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = Image.fromarray(
        search_img
    ).convert(
        "RGB"
    )

    draw = ImageDraw.Draw(
        image
    )

    # Red center cross.
    cx = int(round(predicted_x))
    cy = int(round(predicted_y))

    cross = 12

    draw.line(
        [(cx - cross, cy), (cx + cross, cy)],
        fill=(255, 0, 0),
        width=3,
    )

    draw.line(
        [(cx, cy - cross), (cx, cy + cross)],
        fill=(255, 0, 0),
        width=3,
    )

    # Red bounding box corresponding to the reference template.
    if template_shape is not None:
        th, tw = template_shape

        x0 = int(round(predicted_x - tw / 2))
        y0 = int(round(predicted_y - th / 2))
        x1 = x0 + tw
        y1 = y0 + th

        draw.rectangle(
            [x0, y0, x1, y1],
            outline=(255, 0, 0),
            width=2,
        )

    # Ground truth is optional and only exists for generated data.
    if ground_truth is not None:
        gx = int(round(ground_truth[0]))
        gy = int(round(ground_truth[1]))

        draw.line(
            [(gx - cross, gy), (gx + cross, gy)],
            fill=(0, 255, 0),
            width=3,
        )

        draw.line(
            [(gx, gy - cross), (gx, gy + cross)],
            fill=(0, 255, 0),
            width=3,
        )

    image.save(
        output_path
    )


# =====================================================================
# DATASET GENERATION
# =====================================================================

def generate_dataset_for_run(
    pairs_per_level: int,
    master_seed: int,
    run_dir: Path,
):
    """
    Call the user's generator with an explicit output directory.

    This makes the output location unambiguous.
    """
    if pairs_per_level <= 0:
        raise ValueError(
            "pairs_per_level must be greater than zero."
        )

    run_dir = Path(run_dir).resolve()

    print()
    print("=" * 78)
    print("DATASET GENERATION")
    print("=" * 78)
    print(f"Pairs per level : {pairs_per_level}")
    print(f"Easy            : {pairs_per_level}")
    print(f"Medium          : {pairs_per_level}")
    print(f"High            : {pairs_per_level}")
    print(f"Total pairs     : {3 * pairs_per_level}")
    print(f"Output directory: {run_dir}")
    print("=" * 78)
    print()

    # The generator creates:
    #   run_dir/reference
    #   run_dir/search
    #   run_dir/metadata.json
    #   run_dir/ground_truth.json
    image_generation(
        pairs_per_level=pairs_per_level,
        master_seed=master_seed,
        output_dir=run_dir,
        generate_clean_images=True,
        clean_image_count=3,
    )

    print()
    print("=" * 78)
    print("DATASET READY")
    print("=" * 78)
    print(f"Dataset directory: {run_dir}")
    print(f"Reference images : {run_dir / 'reference'}")
    print(f"Search images    : {run_dir / 'search'}")
    print(f"Metadata         : {run_dir / 'metadata.json'}")
    print(f"Ground truth     : {run_dir / 'ground_truth.json'}")
    print("=" * 78)

    return run_dir


# =====================================================================
# OPTION 1
# =====================================================================

def option_1_generate_only():
    print()
    print("OPTION 1 — DATA GENERATION ONLY")
    print()

    pairs_per_level = int(
        input(
            "How many image pairs per level? "
            "(Easy/Medium/High each get this many): "
        ).strip()
    )

    seed_text = input(
        "Master seed [987654]: "
    ).strip()

    master_seed = (
        int(seed_text)
        if seed_text
        else 987654
    )

    run_dir = make_run_directory()

    generate_dataset_for_run(
        pairs_per_level,
        master_seed,
        run_dir,
    )

    zip_path = zip_directory(
        run_dir
    )

    print()
    print("Generated dataset ZIP:")
    print(f"    {zip_path}")

    print()
    print("You can now use the images in:")
    print(f"    {run_dir / 'reference'}")
    print(f"    {run_dir / 'search'}")


# =====================================================================
# OPTION 2
# =====================================================================

def load_generated_pairs(
    dataset_dir: Path,
):
    """
    Read the generator's ground_truth.json and return image pairs.
    """
    ground_truth_path = (
        dataset_dir / "ground_truth.json"
    )

    if not ground_truth_path.exists():
        raise FileNotFoundError(
            f"ground_truth.json not found in {dataset_dir}"
        )

    with open(
        ground_truth_path,
        "r",
        encoding="utf-8",
    ) as f:
        records = json.load(f)

    pairs = []

    for record in records:
        ref_path = (
            dataset_dir
            / record["reference_file"]
        )

        search_path = (
            dataset_dir
            / record["search_file"]
        )

        gt = record[
            "ground_truth"
        ][
            "reference_center_in_search"
        ]

        pairs.append(
            {
                "pair_id": record["pair_id"],
                "difficulty": record["difficulty"],
                "reference_path": ref_path,
                "search_path": search_path,
                "gt_x": float(gt[0]),
                "gt_y": float(gt[1]),
            }
        )

    return pairs


def option_2_generate_and_predict():
    print()
    print("OPTION 2 — GENERATE DATASET + PREDICT")
    print()

    pairs_per_level = int(
        input(
            "How many image pairs per level? "
            "(Easy/Medium/High each get this many): "
        ).strip()
    )

    seed_text = input(
        "Master seed [987654]: "
    ).strip()

    master_seed = (
        int(seed_text)
        if seed_text
        else 987654
    )

    model_path_text = input(
        f"Model path [{MODEL_PATH}]: "
    ).strip()

    model_path = (
        Path(model_path_text).expanduser()
        if model_path_text
        else MODEL_PATH
    )

    model = load_exported_cnn(
        model_path
    )

    run_dir = make_run_directory()

    dataset_dir = generate_dataset_for_run(
        pairs_per_level,
        master_seed,
        run_dir,
    )

    pairs = load_generated_pairs(
        dataset_dir
    )

    viz_dir = (
        dataset_dir
        / "prediction_visualizations"
    )

    viz_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    print()
    print("=" * 78)
    print("RUNNING MODEL ON GENERATED DATASET")
    print("=" * 78)

    for i, pair in enumerate(
        pairs,
        start=1,
    ):
        ref = load_gray(
            pair["reference_path"]
        )

        search = load_gray(
            pair["search_path"]
        )

        out = localize_with_exported_cnn(
            ref,
            search,
            model,
        )

        error_px = float(
            np.hypot(
                out["predicted_x"] - pair["gt_x"],
                out["predicted_y"] - pair["gt_y"],
            )
        )

        results.append(
            {
                "pair_id": pair["pair_id"],
                "difficulty": pair["difficulty"],
                "predicted_x": out["predicted_x"],
                "predicted_y": out["predicted_y"],
                "ground_truth_x": pair["gt_x"],
                "ground_truth_y": pair["gt_y"],
                "error_px": error_px,
                "cnn_score": out["cnn_score"],
                "zncc_candidate_count": out["num_candidate_peaks"],
                "cnn_candidates_scored": out["num_candidates_scored"],
                "ecc_refined": out["was_refined"],
                "time_sec": out["compute_time_sec"],
            }
        )

        viz_path = (
            viz_dir
            / f"{pair['pair_id']}_prediction.png"
        )

        save_prediction_visualization(
            search,
            out["predicted_x"],
            out["predicted_y"],
            out["template_shape"],
            viz_path,
            ground_truth=(
                pair["gt_x"],
                pair["gt_y"],
            ),
        )

        print(
            f"[{i:03d}/{len(pairs):03d}] "
            f"{pair['difficulty']:6s} "
            f"{pair['pair_id']} | "
            f"pred=({out['predicted_x']:.2f}, "
            f"{out['predicted_y']:.2f}) | "
            f"gt=({pair['gt_x']:.2f}, "
            f"{pair['gt_y']:.2f}) | "
            f"error={error_px:.3f}px | "
            f"CNN={out['cnn_score']:.4f}"
        )

    # -------------------------------------------------------------
    # Save CSV
    # -------------------------------------------------------------
    csv_path = (
        dataset_dir
        / "prediction_results.csv"
    )

    if results:
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(results[0].keys()),
            )
            writer.writeheader()
            writer.writerows(results)

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------
    print()
    print("=" * 78)
    print("PREDICTION SUMMARY")
    print("=" * 78)

    errors = [
        r["error_px"]
        for r in results
    ]

    if errors:
        print(
            f"Overall mean error   : {np.mean(errors):.3f} px"
        )
        print(
            f"Overall median error : {np.median(errors):.3f} px"
        )

        for tol in [1, 2, 5, 15]:
            success = (
                100.0
                * sum(e <= tol for e in errors)
                / len(errors)
            )
            print(
                f"Success @ {tol:2d}px       : {success:.2f}%"
            )

    for level in [
        "Easy",
        "Medium",
        "High",
    ]:
        level_errors = [
            r["error_px"]
            for r in results
            if r["difficulty"] == level
        ]

        if level_errors:
            print(
                f"{level:6s} | "
                f"n={len(level_errors):3d} | "
                f"mean={np.mean(level_errors):.3f}px | "
                f"median={np.median(level_errors):.3f}px"
            )

    print()
    print(f"Results CSV        : {csv_path}")
    print(f"Visualizations     : {viz_dir}")
    print(f"Dataset directory  : {dataset_dir}")

    zip_path = zip_directory(
        dataset_dir
    )

    print(f"Complete ZIP       : {zip_path}")
    print("=" * 78)


# =====================================================================
# OPTION 3
# =====================================================================

def option_3_user_images():
    print()
    print("OPTION 3 — USER-PROVIDED IMAGES")
    print()

    ref_path = Path(
        input(
            "Path to REFERENCE image: "
        ).strip()
    ).expanduser()

    search_path = Path(
        input(
            "Path to SEARCH image: "
        ).strip()
    ).expanduser()

    model_path_text = input(
        f"Model path [{MODEL_PATH}]: "
    ).strip()

    model_path = (
        Path(model_path_text).expanduser()
        if model_path_text
        else MODEL_PATH
    )

    model = load_exported_cnn(
        model_path
    )

    ref = load_gray(
        ref_path
    )

    search = load_gray(
        search_path
    )

    print()
    print("=" * 78)
    print("RUNNING INFERENCE")
    print("=" * 78)

    out = localize_with_exported_cnn(
        ref,
        search,
        model,
    )

    print()
    print(
        f"Predicted reference center:"
    )
    print(
        f"    X = {out['predicted_x']:.4f} px"
    )
    print(
        f"    Y = {out['predicted_y']:.4f} px"
    )

    print()
    print(
        f"CNN confidence          : {out['cnn_score']:.6f}"
    )
    print(
        f"ZNCC candidate peaks    : {out['num_candidate_peaks']}"
    )
    print(
        f"Candidates scored by CNN: {out['num_candidates_scored']}"
    )
    print(
        f"ECC refinement used     : {out['was_refined']}"
    )
    print(
        f"Matched rotation        : {out['matched_angle_deg']:.4f} deg"
    )
    print(
        f"Matched scale            : {out['matched_scale']:.6f}"
    )
    print(
        f"Inference time           : {out['compute_time_sec']:.4f} sec"
    )

    print()
    print("Candidate scores:")

    for candidate in sorted(
        out["candidates"],
        key=lambda x: -x["cnn_score"],
    ):
        print(
            f"  candidate {candidate['candidate_index']:02d} | "
            f"ZNCC={candidate['coarse_zncc']:.4f} | "
            f"CNN={candidate['cnn_score']:.4f} | "
            f"center=({candidate['center_x']:.2f}, "
            f"{candidate['center_y']:.2f})"
        )

    output_dir = (
        HERE / "user_inference_results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = time.strftime(
        "%Y%m%d_%H%M%S"
    )

    visualization_path = (
        output_dir
        / f"prediction_{timestamp}.png"
    )

    save_prediction_visualization(
        search,
        out["predicted_x"],
        out["predicted_y"],
        out["template_shape"],
        visualization_path,
    )

    result_json = (
        output_dir
        / f"prediction_{timestamp}.json"
    )

    serializable = {
        k: v
        for k, v in out.items()
        if k != "candidates"
    }

    serializable["candidates"] = out[
        "candidates"
    ]

    with open(
        result_json,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            serializable,
            f,
            indent=2,
        )

    print()
    print(
        f"Visualization saved to:"
    )
    print(
        f"    {visualization_path}"
    )

    print(
        f"Prediction JSON saved to:"
    )
    print(
        f"    {result_json}"
    )

    print("=" * 78)


# =====================================================================
# MAIN MENU
# =====================================================================

def main():
    print()
    print("=" * 78)
    print("DRIFT-SENSE — DATA GENERATION + MODEL INFERENCE")
    print("=" * 78)
    print()
    print("What do you want to do?")
    print()
    print("  1. Generate a dataset only")
    print("  2. Generate a dataset + run the trained model")
    print("  3. Give my own reference + search images")
    print("  0. Exit")
    print()

    choice = input(
        "Enter your choice: "
    ).strip()

    if choice == "1":
        option_1_generate_only()

    elif choice == "2":
        option_2_generate_and_predict()

    elif choice == "3":
        option_3_user_images()

    elif choice == "0":
        print("Exiting.")

    else:
        print(
            "Invalid choice. Please run the file again and choose 0, 1, 2, or 3."
        )


if __name__ == "__main__":
    main()
