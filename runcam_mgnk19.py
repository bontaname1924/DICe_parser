"""Aqsuite acquisition and image-preparation suite v1 for Allied Vision Alvium 1800 U-319m.

Purpose
-------
- Apply a deterministic full-resolution Mono12 baseline.
- Provide a minimal live setup window for exposure and gain.
- Lock settings before the existing 10-second active preheat.
- Maintain continuous acquisition during the indefinite holding period.
- Save verified, unscaled uint16 TIFF test images until Ctrl+C.

This script intentionally generates no DICe or post-processing scripts.
"""
from __future__ import annotations

import csv
import hashlib
import json
import py_compile
import os
from multiprocessing import shared_memory
import queue
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import vmbpy

# =============================================================================
# USER CONFIGURATION
# =============================================================================
EXPECTED_CAMERA_MODEL = "1800 U-319m"  # exact model; serial is observed only

PIXEL_FORMAT = "Mono12"
EXPECTED_WIDTH = 2064
EXPECTED_HEIGHT = 1544
EXPECTED_EFFECTIVE_MAX = 4095

DEFAULT_EXPOSURE_US = 1_500.0
DEFAULT_GAIN_DB = 0.0
FIXED_BLACK_LEVEL = 0.0
EXPOSURE_SELECTION_MIN_US = 1000
EXPOSURE_SELECTION_MAX_US = 2000

# Camera retrieval remains at 10 fps throughout preheat, thermal hold, and
# experiment capture. Only the image-saving interval expands over time.
BACKGROUND_FRAME_INTERVAL_S = 1.0/20.0  # 1 second / division = FPS e.g. 1/15=15FPS
PREHEAT_DURATION_S = 10.0

# Experiment image-saving schedule.
INITIAL_SAVE_INTERVAL_S = 0.1       # 10 saved images/s
INITIAL_SAVE_DURATION_S = 60.0      # hold 10 fps saving for one minute
GRADUAL_GROWTH_DURATION_S = 20.0 * 60.0
GRADUAL_INTERVAL_MULTIPLIER = 1.01  # +1% after each saved image
LONG_INTERVAL_MULTIPLIER = 1.10     # +10% after each saved image
MAX_SAVE_INTERVAL_S = 20.0 * 60.0   # 20 minutes
TEMPERATURE_POLL_INTERVAL_S = 5.0
FRAME_TIMEOUT_MS = 1000
# Unbounded queues. Write entries are full frames; audit entries are lightweight.
WRITE_QUEUE_CAPACITY = 0
AUDIT_QUEUE_CAPACITY = 0
QUEUE_DEPTH_WARNING = 128
QUEUE_WARNING_REPEAT_S = 30.0
AUDIT_PAUSE_WRITE_QUEUE_DEPTH = 32
AUDIT_RESUME_WRITE_QUEUE_DEPTH = 16
AUDIT_PRESSURE_SLEEP_S = 0.05

SHOW_SATURATION_OVERLAY = True
SATURATION_THRESHOLD = 4095
TIFF_LEFT_SHIFT_BITS = 4  # Store Mono12 across the full uint16 range for normal TIFF viewing.
PREVIEW_WINDOW = "aqsuite - Alvium U-319m exposure and gain setup"

# Deterministic feature settings. Unsupported optional features are recorded.
OPTIONAL_BASELINE = {
    "ExposureAuto": "Off",
    "GainAuto": "Off",
    "Gamma": 1.0,
    "BlackLevel": FIXED_BLACK_LEVEL,
    "OffsetX": 0,
    "OffsetY": 0,
    "BinningHorizontal": 1,
    "BinningVertical": 1,
    "DecimationHorizontal": 1,
    "DecimationVertical": 1,
}


SUITE_NAME = "aqsuite"
SUITE_VERSION = '2026-12-17-v30-k19-live-monitor-r14'
IMG_PREP_SOURCE = '#!/usr/bin/env python3\n"""Prepare Alvium Mono12 TIFF images for later monitoring and DICe processing.\n\nWorkflow\n--------\n1. Discover image_#####.tif acquisition images beside this script.\n2. Verify uint16 TIFF structure and acquisition ledger correspondence.\n3. Estimate integer-only vertical motion relative to the first image.\n4. Stage verified stabilised copies, archive masters in original_images, and promote stabilised TIFFs to the experiment home.\n5. Record every correction and exact-copy check in metrics/stabilisation_log.csv.\n6. Open an image-range and ROI-selection interface.\n7. Save the selection to metrics/imgprep_config.json and preview PNG files.\n\nThe acquisition TIFF encoding is expected to be camera Mono12 digital numbers\nleft-shifted by four bits. Stabilisation copies stored uint16 values exactly and\nnever interpolates image data.\n"""\nfrom __future__ import annotations\n\nimport argparse\nimport csv\nimport hashlib\nimport json\nimport math\nimport os\nimport re\nimport shutil\nfrom dataclasses import dataclass\nfrom pathlib import Path\n\nimport cv2\nimport numpy as np\n\nBUILD = "2026-11-05-imgprep-tiff16-r3"\nIMAGE_RE = re.compile(r"image_(\\d{5})\\.tif{1,2}", re.IGNORECASE)\nEXPECTED_DTYPE = np.uint16\nEXPECTED_WIDTH = 2064\nEXPECTED_HEIGHT = 1544\nTIFF_LEFT_SHIFT_BITS = 4\nCAMERA_DN_MAX = 4095\nSTORED_MAX = CAMERA_DN_MAX << TIFF_LEFT_SHIFT_BITS\n\nORIGINAL_DIRNAME = "original_images"\nMETRICS_DIRNAME = "metrics"\nRESULTS_DIRNAME = "results"\nSTAGING_DIRNAME = ".stabilised_staging"\nLOG_NAME = "stabilisation_log.csv"\nCONFIG_NAME = "imgprep_config.json"\nREFERENCE_PREVIEW_NAME = "reference_roi.png"\n\nWIN = f"AZ31 TIFF Image Preparation [{BUILD}]"\nDISPLAY_MAX_W = 1200\nDISPLAY_MAX_H = 800\nJUMP = 10\nLEFT_KEYS = {2424832, 65361}\nRIGHT_KEYS = {2555904, 65363}\nUP_KEYS = {2490368, 65362}\nDOWN_KEYS = {2621440, 65364}\nBACK_KEYS = {8, 127}\n\n\n@dataclass(frozen=True)\nclass TrackingResult:\n    lag_y: int\n    score: float\n    second_score: float\n    confidence_margin: float\n\n\ndef image_index(path: Path) -> int:\n    match = IMAGE_RE.fullmatch(path.name)\n    if not match:\n        raise ValueError(f"Not a numbered acquisition TIFF: {path.name}")\n    return int(match.group(1))\n\n\ndef acquisition_files(directory: Path) -> list[Path]:\n    if not directory.is_dir():\n        return []\n    return sorted(\n        (p for p in directory.iterdir() if p.is_file() and IMAGE_RE.fullmatch(p.name)),\n        key=image_index,\n    )\n\n\ndef source_files_for_run(work: Path) -> list[Path]:\n    originals = acquisition_files(work / ORIGINAL_DIRNAME)\n    root_images = acquisition_files(work)\n    if originals and root_images:\n        original_names = {p.name for p in originals}\n        root_names = {p.name for p in root_images}\n        if original_names != root_names:\n            raise RuntimeError(\n                "Both root TIFFs and original_images exist with different inventories. "\n                "Resolve the partial promotion before continuing."\n            )\n        # A completed promotion is identified by the log; otherwise fail safely.\n        if (work / METRICS_DIRNAME / LOG_NAME).is_file():\n            return originals\n        raise RuntimeError("Both root TIFFs and original_images exist before preparation completed")\n    return originals or root_images\n\n\ndef load_tiff(path: Path) -> np.ndarray:\n    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)\n    if image is None:\n        raise OSError(f"Could not read TIFF: {path}")\n    if image.ndim == 3 and image.shape[2] == 1:\n        image = image[:, :, 0]\n    if image.ndim != 2 or image.dtype != EXPECTED_DTYPE:\n        raise ValueError(f"Expected one-channel uint16 TIFF, got {image.shape}/{image.dtype}: {path.name}")\n    if image.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH):\n        raise ValueError(\n            f"Expected {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}, got {image.shape[1]}x{image.shape[0]}: {path.name}"\n        )\n    maximum = int(image.max())\n    if maximum > STORED_MAX:\n        raise ValueError(f"Stored value {maximum} exceeds expected Mono12<<4 maximum {STORED_MAX}: {path.name}")\n    # Correct left-shift encoding leaves the low four bits clear.\n    if np.any(image & np.uint16((1 << TIFF_LEFT_SHIFT_BITS) - 1)):\n        raise ValueError(f"TIFF values are not consistently Mono12 left-shifted by four bits: {path.name}")\n    return image\n\n\ndef save_tiff_verified(path: Path, image: np.ndarray) -> None:\n    path.parent.mkdir(parents=True, exist_ok=True)\n    temp = path.with_name(path.stem + ".tmp.tif")\n    if not cv2.imwrite(str(temp), image):\n        raise OSError(f"Could not write TIFF: {temp}")\n    reopened = load_tiff(temp)\n    if not np.array_equal(reopened, image):\n        temp.unlink(missing_ok=True)\n        raise RuntimeError(f"TIFF round-trip changed pixels: {path.name}")\n    os.replace(temp, path)\n\n\ndef camera_dn(image: np.ndarray) -> np.ndarray:\n    return np.right_shift(image, TIFF_LEFT_SHIFT_BITS)\n\n\ndef display_bgr(image: np.ndarray) -> np.ndarray:\n    # Stored TIFF is already Mono12 shifted across uint16; high byte is display-ready.\n    display8 = np.right_shift(image, 8).astype(np.uint8)\n    return cv2.cvtColor(display8, cv2.COLOR_GRAY2BGR)\n\n\ndef edge_profile(image: np.ndarray, x0: int, x1: int) -> np.ndarray:\n    grey = camera_dn(image).astype(np.float64)\n    rows = np.mean(grey[:, x0:x1], axis=1)\n    rows = np.convolve(rows, np.ones(7, dtype=np.float64) / 7.0, mode="same")\n    edge = np.gradient(rows)\n    edge -= edge.mean()\n    norm = np.linalg.norm(edge)\n    if norm == 0:\n        raise ValueError("No detectable specimen boundary signal in the tracking band")\n    return edge / norm\n\n\ndef overlap(ref: np.ndarray, cur: np.ndarray, lag: int, margin: int):\n    lo, hi = margin, len(ref) - margin\n    if lag >= 0:\n        return ref[lo:hi-lag], cur[lo+lag:hi]\n    return ref[lo-lag:hi], cur[lo:hi+lag]\n\n\ndef correlation(a: np.ndarray, b: np.ndarray) -> float:\n    if len(a) < 8:\n        return -np.inf\n    a = a - a.mean()\n    b = b - b.mean()\n    denominator = np.linalg.norm(a) * np.linalg.norm(b)\n    return float(np.dot(a, b) / denominator) if denominator else -np.inf\n\n\ndef estimate_lag(ref: np.ndarray, cur: np.ndarray, max_shift: int, margin: int) -> TrackingResult:\n    candidates = []\n    for lag in range(-max_shift, max_shift + 1):\n        a, b = overlap(ref, cur, lag, margin)\n        candidates.append((correlation(a, b), lag))\n    candidates.sort(reverse=True)\n    best_score, best_lag = candidates[0]\n    second_score = candidates[1][0]\n    return TrackingResult(best_lag, best_score, second_score, best_score - second_score)\n\n\ndef translate_y_integer(image: np.ndarray, correction: int):\n    height = image.shape[0]\n    if abs(correction) >= height:\n        raise ValueError(f"Vertical correction {correction} removes the complete image")\n    output = np.zeros_like(image)\n    if correction == 0:\n        output[...] = image\n        return output, (0, height), (0, height)\n    if correction > 0:\n        source_rows = (0, height - correction)\n        destination_rows = (correction, height)\n    else:\n        source_rows = (-correction, height)\n        destination_rows = (0, height + correction)\n    output[destination_rows[0]:destination_rows[1]] = image[source_rows[0]:source_rows[1]]\n    return output, source_rows, destination_rows\n\n\ndef row_hash(image: np.ndarray, rows: tuple[int, int]) -> str:\n    block = np.ascontiguousarray(image[rows[0]:rows[1]])\n    return hashlib.sha256(block.tobytes()).hexdigest()\n\n\ndef read_ledger_indices(work: Path) -> set[int] | None:\n    path = work / METRICS_DIRNAME / "master_log.csv"\n    if not path.is_file():\n        print("[INFO] master_log.csv is absent; filename-only validation will be used.")\n        return None\n    indices = set()\n    with path.open("r", encoding="utf-8-sig", newline="") as handle:\n        reader = csv.DictReader(handle)\n        if not reader.fieldnames or "Image_Number" not in reader.fieldnames:\n            raise ValueError("master_log.csv lacks Image_Number")\n        for row in reader:\n            index = int(row["Image_Number"])\n            if index in indices:\n                raise ValueError(f"Duplicate Image_Number in master_log.csv: {index}")\n            indices.add(index)\n    return indices\n\n\ndef validate_sequence(work: Path, files: list[Path]) -> None:\n    if not files:\n        raise FileNotFoundError(f"No image_#####.tif files found beside {Path(__file__).name}")\n    file_indices = {image_index(path) for path in files}\n    ledger_indices = read_ledger_indices(work)\n    if ledger_indices is not None:\n        absent_from_ledger = sorted(file_indices - ledger_indices)\n        absent_from_disk = sorted(ledger_indices - file_indices)\n        audit = {\n            "image_indices_present": sorted(file_indices),\n            "ledger_indices_present": sorted(ledger_indices),\n            "files_without_ledger_rows": absent_from_ledger,\n            "ledger_rows_without_files": absent_from_disk,\n            "gaps_between_minimum_and_maximum_present_index": [\n                index for index in range(min(file_indices), max(file_indices) + 1)\n                if index not in file_indices\n            ],\n        }\n        metrics = work / METRICS_DIRNAME\n        metrics.mkdir(exist_ok=True)\n        (metrics / "image_inventory.json").write_text(json.dumps(audit, indent=2) + "\\n", encoding="utf-8")\n        if absent_from_ledger:\n            raise RuntimeError(\n                "TIFF files without ledger rows cannot be mapped safely: "\n                f"{absent_from_ledger[:20]}"\n            )\n        if absent_from_disk:\n            print(f"[WARN] Ledger rows without TIFF files will be omitted and audited: {absent_from_disk[:20]}")\n\n\ndef preparation_complete(work: Path, source_files: list[Path]) -> bool:\n    prepared = work\n    log_path = work / METRICS_DIRNAME / LOG_NAME\n    if not (work / ORIGINAL_DIRNAME).is_dir() or not log_path.exists():\n        return False\n    prepared_files = acquisition_files(prepared) if prepared.is_dir() else []\n    source_names = [p.name.lower() for p in source_files]\n    prepared_names = [p.name.lower() for p in prepared_files]\n    if source_names != prepared_names:\n        raise RuntimeError(\n            "Root stabilised images are incomplete or belong to a different acquisition sequence. "\n            "Use --restabilize to replace it deliberately."\n        )\n    if not log_path.is_file():\n        raise RuntimeError("original_images exists but metrics/stabilisation_log.csv is missing")\n    with log_path.open("r", encoding="utf-8-sig", newline="") as handle:\n        rows = list(csv.DictReader(handle))\n    if len(rows) != len(source_files):\n        raise RuntimeError("stabilisation_log.csv row count does not match the prepared sequence")\n    return True\n\n\ndef stabilise(work: Path, source_files: list[Path], args) -> None:\n    staging = work / STAGING_DIRNAME\n    metrics = work / METRICS_DIRNAME\n    log_path = metrics / LOG_NAME\n    metrics.mkdir(exist_ok=True)\n\n    if args.restabilize:\n        if staging.exists():\n            shutil.rmtree(staging)\n        log_path.unlink(missing_ok=True)\n    elif preparation_complete(work, source_files):\n        print("[PASS] Existing prepared sequence and stabilisation log are complete; stabilisation skipped.")\n        return\n\n    if staging.exists():\n        shutil.rmtree(staging)\n    staging.mkdir(exist_ok=False)\n    reference = load_tiff(source_files[0])\n    height, width = reference.shape\n    x0 = round(width * args.track_start)\n    x1 = round(width * args.track_end)\n    reference_profile = edge_profile(reference, x0, x1)\n\n    records = []\n    common_top = 0\n    common_bottom = height\n    for sequence_number, source in enumerate(source_files):\n        image = load_tiff(source)\n        if sequence_number == 0:\n            result = TrackingResult(0, 1.0, np.nan, np.nan)\n        else:\n            result = estimate_lag(reference_profile, edge_profile(image, x0, x1), args.max_shift, args.margin)\n        correction = -result.lag_y\n        fixed, source_rows, destination_rows = translate_y_integer(image, correction)\n        exact = np.array_equal(\n            image[source_rows[0]:source_rows[1]],\n            fixed[destination_rows[0]:destination_rows[1]],\n        )\n        if not exact:\n            raise RuntimeError(f"Integer pixel-copy validation failed: {source.name}")\n        tracking_ok = sequence_number == 0 or (\n            result.score >= args.min_score and result.confidence_margin >= args.min_margin\n        )\n        if not tracking_ok:\n            print(\n                f"[WARN] Low stabilisation confidence for {source.name}: "\n                f"score={result.score:.6f}, margin={result.confidence_margin:.6f}. "\n                ""\n            )\n        target = staging / source.name\n        save_tiff_verified(target, fixed)\n        common_top = max(common_top, destination_rows[0])\n        common_bottom = min(common_bottom, destination_rows[1])\n        records.append({\n            "sequence_number": sequence_number,\n            "image_number": image_index(source),\n            "source_file": source.name,\n            "stabilised_file": source.name,\n            "observed_lag_y_px": result.lag_y,\n            "applied_correction_y_px": correction,\n            "correlation_score": f"{result.score:.9f}",\n            "confidence_margin": "" if sequence_number == 0 else f"{result.confidence_margin:.9f}",\n            "tracking_ok": tracking_ok,\n            "source_rows": f"{source_rows[0]}:{source_rows[1]}",\n            "destination_rows": f"{destination_rows[0]}:{destination_rows[1]}",\n            "copied_pixels_exact": exact,\n            "valid_pixel_sha256": row_hash(fixed, destination_rows),\n            "common_valid_top_so_far": common_top,\n            "common_valid_bottom_so_far": common_bottom,\n        })\n        label = "OK" if tracking_ok else "REVIEW"\n        print(\n            f"[{sequence_number + 1:04d}/{len(source_files):04d}] {label:6s} {source.name}: "\n            f"observed={result.lag_y:+d}px, correction={correction:+d}px, score={result.score:.6f}"\n        )\n\n    fields = list(records[0])\n    temporary_log = log_path.with_suffix(".tmp.csv")\n    with temporary_log.open("w", encoding="utf-8", newline="") as handle:\n        writer = csv.DictWriter(handle, fieldnames=fields)\n        writer.writeheader()\n        writer.writerows(records)\n    os.replace(temporary_log, log_path)\n\n    # Promote only after every stabilised TIFF and audit row has succeeded.\n    originals = work / ORIGINAL_DIRNAME\n    originals.mkdir(exist_ok=True)\n    source_by_name = {path.name: path for path in source_files}\n    for name, source in source_by_name.items():\n        destination = originals / name\n        if source.parent == work:\n            if destination.exists():\n                raise RuntimeError(f"Original destination already exists: {destination}")\n            os.replace(source, destination)\n    for staged in acquisition_files(staging):\n        destination = work / staged.name\n        if destination.exists():\n            destination.unlink()\n        os.replace(staged, destination)\n    staging.rmdir()\n\n    print(f"[PASS] Prepared {len(records)} uint16 TIFF images without interpolation.")\n    print(f"[PASS] Original TIFFs moved to: {originals}")\n    print("[PASS] Stabilised TIFFs promoted to the experiment home directory.")\n    print(f"[PASS] Common valid row interval: {common_top}:{common_bottom}")\n    print(f"Audit log: {log_path}")\n\n\ndef common_valid_rows(log_path: Path, image_height: int) -> tuple[int, int]:\n    tops, bottoms = [], []\n    with log_path.open("r", encoding="utf-8-sig", newline="") as handle:\n        for row in csv.DictReader(handle):\n            start, end = map(int, row["destination_rows"].split(":"))\n            tops.append(start)\n            bottoms.append(end)\n    if not tops:\n        raise RuntimeError("Stabilisation log is empty")\n    top, bottom = max(tops), min(bottoms)\n    if not (0 <= top < bottom <= image_height):\n        raise RuntimeError(f"Invalid common valid rows: {top}:{bottom}")\n    return top, bottom\n\n\ndef fit_view(image: np.ndarray):\n    scale = min(DISPLAY_MAX_W / image.shape[1], DISPLAY_MAX_H / image.shape[0], 1.0)\n    shown = cv2.resize(\n        image,\n        (round(image.shape[1] * scale), round(image.shape[0] * scale)),\n        interpolation=cv2.INTER_AREA,\n    ) if scale < 1.0 else image.copy()\n    return shown, scale\n\n\ndef add_text(image: np.ndarray, lines: list[str], colour=(255, 255, 255)) -> None:\n    y = 27\n    for line in lines:\n        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)\n        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)\n        y += 25\n\n\ndef detect_specimen_bounds(image: np.ndarray, valid_top: int, valid_bottom: int) -> tuple[int, int, str]:\n    dn = camera_dn(image).astype(np.float64)\n    # The specimen is bright and textured against a dark background. A robust row\n    # brightness profile is sufficient for an initial boundary proposal.\n    row_level = np.percentile(dn, 70, axis=1)\n    within = row_level[valid_top:valid_bottom]\n    low = float(np.percentile(within, 10))\n    high = float(np.percentile(within, 90))\n    threshold = low + 0.35 * (high - low)\n    mask = row_level > threshold\n    indices = np.flatnonzero(mask & (np.arange(len(mask)) >= valid_top) & (np.arange(len(mask)) < valid_bottom))\n    if len(indices) < 20:\n        return round(image.shape[0] * 0.30), round(image.shape[0] * 0.70), "automatic proposal unavailable"\n    # Longest connected bright run is treated as the specimen band.\n    splits = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)\n    run = max(splits, key=len)\n    return int(run[0]), int(run[-1]), f"automatic threshold={threshold:.1f} camera DN"\n\n\ndef missing_indices(files: list[Path], first_position: int, end_position: int) -> list[int]:\n    first = image_index(files[first_position])\n    end = image_index(files[end_position])\n    available = {image_index(path) for path in files}\n    return [index for index in range(first, end + 1) if index not in available]\n\n\ndef save_selection(work: Path, files: list[Path], first_pos: int, end_pos: int,\n                   bounds: dict[str, int], inset: int, valid_rows: tuple[int, int]) -> None:\n    metrics = work / METRICS_DIRNAME\n    results = work / RESULTS_DIRNAME\n    results.mkdir(exist_ok=True)\n    first_file = files[first_pos]\n    end_file = files[end_pos]\n    first_index = image_index(first_file)\n    end_index = image_index(end_file)\n    missing = missing_indices(files, first_pos, end_pos)\n    roi = {\n        "left": bounds["left"],\n        "right": bounds["right"],\n        "top": bounds["top"] + inset,\n        "bottom": bounds["bottom"] - inset,\n    }\n    if roi["left"] >= roi["right"] or roi["top"] >= roi["bottom"]:\n        raise ValueError("ROI is empty after applying the edge inset")\n    if roi["top"] < valid_rows[0] or roi["bottom"] > valid_rows[1]:\n        raise ValueError("ROI extends outside the common valid stabilised rows")\n\n    config = {\n        "build": BUILD,\n        "source_directory": str(work),\n        "stabilised_directory": str(work),\n        "original_directory": str(work / ORIGINAL_DIRNAME),\n        "image_format": "uint16 TIFF; Mono12 camera DN stored left-shifted by four bits",\n        "recover_camera_dn": "stored_uint16 >> 4",\n        "reference_image_number": first_index,\n        "reference_filename": first_file.name,\n        "end_image_number": end_index,\n        "end_filename": end_file.name,\n        "available_image_count_in_selection": end_pos - first_pos + 1,\n        "missing_image_numbers": missing,\n        "common_valid_rows": {"top_inclusive": valid_rows[0], "bottom_exclusive": valid_rows[1]},\n        "validated_specimen_bounds": bounds,\n        "roi_edge_inset_px": inset,\n        "roi": roi,\n        "roi_vertices_xy": [\n            [roi["left"], roi["top"]],\n            [roi["right"], roi["top"]],\n            [roi["right"], roi["bottom"]],\n            [roi["left"], roi["bottom"]],\n        ],\n    }\n    config_path = metrics / CONFIG_NAME\n    temporary = config_path.with_suffix(".tmp.json")\n    temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")\n    json.loads(temporary.read_text(encoding="utf-8"))\n    os.replace(temporary, config_path)\n\n    reference = load_tiff(work / first_file.name)\n    preview = display_bgr(reference)\n    cv2.rectangle(preview, (roi["left"], roi["top"]), (roi["right"], roi["bottom"]), (0, 0, 255), 3)\n    preview_path = results / REFERENCE_PREVIEW_NAME\n    if not cv2.imwrite(str(preview_path), preview):\n        raise OSError(f"Could not write {preview_path}")\n    print(f"[PASS] Image preparation selection saved: {config_path}")\n    print(f"[PASS] Reference ROI preview: {preview_path}")\n\n\ndef roi_interface(work: Path, args) -> None:\n    files = acquisition_files(work)\n    if not files:\n        raise FileNotFoundError("No prepared TIFF images are available")\n    sample = load_tiff(files[0])\n    valid_rows = common_valid_rows(work / METRICS_DIRNAME / LOG_NAME, sample.shape[0])\n\n    state = "range"\n    current = 0\n    first_pos = None\n    end_pos = None\n    reference = None\n    auto_bounds = None\n    bounds = None\n    active = "top"\n    notice = ""\n\n    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)\n    cv2.createTrackbar("Image", WIN, 0, len(files) - 1, lambda _: None)\n\n    while True:\n        if state in ("range", "range_summary"):\n            current = cv2.getTrackbarPos("Image", WIN)\n            base = display_bgr(load_tiff(files[current]))\n            shown, _ = fit_view(base)\n            first_text = "not set" if first_pos is None else str(image_index(files[first_pos]))\n            end_text = "not set" if end_pos is None else str(image_index(files[end_pos]))\n            if state == "range":\n                lines = [\n                    "IMAGE RANGE SELECTION",\n                    f"Current: {files[current].name} [{current + 1}/{len(files)}]",\n                    f"First/reference: {first_text} | End: {end_text}",\n                    "Left/Right: 1 image | Up/Down: 10 images | F: first | E: end",\n                    "ENTER: review | BACKSPACE: clear latest | Q: cancel",\n                ]\n            else:\n                missing = missing_indices(files, first_pos, end_pos)\n                lines = [\n                    "SELECTED IMAGE RANGE",\n                    f"Reference: {files[first_pos].name} | End: {files[end_pos].name}",\n                    f"Available: {end_pos - first_pos + 1} | Missing indices: {missing if missing else \'none\'}",\n                    "ENTER: proceed to ROI | BACKSPACE: reselect | Q: cancel",\n                ]\n            if notice:\n                lines.append("NOTICE: " + notice)\n            add_text(shown, lines)\n        elif state == "adjust":\n            canvas = display_bgr(reference)\n            colours = {"top": (255, 255, 0), "bottom": (255, 255, 0), "left": (255, 255, 0), "right": (255, 255, 0)}\n            for key in colours:\n                if key != active:\n                    colours[key] = (0, 0, 255)\n            cv2.line(canvas, (0, bounds["top"]), (canvas.shape[1] - 1, bounds["top"]), colours["top"], 2)\n            cv2.line(canvas, (0, bounds["bottom"]), (canvas.shape[1] - 1, bounds["bottom"]), colours["bottom"], 2)\n            cv2.line(canvas, (bounds["left"], 0), (bounds["left"], canvas.shape[0] - 1), colours["left"], 2)\n            cv2.line(canvas, (bounds["right"], 0), (bounds["right"], canvas.shape[0] - 1), colours["right"], 2)\n            roi_top = bounds["top"] + args.roi_inset\n            roi_bottom = bounds["bottom"] - args.roi_inset\n            cv2.rectangle(canvas, (bounds["left"], roi_top), (bounds["right"], roi_bottom), (0, 255, 0), 2)\n            shown, scale = fit_view(canvas)\n            lines = [\n                "ROI BOUNDARY ADJUSTMENT",\n                f"Active: {active.upper()} | T/B/L/R selects boundary",\n                f"Specimen T={bounds[\'top\']} B={bounds[\'bottom\']} L={bounds[\'left\']} R={bounds[\'right\']}",\n                f"Green ROI after {args.roi_inset}px vertical inset: T={roi_top} B={roi_bottom}",\n                "Arrow keys: 1px | [ and ]: 10px | 0: reset active | ENTER: review",\n                "BACKSPACE: range summary | Q: cancel",\n            ]\n            if notice:\n                lines.append("NOTICE: " + notice)\n            add_text(shown, lines)\n        else:\n            canvas = display_bgr(reference)\n            roi = {\n                "left": bounds["left"], "right": bounds["right"],\n                "top": bounds["top"] + args.roi_inset,\n                "bottom": bounds["bottom"] - args.roi_inset,\n            }\n            cv2.rectangle(canvas, (roi["left"], roi["top"]), (roi["right"], roi["bottom"]), (0, 0, 255), 3)\n            shown, _ = fit_view(canvas)\n            lines = [\n                "FINAL IMAGE-PREPARATION SUMMARY",\n                f"Images {image_index(files[first_pos])} to {image_index(files[end_pos])}",\n                f"ROI: L={roi[\'left\']} R={roi[\'right\']} T={roi[\'top\']} B={roi[\'bottom\']}",\n                f"Common valid rows: {valid_rows[0]}:{valid_rows[1]}",\n                "ENTER: save configuration | BACKSPACE: adjust | Q: cancel",\n            ]\n            add_text(shown, lines)\n\n        cv2.imshow(WIN, shown)\n        key = cv2.waitKeyEx(20)\n        if key in (27, ord("q"), ord("Q")):\n            print("Cancelled. Existing prepared files were not altered by ROI selection.")\n            break\n        if key == -1:\n            continue\n        notice = ""\n\n        if state == "range":\n            if key in LEFT_KEYS:\n                current = max(0, current - 1)\n                cv2.setTrackbarPos("Image", WIN, current)\n            elif key in RIGHT_KEYS:\n                current = min(len(files) - 1, current + 1)\n                cv2.setTrackbarPos("Image", WIN, current)\n            elif key in UP_KEYS:\n                current = max(0, current - JUMP)\n                cv2.setTrackbarPos("Image", WIN, current)\n            elif key in DOWN_KEYS:\n                current = min(len(files) - 1, current + JUMP)\n                cv2.setTrackbarPos("Image", WIN, current)\n            elif key in (ord("f"), ord("F")):\n                first_pos = current\n                if end_pos is not None and end_pos < first_pos:\n                    end_pos = None\n            elif key in (ord("e"), ord("E")):\n                end_pos = current\n            elif key in BACK_KEYS:\n                if end_pos is not None:\n                    end_pos = None\n                else:\n                    first_pos = None\n            elif key in (10, 13):\n                if first_pos is None or end_pos is None:\n                    notice = "Set both first/reference (F) and end (E)."\n                elif first_pos > end_pos:\n                    notice = "End image must not precede the reference."\n                else:\n                    state = "range_summary"\n        elif state == "range_summary":\n            if key in BACK_KEYS:\n                state = "range"\n            elif key in (10, 13):\n                reference = load_tiff(files[first_pos])\n                top, bottom, note = detect_specimen_bounds(reference, *valid_rows)\n                auto_bounds = {\n                    "top": max(valid_rows[0], top),\n                    "bottom": min(valid_rows[1] - 1, bottom),\n                    "left": round(reference.shape[1] * 0.10),\n                    "right": round(reference.shape[1] * 0.90),\n                }\n                bounds = auto_bounds.copy()\n                active = "top"\n                notice = note\n                state = "adjust"\n        elif state == "adjust":\n            if key in BACK_KEYS:\n                state = "range_summary"\n            elif key in (ord("t"), ord("T")):\n                active = "top"\n            elif key in (ord("b"), ord("B")):\n                active = "bottom"\n            elif key in (ord("l"), ord("L")):\n                active = "left"\n            elif key in (ord("r"), ord("R")):\n                active = "right"\n            elif key == ord("0"):\n                bounds[active] = auto_bounds[active]\n            elif key in (10, 13):\n                roi_top = bounds["top"] + args.roi_inset\n                roi_bottom = bounds["bottom"] - args.roi_inset\n                errors = []\n                if not (valid_rows[0] <= bounds["top"] < bounds["bottom"] < valid_rows[1]):\n                    errors.append("vertical specimen bounds exceed common valid rows")\n                if roi_bottom - roi_top < args.minimum_roi_height:\n                    errors.append("ROI height is too small")\n                if bounds["right"] - bounds["left"] < args.minimum_roi_width:\n                    errors.append("ROI width is too small")\n                if errors:\n                    notice = "; ".join(errors)\n                else:\n                    state = "summary"\n            else:\n                delta = -10 if key == ord("[") else 10 if key == ord("]") else 0\n                if delta == 0:\n                    if active in ("top", "bottom"):\n                        delta = -1 if key in UP_KEYS else 1 if key in DOWN_KEYS else 0\n                    else:\n                        delta = -1 if key in LEFT_KEYS else 1 if key in RIGHT_KEYS else 0\n                if delta:\n                    if active in ("top", "bottom"):\n                        bounds[active] = int(np.clip(bounds[active] + delta, valid_rows[0], valid_rows[1] - 1))\n                    else:\n                        bounds[active] = int(np.clip(bounds[active] + delta, 0, reference.shape[1] - 1))\n        else:\n            if key in BACK_KEYS:\n                state = "adjust"\n            elif key in (10, 13):\n                save_selection(work, files, first_pos, end_pos, bounds, args.roi_inset, valid_rows)\n                done = np.zeros((300, 900, 3), dtype=np.uint8)\n                add_text(done, [\n                    "IMAGE PREPARATION COMPLETE",\n                    "Stabilised TIFFs: experiment home directory",\n                    f"Stabilisation audit: {METRICS_DIRNAME}/{LOG_NAME}",\n                    f"Selection: {METRICS_DIRNAME}/{CONFIG_NAME}",\n                    "Press any key to close.",\n                ], colour=(0, 220, 0))\n                cv2.imshow(WIN, done)\n                cv2.waitKeyEx(0)\n                break\n\n    cv2.destroyAllWindows()\n\n\ndef parse_arguments():\n    parser = argparse.ArgumentParser(description=__doc__)\n    parser.add_argument("--track-start", type=float, default=0.70, help="tracking-band start as image-width fraction")\n    parser.add_argument("--track-end", type=float, default=0.95, help="tracking-band end as image-width fraction")\n    parser.add_argument("--max-shift", type=int, default=300, help="maximum vertical lag searched in pixels")\n    parser.add_argument("--margin", type=int, default=10, help="excluded top/bottom tracking rows")\n    parser.add_argument("--min-score", type=float, default=0.70)\n    parser.add_argument("--min-margin", type=float, default=0.005)\n    parser.add_argument("--roi-inset", type=int, default=80, help="vertical inset from detected specimen edges")\n    parser.add_argument("--minimum-roi-width", type=int, default=100)\n    parser.add_argument("--minimum-roi-height", type=int, default=100)\n    parser.add_argument("--allow-review", action="store_true", help=argparse.SUPPRESS)\n    parser.add_argument("--restabilize", action="store_true", help="replace root stabilised TIFFs from original_images and rebuild the audit log")\n    parser.add_argument("--roi-only", action="store_true", help="open ROI selection from an already complete preparation")\n    args = parser.parse_args()\n    if not 0 <= args.track_start < args.track_end <= 1:\n        parser.error("Require 0 <= track-start < track-end <= 1")\n    return args\n\n\ndef main() -> None:\n    args = parse_arguments()\n    work = Path(__file__).resolve().parent\n    files = source_files_for_run(work)\n    validate_sequence(work, files)\n    if args.roi_only:\n        if not preparation_complete(work, files):\n            raise RuntimeError("--roi-only requires a complete prepared sequence and stabilisation log")\n    else:\n        stabilise(work, files, args)\n    roi_interface(work, args)\n\n\nif __name__ == "__main__":\n    try:\n        main()\n    except Exception as exc:\n        cv2.destroyAllWindows()\n        print("\\n" + "=" * 70)\n        print(f"FATAL ERROR: {type(exc).__name__}: {exc}")\n        print("=" * 70)\n        input("Press ENTER to close...")\n        raise\n'
MONITOR_SOURCE = '#!/usr/bin/env python3\n"""Recoverable, low-priority coarse optical extensometer for Aqsuite.\n\nSafety boundary\n---------------\nThis monitor is deliberately independent of acquisition. It:\n- never opens the camera;\n- never imports or edits the acquisition program;\n- never writes, renames, deletes, or locks acquisition TIFF files;\n- never writes to metrics/master_log.csv or any acquisition ledger;\n- writes only beneath metrics/monitor/;\n- treats monitor failure as local to the monitor process.\n\nMethod\n------\nThe monitor samples an acquisition TIFF sequence at a configurable experiment-time\ninterval. A right-side image strip estimates the specimen\'s vertical centre. Two\ntextured endpoint patches, nominally at one-third and three-quarters of image width,\nare tracked relative to an immutable reference image. Coarse engineering strain is\ncalculated from the change in horizontal endpoint separation.\n\nBoth endpoints use the same bounded search. A clipped or ambiguous peak\ninvalidates the sample and leaves the last accepted strain unchanged.\nRun with --replay RUN_FOLDER for a single pass without a live display.\n\nThe CSV ledger is authoritative. An atomic JSON checkpoint is a disposable cache.\nOn restart, state is reconstructed from the ledger and immutable TIFFs, then any\nmissing scheduled samples are processed chronologically before live monitoring.\nThis remains a coarse trend monitor; final strain should come from DICe.\n"""\nfrom __future__ import annotations\n\nimport argparse\nimport csv\nimport json\nimport math\nimport os\nimport re\nimport signal\nimport time\nfrom multiprocessing import shared_memory\nfrom dataclasses import dataclass\nfrom datetime import datetime\nfrom pathlib import Path\n\nimport cv2\nimport numpy as np\n\nBUILD = "2026-12-17-k19-monitor-r14"\nSCHEMA_VERSION = 3\nIMAGE_RE = re.compile(r"image_(\\d{5})\\.tif{1,2}", re.IGNORECASE)\nEXPECTED_SHAPE = (1544, 2064)\nTIFF_LEFT_SHIFT_BITS = 4\n\n# Sampling and filesystem behaviour.\nSAMPLE_INTERVAL_S = 5.0 * 60.0\nPOLL_INTERVAL_S = 2.0\nLIVE_DISPLAY_INTERVAL_S = 0.05\nLIVE_FRAME_STALE_S = 1.0\nSTABILITY_DELAY_S = 0.10\nFINAL_CATCHUP_QUIET_S = 3.0\n\n# Right-side strip used only to find the specimen\'s vertical band.\nRIGHT_STRIP_START_FRACTION = 0.85\nRIGHT_STRIP_END_FRACTION = 0.95\nBAND_PROFILE_PERCENTILE = 70.0\nBAND_THRESHOLD_FRACTION = 0.35\nBAND_SMOOTHING_ROWS = 11\nMIN_SPECIMEN_HEIGHT_FRACTION = 0.15\nMAX_SPECIMEN_HEIGHT_FRACTION = 0.65\nMIN_BAND_CONTRAST_DN = 80.0\n\n# Coarse extensometer geometry and matching.\nLEFT_X_FRACTION = 1.0 / 3.0\nRIGHT_X_FRACTION = 3.0 / 4.0\nPATCH_SIZE = 101\nSEARCH_X = 240\nSEARCH_Y = 35\nMIN_TEXTURE_STD_DN = 35.0\nMIN_MATCH_SCORE = 0.65\nMAX_ABSOLUTE_STRAIN = 0.50\nMAX_STRAIN_STEP = 0.05\nSUBPIXEL_REFINEMENT = True\nMIN_MARGIN = 0.05\nPEAK_RADIUS = 10\n\n# Display only. Closing the window stops the monitor cleanly.\nWINDOW = "Aqsuite coarse strain monitor"\nVIEW_WIDTH = 1200\nVIEW_HEIGHT = 800\nPAN_STEP = 50\nLEFT_KEYS = {2424832, 65361, 81}\nRIGHT_KEYS = {2555904, 65363, 83}\nUP_KEYS = {2490368, 65362, 82}\nDOWN_KEYS = {2621440, 65364, 84}\n\nMONITOR_SUBDIR = Path("metrics") / "monitor"\nLEDGER_NAME = "coarse_strain.csv"\nCHECKPOINT_NAME = "monitor_checkpoint.json"\nCONFIG_NAME = "monitor_config.json"\nFAILURE_NAME = "monitor_failure.json"\nACQUISITION_STATE_NAME = "acquisition_state.json"\nMASTER_LOG_NAME = "master_log.csv"\nLIVE_FRAME_DESCRIPTOR_NAME = "live_frame.json"\n\nLEDGER_FIELDS = [\n    "Schema_Version", "Image_Number", "Filename", "True_Elapsed_Time_s",\n    "Processed_At", "Reference_Image_Number", "Specimen_Top_px",\n    "Specimen_Bottom_px", "Specimen_Centre_Y_px", "Left_X_px", "Left_Y_px",\n    "Right_X_px", "Right_Y_px", "Current_Gauge_Length_px",\n    "Reference_Gauge_Length_px", "Engineering_Strain", "Strain_Percent",\n    "Left_Score", "Right_Score", "Tracking_Status", "Failure_Reason",\n]\n\nLEDGER_FIELDS += [f"{side}_{field}" for side in ("Left", "Right") for field in (\n    "dx_px", "dy_from_band_px", "Peak_Margin"\n)]\n\nSTOP = False\n\n\n@dataclass(frozen=True)\nclass MasterRow:\n    index: int\n    filename: str\n    elapsed_s: float\n\n\n@dataclass(frozen=True)\nclass Band:\n    top: int\n    bottom: int\n    centre_y: float\n    contrast_dn: float\n\n\n@dataclass(frozen=True)\nclass Match:\n    x: float\n    y: float\n    score: float\n\n\n@dataclass\nclass ReferenceState:\n    image_number: int\n    filename: str\n    elapsed_s: float\n    band: Band\n    left_xy: tuple[float, float]\n    right_xy: tuple[float, float]\n    gauge_length_px: float\n    left_template: np.ndarray\n    right_template: np.ndarray\n\n\nclass LiveFrameClient:\n    """Non-blocking reader for the acquisition-owned double-buffer preview."""\n    def __init__(self, work: Path):\n        self.descriptor = work / "metrics" / LIVE_FRAME_DESCRIPTOR_NAME\n        self.frame_shm = None\n        self.control_shm = None\n        self.frames = None\n        self.control = None\n        self.last_sequence = 0\n        self.last_attach_attempt = 0.0\n\n    def close(self):\n        self.frames = None\n        self.control = None\n        for shm in (self.frame_shm, self.control_shm):\n            if shm is not None:\n                try:\n                    shm.close()\n                except Exception:\n                    pass\n        self.frame_shm = None\n        self.control_shm = None\n\n    def _attach(self) -> bool:\n        if self.frames is not None and self.control is not None:\n            return True\n        now = time.monotonic()\n        if now - self.last_attach_attempt < 0.25:\n            return False\n        self.last_attach_attempt = now\n        try:\n            cfg = json.loads(self.descriptor.read_text(encoding="utf-8"))\n            shape = tuple(int(v) for v in cfg["shape_yx"])\n            if shape != EXPECTED_SHAPE or cfg.get("dtype") != "uint16" or int(cfg.get("slots", 0)) != 2:\n                return False\n            self.frame_shm = shared_memory.SharedMemory(name=cfg["frame_shm"], create=False)\n            self.control_shm = shared_memory.SharedMemory(name=cfg["control_shm"], create=False)\n            self.frames = np.ndarray((2, *shape), dtype=np.uint16, buffer=self.frame_shm.buf)\n            self.control = np.ndarray((5,), dtype=np.uint64, buffer=self.control_shm.buf)\n            return True\n        except (FileNotFoundError, OSError, KeyError, ValueError, json.JSONDecodeError):\n            self.close()\n            return False\n\n    def read_latest(self):\n        if not self._attach():\n            return None\n        try:\n            seq_before = int(self.control[0])\n            if seq_before == 0 or seq_before == self.last_sequence or int(self.control[4]) != 1:\n                return None\n            slot_before = int(self.control[3])\n            if slot_before not in (0, 1):\n                return None\n            capture_ns = int(self.control[1])\n            frame_number = int(self.control[2])\n            candidate = self.frames[slot_before].copy()\n            seq_after = int(self.control[0])\n            slot_after = int(self.control[3])\n            if seq_before != seq_after or slot_before != slot_after:\n                return None\n            self.last_sequence = seq_after\n            return candidate, frame_number, capture_ns\n        except (BufferError, OSError, ValueError):\n            self.close()\n            return None\n\n\ndef request_stop(signum=None, frame=None):\n    global STOP\n    STOP = True\n\n\ndef set_low_priority() -> str:\n    messages = []\n    try:\n        cv2.setNumThreads(1)\n        messages.append("OpenCV threads=1")\n    except Exception as exc:\n        messages.append(f"OpenCV thread limit unavailable: {exc}")\n    try:\n        if os.name == "nt":\n            import ctypes\n            below_normal = 0x00004000\n            handle = ctypes.windll.kernel32.GetCurrentProcess()\n            if ctypes.windll.kernel32.SetPriorityClass(handle, below_normal):\n                messages.append("Windows priority=BELOW_NORMAL")\n            else:\n                messages.append("Windows priority unchanged")\n        else:\n            os.nice(10)\n            messages.append("nice=10")\n    except Exception as exc:\n        messages.append(f"priority unchanged: {exc}")\n    return "; ".join(messages)\n\n\ndef atomic_json(path: Path, payload: dict) -> None:\n    path.parent.mkdir(parents=True, exist_ok=True)\n    temporary = path.with_suffix(path.suffix + ".tmp")\n    text = json.dumps(payload, indent=2, allow_nan=False) + "\\n"\n    temporary.write_text(text, encoding="utf-8")\n    json.loads(temporary.read_text(encoding="utf-8"))\n    os.replace(temporary, path)\n\n\ndef image_number(path: Path) -> int:\n    match = IMAGE_RE.fullmatch(path.name)\n    if not match:\n        raise ValueError(f"Not an acquisition TIFF: {path.name}")\n    return int(match.group(1))\n\n\ndef acquisition_images(work: Path) -> dict[int, Path]:\n    result = {}\n    try:\n        entries = list(work.iterdir())\n    except OSError:\n        return result\n    for path in entries:\n        if path.is_file() and IMAGE_RE.fullmatch(path.name):\n            result[image_number(path)] = path\n    return result\n\n\ndef read_stable_tiff(path: Path) -> np.ndarray | None:\n    """Read a completed TIFF without changing or retaining a handle to it."""\n    try:\n        first = path.stat()\n        if first.st_size <= 0:\n            return None\n        time.sleep(STABILITY_DELAY_S)\n        second = path.stat()\n        if (first.st_size, first.st_mtime_ns) != (second.st_size, second.st_mtime_ns):\n            return None\n        stored = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)\n    except (FileNotFoundError, PermissionError, OSError):\n        return None\n    if stored is None:\n        return None\n    if stored.ndim == 3 and stored.shape[2] == 1:\n        stored = stored[:, :, 0]\n    if stored.shape != EXPECTED_SHAPE or stored.dtype != np.uint16:\n        return None\n    if np.any(stored & np.uint16((1 << TIFF_LEFT_SHIFT_BITS) - 1)):\n        return None\n    return np.right_shift(stored, TIFF_LEFT_SHIFT_BITS).astype(np.float32)\n\n\ndef read_master_rows(work: Path) -> list[MasterRow]:\n    """Read acquisition metadata without writing to or locking the ledger."""\n    path = work / "metrics" / MASTER_LOG_NAME\n    if not path.is_file():\n        return []\n    rows = []\n    try:\n        with path.open("r", encoding="utf-8-sig", newline="") as handle:\n            reader = csv.DictReader(handle)\n            fields = set(reader.fieldnames or [])\n            required = {"Image_Number", "Filename", "True_Elapsed_Time_s"}\n            if not required.issubset(fields):\n                return []\n            for raw in reader:\n                try:\n                    index = int(raw["Image_Number"])\n                    elapsed = float(raw["True_Elapsed_Time_s"])\n                    filename = raw["Filename"].strip()\n                    if filename and math.isfinite(elapsed) and elapsed >= 0:\n                        rows.append(MasterRow(index, filename, elapsed))\n                except (TypeError, ValueError, KeyError):\n                    continue\n    except (OSError, PermissionError):\n        return []\n    unique = {row.index: row for row in rows}\n    return sorted(unique.values(), key=lambda row: (row.elapsed_s, row.index))\n\n\ndef acquisition_state(work: Path) -> str:\n    path = work / "metrics" / ACQUISITION_STATE_NAME\n    try:\n        value = json.loads(path.read_text(encoding="utf-8"))\n        return str(value.get("state", "UNKNOWN")).upper()\n    except (OSError, json.JSONDecodeError, AttributeError):\n        return "UNKNOWN"\n\n\ndef smooth_profile(values: np.ndarray, width: int) -> np.ndarray:\n    width = max(3, int(width) | 1)\n    kernel = np.ones(width, dtype=np.float64) / width\n    return np.convolve(values.astype(np.float64), kernel, mode="same")\n\n\ndef detect_specimen_band(image: np.ndarray) -> Band:\n    height, width = image.shape\n    x0 = int(round(width * RIGHT_STRIP_START_FRACTION))\n    x1 = int(round(width * RIGHT_STRIP_END_FRACTION))\n    if not (0 <= x0 < x1 <= width):\n        raise ValueError("INVALID_RIGHT_STRIP_CONFIGURATION")\n    strip = image[:, x0:x1]\n    profile = np.percentile(strip, BAND_PROFILE_PERCENTILE, axis=1)\n    profile = smooth_profile(profile, BAND_SMOOTHING_ROWS)\n    low, high = np.percentile(profile, [10.0, 90.0])\n    contrast = float(high - low)\n    if not math.isfinite(contrast) or contrast < MIN_BAND_CONTRAST_DN:\n        raise ValueError("LOW_SPECIMEN_BAND_CONTRAST")\n    threshold = float(low + BAND_THRESHOLD_FRACTION * contrast)\n    indices = np.flatnonzero(profile > threshold)\n    if not len(indices):\n        raise ValueError("NO_SPECIMEN_BAND")\n    runs = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)\n    plausible = []\n    min_height = height * MIN_SPECIMEN_HEIGHT_FRACTION\n    max_height = height * MAX_SPECIMEN_HEIGHT_FRACTION\n    for run in runs:\n        if not len(run):\n            continue\n        run_height = int(run[-1] - run[0] + 1)\n        if min_height <= run_height <= max_height:\n            plausible.append(run)\n    if not plausible:\n        raise ValueError("IMPLAUSIBLE_SPECIMEN_BAND_HEIGHT")\n    run = max(plausible, key=len)\n    top, bottom = int(run[0]), int(run[-1])\n    return Band(top, bottom, 0.5 * (top + bottom), contrast)\n\n\ndef extract_patch(image: np.ndarray, x: float, y: float, size: int) -> np.ndarray | None:\n    half = size // 2\n    cx, cy = int(round(x)), int(round(y))\n    x0, x1 = cx - half, cx + half + 1\n    y0, y1 = cy - half, cy + half + 1\n    if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:\n        return None\n    return np.ascontiguousarray(image[y0:y1, x0:x1])\n\n\ndef parabolic_offset(a: float, b: float, c: float) -> float:\n    denominator = a - 2.0 * b + c\n    if abs(denominator) < 1e-12:\n        return 0.0\n    return float(np.clip(0.5 * (a - c) / denominator, -1.0, 1.0))\n\n\ndef build_reference(row: MasterRow, path: Path) -> tuple[ReferenceState, np.ndarray]:\n    image = read_stable_tiff(path)\n    if image is None:\n        raise RuntimeError("REFERENCE_TIFF_UNREADABLE_OR_UNSTABLE")\n    band = detect_specimen_band(image)\n    left_xy = (image.shape[1] * LEFT_X_FRACTION, band.centre_y)\n    right_xy = (image.shape[1] * RIGHT_X_FRACTION, band.centre_y)\n    left_template = extract_patch(image, *left_xy, PATCH_SIZE)\n    right_template = extract_patch(image, *right_xy, PATCH_SIZE)\n    if left_template is None or right_template is None:\n        raise RuntimeError("REFERENCE_PATCH_OUTSIDE_IMAGE")\n    if float(left_template.std()) < MIN_TEXTURE_STD_DN:\n        raise RuntimeError("INSUFFICIENT_LEFT_REFERENCE_TEXTURE")\n    if float(right_template.std()) < MIN_TEXTURE_STD_DN:\n        raise RuntimeError("INSUFFICIENT_RIGHT_REFERENCE_TEXTURE")\n    gauge = float(right_xy[0] - left_xy[0])\n    state = ReferenceState(\n        row.index, path.name, row.elapsed_s, band, left_xy, right_xy, gauge,\n        left_template, right_template,\n    )\n    return state, image\n\n\ndef load_ledger(path: Path) -> list[dict[str, str]]:\n    if not path.is_file():\n        return []\n    with path.open("r", encoding="utf-8-sig", newline="") as handle:\n        reader = csv.DictReader(handle)\n        if reader.fieldnames != LEDGER_FIELDS:\n            raise RuntimeError("Existing coarse_strain.csv has an incompatible header. Use --replay for a separate run.")\n        rows = list(reader)\n    seen = set()\n    previous_time = -math.inf\n    for line, row in enumerate(rows, start=2):\n        try:\n            index = int(row["Image_Number"])\n            elapsed = float(row["True_Elapsed_Time_s"])\n        except (ValueError, KeyError) as exc:\n            raise RuntimeError(f"Invalid monitor ledger row {line}") from exc\n        if index in seen:\n            raise RuntimeError(f"Duplicate image {index} in monitor ledger")\n        if elapsed < previous_time:\n            raise RuntimeError("Monitor ledger elapsed time moves backwards")\n        seen.add(index)\n        previous_time = elapsed\n    return rows\n\n\ndef append_ledger(path: Path, row: dict[str, object]) -> None:\n    exists = path.is_file()\n    serialised = {field: row.get(field, "") for field in LEDGER_FIELDS}\n    with path.open("a", encoding="utf-8", newline="") as handle:\n        writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS)\n        if not exists:\n            writer.writeheader()\n        writer.writerow(serialised)\n        handle.flush()\n        os.fsync(handle.fileno())\n\n\ndef due_rows(master_rows: list[MasterRow], processed: set[int], reference_elapsed: float) -> list[MasterRow]:\n    """Choose the earliest available image at or beyond each unfilled schedule time."""\n    candidates = [row for row in master_rows if row.index not in processed and row.elapsed_s >= reference_elapsed]\n    if not candidates:\n        return []\n    processed_times = []\n    for row in master_rows:\n        if row.index in processed:\n            processed_times.append(row.elapsed_s)\n    if processed_times:\n        last_slot = int(math.floor((max(processed_times) - reference_elapsed + 1e-9) / SAMPLE_INTERVAL_S))\n        next_due = reference_elapsed + (last_slot + 1) * SAMPLE_INTERVAL_S\n    else:\n        next_due = reference_elapsed\n    selected = []\n    cursor = 0\n    while cursor < len(candidates):\n        while cursor < len(candidates) and candidates[cursor].elapsed_s + 1e-9 < next_due:\n            cursor += 1\n        if cursor >= len(candidates):\n            break\n        selected.append(candidates[cursor])\n        cursor += 1\n        next_due += SAMPLE_INTERVAL_S\n    return selected\n\n\ndef format_float(value: float | None, digits: int = 9) -> str:\n    if value is None or not math.isfinite(value):\n        return ""\n    return f"{value:.{digits}f}"\n\n\ndef reference_row(reference: ReferenceState) -> dict[str, object]:\n    left_x, left_y = reference.left_xy\n    right_x, right_y = reference.right_xy\n    row = {\n        "Schema_Version": SCHEMA_VERSION,\n        "Image_Number": reference.image_number,\n        "Filename": reference.filename,\n        "True_Elapsed_Time_s": f"{reference.elapsed_s:.6f}",\n        "Processed_At": datetime.now().isoformat(timespec="seconds"),\n        "Reference_Image_Number": reference.image_number,\n        "Specimen_Top_px": reference.band.top,\n        "Specimen_Bottom_px": reference.band.bottom,\n        "Specimen_Centre_Y_px": f"{reference.band.centre_y:.3f}",\n        "Left_X_px": f"{left_x:.4f}", "Left_Y_px": f"{left_y:.4f}",\n        "Right_X_px": f"{right_x:.4f}", "Right_Y_px": f"{right_y:.4f}",\n        "Current_Gauge_Length_px": f"{reference.gauge_length_px:.6f}",\n        "Reference_Gauge_Length_px": f"{reference.gauge_length_px:.6f}",\n        "Engineering_Strain": "0.000000000",\n        "Strain_Percent": "0.000000",\n        "Left_Score": "1.000000", "Right_Score": "1.000000",\n        "Tracking_Status": "REFERENCE", "Failure_Reason": "",\n    }\n    return row\n\n\n@dataclass(frozen=True)\nclass Peak:\n    match: Match\n    boundary: bool\n    margin: float\n\n\ndef wide_peak(image, template, origin):\n    """Bound the search by available pixels. A truncated peak is not a measurement."""\n    h, w = image.shape\n    half = PATCH_SIZE // 2\n    cx, cy = map(round, origin)\n    x0, y0 = max(0, cx - SEARCH_X - half), max(0, cy - SEARCH_Y - half)\n    x1, y1 = min(w, cx + SEARCH_X + half + 1), min(h, cy + SEARCH_Y + half + 1)\n    if x1-x0 < PATCH_SIZE or y1-y0 < PATCH_SIZE:\n        raise ValueError("NO_SEARCH_AREA")\n    response = cv2.matchTemplate(image[y0:y1, x0:x1], template, cv2.TM_CCOEFF_NORMED)\n    _, score, _, (x, y) = cv2.minMaxLoc(response)\n    edge = x in (0, response.shape[1]-1) or y in (0, response.shape[0]-1)\n    dx = dy = 0.0\n    if SUBPIXEL_REFINEMENT and not edge:\n        dx = parabolic_offset(*map(float, response[y, x-1:x+2]))\n        dy = parabolic_offset(*map(float, response[y-1:y+2, x]))\n    # Remove the local lobe before comparing against other locations.\n    r = PEAK_RADIUS\n    response[max(0, y-r):y+r+1, max(0, x-r):x+r+1] = -1\n    margin = score - cv2.minMaxLoc(response)[1]\n    match = Match(x0 + half + x + dx, y0 + half + y + dy, score)\n    return Peak(match, edge, margin)\n\n\ndef analyse_row(row: MasterRow, path: Path, reference: ReferenceState, previous: float):\n    image = read_stable_tiff(path)\n    result = {\n        "Schema_Version": SCHEMA_VERSION,\n        "Image_Number": row.index, "Filename": path.name,\n        "True_Elapsed_Time_s": f"{row.elapsed_s:.6f}",\n        "Processed_At": datetime.now().isoformat(timespec="seconds"),\n        "Reference_Image_Number": reference.image_number,\n        "Reference_Gauge_Length_px": f"{reference.gauge_length_px:.6f}",\n    }\n    if image is None:\n        result.update(Tracking_Status="INVALID", Failure_Reason="TIFF_UNREADABLE_OR_UNSTABLE")\n        return result, None, None\n    try:\n        band = detect_specimen_band(image)\n    except ValueError as exc:\n        result.update(Tracking_Status="INVALID", Failure_Reason=str(exc))\n        return result, None, image\n    y = band.centre_y\n    result.update(Specimen_Top_px=band.top, Specimen_Bottom_px=band.bottom,\n                  Specimen_Centre_Y_px=f"{y:.3f}")\n    matches = []\n    reasons = []\n    for side, x, template in (\n        ("Left", reference.left_xy[0], reference.left_template),\n        ("Right", reference.right_xy[0], reference.right_template),\n    ):\n        try:\n            best = wide_peak(image, template, (x, y))\n        except (ValueError, cv2.error) as exc:\n            result.update(Tracking_Status="INVALID", Failure_Reason=f"{side.upper()}_MATCH_ERROR={exc}")\n            return result, None, image\n        margin = best.margin\n        m = best.match\n        matches.append(m)\n        result.update({\n            f"{side}_X_px": f"{m.x:.4f}", f"{side}_Y_px": f"{m.y:.4f}",\n            f"{side}_Score": f"{m.score:.6f}",\n            f"{side}_dx_px": f"{m.x-x:.3f}", f"{side}_dy_from_band_px": f"{m.y-round(y):.3f}",\n            f"{side}_Peak_Margin": f"{margin:.6f}",\n        })\n        tag = side.upper()\n        if not math.isfinite(m.score) or m.score < MIN_MATCH_SCORE:\n            reasons.append(f"LOW_{tag}_SCORE")\n        if best.boundary:\n            reasons.append(f"{tag}_SEARCH_EDGE")\n        if not math.isfinite(margin) or margin < MIN_MARGIN:\n            reasons.append(f"{tag}_AMBIGUOUS")\n    gauge = matches[1].x - matches[0].x\n    strain = gauge / reference.gauge_length_px - 1.0\n    if not math.isfinite(strain) or abs(strain) > MAX_ABSOLUTE_STRAIN:\n        reasons.append("IMPLAUSIBLE_ABSOLUTE_STRAIN")\n    if abs(strain-previous) > MAX_STRAIN_STEP:\n        reasons.append("IMPLAUSIBLE_STRAIN_STEP")\n    result.update(Current_Gauge_Length_px=f"{gauge:.6f}",\n                  Engineering_Strain="" if reasons else format_float(strain),\n                  Strain_Percent="" if reasons else format_float(100*strain, 6),\n                  Tracking_Status="INVALID" if reasons else "VALID",\n                  Failure_Reason=";".join(reasons))\n    return result, None if reasons else strain, image\n\n\ndef last_accepted(rows, field):\n    return next((float(r[field]) for r in reversed(rows) if r.get(field)), 0.0)\n\n\ndef checkpoint_payload(reference: ReferenceState, ledger_rows: list[dict[str, str]]) -> dict:\n    last = ledger_rows[-1] if ledger_rows else None\n    valid = [row for row in ledger_rows if row.get("Tracking_Status") in {"REFERENCE", "VALID"}]\n    last_valid = valid[-1] if valid else None\n    return {\n        "schema_version": SCHEMA_VERSION,\n        "build": BUILD,\n        "ledger_is_authoritative": True,\n        "reference_image_number": reference.image_number,\n        "reference_filename": reference.filename,\n        "reference_elapsed_time_s": reference.elapsed_s,\n        "reference_gauge_length_px": reference.gauge_length_px,\n        "reference_left_xy": list(reference.left_xy),\n        "reference_right_xy": list(reference.right_xy),\n        "last_committed_image_number": None if last is None else int(last["Image_Number"]),\n        "last_committed_elapsed_time_s": None if last is None else float(last["True_Elapsed_Time_s"]),\n        "last_valid_strain": None if last_valid is None else float(last_valid.get("Engineering_Strain") or 0.0),\n        "ledger_rows": len(ledger_rows),\n        "updated_at": datetime.now().isoformat(timespec="seconds"),\n    }\n\n\ndef render(image: np.ndarray | None, latest_row: dict[str, str] | None, ledger_rows: list[dict[str, str]],\n           status: str, true_zoom: bool = False, pan_x: int | None = None,\n           pan_y: int | None = None) -> np.ndarray:\n    """Render fitted overview with graph, or a pannable native 1:1 crop."""\n    crop_x0 = 0\n    crop_y0 = 0\n    if image is None:\n        canvas = np.zeros((700, 1100, 3), dtype=np.uint8)\n        scale = 1.0\n    else:\n        display8 = np.clip(image / 16.0, 0, 255).astype(np.uint8)\n        colour = cv2.cvtColor(display8, cv2.COLOR_GRAY2BGR)\n        if true_zoom:\n            image_h, image_w = colour.shape[:2]\n            crop_w = min(VIEW_WIDTH, image_w)\n            crop_h = min(VIEW_HEIGHT, image_h)\n            centre_x = image_w // 2 if pan_x is None else int(pan_x)\n            centre_y = image_h // 2 if pan_y is None else int(pan_y)\n            centre_x = int(np.clip(centre_x, 0, image_w - 1))\n            centre_y = int(np.clip(centre_y, 0, image_h - 1))\n            crop_x0 = int(np.clip(centre_x - crop_w // 2, 0, image_w - crop_w))\n            crop_y0 = int(np.clip(centre_y - crop_h // 2, 0, image_h - crop_h))\n            canvas = colour[crop_y0:crop_y0 + crop_h, crop_x0:crop_x0 + crop_w].copy()\n            scale = 1.0\n        else:\n            scale = min(VIEW_WIDTH / colour.shape[1], VIEW_HEIGHT / colour.shape[0], 1.0)\n            canvas = cv2.resize(colour, (round(colour.shape[1] * scale), round(colour.shape[0] * scale)), interpolation=cv2.INTER_AREA)\n\n    if latest_row and image is not None:\n        try:\n            lx = int(round(float(latest_row["Left_X_px"]) * scale - crop_x0))\n            ly = int(round(float(latest_row["Left_Y_px"]) * scale - crop_y0))\n            rx = int(round(float(latest_row["Right_X_px"]) * scale - crop_x0))\n            ry = int(round(float(latest_row["Right_Y_px"]) * scale - crop_y0))\n            colour = (0, 220, 0) if latest_row.get("Tracking_Status") in {"VALID", "REFERENCE"} else (0, 0, 255)\n            cv2.line(canvas, (lx, ly), (rx, ry), colour, 2, cv2.LINE_AA)\n            cv2.circle(canvas, (lx, ly), 7, colour, 2, cv2.LINE_AA)\n            cv2.circle(canvas, (rx, ry), 7, colour, 2, cv2.LINE_AA)\n        except (ValueError, KeyError):\n            pass\n\n    white = (245, 245, 245)\n    if not true_zoom:\n        points_data = []\n        for sample_index, row in enumerate(ledger_rows):\n            try:\n                if row.get("Tracking_Status") in {"REFERENCE", "VALID"} and row.get("Engineering_Strain", "") != "":\n                    points_data.append((float(row["True_Elapsed_Time_s"]), 100.0 * float(row["Engineering_Strain"]), sample_index))\n            except (ValueError, KeyError):\n                continue\n\n        # Anchor the graph to the bottom edge, inside the lower black image field.\n        x0, x1 = 18, canvas.shape[1] - 18\n        y1 = canvas.shape[0] - 18\n        panel_height = min(250, max(185, canvas.shape[0] // 3))\n        y0 = y1 - panel_height\n        overlay = canvas.copy()\n        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)\n        cv2.addWeighted(overlay, 0.42, canvas, 0.58, 0.0, canvas)\n\n        cyan = (255, 245, 80)  # BGR: bright light teal/cyan\n        red = (20, 20, 255)\n        left, right = x0 + 78, x1 - 24\n        top, bottom = y0 + 42, y1 - 45\n        cv2.line(canvas, (left, top), (left, bottom), cyan, 2, cv2.LINE_AA)\n        cv2.line(canvas, (left, bottom), (right, bottom), cyan, 2, cv2.LINE_AA)\n        cv2.putText(canvas, "STRAIN-TIME", (x0 + 12, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, white, 2, cv2.LINE_AA)\n\n        if points_data:\n            times = np.array([v[0] for v in points_data], dtype=float)\n            strains = np.array([v[1] for v in points_data], dtype=float)\n            t0, t1 = float(times.min()), float(ledger_rows[-1]["True_Elapsed_Time_s"])\n            time_span = max(t1 - t0, 1.0)\n            low, high = float(strains.min()), float(strains.max())\n            padding = max((high - low) * 0.12, 1e-4)\n            low -= padding\n            high += padding\n            for index in range(5):\n                fraction = index / 4.0\n                x = int(round(left + fraction * (right - left)))\n                y = int(round(bottom - fraction * (bottom - top)))\n                cv2.line(canvas, (x, bottom - 4), (x, bottom + 5), cyan, 1, cv2.LINE_AA)\n                cv2.putText(canvas, f"{(t0 + fraction * time_span) / 60.0:.1f}", (x - 14, bottom + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.36, cyan, 1, cv2.LINE_AA)\n                cv2.line(canvas, (left - 5, y), (left + 4, y), cyan, 1, cv2.LINE_AA)\n                cv2.putText(canvas, f"{low + fraction * (high - low):+.4f}", (x0 + 5, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, cyan, 1, cv2.LINE_AA)\n            last_point = None\n            last_index = -2\n            for elapsed, strain, sample_index in points_data:\n                x = left + int(round((elapsed - t0) / time_span * (right - left)))\n                y = bottom - int(round((strain - low) / (high - low) * (bottom - top)))\n                point = (x, y)\n                # Leave a gap wherever the TIFF failed quality checks.\n                if last_point is not None and sample_index == last_index + 1:\n                    cv2.line(canvas, last_point, point, red, 2, cv2.LINE_AA)\n                cv2.circle(canvas, point, 3, red, -1, cv2.LINE_AA)\n                last_point, last_index = point, sample_index\n            cv2.putText(canvas, f"LAST ACCEPTED: {strains[-1]:+.6f} %", (max(left, x1 - 320), y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, red, 2, cv2.LINE_AA)\n            cv2.putText(canvas, "elapsed time [min]", (right - 135, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.39, cyan, 1, cv2.LINE_AA)\n            cv2.putText(canvas, "strain [%]", (x0 + 8, top - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.39, cyan, 1, cv2.LINE_AA)\n        else:\n            cv2.putText(canvas, "No valid strain points yet", (left + 20, top + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, white, 1, cv2.LINE_AA)\n\n    view_help = (f"Z: fitted view | Arrows: pan {PAN_STEP}px (graph hidden)" if true_zoom else "Z: true 1:1 zoom")\n    sample = "Waiting for the first TIFF"\n    if ledger_rows:\n        last = ledger_rows[-1]\n        sample = (f"TIFF {last[\'Image_Number\']}   {last[\'Tracking_Status\']}  "\n                  f"L {last.get(\'Left_Score\', \'\')}  R {last.get(\'Right_Score\', \'\')}   "\n                  f"{last.get(\'Failure_Reason\', \'\')}")\n    lines = (\n        f"COARSE MONITOR | {BUILD}", status,\n        "LIVE IMAGE: newest retrieved camera frame | strain graph: 5-minute TIFF samples",\n        f"{view_help} | Q/ESC: close", sample,\n    )\n    for index, line in enumerate(lines):\n        y = 25 + 23 * index\n        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)\n        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, white, 1, cv2.LINE_AA)\n    return canvas\n\ndef write_config(output: Path, priority: str, offline: bool = False) -> None:\n    payload = {\n        "schema_version": SCHEMA_VERSION, "build": BUILD, "priority": priority,\n        "sample_interval_s": SAMPLE_INTERVAL_S,\n        "live_display_interval_s": LIVE_DISPLAY_INTERVAL_S,\n        "live_frame_source": "acquisition-owned two-slot shared memory; newest complete camera frame",\n        "expected_shape_yx": list(EXPECTED_SHAPE),\n        "right_strip_fraction": [RIGHT_STRIP_START_FRACTION, RIGHT_STRIP_END_FRACTION],\n        "endpoint_x_fractions": [LEFT_X_FRACTION, RIGHT_X_FRACTION],\n        "patch_size_px": PATCH_SIZE, "search_x_px": SEARCH_X, "search_y_px": SEARCH_Y,\n        "minimum_match_score": MIN_MATCH_SCORE,\n        "offline_replay": offline,\n        "minimum_peak_margin": MIN_MARGIN,\n        "peak_exclusion_radius_px": PEAK_RADIUS, "max_strain_step": MAX_STRAIN_STEP,\n        "max_absolute_strain": MAX_ABSOLUTE_STRAIN,\n        "tracking_logic": "symmetric reference search with peak margin and boundary checks",\n        "strain_definition": "((right_x-left_x)-reference_gauge)/reference_gauge",\n        "safety_boundary": "read-only acquisition inputs; writes only beneath metrics/monitor",\n        "note": "coarse trend monitor; final strain must come from DICe",\n    }\n    atomic_json(output / CONFIG_NAME, payload)\n\n\ndef replay(work: Path) -> None:\n    """One pass without GUI, shared memory or any acquisition-side writes."""\n    priority = set_low_priority()\n    files = acquisition_images(work)\n    history = read_master_rows(work)\n    if not history or not files:\n        raise RuntimeError("Need metrics/master_log.csv and numbered TIFFs in the run folder")\n    if history[0].index not in files:\n        raise RuntimeError(f"Missing first TIFF {history[0].filename}. Refusing to change the reference.")\n    rows = [r for r in history if r.index in files]\n    if len(rows) < len(history):\n        print(f"Warning: {len(history)-len(rows)} master log images missing. Replay uses available TIFFs.")\n    reference, _ = build_reference(rows[0], files[rows[0].index])\n    output = work / MONITOR_SUBDIR / ("replay_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))\n    output.mkdir(parents=True, exist_ok=False)\n    write_config(output, priority, offline=True)\n    ledger = output / LEDGER_NAME\n    append_ledger(ledger, reference_row(reference))\n    previous = 0.0\n    invalid = 0\n    targets = due_rows(rows, {reference.image_number}, reference.elapsed_s)\n    for target in targets:\n        row, strain, _ = analyse_row(target, files[target.index], reference, previous)\n        append_ledger(ledger, row)\n        if strain is not None:\n            previous = float(row["Engineering_Strain"])\n        else:\n            invalid += 1\n    print(f"{len(targets)} samples after reference {reference.image_number}. Invalid samples: {invalid}")\n    print(ledger)\n\n\ndef main() -> None:\n    parser = argparse.ArgumentParser(description="RunCam k19 coarse strain monitor")\n    parser.add_argument("--replay", type=Path, nargs="?", const=Path(__file__).resolve().parent,\n                        help="Replay a run once without a window. Defaults to this script\'s folder.")\n    args = parser.parse_args()\n    if args.replay is not None:\n        replay(args.replay.resolve())\n    else:\n        run_live_guarded()\n\n\ndef run_live() -> None:\n    work = Path(__file__).resolve().parent\n    output = work / MONITOR_SUBDIR\n    output.mkdir(parents=True, exist_ok=True)\n    ledger_path = output / LEDGER_NAME\n    checkpoint_path = output / CHECKPOINT_NAME\n    ledger_rows = load_ledger(ledger_path)\n    priority = set_low_priority()\n    write_config(output, priority)\n    (output / FAILURE_NAME).unlink(missing_ok=True)\n    print(f"[{BUILD}] {priority}")\n    print("LIVE MONITOR: acquisition-owned shared-memory preview enabled.")\n    print("Acquisition TIFFs and acquisition ledgers are read-only to this monitor.")\n    print(f"Monitor outputs: {output}")\n\n    signal.signal(signal.SIGINT, request_stop)\n    if hasattr(signal, "SIGTERM"):\n        signal.signal(signal.SIGTERM, request_stop)\n    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)\n\n    live_client = LiveFrameClient(work)\n    processed = {int(row["Image_Number"]) for row in ledger_rows}\n    latest_image = None\n    latest_analysed_image = None\n    display_is_live = False\n    live_frame_number = -1\n    live_capture_ns = 0\n    latest_row = ledger_rows[-1] if ledger_rows else None\n    reference = None\n    previous_valid_strain = 0.0\n    stopped_seen_at = None\n    status = "Waiting for master_log.csv and a stable reference TIFF..."\n    true_zoom = False\n    pan_x = EXPECTED_SHAPE[1] // 2\n    pan_y = EXPECTED_SHAPE[0] // 2\n\n    def handle_view_key(key: int) -> str | None:\n        nonlocal true_zoom, pan_x, pan_y\n        if key in (ord("z"), ord("Z")):\n            true_zoom = not true_zoom\n            return "redraw"\n        moved = False\n        if true_zoom:\n            if key in LEFT_KEYS:\n                pan_x -= PAN_STEP\n                moved = True\n            elif key in RIGHT_KEYS:\n                pan_x += PAN_STEP\n                moved = True\n            elif key in UP_KEYS:\n                pan_y -= PAN_STEP\n                moved = True\n            elif key in DOWN_KEYS:\n                pan_y += PAN_STEP\n                moved = True\n        if moved:\n            pan_x = int(np.clip(pan_x, 0, EXPECTED_SHAPE[1] - 1))\n            pan_y = int(np.clip(pan_y, 0, EXPECTED_SHAPE[0] - 1))\n            return "redraw"\n        if key in (27, ord("q"), ord("Q")):\n            return "quit"\n        return None\n\n    while not STOP:\n        master_rows = read_master_rows(work)\n        files = acquisition_images(work)\n        if master_rows:\n            master_rows = [row for row in master_rows if row.index in files]\n        if reference is None and master_rows:\n            reference_row_number = None\n            if ledger_rows:\n                try:\n                    reference_row_number = int(ledger_rows[0]["Reference_Image_Number"])\n                except (ValueError, KeyError):\n                    reference_row_number = None\n            ref_row = next((row for row in master_rows if row.index == reference_row_number), None)\n            if ledger_rows and ref_row is None:\n                raise RuntimeError("Reference TIFF missing. Refusing to change the gauge.")\n            ref_row = ref_row or master_rows[0]\n            try:\n                reference, reference_image = build_reference(ref_row, files[ref_row.index])\n                latest_image = reference_image\n                if latest_row and int(latest_row["Image_Number"]) != reference.image_number:\n                    last_path = files.get(int(latest_row["Image_Number"]))\n                    latest_image = read_stable_tiff(last_path) if last_path else None\n                latest_analysed_image = latest_image\n                display_is_live = False\n                if not ledger_rows:\n                    new_row = reference_row(reference)\n                    append_ledger(ledger_path, new_row)\n                    ledger_rows.append({field: str(new_row.get(field, "")) for field in LEDGER_FIELDS})\n                    processed.add(reference.image_number)\n                    latest_row = ledger_rows[-1]\n                previous_valid_strain = last_accepted(ledger_rows, "Engineering_Strain")\n                atomic_json(checkpoint_path, checkpoint_payload(reference, ledger_rows))\n                status = f"Reference image {reference.image_number}; gauge={reference.gauge_length_px:.2f}px"\n            except (RuntimeError, ValueError) as exc:\n                status = f"Reference not ready: {exc}"\n\n        if reference is not None:\n            targets = due_rows(master_rows, processed, reference.elapsed_s)\n            for target in targets:\n                if STOP:\n                    break\n                row, strain, image = analyse_row(\n                    target, files[target.index], reference, previous_valid_strain\n                )\n                append_ledger(ledger_path, row)\n                ledger_rows.append({field: str(row.get(field, "")) for field in LEDGER_FIELDS})\n                processed.add(target.index)\n                latest_row = ledger_rows[-1]\n                if image is not None:\n                    latest_analysed_image = image\n                    if not display_is_live:\n                        latest_image = image\n                if strain is not None:\n                    previous_valid_strain = float(row["Engineering_Strain"])\n                    status = f"{target.filename}: strain={strain:+.6e}; L={row[\'Left_Score\']}; R={row[\'Right_Score\']}"\n                else:\n                    status = f"{target.filename}: rejected: {row.get(\'Failure_Reason\', \'UNKNOWN\')}"\n                atomic_json(checkpoint_path, checkpoint_payload(reference, ledger_rows))\n                print(f"[{row[\'Tracking_Status\']}] {status}")\n                cv2.imshow(WINDOW, render(latest_image, None if display_is_live else latest_row, ledger_rows, status, true_zoom, pan_x, pan_y))\n                cv2.waitKeyEx(1)\n\n        live = live_client.read_latest()\n        if live is not None:\n            latest_image, live_frame_number, live_capture_ns = live\n            display_is_live = True\n            age_s = max(0.0, (time.monotonic_ns() - live_capture_ns) / 1e9)\n            status = f"LIVE camera frame {live_frame_number}; age={age_s:.3f}s; coarse strain every {SAMPLE_INTERVAL_S/60.0:.1f} min"\n\n        if display_is_live and live_capture_ns:\n            live_age_s = max(0.0, (time.monotonic_ns() - live_capture_ns) / 1e9)\n            if live_age_s > LIVE_FRAME_STALE_S:\n                display_is_live = False\n                if latest_analysed_image is not None:\n                    latest_image = latest_analysed_image\n                status = (\n                    f"Live camera feed unavailable for {live_age_s:.2f}s; "\n                    "showing latest analysed TIFF."\n                )\n\n        state = acquisition_state(work)\n        unprocessed_due = bool(reference and due_rows(master_rows, processed, reference.elapsed_s))\n        if state in {"STOPPED", "FAILED"}:\n            if stopped_seen_at is None:\n                stopped_seen_at = time.monotonic()\n                status = f"Acquisition {state}; completing final catch-up..."\n            if not unprocessed_due and time.monotonic() - stopped_seen_at >= FINAL_CATCHUP_QUIET_S:\n                # A completed historical set is still a viewing session. Keep the\n                # graph visible until the operator closes this monitor explicitly.\n                status = (\n                    f"Acquisition {state}; final catch-up complete. "\n                    "Graph remains open until Q, ESC, or window close."\n                )\n        else:\n            stopped_seen_at = None\n\n        cv2.imshow(WINDOW, render(latest_image, None if display_is_live else latest_row, ledger_rows, status, true_zoom, pan_x, pan_y))\n        key = cv2.waitKeyEx(50)\n        action = handle_view_key(key)\n        if action == "redraw":\n            cv2.imshow(WINDOW, render(latest_image, None if display_is_live else latest_row, ledger_rows, status, true_zoom, pan_x, pan_y))\n        elif action == "quit":\n            break\n        deadline = time.monotonic() + POLL_INTERVAL_S\n        next_live_refresh = time.monotonic()\n        while not STOP and time.monotonic() < deadline:\n            now = time.monotonic()\n            if now >= next_live_refresh:\n                next_live_refresh = now + LIVE_DISPLAY_INTERVAL_S\n                live = live_client.read_latest()\n                if live is not None:\n                    latest_image, live_frame_number, live_capture_ns = live\n                    display_is_live = True\n                    age_s = max(0.0, (time.monotonic_ns() - live_capture_ns) / 1e9)\n                    status = f"LIVE camera frame {live_frame_number}; age={age_s:.3f}s; coarse strain every {SAMPLE_INTERVAL_S/60.0:.1f} min"\n                    cv2.imshow(WINDOW, render(latest_image, None, ledger_rows, status, true_zoom, pan_x, pan_y))\n                elif display_is_live and live_capture_ns:\n                    live_age_s = max(0.0, (time.monotonic_ns() - live_capture_ns) / 1e9)\n                    if live_age_s > LIVE_FRAME_STALE_S:\n                        display_is_live = False\n                        if latest_analysed_image is not None:\n                            latest_image = latest_analysed_image\n                        status = (\n                            f"Live camera feed unavailable for {live_age_s:.2f}s; "\n                            "showing latest analysed TIFF."\n                        )\n                        cv2.imshow(WINDOW, render(latest_image, latest_row, ledger_rows, status, true_zoom, pan_x, pan_y))\n            key = cv2.waitKeyEx(1)\n            action = handle_view_key(key)\n            if action == "redraw":\n                cv2.imshow(WINDOW, render(latest_image, None if display_is_live else latest_row, ledger_rows, status, true_zoom, pan_x, pan_y))\n            elif action == "quit":\n                request_stop()\n                break\n            time.sleep(0.005)\n\n    live_client.close()\n    cv2.destroyAllWindows()\n    print("Monitor stopped cleanly. Acquisition was not instructed to stop.")\n\n\ndef run_live_guarded():\n    try:\n        run_live()\n    except Exception as exc:\n        cv2.destroyAllWindows()\n        try:\n            here = Path(__file__).resolve().parent / MONITOR_SUBDIR\n            here.mkdir(parents=True, exist_ok=True)\n            atomic_json(here / FAILURE_NAME, {\n                "build": BUILD, "error_type": type(exc).__name__, "error": str(exc),\n                "failed_at": datetime.now().isoformat(timespec="seconds"),\n                "acquisition_impact": "none intended; monitor does not control acquisition",\n            })\n        except Exception:\n            pass\n        print(f"FATAL MONITOR ERROR: {type(exc).__name__}: {exc}")\n        raise\n\n\nif __name__ == "__main__":\n    main()\n'
RUNDICE_SOURCE = '#!/usr/bin/env python3\n"""Run DICe v2.0 from verified aqsuite 16-bit TIFF images."""\nfrom __future__ import annotations\nimport csv, hashlib, json, os, shutil, subprocess, sys\nfrom datetime import datetime\nfrom pathlib import Path\nimport cv2\nimport numpy as np\n\n# =============================================================================\n# USER CONTROL PANEL\n# =============================================================================\n# Original acquisition indices to omit. Examples: [12, (20, 29), 35]\nOMIT_IMAGES = []\nSUBSET_SIZE = 81\nSTEP_SIZE = 19\nSTRAIN_WINDOW_IN_SUBSETS = 5\nINITIALIZATION_METHOD = "USE_FEATURE_MATCHING"\nOPTIMIZATION_METHOD = "SIMPLEX_THEN_GRADIENT_BASED"\nSHAPE_FUNCTION_TYPE = "AFFINE"\nNUM_CORES = 16\n# Default: preserve Mono12 data in uint16 TIFF. Use "bmp8" only for comparison.\nINPUT_MODE = "tiff16"  # "tiff16" or "bmp8"\nDOCKER_IMAGE = "dice-mpi:v2.0"\nMPI_ALLOW_OVERSUBSCRIBE = True\nREBUILD_DICE_FILES = True\nDRY_RUN = False\n# =============================================================================\n\nBUILD = "2026-11-05-rundice-r12"\nEXPECTED_SHAPE = (1544, 2064)\nSTORED_MAX = 4095 << 4\n\n\ndef atomic_text(path, text):\n    path.parent.mkdir(parents=True, exist_ok=True)\n    tmp = path.with_suffix(path.suffix + ".tmp")\n    tmp.write_text(text, encoding="utf-8", newline="\\n")\n    os.replace(tmp, path)\n\n\ndef sha256(path):\n    h = hashlib.sha256()\n    with path.open("rb") as f:\n        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)\n    return h.hexdigest()\n\n\ndef load_tiff(path):\n    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)\n    if a is None: raise OSError(f"Cannot read {path}")\n    if a.ndim == 3 and a.shape[2] == 1: a = a[:, :, 0]\n    if a.dtype != np.uint16 or a.shape != EXPECTED_SHAPE:\n        raise ValueError(f"Expected uint16 {EXPECTED_SHAPE}, got {a.dtype} {a.shape}: {path.name}")\n    if int(a.max()) > STORED_MAX or np.any(a & np.uint16(15)):\n        raise ValueError(f"Not a verified Mono12<<4 TIFF: {path.name}")\n    return a\n\n\ndef expand_omit(spec):\n    out = set()\n    for x in spec:\n        if isinstance(x, int): out.add(x)\n        elif isinstance(x, (tuple, list)) and len(x) == 2 and all(isinstance(v, int) for v in x) and x[0] <= x[1]:\n            out.update(range(x[0], x[1] + 1))\n        else: raise ValueError(f"Invalid OMIT_IMAGES entry: {x!r}")\n    return out\n\n\ndef vsg_size():\n    if STRAIN_WINDOW_IN_SUBSETS < 3 or STRAIN_WINDOW_IN_SUBSETS % 2 == 0:\n        raise ValueError("STRAIN_WINDOW_IN_SUBSETS must be odd and >= 3")\n    n = (STRAIN_WINDOW_IN_SUBSETS - 1) * STEP_SIZE + SUBSET_SIZE\n    return n if n % 2 else n + 1\n\n\ndef stage(work, cfg, ledger):\n    first, end = int(cfg["reference_image_number"]), int(cfg["end_image_number"])\n    manual = {i for i in expand_omit(OMIT_IMAGES) if first <= i <= end}\n    if first in manual: raise ValueError("Reference image cannot be omitted")\n    missing = set(map(int, cfg.get("missing_image_numbers", [])))\n    accepted = []\n    for i in range(first, end + 1):\n        p = work / f"image_{i:05d}.tif"\n        if p.is_file() and i not in manual: accepted.append((i, p))\n        elif not p.is_file(): missing.add(i)\n    if len(accepted) < 2: raise ValueError("At least two images must remain")\n    if accepted[0][0] != first: raise ValueError("Reference image is unavailable")\n\n    dice = work / "dice"; images = work / "dice_images"; results = work / "results" / "dice"\n    if REBUILD_DICE_FILES:\n        shutil.rmtree(dice, ignore_errors=True); shutil.rmtree(images, ignore_errors=True); shutil.rmtree(results, ignore_errors=True)\n    dice.mkdir(exist_ok=True); images.mkdir(exist_ok=True); results.mkdir(parents=True, exist_ok=True)\n    if any(images.iterdir()): raise RuntimeError("dice_images is not empty; enable REBUILD_DICE_FILES")\n\n    ext = ".tif" if INPUT_MODE == "tiff16" else ".bmp"\n    rows = []\n    for j, (i, src) in enumerate(accepted):\n        data = load_tiff(src)\n        dst = images / f"image_{j:05d}{ext}"\n        tmp = dst.with_name(dst.stem + ".writing" + ext)\n        if INPUT_MODE == "tiff16":\n            shutil.copy2(src, tmp)\n            if not np.array_equal(load_tiff(tmp), data): raise RuntimeError(f"TIFF staging changed {src.name}")\n            conversion = "direct uint16 TIFF; Mono12 DN stored left-shifted 4 bits"\n        elif INPUT_MODE == "bmp8":\n            b = np.right_shift(data, 8).astype(np.uint8)\n            if not cv2.imwrite(str(tmp), b): raise OSError(f"Could not write {tmp}")\n            q = cv2.imread(str(tmp), cv2.IMREAD_UNCHANGED)\n            if q is None or not np.array_equal(q, b): raise RuntimeError(f"BMP verification failed: {dst.name}")\n            conversion = "fixed uint16>>8 compatibility conversion"\n        else: raise ValueError("INPUT_MODE must be \'tiff16\' or \'bmp8\'")\n        os.replace(tmp, dst)\n        if i not in ledger: raise ValueError(f"No master_log row for image {i}")\n        rows.append({"ParaView_Time": j + 1, "DICe_Image_Index": j, "DICe_Filename": dst.name,\n                     "Original_Image_Number": i, "Original_Filename": src.name,\n                     "True_Elapsed_Time_s": ledger[i], "Input_Mode": INPUT_MODE,\n                     "Conversion": conversion, "Source_SHA256": sha256(src), "Staged_SHA256": sha256(dst)})\n        print(f"[{j+1:04d}/{len(accepted):04d}] {src.name} -> {dst.name}")\n    with (dice / "image_map.csv").open("w", encoding="utf-8", newline="") as f:\n        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)\n    with (dice / "omitted_images.csv").open("w", encoding="utf-8", newline="") as f:\n        w = csv.writer(f); w.writerow(["Original_Image_Number", "Reason"])\n        for i in sorted(set(range(first, end + 1)) - {x[0] for x in accepted}):\n            w.writerow([i, "USER_OMIT" if i in manual else "MISSING_FILE"])\n    return dice, rows\n\n\ndef subset_text(roi):\n    return f"""begin region_of_interest\n  begin boundary\n    begin polygon\n      begin vertices\n        {roi[\'left\']} {roi[\'top\']}\n        {roi[\'right\']} {roi[\'top\']}\n        {roi[\'right\']} {roi[\'bottom\']}\n        {roi[\'left\']} {roi[\'bottom\']}\n      end vertices\n    end polygon\n  end boundary\nend region_of_interest"""\n\n\ndef params_xml():\n    return f\'\'\'<ParameterList>\n  <Parameter name="write_exodus_output" type="bool" value="true" />\n  <Parameter name="initialization_method" type="string" value="{INITIALIZATION_METHOD}" />\n  <Parameter name="optimization_method" type="string" value="{OPTIMIZATION_METHOD}" />\n  <Parameter name="shape_function_type" type="string" value="{SHAPE_FUNCTION_TYPE}" />\n  <ParameterList name="output_spec">\n    <Parameter name="COORDINATE_X" type="bool" value="true"/><Parameter name="COORDINATE_Y" type="bool" value="true"/>\n    <Parameter name="DISPLACEMENT_X" type="bool" value="true"/><Parameter name="DISPLACEMENT_Y" type="bool" value="true"/>\n    <Parameter name="GAMMA" type="bool" value="true"/><Parameter name="SIGMA" type="bool" value="true"/>\n    <Parameter name="BETA" type="bool" value="true"/><Parameter name="STATUS_FLAG" type="bool" value="true"/>\n    <Parameter name="UNCERTAINTY" type="bool" value="true"/>\n    <Parameter name="VSG_STRAIN_XX" type="bool" value="true"/><Parameter name="VSG_STRAIN_YY" type="bool" value="true"/>\n    <Parameter name="VSG_STRAIN_XY" type="bool" value="true"/>\n  </ParameterList>\n  <ParameterList name="post_process_vsg_strain">\n    <Parameter name="strain_window_size_in_pixels" type="int" value="{vsg_size()}"/>\n    <Parameter name="strain_formulation" type="string" value="ENGINEERING"/>\n  </ParameterList>\n</ParameterList>\'\'\'\n\n\ndef input_xml(n):\n    ext = ".tif" if INPUT_MODE == "tiff16" else ".bmp"\n    return f\'\'\'<ParameterList>\n  <Parameter name="image_folder" type="string" value="/data/dice_images" />\n  <Parameter name="output_folder" type="string" value="/data/results" />\n  <Parameter name="image_file_prefix" type="string" value="/image_" />\n  <Parameter name="image_file_extension" type="string" value="{ext}" />\n  <Parameter name="num_file_suffix_digits" type="int" value="5" />\n  <Parameter name="reference_image_index" type="int" value="0" />\n  <Parameter name="start_image_index" type="int" value="0" />\n  <Parameter name="end_image_index" type="int" value="{n-1}" />\n  <Parameter name="subset_file" type="string" value="/data/dice/subset.txt" />\n  <Parameter name="subset_size" type="int" value="{SUBSET_SIZE}" />\n  <Parameter name="step_size" type="int" value="{STEP_SIZE}" />\n  <Parameter name="correlation_parameters_file" type="string" value="/data/dice/params.xml" />\n</ParameterList>\'\'\'\n\n\ndef verify_control_values(dice: Path, cfg: dict, rows: list[dict]) -> None:\n    input_text = (dice / "input.xml").read_text(encoding="utf-8")\n    params_text = (dice / "params.xml").read_text(encoding="utf-8")\n    expected = {\n        "input_mode": INPUT_MODE,\n        "staged_extension": ".tif" if INPUT_MODE == "tiff16" else ".bmp",\n        "staged_count": len(rows),\n        "subset_size": SUBSET_SIZE,\n        "step_size": STEP_SIZE,\n        "vsg_size": vsg_size(),\n        "manual_omissions": OMIT_IMAGES,\n        "roi": cfg["roi"],\n        "mpi_ranks": NUM_CORES,\n        "mpi_oversubscribe": MPI_ALLOW_OVERSUBSCRIBE,\n    }\n    required_input = [\n        f\'value="{expected["staged_extension"]}"\',\n        f\'name="end_image_index" type="int" value="{len(rows)-1}"\',\n        f\'name="subset_size" type="int" value="{SUBSET_SIZE}"\',\n        f\'name="step_size" type="int" value="{STEP_SIZE}"\',\n        \'value="/data/results"\',\n    ]\n    required_params = [\n        f\'name="strain_window_size_in_pixels" type="int" value="{vsg_size()}"\',\n        f\'value="{INITIALIZATION_METHOD}"\',\n        f\'value="{OPTIMIZATION_METHOD}"\',\n        f\'value="{SHAPE_FUNCTION_TYPE}"\',\n    ]\n    missing = [token for token in required_input if token not in input_text]\n    missing += [token for token in required_params if token not in params_text]\n    if missing:\n        raise RuntimeError(f"Generated DICe controls do not reflect the control panel: {missing}")\n    atomic_text(dice / "effective_settings.json", json.dumps(expected, indent=2))\n\n\n\n\ndef is_exodus_output_name(name: str) -> bool:\n    """Detect serial and MPI-partitioned DICe Exodus output filenames."""\n    lower = name.lower()\n    return lower.endswith(".e") or ".e." in lower\n\n\ndef is_dice_raw_output(path: Path) -> bool:\n    """Detect DICe text and Exodus outputs without matching control files."""\n    if not path.is_file():\n        return False\n    name = path.name.lower()\n    return is_exodus_output_name(name) or (name.startswith("result") and name.endswith(".txt"))\n\n\ndef normalise_raw_outputs(work: Path) -> list[str]:\n    """Move all raw DICe numerical outputs into results/dice, overwriting reruns."""\n    results = work / "results"\n    results.mkdir(exist_ok=True)\n    destination_dir = results / "dice"\n    destination_dir.mkdir(exist_ok=True)\n    final_products = results / "final_products"\n    final_products.mkdir(exist_ok=True)\n\n    search_locations = [work, results, destination_dir]\n    candidates = []\n    for directory in search_locations:\n        if not directory.is_dir():\n            continue\n        for path in directory.iterdir():\n            if is_dice_raw_output(path):\n                candidates.append(path)\n\n    normalised = []\n    for source in candidates:\n        destination = destination_dir / source.name\n        if source.resolve() == destination.resolve():\n            normalised.append(destination.name)\n            continue\n        # A rerun is treated as a replacement of the previous failed/incomplete\n        # run. The newest completed output therefore overwrites the old file.\n        if destination.exists():\n            destination.unlink()\n        os.replace(source, destination)\n        normalised.append(destination.name)\n    return sorted(set(normalised))\n\n\ndef normalise_dice_diagnostics(work: Path) -> list[str]:\n    """Move DICe\'s hidden .dice diagnostic directory to results/dice_diagnostics."""\n    results = work / "results"\n    destination = results / "dice_diag"\n    sources = [work / ".dice", results / ".dice", results / "dice" / ".dice"]\n    moved = []\n    for source in sources:\n        if not source.is_dir():\n            continue\n        destination.mkdir(parents=True, exist_ok=True)\n        for item in source.iterdir():\n            target = destination / item.name\n            if target.exists():\n                if target.is_dir(): shutil.rmtree(target)\n                else: target.unlink()\n            os.replace(item, target)\n            moved.append(item.name)\n        try: source.rmdir()\n        except OSError: pass\n    return sorted(set(moved))\n\n\ndef recover_existing_outputs(work: Path) -> list[str]:\n    """Normalise files left by a previously interrupted DICe run."""\n    recovered = normalise_raw_outputs(work)\n    diagnostics = normalise_dice_diagnostics(work)\n    if recovered:\n        print(f"[RECOVERY] Normalised {len(recovered)} existing DICe output file(s) into results/dice/.")\n    if diagnostics:\n        print(f"[RECOVERY] Moved {len(diagnostics)} DICe diagnostic file(s) to results/dice_diag/.")\n    return recovered\n\n\ndef main():\n    work = Path(__file__).resolve().parent\n    recover_existing_outputs(work)\n    cfg = json.loads((work / "metrics" / "imgprep_config.json").read_text(encoding="utf-8"))\n    ledger = {}\n    with (work / "metrics" / "master_log.csv").open(encoding="utf-8-sig", newline="") as f:\n        for r in csv.DictReader(f): ledger[int(r["Image_Number"])] = r["True_Elapsed_Time_s"]\n    dice, rows = stage(work, cfg, ledger)\n    atomic_text(dice / "subset.txt", subset_text(cfg["roi"]))\n    atomic_text(dice / "params.xml", params_xml())\n    atomic_text(dice / "input.xml", input_xml(len(rows)))\n    verify_control_values(dice, cfg, rows)\n    mount = str(work).replace("\\\\", "/").rstrip("/")\n    mpi = ["mpiexec", "--allow-run-as-root"]\n    if MPI_ALLOW_OVERSUBSCRIBE: mpi.append("--oversubscribe")\n    # DICe v2.0 labels output_folder as unused and emits result files in its\n    # process working directory. Therefore set Docker\'s working directory to\n    # /data/results. This maps directly to the host results directory.\n    cmd = [\n        "docker", "run", "--rm",\n        "-v", f"{mount}:/data",\n        "-w", "/data/results",\n        DOCKER_IMAGE,\n    ] + mpi + ["-n", str(NUM_CORES), "dice", "-i", "/data/dice/input.xml", "-v"]\n    atomic_text(dice / "dice_run.txt", subprocess.list2cmdline(cmd))\n    run_cfg = {"build": BUILD, "input_mode": INPUT_MODE, "manual_omissions": OMIT_IMAGES,\n               "subset_size": SUBSET_SIZE, "step_size": STEP_SIZE, "vsg_size": vsg_size(),\n               "cores": NUM_CORES, "oversubscribe": MPI_ALLOW_OVERSUBSCRIBE,\n               "host_output_directory": str(work / "results" / "dice"),\n               "container_output_directory": "/data/results",\n               "docker_working_directory": "/data/results",\n               "command": cmd,\n               "created_at": datetime.now().isoformat(timespec="seconds")}\n    atomic_text(dice / "run_config.json", json.dumps(run_cfg, indent=2))\n    print(f"Prepared {len(rows)} images in {INPUT_MODE}; VSG={vsg_size()} px")\n    if DRY_RUN: print("DRY_RUN: DICe execution skipped"); return\n    env = os.environ.copy(); env["OMP_NUM_THREADS"] = "1"\n    print("Executing DICe:")\n    print(subprocess.list2cmdline(cmd))\n    stdout_path = dice / "stdout.log"\n    stderr_path = dice / "stderr.log"\n    with stdout_path.open("w", encoding="utf-8", newline="") as stdout_file, \\\n         stderr_path.open("w", encoding="utf-8", newline="") as stderr_file:\n        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,\n                                   text=True, bufsize=1, env=env)\n        try:\n            # DICe progress is primarily on stdout. Stream it so a long run does\n            # not look frozen, while retaining the complete log.\n            while True:\n                line = process.stdout.readline()\n                if line:\n                    print(line, end="")\n                    stdout_file.write(line); stdout_file.flush()\n                elif process.poll() is not None:\n                    break\n            stderr_text = process.stderr.read()\n            if stderr_text:\n                stderr_file.write(stderr_text); stderr_file.flush()\n                print(stderr_text, file=sys.stderr, end="")\n            returncode = process.wait()\n        except KeyboardInterrupt:\n            print("\\n[STOP] DICe interruption requested; terminating Docker process...")\n            process.terminate()\n            try: process.wait(timeout=5)\n            except subprocess.TimeoutExpired: process.kill(); process.wait()\n            raise\n    if returncode:\n        raise RuntimeError(f"DICe returned {returncode}; see dice/stderr.log")\n    output_files = normalise_raw_outputs(work)\n    diagnostic_files = normalise_dice_diagnostics(work)\n    atomic_text(dice / "output_inventory.json", json.dumps({\n        "raw_output_directory": str(work / "results" / "dice"),\n        "diagnostic_directory": str(work / "results" / "dice_diag"),\n        "final_products_directory": str(work / "results" / "final_products"),\n        "container_working_directory": "/data/results",\n        "raw_output_files": output_files,\n        "text_outputs": [name for name in output_files if name.lower().endswith(".txt")],\n        "exodus_outputs": [name for name in output_files if is_exodus_output_name(name)],\n        "diagnostic_files": diagnostic_files,\n    }, indent=2))\n    text_outputs = [name for name in output_files if name.lower().endswith(".txt")]\n    exodus_outputs = [name for name in output_files if is_exodus_output_name(name)]\n    if not output_files:\n        raise RuntimeError("DICe completed but no numerical .txt or Exodus .e outputs were found")\n    if not text_outputs:\n        print("[WARN] No DICe text outputs were found after successful completion.")\n    if not exodus_outputs:\n        print("[WARN] No DICe Exodus .e outputs were found after successful completion.")\n    print(\n        f"DICe completed. Raw outputs consolidated in results/dice/: "\n        f"{len(text_outputs)} text, {len(exodus_outputs)} Exodus"\n    )\n    if diagnostic_files:\n        print(f"DICe diagnostics moved to results/dice_diag/ ({len(diagnostic_files)} files)")\n    print("Future merged/final outputs belong in results/final_products/")\n\n\nif __name__ == "__main__":\n    try: main()\n    except Exception as exc:\n        print("\\n" + "="*72 + f"\\nFATAL RUNDICE ERROR: {type(exc).__name__}: {exc}\\n" + "="*72)\n        input("Press ENTER to close...")\n        raise\n'
MERGE_SOURCE = '#!/usr/bin/env python3\n"""Create a Strain-Time Plotter compatible CSV from Aqsuite and ParaView exports."""\nfrom __future__ import annotations\n\nimport csv\nimport hashlib\nimport json\nimport math\nimport os\nimport re\nfrom datetime import datetime\nfrom pathlib import Path\n\nBUILD = "2026-11-07-merge-r4-average-strain"\nFIXED_COLUMNS = ["Image_Number", "True_Elapsed_Time_s", "Phase", "Temperature_C"]\nSTATE_ALIASES = ("Time", "time", "TimeStep", "Timestep")\nPREFERRED_STRAIN_COLUMN = "avg(VSG_STRAIN (0))"\nPHASE_NAMES = {\n    "10FPS_HOLD": "Constant",\n    "1PCT_GROWTH": "Phase 1",\n    "10PCT_GROWTH_TO_20MIN": "Phase 2",\n    "20MIN_CAP": "Phase 3",\n}\n\n\ndef file_hash(path: Path) -> str:\n    digest = hashlib.sha256()\n    with path.open("rb") as handle:\n        for block in iter(lambda: handle.read(1 << 20), b""):\n            digest.update(block)\n    return digest.hexdigest()\n\n\ndef read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:\n    if not path.is_file():\n        raise FileNotFoundError(f"Required CSV missing: {path}")\n    with path.open("r", encoding="utf-8-sig", newline="") as handle:\n        reader = csv.DictReader(handle)\n        headers = [str(name).strip() for name in (reader.fieldnames or [])]\n        if not headers or len(headers) != len(set(headers)):\n            raise ValueError(f"Invalid or duplicate CSV header: {path}")\n        rows = [\n            {str(key).strip(): (value or "").strip() for key, value in row.items()}\n            for row in reader\n        ]\n    if not rows:\n        raise ValueError(f"CSV contains no data rows: {path}")\n    return headers, rows\n\n\ndef integer(value: str, label: str) -> int:\n    try:\n        number = float(value)\n    except ValueError as exc:\n        raise ValueError(f"{label} is not numeric: {value!r}") from exc\n    rounded = round(number)\n    if not math.isfinite(number) or abs(number - rounded) > 1e-9:\n        raise ValueError(f"{label} is not integer-valued: {value!r}")\n    return int(rounded)\n\n\ndef numeric(value: str, label: str, allow_blank: bool = False) -> float | None:\n    if value == "" and allow_blank:\n        return None\n    if value == "":\n        raise ValueError(f"{label} is blank")\n    try:\n        number = float(value)\n    except ValueError as exc:\n        raise ValueError(f"{label} is not numeric: {value!r}") from exc\n    if not math.isfinite(number):\n        raise ValueError(f"{label} is non-finite")\n    return number\n\n\ndef keyed(rows: list[dict[str, str]], column: str, path: Path) -> dict[int, dict[str, str]]:\n    result = {}\n    for line, row in enumerate(rows, start=2):\n        key = integer(row[column], f"{path.name}:{line}:{column}")\n        if key in result:\n            raise ValueError(f"Duplicate {column}={key} in {path.name}")\n        result[key] = row\n    return result\n\n\ndef detect_export_columns(headers: list[str], path: Path) -> tuple[str, str, list[str]]:\n    """Choose the mean VSG strain and explicitly exclude standard deviation.\n\n    ParaView commonly exports both ``avg(VSG_STRAIN (0))`` and\n    ``std(VSG_STRAIN (0))``. Only the average is a plotted strain series. The\n    standard-deviation field is audit/statistical information and is not copied\n    into strain_time.csv, otherwise the current plotter auto-detects it as a\n    second strain series merely because its name contains ``STRAIN``.\n    """\n    state_columns = [name for name in STATE_ALIASES if name in headers]\n    if len(state_columns) != 1:\n        raise ValueError(\n            f"{path.name}: expected exactly one state column from "\n            f"{STATE_ALIASES}; found {state_columns}"\n        )\n\n    strain_candidates = [\n        name for name in headers\n        if name != state_columns[0] and "STRAIN" in name.upper()\n    ]\n    exact_preferred = [\n        name for name in strain_candidates\n        if name.casefold() == PREFERRED_STRAIN_COLUMN.casefold()\n    ]\n    average_candidates = [\n        name for name in strain_candidates\n        if name.strip().lower().startswith("avg(")\n    ]\n\n    if len(exact_preferred) == 1:\n        selected = exact_preferred[0]\n    elif len(average_candidates) == 1:\n        selected = average_candidates[0]\n    elif len(strain_candidates) == 1:\n        selected = strain_candidates[0]\n    elif not strain_candidates:\n        raise ValueError(f"{path.name}: no strain column was found")\n    else:\n        raise ValueError(\n            f"{path.name}: multiple strain fields were found but no unique "\n            f"average field could be selected. Candidates={strain_candidates}; "\n            f"average candidates={average_candidates}. Export exactly one mean "\n            "strain component, preferably avg(VSG_STRAIN (0))."\n        )\n\n    excluded = [name for name in headers if name not in {state_columns[0], selected}]\n    return state_columns[0], selected, excluded\n\n\ndef region_name(path: Path) -> str:\n    value = path.stem[3:].lower()\n    if not re.fullmatch(r"[a-z0-9]+", value):\n        raise ValueError(\n            f"{path.name}: use one lowercase letters/digits region token, "\n            "for example pv_leftedge.csv"\n        )\n    return value\n\n\ndef format_number(value: float | None) -> str:\n    return "" if value is None else format(value, ".15g")\n\n\ndef atomic_json(path: Path, payload: dict) -> None:\n    temporary = path.with_suffix(".tmp.json")\n    temporary.write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")\n    json.loads(temporary.read_text(encoding="utf-8"))\n    os.replace(temporary, path)\n\n\ndef merge(work: Path) -> dict:\n    metrics = work / "metrics"\n    exports = work / "results" / "para_exports"\n    final_products = work / "results" / "final_products"\n    metrics.mkdir(exist_ok=True)\n    exports.mkdir(parents=True, exist_ok=True)\n    final_products.mkdir(parents=True, exist_ok=True)\n\n    master_path = metrics / "master_log.csv"\n    map_path = work / "dice" / "image_map.csv"\n    global_path = exports / "data_index.csv"\n\n    master_headers, master_rows = read_csv(master_path)\n    for column in ("Image_Number", "True_Elapsed_Time_s", "Temperature_C"):\n        if column not in master_headers:\n            raise ValueError(f"master_log.csv missing {column}")\n    phase_column = (\n        "Schedule_Phase" if "Schedule_Phase" in master_headers\n        else "Phase" if "Phase" in master_headers\n        else None\n    )\n    if phase_column is None:\n        raise ValueError("master_log.csv missing Schedule_Phase/Phase")\n    master_by_image = keyed(master_rows, "Image_Number", master_path)\n\n    map_headers, map_rows = read_csv(map_path)\n    for column in ("ParaView_Time", "DICe_Image_Index", "Original_Image_Number"):\n        if column not in map_headers:\n            raise ValueError(f"image_map.csv missing {column}")\n    map_by_state = keyed(map_rows, "ParaView_Time", map_path)\n    keyed(map_rows, "DICe_Image_Index", map_path)\n    keyed(map_rows, "Original_Image_Number", map_path)\n\n    export_specs = []\n    export_paths = [(global_path, "Global")]\n    export_paths.extend(\n        (path, region_name(path))\n        for path in sorted(exports.glob("pv_*.csv"), key=lambda item: item.name.lower())\n    )\n\n    for path, suffix in export_paths:\n        headers, rows = read_csv(path)\n        state_column, strain_column, excluded_columns = detect_export_columns(headers, path)\n        rows_by_state = keyed(rows, state_column, path)\n        if set(rows_by_state) != set(map_by_state):\n            raise ValueError(f"{path.name}: state set does not match dice/image_map.csv")\n        export_specs.append({\n            "path": path,\n            "suffix": suffix,\n            "state_column": state_column,\n            "strain_column": strain_column,\n            "excluded_columns": excluded_columns,\n            "rows": rows_by_state,\n        })\n        if excluded_columns:\n            print(\n                f"[INFO] {path.name}: using {strain_column!r}; "\n                f"excluding {excluded_columns}"\n            )\n\n    dynamic_columns = []\n    for spec in export_specs:\n        name = f"{spec[\'strain_column\']}_{spec[\'suffix\']}"\n        if name in FIXED_COLUMNS or name in dynamic_columns:\n            raise ValueError(f"Duplicate final output column: {name}")\n        dynamic_columns.append(name)\n    output_columns = FIXED_COLUMNS + dynamic_columns\n\n    output_rows = []\n    unexpected_phases = set()\n    for state in sorted(map_by_state):\n        image_number = integer(\n            map_by_state[state]["Original_Image_Number"],\n            "Original_Image_Number",\n        )\n        if image_number not in master_by_image:\n            raise ValueError(f"No master-log row for original image {image_number}")\n        ledger_row = master_by_image[image_number]\n        phase_raw = ledger_row[phase_column]\n        if phase_column == "Schedule_Phase" and phase_raw not in PHASE_NAMES:\n            unexpected_phases.add(phase_raw)\n\n        output_row = {\n            "Image_Number": str(image_number),\n            "True_Elapsed_Time_s": format_number(\n                numeric(ledger_row["True_Elapsed_Time_s"], "elapsed time")\n            ),\n            "Phase": PHASE_NAMES.get(phase_raw, phase_raw),\n            "Temperature_C": format_number(\n                numeric(ledger_row["Temperature_C"], "temperature", allow_blank=True)\n            ),\n        }\n        for spec in export_specs:\n            value = numeric(\n                spec["rows"][state][spec["strain_column"]],\n                f"{spec[\'path\'].name}:{state}:{spec[\'strain_column\']}",\n            )\n            output_row[f"{spec[\'strain_column\']}_{spec[\'suffix\']}"] = format_number(value)\n        output_rows.append(output_row)\n\n    elapsed = [float(row["True_Elapsed_Time_s"]) for row in output_rows]\n    if any(current <= previous for previous, current in zip(elapsed, elapsed[1:])):\n        raise ValueError("Merged elapsed time is not strictly increasing")\n\n    target = final_products / "strain_time.csv"\n    temporary = target.with_suffix(".tmp.csv")\n    with temporary.open("w", encoding="utf-8", newline="") as handle:\n        writer = csv.DictWriter(handle, fieldnames=output_columns)\n        writer.writeheader()\n        writer.writerows(output_rows)\n        handle.flush()\n        os.fsync(handle.fileno())\n\n    check_headers, check_rows = read_csv(temporary)\n    if check_headers != output_columns or len(check_rows) != len(output_rows):\n        raise RuntimeError("Temporary output verification failed")\n    output_hash = file_hash(temporary)\n    os.replace(temporary, target)\n\n    report = {\n        "status": "PASS",\n        "build": BUILD,\n        "created_at": datetime.now().isoformat(timespec="seconds"),\n        "compatibility": {\n            "time_column": "True_Elapsed_Time_s",\n            "temperature_column": "Temperature_C",\n            "strain_selection": "prefer exact avg(VSG_STRAIN (0)); otherwise unique avg strain",\n            "standard_deviation_strain_columns_exported": False,\n            "blank_strain_allowed": False,\n            "strain_unit": "dimensionless; plotter converts to percent",\n        },\n        "fixed_columns": FIXED_COLUMNS,\n        "dynamic_strain_columns": dynamic_columns,\n        "output_columns": output_columns,\n        "unexpected_phase_labels": sorted(unexpected_phases),\n        "exports": [\n            {\n                "path": str(spec["path"].relative_to(work)),\n                "suffix": spec["suffix"],\n                "state_column": spec["state_column"],\n                "selected_strain_column": spec["strain_column"],\n                "excluded_columns": spec["excluded_columns"],\n            }\n            for spec in export_specs\n        ],\n        "inputs": [\n            {\n                "path": str(path.relative_to(work)),\n                "sha256": file_hash(path),\n                "rows": len(read_csv(path)[1]),\n            }\n            for path in [master_path, map_path] + [spec["path"] for spec in export_specs]\n        ],\n        "output": {\n            "path": str(target.relative_to(work)),\n            "rows": len(output_rows),\n            "columns": len(output_columns),\n            "sha256": output_hash,\n        },\n    }\n    atomic_json(metrics / "merge_report.json", report)\n    (metrics / "merge_failure.json").unlink(missing_ok=True)\n    return report\n\n\ndef main() -> None:\n    work = Path(__file__).resolve().parent\n    try:\n        report = merge(work)\n    except Exception as exc:\n        metrics = work / "metrics"\n        metrics.mkdir(exist_ok=True)\n        atomic_json(metrics / "merge_failure.json", {\n            "status": "FAIL",\n            "build": BUILD,\n            "error_type": type(exc).__name__,\n            "error": str(exc),\n        })\n        raise\n    print(\n        f"[PASS] strain_time.csv: {report[\'output\'][\'rows\']} rows, "\n        f"{report[\'output\'][\'columns\']} columns"\n    )\n    for name in report["dynamic_strain_columns"]:\n        print(f"  {name}")\n\n\nif __name__ == "__main__":\n    try:\n        main()\n    except Exception as exc:\n        print("\\n" + "=" * 72)\n        print(f"FATAL MERGE ERROR: {type(exc).__name__}: {exc}")\n        print("=" * 72)\n        input("Press ENTER to close...")\n        raise\n'


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_verified_text(path: Path, text: str) -> str:
    encoded = text.encode("utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(encoded)
    if temporary.read_bytes() != encoded:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Generated file verification failed: {path.name}")
    os.replace(temporary, path)
    if path.read_bytes() != encoded:
        raise RuntimeError(f"Final generated file verification failed: {path.name}")
    return sha256_bytes(encoded)


def generate_suite_files(output_dir: Path) -> dict:
    """Generate current suite children and keep machine-only artefacts in metrics."""
    metrics_dir = output_dir / "metrics"
    results_dir = output_dir / "results"
    metrics_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    (results_dir / "para_exports").mkdir(exist_ok=True)
    (results_dir / "final_products").mkdir(exist_ok=True)

    imgprep_path = output_dir / "imgprep.py"
    imgprep_hash = write_verified_text(imgprep_path, IMG_PREP_SOURCE)
    imgprep_pyc = metrics_dir / "imgprep.pyc"
    py_compile.compile(str(imgprep_path), cfile=str(imgprep_pyc), doraise=True)

    monitor_path = output_dir / "monitor.py"
    monitor_hash = write_verified_text(monitor_path, MONITOR_SOURCE)
    monitor_pyc = metrics_dir / "monitor.pyc"
    py_compile.compile(str(monitor_path), cfile=str(monitor_pyc), doraise=True)

    rundice_path = output_dir / "rundice.py"
    rundice_hash = write_verified_text(rundice_path, RUNDICE_SOURCE)
    rundice_pyc = metrics_dir / "rundice.pyc"
    py_compile.compile(str(rundice_path), cfile=str(rundice_pyc), doraise=True)

    merge_path = output_dir / "merge.py"
    merge_hash = write_verified_text(merge_path, MERGE_SOURCE)
    merge_pyc = metrics_dir / "merge.pyc"
    py_compile.compile(str(merge_path), cfile=str(merge_pyc), doraise=True)

    suite_path = Path(__file__).resolve()
    suite_hash = sha256_bytes(suite_path.read_bytes())
    manifest = {
        "suite_name": SUITE_NAME,
        "suite_version": SUITE_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "layout_policy": {
            "metrics": "machine-readable configuration, ledgers, audits, manifests and bytecode",
            "results": "human-facing derived outputs",
            "results/para_exports": "operator-exported ParaView CSV sources",
            "results/final_products": "validated graphing-ready merged CSVs",
            "home": "stabilised TIFF sequence and operator-run scripts",
            "original_images": "unaltered acquired TIFF masters after imgprep promotion",
        },
        "files": {
            suite_path.name: {"role": "camera setup and acquisition", "sha256": suite_hash},
            "imgprep.py": {"role": "TIFF validation, integer stabilisation, image range and ROI", "sha256": imgprep_hash},
            "monitor.py": {"role": "low-priority read-only coarse strain monitor", "sha256": monitor_hash},
            "rundice.py": {"role": "DICe TIFF staging and execution", "sha256": rundice_hash},
            "merge.py": {"role": "temporal merge of ParaView strain exports and acquisition metadata", "sha256": merge_hash},
            "metrics/imgprep.pyc": {"role": "generated bytecode integrity check"},
            "metrics/monitor.pyc": {"role": "generated bytecode integrity check"},
            "metrics/rundice.pyc": {"role": "generated bytecode integrity check"},
            "metrics/merge.pyc": {"role": "generated bytecode integrity check"},
        },
    }
    manifest_path = metrics_dir / "suite_manifest.json"
    manifest_hash = write_verified_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    print(f"[PASS] Generated and compiled imgprep.py | SHA-256 {imgprep_hash}")
    print(f"[PASS] Generated and compiled monitor.py | SHA-256 {monitor_hash}")
    print(f"[PASS] Generated and compiled rundice.py | SHA-256 {rundice_hash}")
    print(f"[PASS] Generated and compiled merge.py | SHA-256 {merge_hash}")
    print(f"[PASS] Suite manifest written in metrics | SHA-256 {manifest_hash}")
    return manifest


def camera_text(cam, method_name: str) -> str:
    try:
        return str(getattr(cam, method_name)())
    except Exception:
        return "N/A"


def feature(cam, name: str):
    return cam.get_feature_by_name(name)


def is_readable(f) -> bool:
    try:
        return bool(f.is_readable())
    except Exception:
        return True


def is_writeable(f) -> bool:
    try:
        return bool(f.is_writeable())
    except Exception:
        return True


def read_feature(cam, name: str, default=None):
    try:
        f = feature(cam, name)
        if not is_readable(f):
            return default
        return f.get()
    except Exception:
        return default


def enum_symbol(value):
    """Extract a stable symbolic value from VmbPy EnumEntry objects."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    for attribute in ("get_name", "name"):
        try:
            member = getattr(value, attribute)
            return member() if callable(member) else member
        except Exception:
            pass
    return str(value)


def values_match(actual, requested) -> bool:
    actual = enum_symbol(actual)
    if isinstance(requested, str):
        return str(actual).strip().lower() == requested.strip().lower()
    try:
        return actual == requested or float(actual) == float(requested)
    except (TypeError, ValueError):
        return False


def set_required(cam, name: str, value):
    """Set a required feature or accept a locked feature already at target."""
    f = feature(cam, name)
    current = f.get() if is_readable(f) else None
    if not is_writeable(f):
        if current is not None and values_match(current, value):
            print(f"[LOCKED-OK] {name}: current={enum_symbol(current)!r}")
            return current
        raise RuntimeError(
            f"Required camera feature is locked with the wrong value: {name}; "
            f"required={value!r}; current={enum_symbol(current)!r}. "
            "Close Vimba Viewer and any other camera client, reconnect the camera, and retry."
        )
    f.set(value)
    actual = f.get()
    if not values_match(actual, value):
        raise RuntimeError(
            f"Required camera feature read-back mismatch: {name}; "
            f"required={value!r}; actual={enum_symbol(actual)!r}"
        )
    print(f"[SET] {name}: requested={value!r}, read-back={enum_symbol(actual)!r}")
    return actual


def set_optional(cam, name: str, value, report: dict):
    try:
        f = feature(cam, name)
        if not is_writeable(f):
            report[name] = {"status": "not_writeable", "value": plain_value(read_feature(cam, name))}
            return
        f.set(value)
        report[name] = {"status": "set", "value": plain_value(f.get())}
        print(f"[SET] {name}: requested={value!r}, read-back={report[name]['value']!r}")
    except Exception as exc:
        report[name] = {"status": "unsupported_or_rejected", "error": str(exc)}
        print(f"[INFO] Optional feature {name} not applied: {exc}")


def numeric_range(cam, name: str, fallback_min: float, fallback_max: float):
    f = feature(cam, name)
    try:
        lo, hi = f.get_range()
        return float(lo), float(hi)
    except Exception:
        return fallback_min, fallback_max


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def plain_value(value):
    """Convert VmbPy feature values and other objects to JSON-safe values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_value(v) for v in value]
    # EnumEntry objects stringify to their symbolic name in VmbPy.
    return str(value)


def choose_camera(vmb):
    cams = list(vmb.get_all_cameras())
    if not cams:
        raise RuntimeError("No Allied Vision camera was found. Check USB connection and Vimba X drivers.")
    rows = [{
        "camera": cam,
        "name": camera_text(cam, "get_name"),
        "model": camera_text(cam, "get_model"),
        "serial": camera_text(cam, "get_serial"),
        "id": camera_text(cam, "get_id"),
    } for cam in cams]
    print("Detected camera(s):")
    for row in rows:
        print(f"  model={row['model']} | name={row['name']} | serial={row['serial']} | id={row['id']}")
    matches = [row for row in rows
               if row["model"].strip().casefold() == EXPECTED_CAMERA_MODEL.casefold()]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one {EXPECTED_CAMERA_MODEL!r}; matching count={len(matches)}; "
            f"detected models={[row['model'] for row in rows]}."
        )
    print(f"[PASS] Camera model verified: {matches[0]['model']} (serial observed only: {matches[0]['serial']})")
    return matches[0]["camera"]


def get_frame(cam):
    try:
        return cam.get_frame(timeout_ms=FRAME_TIMEOUT_MS)
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}".lower()
        if "timeout" in text or "timed out" in text:
            return None
        raise


def frame_to_mono12(frame) -> np.ndarray:
    # Mono12 is not an OpenCV-compatible VmbPy pixel format. Read the native
    # frame buffer as a NumPy array instead, preserving the uint16 container
    # and all 12 effective sensor bits.
    image = frame.as_numpy_ndarray()
    if image is None:
        raise RuntimeError("VmbPy returned no NumPy image.")
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    if image.ndim != 2:
        raise RuntimeError(f"Expected one-channel Mono12 data, received shape {image.shape}.")
    if image.dtype != np.uint16:
        raise RuntimeError(f"Expected Mono12 in a uint16 container, received {image.dtype}.")
    if image.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH):
        raise RuntimeError(
            f"Expected {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}; received {image.shape[1]}x{image.shape[0]}."
        )
    maximum = int(image.max())
    if maximum > EXPECTED_EFFECTIVE_MAX:
        raise RuntimeError(
            f"Mono12 values exceeded {EXPECTED_EFFECTIVE_MAX}: observed maximum {maximum}. "
            "Inspect the SDK's bit alignment before proceeding."
        )
    return image.copy()


class PreviewView:
    """Single-window fitted overview and native 1:1 focus state."""

    DISPLAY_WIDTH = 1200
    DISPLAY_HEIGHT = 800
    PAN_STEP = 50

    def __init__(self):
        self.true_scale = False
        # The first 1:1 view starts at the exact sensor-frame centre.
        self.native_x = EXPECTED_WIDTH // 2
        self.native_y = EXPECTED_HEIGHT // 2
        self.fit_scale = 1.0
        self.crop_x0 = 0
        self.crop_y0 = 0


    def toggle_zoom(self):
        self.true_scale = not self.true_scale
        mode = "1:1 true-scale focus" if self.true_scale else "fitted overview"
        print(f"[VIEW] Switched to {mode} in the main window.")

    def pan(self, dx, dy):
        self.native_x = int(np.clip(self.native_x + dx, 0, EXPECTED_WIDTH - 1))
        self.native_y = int(np.clip(self.native_y + dy, 0, EXPECTED_HEIGHT - 1))


def make_preview(raw: np.ndarray, clipped_fraction: float, view: PreviewView) -> np.ndarray:
    """Create either the fitted overview or an unscaled native-pixel crop."""
    preview8 = np.right_shift(raw, 4).astype(np.uint8)
    colour = cv2.cvtColor(preview8, cv2.COLOR_GRAY2BGR)
    if SHOW_SATURATION_OVERLAY:
        colour[raw >= SATURATION_THRESHOLD] = (0, 0, 255)

    if view.true_scale:
        crop_w = min(view.DISPLAY_WIDTH, colour.shape[1])
        crop_h = min(view.DISPLAY_HEIGHT, colour.shape[0])
        x0 = int(np.clip(view.native_x - crop_w // 2, 0, colour.shape[1] - crop_w))
        y0 = int(np.clip(view.native_y - crop_h // 2, 0, colour.shape[0] - crop_h))
        view.crop_x0, view.crop_y0 = x0, y0
        # No resize and no interpolation: 1 sensor pixel = 1 displayed image pixel.
        shown = colour[y0:y0 + crop_h, x0:x0 + crop_w].copy()
        mode = f"TRUE 1:1 | centre=({view.native_x}, {view.native_y})"
    else:
        scale = min(view.DISPLAY_WIDTH / colour.shape[1], view.DISPLAY_HEIGHT / colour.shape[0], 1.0)
        view.fit_scale = scale
        fitted = cv2.resize(
            colour,
            (round(colour.shape[1] * scale), round(colour.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        ) if scale < 1.0 else colour.copy()
        # Return the fitted image at its actual aspect ratio. Do not place it on
        # a fixed-width black canvas, which created the strip on the right.
        shown = fitted
        mode = "FIT VIEW"

    lines = [
        f"{mode} | Mono12 native; display conversion only",
        f"Clipped pixels: {100.0 * clipped_fraction:.6f}%",
        "Z: toggle fit/1:1 | Arrows: pan from centre | ENTER: accept | ESC: abort",
    ]
    y = 26
    for text in lines:
        cv2.putText(shown, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(shown, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return shown


def setup_preview(cam):
    exposure_feature = feature(cam, "ExposureTime")
    gain_feature = feature(cam, "Gain")
    cam_exp_lo, cam_exp_hi = numeric_range(cam, "ExposureTime", 26.0, 10_000_000.0)
    gain_lo, gain_hi = numeric_range(cam, "Gain", 0.0, 48.0)
    exp_lo = max(cam_exp_lo, EXPOSURE_SELECTION_MIN_US)
    exp_hi = min(cam_exp_hi, EXPOSURE_SELECTION_MAX_US)
    print(f"[CONTROL] Exposure selection is fixed to {exp_lo:.0f}..{exp_hi:.0f} us; default {DEFAULT_EXPOSURE_US:.0f} us.")
    if exp_hi <= exp_lo:
        raise RuntimeError("Invalid ExposureTime range reported by the camera.")

    initial_exp = clamp(DEFAULT_EXPOSURE_US, exp_lo, exp_hi)
    initial_gain = clamp(DEFAULT_GAIN_DB, gain_lo, gain_hi)
    exposure_feature.set(initial_exp)
    gain_feature.set(initial_gain)

    exp_span = max(1, int(round(exp_hi - exp_lo)))
    gain_span = max(0.01, gain_hi - gain_lo)

    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_AUTOSIZE)
    view = PreviewView()
    cv2.createTrackbar("Exposure us", PREVIEW_WINDOW, int(exp_lo), int(exp_hi), lambda _: None)
    cv2.createTrackbar("Gain", PREVIEW_WINDOW, 0, 1000, lambda _: None)
    cv2.setTrackbarMin("Exposure us", PREVIEW_WINDOW, int(exp_lo))
    cv2.setTrackbarPos("Exposure us", PREVIEW_WINDOW, int(round(initial_exp)))
    cv2.setTrackbarPos("Gain", PREVIEW_WINDOW, round(1000 * (initial_gain - gain_lo) / gain_span))

    applied_exp = None
    applied_gain = None
    accepted_frame = None

    print("\nLive setup controls:")
    print(f"  Exposure trackbar: {exp_lo:.0f} to {exp_hi:.0f} us")
    print("  Gain trackbar: camera-reported range")
    print("  Z: toggle fitted overview and 1:1 focus in the same window")
    print("  1:1 view starts at the image centre; arrow keys pan only")
    print("  ENTER: accept and lock settings")
    print("  ESC: abort")

    try:
        while True:
            exp_pos = cv2.getTrackbarPos("Exposure us", PREVIEW_WINDOW)
            gain_pos = cv2.getTrackbarPos("Gain", PREVIEW_WINDOW)
            requested_exp = float(exp_pos)
            requested_gain = gain_lo + gain_span * gain_pos / 1000.0

            if applied_exp is None or abs(requested_exp - applied_exp) >= 0.5:
                exposure_feature.set(requested_exp)
                applied_exp = float(exposure_feature.get())
            if applied_gain is None or abs(requested_gain - applied_gain) >= 0.001:
                gain_feature.set(requested_gain)
                applied_gain = float(gain_feature.get())

            frame = get_frame(cam)
            if frame is None:
                key = cv2.waitKeyEx(1)
                if key == 27:
                    raise KeyboardInterrupt("Setup cancelled by operator.")
                continue

            raw = frame_to_mono12(frame)
            clipped_fraction = float(np.count_nonzero(raw >= SATURATION_THRESHOLD)) / raw.size
            preview = make_preview(raw, clipped_fraction, view)
            status = f"Exposure {applied_exp / 1000.0:.3f} ms | Gain {applied_gain:.3f} dB"
            cv2.putText(preview, status, (12, preview.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(preview, status, (12, preview.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(PREVIEW_WINDOW, preview)

            key = cv2.waitKeyEx(1)
            if key in (ord("z"), ord("Z")):
                view.toggle_zoom()
                continue
            if view.true_scale and key in (2424832, 65361, 81):  # left arrow
                view.pan(-view.PAN_STEP, 0)
                continue
            if view.true_scale and key in (2555904, 65363, 83):  # right arrow
                view.pan(view.PAN_STEP, 0)
                continue
            if view.true_scale and key in (2490368, 65362, 82):  # up arrow
                view.pan(0, -view.PAN_STEP)
                continue
            if view.true_scale and key in (2621440, 65364, 84):  # down arrow
                view.pan(0, view.PAN_STEP)
                continue
            if key in (10, 13):
                accepted_frame = raw
                break
            if key == 27:
                raise KeyboardInterrupt("Setup cancelled by operator.")
    finally:
        cv2.destroyAllWindows()

    final_exp = float(exposure_feature.get())
    final_gain = float(gain_feature.get())
    if not (exp_lo - 1e-6 <= final_exp <= exp_hi + 1e-6):
        raise RuntimeError(f"Accepted exposure {final_exp} us is outside {exp_lo}..{exp_hi} us.")
    return accepted_frame, final_exp, final_gain


def stored_tiff_array(image: np.ndarray) -> np.ndarray:
    """Convert native Mono12 DN to the lossless viewer-friendly uint16 form."""
    if image.dtype != np.uint16 or image.ndim != 2:
        raise ValueError(f"TIFF writer requires 2D uint16 data, received {image.shape} {image.dtype}.")
    if int(image.max()) > EXPECTED_EFFECTIVE_MAX:
        raise ValueError("Image contains values outside the expected 12-bit range.")
    return np.left_shift(image, TIFF_LEFT_SHIFT_BITS).astype(np.uint16, copy=False)


def pixel_sha256(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def write_tiff_atomic(path: Path, image: np.ndarray) -> dict:
    """Write and publish a TIFF without waiting for disk read-back auditing."""
    stored = stored_tiff_array(image)
    expected_hash = pixel_sha256(stored)
    temporary = path.with_name(path.stem + ".writing.tif")
    if not cv2.imwrite(str(temporary), stored):
        raise OSError(f"cv2.imwrite returned False for {temporary}")
    size_bytes = temporary.stat().st_size
    if size_bytes <= 0:
        temporary.unlink(missing_ok=True)
        raise OSError(f"TIFF writer produced an empty file: {temporary}")
    os.replace(temporary, path)
    return {
        "path": path,
        "expected_sha256": expected_hash,
        "expected_shape": tuple(stored.shape),
        "expected_dtype": str(stored.dtype),
        "size_bytes": size_bytes,
    }


def audit_tiff(job: dict) -> dict:
    """Reopen a published TIFF and verify representation, hash, and reversibility."""
    path = job["path"]
    reopened = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if reopened is None:
        raise OSError(f"Could not reopen TIFF: {path}")
    observed_hash = pixel_sha256(reopened)
    if tuple(reopened.shape) != tuple(job["expected_shape"]):
        raise RuntimeError(f"TIFF shape changed: {path.name}: {reopened.shape}")
    if str(reopened.dtype) != job["expected_dtype"]:
        raise RuntimeError(f"TIFF dtype changed: {path.name}: {reopened.dtype}")
    if observed_hash != job["expected_sha256"]:
        raise RuntimeError(f"TIFF pixel hash mismatch: {path.name}")
    camera_dn = np.right_shift(reopened, TIFF_LEFT_SHIFT_BITS)
    if int(camera_dn.max()) > EXPECTED_EFFECTIVE_MAX:
        raise RuntimeError(f"TIFF is not reversibly encoded Mono12: {path.name}")
    return {
        "observed_sha256": observed_hash,
        "observed_shape": tuple(reopened.shape),
        "observed_dtype": str(reopened.dtype),
    }


def read_temperature(cam):
    for name in ("DeviceTemperature", "SensorTemperature", "MainboardTemperature", "Temperature"):
        value = read_feature(cam, name, None)
        if value is not None:
            try:
                return name, float(value)
            except (TypeError, ValueError):
                pass
    return "UNSUPPORTED", None


def append_csv(path: Path, row: dict):
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def apply_baseline(cam):
    report = {}
    set_optional(cam, "TriggerSelector", "FrameStart", report)
    set_optional(cam, "TriggerMode", "Off", report)
    trigger_value = enum_symbol(read_feature(cam, "TriggerMode", None))
    print(f"[CHECK] TriggerMode read-back: {trigger_value!r}")
    set_required(cam, "PixelFormat", PIXEL_FORMAT)

    # Set full sensor dimensions after offsets are reset where possible.
    for name, value in OPTIONAL_BASELINE.items():
        set_optional(cam, name, value, report)

    set_required(cam, "Width", EXPECTED_WIDTH)
    set_required(cam, "Height", EXPECTED_HEIGHT)

    pixel_format = str(read_feature(cam, "PixelFormat", ""))
    width = int(read_feature(cam, "Width", -1))
    height = int(read_feature(cam, "Height", -1))
    if pixel_format != PIXEL_FORMAT:
        raise RuntimeError(f"PixelFormat read-back is {pixel_format!r}, expected {PIXEL_FORMAT!r}.")
    if (width, height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
        raise RuntimeError(f"Active image is {width}x{height}, expected {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}.")
    return report


def active_preheat_and_hold(cam):
    print("\n" + "=" * 56)
    print("ACTIVE PREHEAT: 10 seconds")
    print("=" * 56)
    start = time.monotonic()
    target = start
    last_temp = start - TEMPERATURE_POLL_INTERVAL_S

    while time.monotonic() - start < PREHEAT_DURATION_S:
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        target += BACKGROUND_FRAME_INTERVAL_S
        frame = get_frame(cam)
        if frame is None:
            continue
        frame_to_mono12(frame)
        now = time.monotonic()
        if now - last_temp >= TEMPERATURE_POLL_INTERVAL_S:
            temp_name, temp = read_temperature(cam)
            print(f"Preheating | {temp_name}: {'N/A' if temp is None else f'{temp:.2f} deg C'}")
            last_temp = now

    print("[READY] 10-second active preheat complete.")
    ready = threading.Event()

    def wait_for_enter():
        input("\n>>> PRESS ENTER TO START TEST IMAGE CAPTURE <<<\n")
        ready.set()

    threading.Thread(target=wait_for_enter, daemon=True).start()
    print("Continuous acquisition is maintaining thermal conditioning.")
    target = time.monotonic()
    while not ready.is_set():
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        target += BACKGROUND_FRAME_INTERVAL_S
        frame = get_frame(cam)
        if frame is None:
            continue
        frame_to_mono12(frame)
        now = time.monotonic()
        if now - last_temp >= TEMPERATURE_POLL_INTERVAL_S:
            temp_name, temp = read_temperature(cam)
            print(f"Thermal hold | {temp_name}: {'N/A' if temp is None else f'{temp:.2f} deg C'}")
            last_temp = now


def write_acquisition_state(output_dir: Path, state: str, detail: str = "") -> None:
    path = output_dir / "metrics" / "acquisition_state.json"
    payload = {
        "state": state,
        "detail": detail,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def launch_monitor(output_dir: Path):
    """Launch the generated monitor independently; acquisition never depends on it."""
    monitor_path = output_dir / "monitor.py"
    if not monitor_path.is_file():
        print("[WARN] monitor.py is missing; acquisition will continue without monitoring.")
        return None
    kwargs = {
        "cwd": str(output_dir),
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    try:
        process = subprocess.Popen([sys.executable, str(monitor_path)], **kwargs)
        print(f"[PASS] monitor.py launched automatically (PID {process.pid}).")
        return process
    except Exception as exc:
        print(f"[WARN] monitor.py could not be launched: {type(exc).__name__}: {exc}")
        print("[WARN] Acquisition will continue normally without the monitor.")
        return None


def stop_monitor(output_dir: Path, process) -> None:
    """Publish acquisition completion without forcing the independent monitor closed."""
    write_acquisition_state(output_dir, "STOPPED", "Acquisition capture loop finished")
    if process is None:
        return
    if process.poll() is None:
        print("[PASS] Acquisition STOPPED state published; monitor remains open for final catch-up and operator review.")
    else:
        print(f"[INFO] monitor.py had already exited with return code {process.returncode}.")


def advance_save_schedule(elapsed_s: float, current_interval_s: float):
    """Return the next save interval and phase after one image is queued.

    Camera retrieval remains fixed at 10 fps. This function controls only which
    retrieved frames are retained as experiment TIFFs.
    """
    gradual_end_s = INITIAL_SAVE_DURATION_S + GRADUAL_GROWTH_DURATION_S
    if elapsed_s < INITIAL_SAVE_DURATION_S:
        return INITIAL_SAVE_INTERVAL_S, "10FPS_HOLD"
    if elapsed_s < gradual_end_s:
        return min(
            current_interval_s * GRADUAL_INTERVAL_MULTIPLIER,
            MAX_SAVE_INTERVAL_S,
        ), "1PCT_GROWTH"
    return min(
        current_interval_s * LONG_INTERVAL_MULTIPLIER,
        MAX_SAVE_INTERVAL_S,
    ), "10PCT_GROWTH_TO_20MIN"


def schedule_phase(elapsed_s: float, interval_s: float) -> str:
    if elapsed_s < INITIAL_SAVE_DURATION_S:
        return "10FPS_HOLD"
    if elapsed_s < INITIAL_SAVE_DURATION_S + GRADUAL_GROWTH_DURATION_S:
        return "1PCT_GROWTH"
    if interval_s < MAX_SAVE_INTERVAL_S:
        return "10PCT_GROWTH_TO_20MIN"
    return "20MIN_CAP"


def format_elapsed_clock(elapsed_s: float) -> str:
    """Format monotonic experiment time as fixed-width days and clock time."""
    elapsed_ms = max(0, int(round(elapsed_s * 1000.0)))
    days, remainder_ms = divmod(elapsed_ms, 86_400_000)
    hours, remainder_ms = divmod(remainder_ms, 3_600_000)
    minutes, remainder_ms = divmod(remainder_ms, 60_000)
    seconds, milliseconds = divmod(remainder_ms, 1000)
    return f"{days:03d}d {hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


class LiveFramePublisher:
    """Publish every retrieved camera frame through a bounded two-slot buffer."""
    def __init__(self, output_dir: Path):
        self.frame_shm = None
        self.control_shm = None
        self.frames = None
        self.control = None
        self.descriptor = output_dir / "metrics" / "live_frame.json"
        temporary = self.descriptor.with_suffix(".tmp.json")
        token = f"{os.getpid()}_{time.time_ns()}"
        try:
            frame_bytes = 2 * EXPECTED_HEIGHT * EXPECTED_WIDTH * np.dtype(np.uint16).itemsize
            self.frame_shm = shared_memory.SharedMemory(
                name=f"aqsuite_frame_{token}", create=True, size=frame_bytes
            )
            self.control_shm = shared_memory.SharedMemory(
                name=f"aqsuite_control_{token}", create=True,
                size=5 * np.dtype(np.uint64).itemsize,
            )
            self.frames = np.ndarray(
                (2, EXPECTED_HEIGHT, EXPECTED_WIDTH), dtype=np.uint16,
                buffer=self.frame_shm.buf,
            )
            self.control = np.ndarray((5,), dtype=np.uint64, buffer=self.control_shm.buf)
            self.frames.fill(0)
            self.control.fill(0)
            self.sequence = 0
            self.frame_number = 0
            self.active_slot = 0
            payload = {
                "schema_version": 2,
                "frame_shm": self.frame_shm.name,
                "control_shm": self.control_shm.name,
                "shape_yx": [EXPECTED_HEIGHT, EXPECTED_WIDTH],
                "slots": 2,
                "dtype": "uint16",
                "encoding": "native Mono12 camera DN",
                "retrieval_interval_s": BACKGROUND_FRAME_INTERVAL_S,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, self.descriptor)
        except Exception:
            temporary.unlink(missing_ok=True)
            self.close()
            raise

    def publish(self, raw: np.ndarray, capture_ns: int) -> None:
        # Write only to the inactive slot. Publish metadata and slot last.
        target_slot = 1 - self.active_slot
        self.frames[target_slot, ...] = raw
        self.frame_number += 1
        self.sequence += 1
        self.control[1] = np.uint64(capture_ns)
        self.control[2] = np.uint64(self.frame_number)
        self.control[3] = np.uint64(target_slot)
        self.control[4] = np.uint64(1)
        self.control[0] = np.uint64(self.sequence)
        self.active_slot = target_slot

    def close(self) -> None:
        try:
            if self.control is not None:
                self.control[4] = np.uint64(0)
        except Exception:
            pass
        self.frames = None
        self.control = None
        for attribute in ("frame_shm", "control_shm"):
            shm = getattr(self, attribute, None)
            if shm is None:
                continue
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass
            setattr(self, attribute, None)
        try:
            self.descriptor.unlink(missing_ok=True)
        except Exception:
            pass

def capture_test(cam, output_dir: Path, exposure_us: float, gain_db: float):
    metrics_dir = output_dir / "metrics"
    log_path = metrics_dir / "master_log.csv"

    # Exposure and gain are locked after setup_preview(). Cache their ledger
    # representations so acquisition never re-queries these static camera features.
    cached_exposure_time_us = f"{float(exposure_us):.3f}"
    cached_gain_db = f"{float(gain_db):.6f}"
    write_log_path = metrics_dir / "write_log.csv"
    audit_log_path = metrics_dir / "audit_log.csv"
    pressure_log_path = metrics_dir / "queue_pressure_log.csv"
    integrity_path = metrics_dir / "acquisition_integrity.json"

    write_acquisition_state(output_dir, "RUNNING", "Image acquisition started")
    live_publisher = None
    try:
        live_publisher = LiveFramePublisher(output_dir)
    except Exception as exc:
        print(
            f"[WARN] Live-frame publisher unavailable: "
            f"{type(exc).__name__}: {exc}"
        )
        print("[WARN] Acquisition will continue without live monitor images.")
    monitor_process = launch_monitor(output_dir)

    write_queue = queue.Queue(maxsize=WRITE_QUEUE_CAPACITY)
    audit_queue = queue.Queue(maxsize=AUDIT_QUEUE_CAPACITY)
    write_failures = []
    audit_failures = []
    counters = {
        "queued": 0, "written": 0, "verified": 0,
        "maximum_write_queue_depth": 0,
        "maximum_audit_queue_depth": 0,
        "audit_pause_count": 0,
        "audit_pause_time_s": 0.0,
        "queue_pressure_warnings": 0,
        "maximum_estimated_write_queue_mib": 0.0,
    }
    stop_requested = threading.Event()
    writes_complete = threading.Event()

    def writer():
        while True:
            item = write_queue.get()
            try:
                if item is None:
                    return
                image_number_for_job, path, image = item
                started = time.monotonic()
                job = write_tiff_atomic(path, image)
                job["image_number"] = image_number_for_job
                job["write_duration_s"] = time.monotonic() - started
                append_csv(write_log_path, {
                    "Image_Number": image_number_for_job,
                    "Filename": path.name,
                    "Write_Status": "WRITTEN",
                    "Write_Duration_s": f"{job['write_duration_s']:.6f}",
                    "Size_Bytes": job["size_bytes"],
                    "Expected_SHA256": job["expected_sha256"],
                })
                counters["written"] += 1
                audit_queue.put_nowait(job)
                counters["maximum_audit_queue_depth"] = max(
                    counters["maximum_audit_queue_depth"], audit_queue.qsize()
                )
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                write_failures.append(message)
                if item is not None:
                    image_number_for_job, path, _ = item
                    append_csv(write_log_path, {
                        "Image_Number": image_number_for_job,
                        "Filename": path.name,
                        "Write_Status": "FAILED",
                        "Write_Duration_s": "",
                        "Size_Bytes": "",
                        "Expected_SHA256": "",
                    })
            finally:
                write_queue.task_done()

    def auditor():
        paused = False
        pause_started = None
        while True:
            job = audit_queue.get()
            try:
                if job is None:
                    return
                while not writes_complete.is_set():
                    depth = write_queue.qsize()
                    if not paused and depth >= AUDIT_PAUSE_WRITE_QUEUE_DEPTH:
                        paused = True
                        pause_started = time.monotonic()
                        counters["audit_pause_count"] += 1
                        print(f"[AUDIT] Paused at write_q={depth}; writer priority active.")
                    if paused and depth <= AUDIT_RESUME_WRITE_QUEUE_DEPTH:
                        paused = False
                        counters["audit_pause_time_s"] += time.monotonic() - pause_started
                        pause_started = None
                        print(f"[AUDIT] Resumed at write_q={depth}.")
                    if not paused:
                        break
                    time.sleep(AUDIT_PRESSURE_SLEEP_S)
                if paused and pause_started is not None:
                    counters["audit_pause_time_s"] += time.monotonic() - pause_started
                    paused = False
                    pause_started = None
                started = time.monotonic()
                result = audit_tiff(job)
                counters["verified"] += 1
                append_csv(audit_log_path, {
                    "Image_Number": job["image_number"], "Filename": job["path"].name,
                    "Audit_Status": "VERIFIED",
                    "Audit_Duration_s": f"{time.monotonic()-started:.6f}",
                    "Expected_SHA256": job["expected_sha256"],
                    "Observed_SHA256": result["observed_sha256"], "Audit_Error": ""})
            except Exception as exc:
                message=f"{type(exc).__name__}: {exc}"
                audit_failures.append(message)
                if job is not None:
                    append_csv(audit_log_path, {
                        "Image_Number": job.get("image_number", ""),
                        "Filename": job.get("path", Path("unknown")).name,
                        "Audit_Status": "FAILED", "Audit_Duration_s": "",
                        "Expected_SHA256": job.get("expected_sha256", ""),
                        "Observed_SHA256": "", "Audit_Error": message})
            finally:
                audit_queue.task_done()

    def request_stop(signum, frame):
        if not stop_requested.is_set():
            print("\n[STOP] Ctrl+C received. Finishing queued TIFF writes and audits...")
        stop_requested.set()

    writer_worker = threading.Thread(target=writer, name="TIFFWriter", daemon=True)
    audit_worker = threading.Thread(target=auditor, name="TIFFAuditor", daemon=True)
    writer_worker.start()
    audit_worker.start()

    previous_sigint_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, request_stop)

    print("\nAQSUITE CAPTURE STARTED. Press Ctrl+C once to stop cleanly.")
    print(
        f"Asynchronous integrity pipeline: write queue={WRITE_QUEUE_CAPACITY}, "
        f"audit queue={AUDIT_QUEUE_CAPACITY}."
    )
    start = time.monotonic()
    target_frame = start
    next_save = 0.0
    save_interval_s = INITIAL_SAVE_INTERVAL_S
    image_number = 0
    last_temp_read = start - TEMPERATURE_POLL_INTERVAL_S
    temp_name, temperature = "UNSUPPORTED", None
    capture_error = None
    last_queue_warning_time = start - QUEUE_WARNING_REPEAT_S

    try:
        while not stop_requested.is_set():
            delay = target_frame - time.monotonic()
            if delay > 0 and stop_requested.wait(delay):
                break
            target_frame += BACKGROUND_FRAME_INTERVAL_S
            if stop_requested.is_set():
                break
            try:
                frame = get_frame(cam)
            except Exception as exc:
                if stop_requested.is_set():
                    print(f"[INFO] Camera operation ended during requested shutdown: {type(exc).__name__}: {exc}")
                    break
                raise
            if frame is None:
                continue
            retrieved = time.monotonic()
            elapsed = retrieved - start
            raw = frame_to_mono12(frame)
            if live_publisher is not None:
                try:
                    live_publisher.publish(raw, time.monotonic_ns())
                except Exception as exc:
                    print(
                        f"[WARN] Live-frame publication disabled: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    try:
                        live_publisher.close()
                    except Exception:
                        pass
                    live_publisher = None
            if retrieved - last_temp_read >= TEMPERATURE_POLL_INTERVAL_S:
                temp_name, temperature = read_temperature(cam)
                last_temp_read = retrieved

            if elapsed >= next_save:
                filename = f"image_{image_number:05d}.tif"
                path = output_dir / filename
                write_queue.put_nowait((image_number, path, raw))
                write_depth = write_queue.qsize()
                estimated_queue_mib = write_depth * raw.nbytes / (1024.0 * 1024.0)
                counters["maximum_estimated_write_queue_mib"] = max(
                    counters["maximum_estimated_write_queue_mib"], estimated_queue_mib
                )
                if (write_depth >= QUEUE_DEPTH_WARNING and
                        retrieved - last_queue_warning_time >= QUEUE_WARNING_REPEAT_S):
                    counters["queue_pressure_warnings"] += 1
                    last_queue_warning_time = retrieved
                    append_csv(pressure_log_path, {
                        "Elapsed_Time_s": f"{elapsed:.9f}",
                        "Write_Queue_Depth": write_depth,
                        "Estimated_Queued_Image_MiB": f"{estimated_queue_mib:.3f}",
                        "Audit_Queue_Depth": audit_queue.qsize(),
                    })
                    print(f"[QUEUE WARNING] write_q={write_depth} (~{estimated_queue_mib:.1f} MiB); acquisition continues.")

                counters["queued"] += 1
                counters["maximum_write_queue_depth"] = max(
                    counters["maximum_write_queue_depth"], write_queue.qsize()
                )
                row = {
                    "Image_Number": image_number,
                    "Filename": filename,
                    "True_Elapsed_Time_s": f"{elapsed:.6f}",
                    "Exposure_Time_us": cached_exposure_time_us,
                    "Gain_dB": cached_gain_db,
                    "Temperature_Feature": temp_name,
                    "Temperature_C": "" if temperature is None else f"{temperature:.3f}",
                    "Min_DN": int(raw.min()),
                    "Max_DN": int(raw.max()),
                    "Clipped_Fraction": f"{np.count_nonzero(raw >= SATURATION_THRESHOLD) / raw.size:.9f}",
                    "Schedule_Phase": schedule_phase(elapsed, save_interval_s),
                    "Save_Interval_s": f"{save_interval_s:.9f}",
                    "Scheduled_Target_Time_s": f"{next_save:.9f}",
                    "Write_Status_At_Ledger": "QUEUED",
                    "Audit_Status_At_Ledger": "PENDING",
                }
                append_csv(log_path, row)
                display_write_depth = write_queue.qsize()
                display_audit_depth = audit_queue.qsize()
                display_queue_mib = display_write_depth * raw.nbytes / (1024.0 * 1024.0)
                display_temperature = "N/A" if temperature is None else f"{temperature:.1f} C"
                print(
                    f"Queued: {filename} | Elapsed: {format_elapsed_clock(elapsed)} | "
                    f"Target int.: {save_interval_s:.3f} s | Phase: {row['Schedule_Phase']} | "
                    f"Temp.: {display_temperature} | "
                    f"WQ: {display_write_depth} (~{display_queue_mib:.1f} MiB) | "
                    f"AQ: {display_audit_depth} | "
                    f"PIPE: {counters['queued']}Q / {counters['written']}W / {counters['verified']}A"
                )
                image_number += 1
                previous_target = next_save
                save_interval_s, _ = advance_save_schedule(elapsed, save_interval_s)
                next_save = previous_target + save_interval_s
                if next_save <= elapsed:
                    next_save = elapsed + save_interval_s
    except Exception as exc:
        capture_error = exc
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)

        # Drain the full-image write queue first. The writer then places one
        # lightweight hash job per successfully published TIFF on the audit queue.
        write_queue.put(None)
        writer_worker.join()
        writes_complete.set()
        audit_queue.put(None)
        audit_worker.join()
        stop_monitor(output_dir, monitor_process)
        if live_publisher is not None:
            try:
                live_publisher.close()
            except Exception as exc:
                print(f"[WARN] Live-frame publisher cleanup failed: {type(exc).__name__}: {exc}")

        tif_count = len(list(output_dir.glob("image_*.tif")))
        integrity = {
            "queued_images": counters["queued"],
            "written_images": counters["written"],
            "verified_images": counters["verified"],
            "published_tiff_count": tif_count,
            "failed_writes": len(write_failures),
            "failed_audits": len(audit_failures),
            "maximum_write_queue_depth": counters["maximum_write_queue_depth"],
            "maximum_audit_queue_depth": counters["maximum_audit_queue_depth"],
            "write_queue_capacity": WRITE_QUEUE_CAPACITY,
            "audit_queue_capacity": AUDIT_QUEUE_CAPACITY,
            "audit_pause_write_queue_depth": AUDIT_PAUSE_WRITE_QUEUE_DEPTH,
            "audit_resume_write_queue_depth": AUDIT_RESUME_WRITE_QUEUE_DEPTH,
            "audit_pause_count": counters["audit_pause_count"],
            "audit_pause_time_s": counters["audit_pause_time_s"],
            "queue_pressure_warnings": counters["queue_pressure_warnings"],
            "maximum_estimated_write_queue_mib": counters["maximum_estimated_write_queue_mib"],
            "write_queue_unbounded": True,
            "audit_queue_unbounded": True,
            "retention_schedule_status": "COMPLETE",
            "integrity_status": "PASS" if (
                not write_failures and not audit_failures and
                counters["queued"] == counters["written"] == counters["verified"] == tif_count
            ) else "FAIL",
        }
        temporary_integrity = integrity_path.with_suffix(".tmp.json")
        temporary_integrity.write_text(json.dumps(integrity, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary_integrity, integrity_path)

        if write_failures:
            print("[FAIL] TIFF writer error(s):")
            for failure in write_failures[:20]:
                print("  " + failure)
        if audit_failures:
            print("[FAIL] TIFF audit error(s):")
            for failure in audit_failures[:20]:
                print("  " + failure)
        if integrity["integrity_status"] != "PASS" and capture_error is None:
            capture_error = RuntimeError(
                "Acquisition integrity failed. See metrics/acquisition_integrity.json, "
                "write_log.csv, and audit_log.csv."
            )

        if capture_error is None:
            print(
                f"[PASS] Clean stop. Queued={counters['queued']}, written={counters['written']}, "
                f"verified={counters['verified']}, TIFFs={tif_count}."
            )
            print(
                f"Queue peaks: write={counters['maximum_write_queue_depth']}/"
                f"{WRITE_QUEUE_CAPACITY}, audit={counters['maximum_audit_queue_depth']}/"
                f"{AUDIT_QUEUE_CAPACITY}."
            )
            print(f"Master log: {log_path}")
            print(f"Integrity summary: {integrity_path}")
        else:
            print(f"[FAIL] Capture ended because of {type(capture_error).__name__}: {capture_error}")

    if capture_error is not None:
        raise capture_error


def main():
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path.home() / "AZ31DIC" / "DIC" / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Aqsuite experiment directory:\n{output_dir}")
    generate_suite_files(output_dir)

    with vmbpy.VmbSystem.get_instance() as vmb:
        cam_handle = choose_camera(vmb)
        with cam_handle as cam:
            print(f"\nConnected: {camera_text(cam, 'get_model')} | serial {camera_text(cam, 'get_serial')}")
            baseline_report = apply_baseline(cam)
            _accepted_frame, exposure_us, gain_db = setup_preview(cam)
            del _accepted_frame

            config = {
                "suite_name": SUITE_NAME,
                "suite_version": SUITE_VERSION,
                "timestamp": timestamp,
                "camera_name": camera_text(cam, "get_name"),
                "camera_model": camera_text(cam, "get_model"),
                "camera_serial": camera_text(cam, "get_serial"),
                "camera_id": camera_text(cam, "get_id"),
                "pixel_format": plain_value(read_feature(cam, "PixelFormat", "N/A")),
                "width_px": int(read_feature(cam, "Width", -1)),
                "height_px": int(read_feature(cam, "Height", -1)),
                "stored_format": "uint16 TIFF",
                "tiff_encoding": "Mono12 camera DN left-shifted by 4 bits",
                "tiff_stored_value_range": [0, 65520],
                "recover_camera_dn": "stored_uint16 >> 4",
                "effective_bit_depth": 12,
                "native_value_range": [0, EXPECTED_EFFECTIVE_MAX],
                "exposure_time_us": exposure_us,
                "gain_db": gain_db,
                "black_level": plain_value(read_feature(cam, "BlackLevel", None)),
                "preheat_duration_s": PREHEAT_DURATION_S,
                "background_camera_retrieval_interval_s": BACKGROUND_FRAME_INTERVAL_S,
                "background_camera_retrieval_fps": 1.0 / BACKGROUND_FRAME_INTERVAL_S,
                "save_schedule": {
                    "initial_interval_s": INITIAL_SAVE_INTERVAL_S,
                    "initial_duration_s": INITIAL_SAVE_DURATION_S,
                    "gradual_growth_duration_s": GRADUAL_GROWTH_DURATION_S,
                    "gradual_multiplier_per_saved_image": GRADUAL_INTERVAL_MULTIPLIER,
                    "long_multiplier_per_saved_image": LONG_INTERVAL_MULTIPLIER,
                    "maximum_interval_s": MAX_SAVE_INTERVAL_S
                },
                "optional_baseline": baseline_report,
            }
            (output_dir / "metrics" / "acquisition_config.json").write_text(
                json.dumps(plain_value(config), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print("Settings locked and written to metrics/acquisition_config.json.")

            active_preheat_and_hold(cam)
            capture_test(cam, output_dir, exposure_us, gain_db)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt as exc:
        cv2.destroyAllWindows()
        print(f"\nCancelled: {exc}")
    except Exception as exc:
        cv2.destroyAllWindows()
        print("\n" + "=" * 60)
        print(f"FATAL ERROR: {type(exc).__name__}: {exc}")
        print("=" * 60)
        raise
    finally:
        input("Press ENTER to close...")
