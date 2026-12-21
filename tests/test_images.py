"""Offline integration check using two synthetic, full-size camera frames."""

import csv
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from k19_tools import unpack


def exercise(work):
    unpack(work)
    metrics = work / "metrics"
    metrics.mkdir()
    (metrics / "master_log.csv").write_text(
        "Image_Number,Filename,True_Elapsed_Time_s\n"
        "1,image_00001.tif,0\n2,image_00002.tif,300\n", encoding="utf-8"
    )
    # Move a bright, textured band down 6 rows and its right half 4 pixels right.
    # This tests tracking of two patches, not a physical deformation model.
    rng = np.random.default_rng(19)
    band = rng.integers(500, 3800, (420, 2064), dtype=np.uint16)
    band = cv2.GaussianBlur(band, (5, 5), 0.9)
    for index, shift in [(1, 0), (2, 6)]:
        raw = np.full((1544, 2064), 150, np.uint16)
        raw[540 + shift:960 + shift] = band
        if index == 2:
            raw[:, 1036:] = raw[:, 1032:-4].copy()
        if not cv2.imwrite(str(work / f"image_{index:05d}.tif"), raw << 4):
            raise OSError("Could not write synthetic TIFF")

    subprocess.run([sys.executable, str(work / "monitor.py"), "--replay"], check=True)
    ledger = next(metrics.glob("monitor/replay_*/coarse_strain.csv"))
    with ledger.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    prep = runpy.run_path(str(work / "imgprep.py"))
    files = prep["acquisition_files"](work)
    prep["validate_sequence"](work, files)
    prep["stabilise"](work, files, SimpleNamespace(
        restabilize=False, track_start=0.70, track_end=0.95,
        max_shift=300, margin=10, min_score=0.70, min_margin=0.005,
    ))
    cfg = {"reference_image_number": 1, "end_image_number": 2,
           "roi": {"left": 300, "right": 1750, "top": 620, "bottom": 880}}
    (metrics / "imgprep_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    main = runpy.run_path(str(work / "rundice.py"))["main"]
    main.__globals__["DRY_RUN"] = True
    main()
    return rows


class ImageTests(unittest.TestCase):
    def test_replay_stabilisation_and_dice_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "run"
            rows = exercise(work)
            self.assertEqual([r["Tracking_Status"] for r in rows], ["REFERENCE", "VALID"])
            self.assertAlmostEqual(float(rows[1]["Engineering_Strain"]), 4 / 860, delta=0.0001)
            with (work / "metrics/stabilisation_log.csv").open(encoding="utf-8") as handle:
                log = list(csv.DictReader(handle))
            self.assertEqual(log[1]["applied_correction_y_px"], "-6")
            self.assertEqual(log[1]["copied_pixels_exact"], "True")
            self.assertTrue((work / "dice/input.xml").is_file())
            self.assertEqual((work / "image_00002.tif").read_bytes(),
                             (work / "dice_images/image_00001.tif").read_bytes())
