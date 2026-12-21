# Lab guide · RunCam K19

[Project overview](../README.md) · [Contributing](../CONTRIBUTING.md)

This guide follows build `2026-12-17-v30-k19-live-monitor-r14`. Start with a short trial and check your camera, storage and analysis settings before committing to a long experiment.

## 1. Set up the workstation

For capture, connect exactly one matching **Allied Vision Alvium 1800 U-319m**. The script checks the reported model, 2064 × 1544 frame size and Mono12 pixel format. Install [Vimba X and the appropriate camera drivers](https://github.com/alliedvision/VmbPy#installation). Check that the camera is visible in the vendor viewer and close the viewer before capture.

In PowerShell, open the extracted source folder. Use Python 3.10 or newer and the VmbPy wheel supplied with your SDK. Replace the example path with the actual wheel path.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install "C:\path\to\vmbpy.whl"
python -c "import cv2, numpy, vmbpy"
python runcam_mgnk19.py
```

Use desktop OpenCV for the preview and region selection. The offline tests can also use headless OpenCV. The K19 release checks used Python 3.14.4, NumPy 2.4.4, OpenCV 4.13.0 and VmbPy 1.2.1 on Windows. They covered offline processing and imports. Verify live operation on your own equipment.

## 2. Capture and monitor

1. Note the new folder printed in the terminal, under `~/AZ31DIC/DIC/<timestamp>/`. All remaining commands in this guide run **inside that experiment folder**, with the same environment active.
2. Adjust exposure and gain. Press **Z** for 1:1 focus and use arrow keys to pan. **Enter** locks settings and **Esc** cancels setup.
3. After the ten-second preheat, press **Enter** in the terminal to start saving. During the hold, the camera continues acquiring.
4. Watch for write-queue warnings. Queues are unbounded. A single 2064 × 1544 frame occupies about 6.1 MiB before compression, and a slow disk can cause memory use to grow.
5. Press **Ctrl+C once** in the acquisition terminal to stop. Let pending writes and audits finish. Inspect `metrics/acquisition_integrity.json`, `write_log.csv` and `audit_log.csv` in the metrics folder before analysis.

K19 targets a 50 ms camera retrieval interval. It initially saves every 0.1 s for 60 s, then increases the save interval by 1% per saved frame for 20 minutes and by 10% thereafter, up to 20 minutes between saves. Use `True_Elapsed_Time_s` from `metrics/master_log.csv` for analysis. The temperature column comes from the camera.

The automatic monitor tracks two textured patches and estimates engineering strain from the change in their horizontal separation. Its five-minute samples appear in `metrics/monitor/coarse_strain.csv`. Check tracking status and failure reasons. Closing the monitor leaves acquisition running. To replay the original TIFFs without a window, run `python monitor.py --replay` **before** image preparation. Replay writes its own subfolder under `metrics/monitor/`.

## 3. Prepare the images

Back up the run first. The TIFF files store each 12-bit camera value shifted left by four bits. Recover the original digital number with `stored_uint16 >> 4`.

```sh
python imgprep.py
```

Preparation estimates vertical drift and copies whole rows without interpolation. It moves originals to `original_images/` and places stabilised copies in the run folder. Review `metrics/stabilisation_log.csv` for low confidence, correction size and valid rows. Keep the region of interest (ROI) clear of zero-filled borders.

Use the arrows to browse, **F** for the reference frame and **E** for the end. Press **Enter** to review and proceed. Select the top, bottom, left or right boundary with **T**, **B**, **L** or **R**. Adjust with the arrows, then review and save with **Enter**. Inspect `results/reference_roi.png` and `metrics/imgprep_config.json`. Use `python imgprep.py --roi-only` to revisit a completed selection.

## 4. Stage and solve with DICe

> [!WARNING]
> Work on a copy when repeating an analysis. With the default `REBUILD_DICE_FILES = True`, staging removes and rebuilds `dice/`, `dice_images/` and `results/dice/`. This also happens during a dry run.

Review the user settings at the top of the generated `rundice.py`. Defaults include 81 px subsets, 19 px steps, a five-subset strain window, 16 MPI processes and 16-bit TIFF input. Check these choices against your specimen and resources.

- **To check inputs only**, set `DRY_RUN = True` in the generated script. Run `python rundice.py` and inspect `dice/input.xml`, `dice/params.xml`, `dice/subset.txt`, `dice/image_map.csv` and `dice/dice_run.txt`.
- **To solve**, supply a trusted Docker image containing [DICe v2.0](https://github.com/dicengine/dice) with MPI support. K19 expects `mpiexec` with Open MPI flags and `dice` on the container PATH. The default `dice-mpi:v2.0` is a local tag. This repository provides neither a container nor a build recipe. Set `DOCKER_IMAGE` to your compatible image and set `NUM_CORES` appropriately. The run folder mounts read/write at `/data`.
- Start Docker, set `DRY_RUN = False` and run `python rundice.py`. Check `dice/stdout.log`, `dice/stderr.log` and `dice/output_inventory.json`. Solver outputs go to `results/dice/`.

## 5. Merge ParaView exports

Open the DICe results in [ParaView](https://www.paraview.org/). Select the region and strain component appropriate to the experiment. Export one mean value per state to `results/para_exports/data_index.csv`. Optional region files follow the pattern `pv_leftedge.csv` using letters and digits after `pv_`.

Use integer state identifiers matching **ParaView_Time** in `dice/image_map.csv`. K19 stages images from index 0 and numbers ParaView states from 1. Check your exported time values against the map before merging. For the default strain component, a minimal synthetic CSV looks like this.

```csv
Time,avg(VSG_STRAIN (0))
1,0
2,0.0015
```

Run `python merge.py`. The result is `results/final_products/strain_time.csv`. Verify the selected columns in `metrics/merge_report.json`, particularly if your export includes standard deviations or multiple components. If the merge fails, inspect `metrics/merge_failure.json` before using any existing output.

## Keep a reproducible record

Archive the unaltered images, acquisition logs, suite manifest, final helper scripts, selection and solver settings, Docker image identifier, ParaView filters and source exports. Record omitted frames and the reason for each omission. The manifest records scripts as generated, so document any later edits separately. Remove camera serial numbers, machine paths and unpublished data before sharing logs publicly.
