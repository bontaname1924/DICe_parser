# DICe_parser · RunCam K19

[![Offline checks](https://github.com/bontaname1924/DICe_parser/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/bontaname1924/DICe_parser/actions/workflows/checks.yml)
[![License: GPLv3](https://img.shields.io/badge/license-GPLv3-225b63)](LICENSE)

RunCam captures images for digital image correlation (DIC) and connects strain measurements to the time each frame was taken. It was built for experiments where the interval between saved images changes over time.

**[Download K19](https://github.com/bontaname1924/DICe_parser/releases/tag/k19)** · [Lab guide](docs/workflow.md) · [Cite this software](CITATION.cff) · [Contribute](CONTRIBUTING.md)

## Try it without a camera

Download and extract the [K19 source ZIP](https://github.com/bontaname1924/DICe_parser/archive/refs/tags/k19.zip). Open a terminal in the extracted folder and run this command with Python 3.10 or newer. The example uses only the Python standard library.

```sh
python k19_tools.py demo
```

The example feeds two synthetic ParaView rows to K19's own merge code. It reverses their order and skips image 42 to illustrate why row numbers alone cannot identify a frame.

| ParaView state | Original image | Elapsed time | Mean strain |
| ---: | ---: | ---: | ---: |
| 1 | 41 | 0.0 s | 0 |
| 2 | 43 | 0.2 s | 0.0015 |

Run `python k19_tools.py demo example-run` to keep the inputs and outputs in a new folder. Compare `dice/image_map.csv` with `results/final_products/strain_time.csv`. The last strain value is dimensionless and corresponds to **0.15%**.

## From the camera to a strain curve

| Stage | What you do | What to inspect |
| --- | --- | --- |
| Capture | Set exposure and gain on an Allied Vision Alvium 1800 U-319m. | Mono12 TIFFs, timestamps and readback audits |
| Monitor | Follow two textured patches while the test runs. | Coarse engineering strain and tracking status |
| Prepare | Select the frame range and region of interest after vertical stabilisation. | Archived originals and the pixel-copy log |
| Correlate | Run [DICe](https://github.com/dicengine/dice) in Docker and export mean strain from [ParaView](https://www.paraview.org/). | Image mapping, solver settings and strain fields |
| Merge | Match ParaView states to acquisition records. | Time, acquisition phase, camera temperature and strain in one CSV |

![K19 monitor showing two tracked points on a synthetic textured band and a two-sample strain graph](docs/monitor.png)

*The [synthetic test](tests/test_images.py) increases the distance between two patches from 860 to 864 pixels. The monitor reports approximately 0.465% engineering strain. This is a tracking check. Use the full DIC analysis for spatial strain fields.*

## Run an experiment

Start with the [lab guide](docs/workflow.md) for installation, controls, output files and rerun precautions. The entry point is [`runcam_mgnk19.py`](runcam_mgnk19.py). It writes four helper scripts into each new experiment folder. The [K10 version](legacy/run_camera_k10pAZ31.py) remains available for reproducing older work.

Capture requires Vimba X, VmbPy, NumPy and desktop OpenCV. The solver step expects a separately supplied MPI-enabled DICe v2.0 Docker image. **The image is not included.** You can run the example, inspect the helpers and test the processing code without that image.

## Research use and credit

Please cite the version you used and describe any changes to the acquisition or analysis settings. GitHub's **Cite this repository** option uses [CITATION.cff](CITATION.cff).

> Bontaname (2026). *DICe_parser: RunCam K19 for digital image correlation* (K19) [Software]. [GitHub](https://github.com/bontaname1924/DICe_parser/releases/tag/k19).

RunCam is an independent project. Please credit the DICe and ParaView teams separately when their software contributes to your results.

This project is released under the [GNU General Public License v3.0](LICENSE). Contributions from students, researchers and other users are welcome. The [contribution guide](CONTRIBUTING.md) explains how to edit the embedded scripts, run checks and share a reproducible change.
