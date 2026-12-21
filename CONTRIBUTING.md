# Contributing to RunCam

Bug reports, documentation corrections, teaching examples and tested changes are welcome. For a question or bug, [open an issue](https://github.com/bontaname1924/DICe_parser/issues/new) with your version, operating system, steps to reproduce, expected result and actual result. A small synthetic input is especially useful. Remove identifying paths, serial numbers and unpublished observations.

## Edit a helper

K19 ships as [one Python file](runcam_mgnk19.py) so an experiment can generate its own analysis scripts. To edit one of the four embedded scripts, start at the repository root.

```sh
python k19_tools.py unpack helpers
```

Edit `helpers/monitor.py`, `imgprep.py`, `rundice.py` or `merge.py`. Rebuild into a fresh file.

```sh
python k19_tools.py rebuild helpers candidate.py
```

Review the differences and replace `runcam_mgnk19.py` in your working branch with the reviewed candidate before testing. The tool refuses to overwrite an existing output. For camera-only changes, edit the main file directly. Keep generated files from individual experiments out of commits.

## Check your change

```sh
python k19_tools.py demo
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests exercise the embedded scripts using temporary folders. They cover helper extraction, rebuilding, synthetic TIFF tracking, vertical stabilisation, DICe input staging and CSV alignment. They require no camera, VmbPy, Docker or ParaView. To run only standard-library tests, use `python -m unittest discover -s tests -p test_k19.py`.

## Submit a pull request

Fork the repository, create a branch and make a focused change. Explain the problem, show how you tested the solution and identify any untested hardware or external software. For changes to measurement logic, include the expected numerical result, tolerance and effect on existing data. Credit sources and keep their notices. Contributions are shared under the [project license](LICENSE).
