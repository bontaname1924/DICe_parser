"""Inspect, rebuild, or demonstrate RunCam K19 without the camera SDK."""

import argparse
import ast
import csv
from pathlib import Path
import runpy
import tempfile

SOURCE = Path(__file__).resolve().with_name("runcam_mgnk19.py")
HELPERS = {
    "IMG_PREP_SOURCE": "imgprep.py",
    "MONITOR_SOURCE": "monitor.py",
    "RUNDICE_SOURCE": "rundice.py",
    "MERGE_SOURCE": "merge.py",
}


def embedded(source):
    """Return assignment locations and decoded helper code, without running K19."""
    compile(source, SOURCE.name, "exec")
    found = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        name = getattr(node.targets[0], "id", None)
        if name not in HELPERS:
            continue
        filename = HELPERS[name]
        if filename in found or node.lineno != node.end_lineno:
            raise ValueError(f"Expected a single one-line assignment for {name}")
        code = ast.literal_eval(node.value)
        compile(code, filename, "exec")
        found[filename] = (node.lineno - 1, name, code)
    if set(found) != set(HELPERS.values()):
        raise ValueError("Missing K19 helper script")
    return found


def unpack(folder):
    scripts = embedded(SOURCE.read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=False)
    for filename, (_, _, code) in scripts.items():
        (folder / filename).write_text(code, encoding="utf-8", newline="\n")


def rebuild(folder, output):
    source = SOURCE.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    for filename, (index, name, original) in embedded(source).items():
        code = (folder / filename).read_text(encoding="utf-8")
        if code != original:
            lines[index] = f"{name} = {code!r}\n"
    candidate = "".join(lines)
    embedded(candidate)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(candidate)


def demo(folder):
    """Create a new example run. State order differs from acquisition order on purpose."""
    unpack(folder)
    files = {
        "metrics/master_log.csv": (
            "Image_Number,True_Elapsed_Time_s,Phase,Temperature_C\n"
            "41,0,Constant,24.1\n42,0.1,Constant,24.2\n43,0.2,Constant,24.3\n"
        ),
        "dice/image_map.csv": (
            "ParaView_Time,DICe_Image_Index,Original_Image_Number\n1,0,41\n2,1,43\n"
        ),
        "results/para_exports/data_index.csv": (
            "Time,avg(VSG_STRAIN (0)),std(VSG_STRAIN (0))\n"
            "2,0.0015,0.0002\n1,0,0.0001\n"
        ),
    }
    for name, data in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8", newline="\n")
    merge = runpy.run_path(str(folder / "merge.py"))["merge"]
    merge(folder)
    with (folder / "results/final_products/strain_time.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="Run a synthetic ParaView merge")
    example.add_argument("folder", type=Path, nargs="?", help="Keep files in a new folder")
    extract = commands.add_parser("unpack", help="Extract the four helpers to a new folder")
    extract.add_argument("folder", type=Path)
    build = commands.add_parser("rebuild", help="Bundle edited helpers into a new .py file")
    build.add_argument("folder", type=Path)
    build.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "unpack":
        unpack(args.folder)
    elif args.command == "rebuild":
        rebuild(args.folder, args.output)
    else:
        if args.folder is None:
            with tempfile.TemporaryDirectory() as tmp:
                rows = demo(Path(tmp) / "example")
        else:
            rows = demo(args.folder)
        print("Synthetic example")
        for row in rows:
            print(f"Image {row['Image_Number']} at {row['True_Elapsed_Time_s']} s"
                  f"    mean strain {row['avg(VSG_STRAIN (0))_Global']}")


if __name__ == "__main__":
    main()
