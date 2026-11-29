#!/usr/bin/env python3
"""Export CMG's collision-independent material map tables for Steel."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import subprocess
import tempfile


@contextmanager
def build_exporter(cmg_root):
    """Build the adapter and CMG's pack reader against the same header."""
    root = cmg_root.resolve()
    lab = root / "runtime" / "lab"
    cmg_library = root / "compiler" / "build" / "libcmg.a"
    if not cmg_library.is_file():
        raise FileNotFoundError(f"Build the CMG compiler in {root / 'compiler'} first")
    source = Path(__file__).with_suffix(".c").resolve()
    with tempfile.TemporaryDirectory(prefix="steel-cmg-exporter-") as work:
        executable = Path(work) / "export-cmg"
        subprocess.run([
            "xcrun", "clang", "-std=c11", "-O2", "-fblocks", "-DCMG_ACCELERATE",
            "-Wno-deprecated-declarations", "-I", str(lab), "-I", str(root / "compiler" / "include"),
            "-I", str(root / "runtime" / "include"), "-I", str(root / "ray" / "include"),
            str(source), str(lab / "lab_pack.c"), str(cmg_library), "-framework", "Accelerate",
            "-o", str(executable),
        ], check=True)
        yield executable


def export(executable, body, points, output, framed=False):
    if any(len(point) != 3 for point in points):
        raise ValueError("each probe must be a three-component rest-space point")
    values = [coordinate for point in points for coordinate in point]
    probe_bytes = struct.pack(f"<{len(values)}d", *values)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="steel-cmg-tables-") as work:
        tables = Path(work) / "tables"
        tables.mkdir()
        subprocess.run([executable, body.resolve(), str(len(points)), str(int(framed))],
                       input=probe_bytes, cwd=tables, check=True)
        tables.rename(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmg_root", type=Path, help="CMG checkout with a built compiler")
    parser.add_argument("compiled_body", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--points", type=Path, help="JSON array of rest-space probe positions in metres")
    parser.add_argument("--framed", action="store_true", help="enable the free SE(3) frame")
    args = parser.parse_args()
    points = json.loads(args.points.read_text()) if args.points else []
    with build_exporter(args.cmg_root) as executable:
        export(executable, args.compiled_body, points, args.output, args.framed)


if __name__ == "__main__":
    main()
