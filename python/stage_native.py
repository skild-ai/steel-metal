# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage the native library into a self-contained folder: libSteelC.dylib plus
steel-metal_SteelMetal.bundle and steel-metal_SteelCollision.bundle (the Metal
shader sources it compiles at run time).

The library finds the bundle next to itself, so the folder can be copied
anywhere: into this package (the default, as a wheel would ship it), or any
directory named by --out. Point steel_metal at a folder elsewhere with
STEEL_METAL_LIB=<folder>/libSteelC.dylib.

Usage: python stage_native.py [--config release|debug] [--build] [--out DIR]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUNDLES = ("steel-metal_SteelMetal.bundle", "steel-metal_SteelCollision.bundle")
BUNDLE = BUNDLES[0]  # the solver's shaders, which sm.shader_directory() reports
LIBRARY = "libSteelC.dylib"


def stage(out: Path, config: str = "release", build: bool = False) -> Path:
    """Copy the built library and its shader bundle into `out`; returns the library path."""
    if build:
        subprocess.run(["swift", "build", "-c", config, "--product", "SteelC"], cwd=REPO, check=True)
    products = REPO / ".build" / config
    library = products / LIBRARY
    for path in (library, *(products / name for name in BUNDLES)):
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist; build with `swift build -c {config} --product SteelC`")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(library, out / LIBRARY)
    for name in BUNDLES:
        if (out / name).exists():
            shutil.rmtree(out / name)
        shutil.copytree(products / name, out / name)
    return out / LIBRARY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", choices=("release", "debug"), default="release")
    parser.add_argument("--build", action="store_true", help="run swift build first")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "steel_metal" / "_lib")
    args = parser.parse_args()
    print(stage(args.out, args.config, args.build))


if __name__ == "__main__":
    main()
