"""Build the G1 MLX/Metal feedback primitive in the trainer's local cache."""

import hashlib
import platform
import subprocess
import sys
import sysconfig
import tempfile
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import nanobind


def build(cache):
    source = Path(__file__).with_name("feedback.cpp")
    abi = (platform.machine(), sys.implementation.cache_tag, version("mlx"), version("nanobind"))
    key = hashlib.sha256(source.read_bytes() + repr(abi).encode()).hexdigest()[:16]
    directory = cache / f"feedback-{key}"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ("steel_walk_feedback" + sysconfig.get_config_var("EXT_SUFFIX"))
    if target.is_file():
        return directory
    mlx = Path(mx.__file__).parent
    nb = Path(nanobind.__file__).parent
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        out = Path(tmp) / target.name
        subprocess.run(
            [
                "xcrun", "clang++", "-std=c++20", "-O2", "-DNDEBUG", "-DNB_DOMAIN=mlx",
                "-fvisibility=hidden", "-bundle", "-undefined", "dynamic_lookup",
                "-I" + sysconfig.get_paths()["include"], "-I" + str(nb / "include"),
                "-I" + str(nb / "ext/robin_map/include"), "-I" + str(mlx / "include"),
                "-I" + str(mlx / "include/metal_cpp"), str(nb / "src/nb_combined.cpp"), str(source),
                "-L" + str(mlx / "lib"), "-lmlx", "-framework", "Metal", "-framework", "Foundation",
                "-Wl,-rpath," + str(mlx / "lib"), "-o", str(out),
            ],
            check=True,
        )
        out.replace(target)
    return directory


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
