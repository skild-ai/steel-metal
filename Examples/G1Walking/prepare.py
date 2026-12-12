"""Fetch the pinned tracking code and its G1 training walk."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

UPSTREAM = "https://github.com/VittorioPastore/m1mic-mlx.git"
REVISION = "55e15ed1b5a2619d67670679e090cdec9fa3f86d"
DATA = "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/ce1572906efe6157840e8474d5a0d7aa87481e74"
MOTION = "data/lafan1_g1/walk1_subject1.csv"
HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    patch = HERE / "m1mic-steel.patch"
    target = cache / f"m1mic-{REVISION[:10]}-{digest(patch)[:12]}"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            repo = Path(temp) / "source"
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            for args in (
                ["fetch", "-q", "--depth=1", UPSTREAM, REVISION],
                ["checkout", "-q", "--detach", "FETCH_HEAD"],
                ["apply", str(patch)],
            ):
                subprocess.run(["git", "-C", str(repo), *args], check=True)
            if not target.exists():
                try:
                    repo.rename(target)
                except OSError:
                    if not target.is_dir():
                        raise

    manifest = (target / "tools/data_sha256.txt").read_text().splitlines()
    checksums = {name: checksum for checksum, name in (entry.split() for entry in manifest if entry.strip())}
    expected = checksums[MOTION]
    path = target / MOTION
    if not path.is_file() or digest(path) != expected:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            part = Path(temp) / "download"
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "3",
                    "--output",
                    str(part),
                    f"{DATA}/g1/{path.name}",
                ],
                check=True,
            )
            if digest(part) != expected:
                raise ValueError(f"Checksum mismatch for {MOTION}")
            part.replace(path)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    print(prepare(parser.parse_args().cache))
