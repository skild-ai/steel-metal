#!/usr/bin/env python3
"""Prepare contactless CMG reference trajectories and Steel assets on Metal."""
import argparse
import ctypes as c
import json
from pathlib import Path
import sys

from export_cmg_asset import build_exporter, export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmg_root", type=Path)
    parser.add_argument("beam", type=Path, help="compiled 20 MPa supported beam")
    parser.add_argument("fork", type=Path, help="compiled three-member fork")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.cmg_root.resolve()
    sys.path[:0] = [str(root), str(root / "runtime" / "lab")]
    import lab_py as lab

    library = root / "runtime" / "lab" / "build" / "libcmglab.dylib"
    sampler = c.CDLL(str(library)).lab_sample_support_band
    sampler.argtypes = [c.c_char_p, c.c_int, c.c_float, c.c_float, c.c_int,
                        c.POINTER(c.c_double), c.c_char_p, c.c_int]
    sampler.restype = c.c_int
    fixtures = [
        ("beam", args.beam, 0.005, 5e6, 200, 0.003, (0, 0, 0.1),
         (0, 0, -9.81), [(0.095, 0, 0), (0.097, 0, 0), (0.099, 0, 0)]),
        ("fork", args.fork, 0.003, 3e6, 90, 0.012, (0, 0, 0),
         (0, 2.5, -9.81), [(0.035, 0, 0), (0.074, 0.021, 0), (0.074, -0.021, 0)]),
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    with build_exporter(root) as executable:
        for name, body, extent, stiffness, damping, tau, origin, gravity, probes in fixtures:
            points = (c.c_double * 108)()
            err = c.create_string_buffer(1024)
            count = sampler(bytes(body.resolve()), 0, 0, extent, 36, points, err, len(err))
            if count <= 0:
                raise RuntimeError(f"cannot sample {name} support: {err.value.decode()}")
            pins = [list(points[3*i:3*i+3]) for i in range(count)]
            export(executable, body, pins + probes, args.output / name, framed=True)
            checkpoints = []
            substeps, iterations = 4, 3
            with lab.LabWorld(gravity=gravity, substeps=substeps, iterations=iterations,
                              sweeps=1, solver_mode=lab.MODE_SPLIT_PGS) as world:
                block = world.add_nonlinear_cmg(body, t=origin, damping_tau=tau)
                actual = world.add_support_band(block, axis=0, value=0, extent=extent,
                                                stiffness=stiffness, damping=damping)
                if actual != count:
                    raise RuntimeError(f"{name} support sample count differs from runtime")
                world.finalize()
                previous = 0
                for frame in (0, 1, 10, 35, 90):
                    if frame != previous:
                        world.step(frame - previous)
                    previous = frame
                    checkpoints.append({"frame": frame, "points": world.eval_block_surface(block, probes).tolist()})
            info = dict(substeps=substeps, iterations=iterations, frameDuration=lab.FRAME_DT, gravity=gravity,
                        origin=origin, dampingTime=tau, pinCount=count, pinStiffness=stiffness/count,
                        pinDamping=damping/count, checkpoints=checkpoints)
            (args.output / name / "reference.json").write_text(json.dumps(info, indent=2) + "\n")
            print(name, "tip positions at final frame:", checkpoints[-1]["points"])


if __name__ == "__main__":
    main()
