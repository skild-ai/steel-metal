#!/usr/bin/env python3
"""Measure functional outcomes and frame times through the public Python API.

Run inside the repo GPU lock. Use one process per combination so each run starts
from the same model, controls and sleep state. JSON output includes the workload,
settings, step time and physical measurements for that run.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import steel_metal as sm

HERE = Path(__file__).resolve().parent
DT = 1 / 240
SUBSTEPS = 4


def step_samples(sim, frames, controls, observe):
    elapsed = []
    for frame in range(frames):
        controls(frame)
        start = time.perf_counter_ns()
        sim.step(SUBSTEPS)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        observe(frame)
    if sim.failed.any():
        raise RuntimeError("one or more worlds failed")
    # Discard the first 15 frames from timing; the physical measurements retain them.
    times = np.asarray(elapsed[15:])
    return {"frames": frames, "timed_frames": len(times), "mean_ms": float(times.mean()),
            "p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def arm_push(mode, worlds, active):
    keys = np.array([[0, 1.3, 0], [.5, 1.3, 0], [2.5, -.4, .2], [3, -.4, .2]])
    model = sm.pushing_arm()
    with sm.Sim(model, worlds, solve_mode=mode, dt=DT, substeps=SUBSTEPS, iterations=12) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, sim.coord_slice("shoulder")] = 1.3
        q[:, sim.coord_slice("elbow")] = 0
        sim.set_state(q)
        box = sim.coord_slice("box")
        initial = q[:, box.start:box.start + 3].copy()
        final = initial.copy()
        heights = []
        def controls(frame):
            t = frame * DT * SUBSTEPS if active else 0
            sim.set_targets({"shoulder": np.interp(t, keys[:, 0], keys[:, 1]),
                             "elbow": np.interp(t, keys[:, 0], keys[:, 2])})
        def observe(frame):
            final[:] = sim.joint_q.numpy()[:, box.start:box.start + 3]
            heights.append(final[:, 2].copy())
        result = step_samples(sim, 240, controls, observe)
        pushed = initial[:, 1] - final[:, 1]
        result.update(push_min_m=float(pushed.min()), push_max_m=float(pushed.max()),
                      final_height_error_m=float(np.max(np.abs(final[:, 2] - .08))),
                      min_height_m=float(np.min(heights)))
        result["passed"] = bool(np.isfinite(heights).all() and result["final_height_error_m"] < .01
                                and (pushed.min() > .3 if active else np.max(np.abs(pushed)) < .01))
        return result


def rotate(q, p):
    # World-space location of a local lever arm for a batch of xyzw quaternions.
    v = q[:, :3]
    return p + 2 * np.cross(v, np.cross(v, p) + q[:, 3:] * p)


def four_bar(mode, worlds, active):
    # Loop closures are fixed at construction, so only the authored (engaged) closure runs.
    if not active:
        raise NotImplementedError("loop closures cannot be released at run time")
    folder = HERE / "golden" / "driven_four_bar"
    with sm.Sim(sm.load(folder), worlds, solve_mode=mode, preset="newton",
                dt=DT, substeps=SUBSTEPS, iterations=16) as sim:
        with (folder / "golden.json").open() as source:
            meta = json.load(source)
        layout = next(x for x in meta["trajectory"]["arrays"] if x["name"] == "joint_q")
        reference = np.memmap(folder / "trajectory.bin", dtype="<f4", mode="r",
                              offset=layout["offset"], shape=tuple(layout["shape"]))
        gaps, rocker_angles, reference_errors = [], [], []
        def observe(frame):
            q = sim.joint_q.numpy()[:, :3]
            p = sim.body_position.numpy()
            r = sim.body_rotation.numpy()
            end_a = p[:, 1, :3] + rotate(r[:, 1], np.array([.2, 0, 0]))
            end_b = p[:, 2, :3] + rotate(r[:, 2], np.array([0, 0, -.1]))
            gaps.append(np.linalg.norm(end_a - end_b, axis=1))
            rocker_angles.append(q[:, 2].copy())
            if active:
                reference_errors.append(float(np.max(np.abs(q - reference[(frame + 1) * SUBSTEPS, :3]))))
        result = step_samples(sim, 180, lambda frame: None, observe)
        gap = float(np.max(gaps))
        rocker = float(np.min(rocker_angles[-1]))
        result.update(max_anchor_gap_m=gap, final_rocker_rad=rocker)
        if active:
            result["max_joint_reference_error_rad"] = max(reference_errors)
        # 2 mm closure and 0.3 rad passive travel follow Newton's own functional checks.
        result["passed"] = bool(np.isfinite(gaps).all() and (gap < .002 and rocker > .3
                                if active else gap > .03 and abs(rocker) < .01))
        return result


def constant_load(mode, worlds, active):
    """The same force on the COM via new body-wrench input or equivalent root joint effort."""
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="free", mass=2., inertia=(2., 2., 2.))])
    with sm.Sim(model, worlds, solve_mode=mode, preset="newton", dt=DT, substeps=SUBSTEPS, iterations=8) as sim:
        if active:
            sim.body_wrench.numpy()[:, 0, 0] = 4.
        else:
            sim.joint_torque.numpy()[:, 0] = 4.
        errors = []
        def observe(frame):
            speed = sim.joint_qd.numpy()
            expected = 2 * (frame + 1) * SUBSTEPS * DT
            errors.append(max(float(np.max(np.abs(speed[:, 0] - expected))), float(np.max(np.abs(speed[:, 1:])))))
        result = step_samples(sim, 120, lambda frame: None, observe)
        result["max_velocity_error_m_s"] = max(errors)
        result["passed"] = bool(np.isfinite(errors).all() and max(errors) < .001)
        return result


def slider_decay(mode, worlds, active):
    """A released 1 kg slider on a 16 N/m spring with selectable 2 N·s/m damping."""
    damping = 2. if active else 0.
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="prismatic", axis=(1, 0, 0), mass=1., passive_stiffness=16.,
                passive_damping=damping)])
    with sm.Sim(model, worlds, solve_mode=mode, preset="newton", dt=DT, substeps=SUBSTEPS) as sim:
        sim.set_state(np.full((worlds, 1), .2, dtype=np.float32))
        position_errors, velocity_errors, energies = [], [], []
        # Newton applies both spring and damper explicitly, then integrates the updated speed.
        x, v = .2, 0.
        def observe(frame):
            nonlocal x, v
            for _ in range(SUBSTEPS):
                v -= DT * (16. * x + damping * v)
                x += DT * v
            actual_x = sim.joint_q.numpy()[:, 0]
            actual_v = sim.joint_qd.numpy()[:, 0]
            position_errors.append(float(np.max(np.abs(actual_x - x))))
            velocity_errors.append(float(np.max(np.abs(actual_v - v))))
            energies.append((8 * actual_x ** 2 + .5 * actual_v ** 2).copy())
        result = step_samples(sim, 300, lambda frame: None, observe)
        initial_energy = .5 * 16 * .2 ** 2
        energy_ratio = np.asarray(energies) / initial_energy
        result.update(max_position_error_m=max(position_errors), max_velocity_error_m_s=max(velocity_errors),
                      min_relative_energy=float(energy_ratio.min()), max_relative_energy=float(energy_ratio.max()),
                      final_relative_energy=float(energy_ratio[-1].max()))
        result["passed"] = bool(max(position_errors) < .0001 and max(velocity_errors) < .001
                                and (energy_ratio[-1].max() < .001 if active
                                     else np.max(np.abs(energy_ratio - 1)) < .015))
        return result


CASES = {"arm-push": arm_push, "four-bar": four_bar, "constant-load": constant_load, "slider-decay": slider_decay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--mode", choices=("serial", "colored"), required=True)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--feature", choices=("off", "on"), required=True)
    args = parser.parse_args()
    result = CASES[args.case](args.mode, args.worlds, args.feature == "on")
    print(json.dumps(dict(case=args.case, mode=args.mode, worlds=args.worlds, feature=args.feature,
                          dt=DT, substeps=SUBSTEPS, **result), allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
