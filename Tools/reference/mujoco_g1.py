#!/usr/bin/env python3
"""MuJoCo on the CPU of this machine, the reference for steel-metal's batch throughput.

The workload of m1mic-mlx (github.com/VittorioPastore/m1mic-mlx, sim.py): Unitree G1, 29 dofs, a
control step of 4 physics steps of 5 ms (50 Hz). Here the G1 stands on a floor with two boxes at
its feet, its motors turned into PD position servos holding the pose it starts in, so contacts
stay on (feet, boxes) through the run. Worlds are stepped by mujoco.rollout across threads.

    python3 Tools/reference/mujoco_g1.py <g1_29dof.xml> [--worlds 1024] [--threads N] [--control-steps 50]

Prints physics steps and control steps a second, summed over the worlds, and the contacts a world
has at the end.
"""

import argparse
import os
import time
from pathlib import Path

import mujoco
import mujoco.rollout
import numpy as np


def scene(g1: Path, dt: float = 0.005) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(g1))
    spec.option.timestep = dt
    # Implicit in the velocity-dependent forces, as the menagerie G1 is: explicit Euler with the
    # servo damping (kd 10) on the light wrist joints diverges within 25 steps.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world = spec.worldbody
    # The ground is the MJCF's own floor (a second plane doubled every foot and box contact).
    for i, x in enumerate((0.35, -0.35)):
        box = world.add_body(name=f"box{i}", pos=[x, 0.25, 0.08])
        box.add_freejoint()
        box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.08, 0.08], mass=1.0)
    model = spec.compile()
    # Motors become PD servos: torque = kp (target - q) - kd qdot, the target being the control.
    for a in range(model.nu):
        model.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_gainprm[a, 0] = 500.0
        model.actuator_biasprm[a, :3] = [0.0, -500.0, -10.0]
        model.actuator_ctrllimited[a] = 0
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("g1", type=Path)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--control-steps", type=int, default=50)
    parser.add_argument("--dt", type=float, default=0.005, help="physics step; a control step is 20 ms")
    arguments = parser.parse_args()
    model = scene(arguments.g1, arguments.dt)
    per_control = round(0.02 / arguments.dt)
    data = mujoco.MjData(model)
    # Stand: the pelvis at its standing height, every joint at zero, the servos holding that.
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.79
    mujoco.mj_forward(model, data)
    state_size = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    state = np.zeros(state_size)
    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    hinge_q = data.qpos[7 : 7 + model.nu].copy()
    worlds, steps = arguments.worlds, per_control * arguments.control_steps
    initial = np.tile(state, (worlds, 1))
    control = np.tile(hinge_q, (worlds, steps, 1))
    datas = [mujoco.MjData(model) for _ in range(arguments.threads)]
    with mujoco.rollout.Rollout(nthread=arguments.threads) as rollout:
        rollout.rollout(model, datas, initial, control[:, :per_control], nstep=per_control)  # warm
        start = time.perf_counter()
        states, _ = rollout.rollout(model, datas, initial, control, nstep=steps)
        seconds = time.perf_counter() - start
    physics = worlds * steps / seconds
    probe = mujoco.MjData(model)
    mujoco.mj_setState(model, probe, states[0, -1], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    mujoco.mj_forward(model, probe)
    print(
        f"MuJoCo {mujoco.__version__}, G1 + floor + 2 boxes, nq {model.nq} nv {model.nv} ngeom {model.ngeom}, "
        f"dt {arguments.dt * 1000:g} ms, solver {mujoco.mjtSolver(model.opt.solver).name} iterations {model.opt.iterations}, "
        f"{worlds} worlds on {arguments.threads} threads: {physics:,.0f} physics steps/s, "
        f"{physics / per_control:,.0f} control steps/s; pelvis z {probe.qpos[2]:.3f}, contacts {probe.ncon}"
    )


if __name__ == "__main__":
    main()
