# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""World-steps per second for N-link pendulum chains, and what the policy coupling costs.

A "world-step" is one control step of one world: `--substeps` solver substeps
of dt with the action held. Every mode runs the same PD controller
(torque = -2 q - 0.5 qd), so the physics work is identical and the difference
between modes is the coupling. Each step is split into
  coupling   observation -> action -> simulator input (policy math included)
  step       sim.step(): GPU submission of all substeps, wait
Modes:
  numpy      numpy views of joint_q/joint_qd, PD in numpy, np.copyto into joint_torque
  mlx        zero-copy: MLX views of joint_q/joint_qd, PD in MLX, mx.eval, then
             set_inputs(joint_torque=action) binds MLX's MTLBuffer (GPU copy in the step)
  mlx-copy   the naive coupling: copy observations into new MLX arrays, PD in MLX,
             mx.eval, copy the action back through numpy into joint_torque
  open-loop  no coupling: constant torque, one blocking sim.step() per step
  pipelined  no coupling: sim.step(wait=False) per step, one synchronize() per
             round (its wait is counted in the step time); compare to open-loop

Usage: python bench.py [--worlds 64 256 1024 4096 16384] [--links 3] [--steps 100] [--rounds 7]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import steel_metal as sm


def make_step(sim, mode):
    """Returns one() -> (coupling seconds, step seconds)."""
    import mlx.core as mx

    q_np, qd_np = sim.joint_q.numpy(), sim.joint_qd.numpy()
    tau_np = sim.joint_torque.numpy()
    q_mx, qd_mx = sim.joint_q.mlx(), sim.joint_qd.mlx()
    clock = time.perf_counter

    def one():
        t0 = clock()
        keep = None
        if mode == "numpy":
            np.copyto(tau_np, -2.0 * q_np - 0.5 * qd_np)
        elif mode == "mlx":
            action = -2.0 * q_mx - 0.5 * qd_mx  # reads simulator memory in place
            mx.eval(action)
            keep = sim.set_inputs(joint_torque=action)  # bind, no host copy
        elif mode in ("open-loop", "pipelined"):
            pass
        elif mode == "mlx-copy":
            q, qd = mx.array(q_np), mx.array(qd_np)  # host -> new MLX buffers
            action = -2.0 * q - 0.5 * qd
            mx.eval(action)
            np.copyto(tau_np, np.array(action))  # MLX -> host -> simulator buffer
        else:
            raise ValueError(mode)
        t1 = clock()
        sim.step(wait=mode != "pipelined")
        t2 = clock()
        del keep
        return t1 - t0, t2 - t1

    return one


def timed(sim, one, steps):
    """Mean (coupling, step) seconds per step over `steps` steps from the reset state."""
    sim.set_state(np.zeros((sim.worlds, sim.coords_per_world), np.float32))
    sim.joint_torque.numpy()[:] = 0.1
    coupling = stepping = 0.0
    for _ in range(steps):
        c, s = one()
        coupling += c
        stepping += s
    start = time.perf_counter()
    sim.synchronize()
    stepping += time.perf_counter() - start
    if not np.all(np.isfinite(sim.joint_q.numpy())):
        raise RuntimeError("non-finite state")
    return coupling / steps, stepping / steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worlds", type=int, nargs="+", default=[64, 256, 1024, 4096, 16384])
    parser.add_argument("--links", type=int, default=3)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100, help="timed steps per round")
    parser.add_argument("--rounds", type=int, default=7, help="interleaved rounds; the median is reported")
    parser.add_argument("--modes", nargs="+", default=["numpy", "mlx", "mlx-copy", "open-loop", "pipelined"])
    args = parser.parse_args()

    import mlx.core as mx

    print(f"steel_metal {sm.__version__}, mlx {mx.__version__}; model: {args.links}-link revolute pendulum chain, "
          f"dt=1/240, {args.substeps} substeps per step, serial solve; median of {args.rounds} interleaved rounds "
          f"of {args.steps} steps")
    header = (f"{'worlds':>7} {'mode':>9} {'total ms':>9} {'coupling':>9} {'step ms':>8} "
              f"{'world-steps/s':>14}")
    print(header)
    print("-" * len(header))
    for worlds in args.worlds:
        sim = sm.Sim(sm.pendulum_chain(args.links), worlds=worlds, substeps=args.substeps)
        steppers = {mode: make_step(sim, mode) for mode in args.modes}
        for one in steppers.values():  # warm up pipelines, allocators and GPU clocks
            timed(sim, one, 20)
        samples = {mode: [] for mode in args.modes}
        for _ in range(args.rounds):
            for mode, one in steppers.items():
                samples[mode].append(timed(sim, one, args.steps))
        for mode in args.modes:
            coupling = 1e3 * float(np.median([c for c, _ in samples[mode]]))
            stepping = 1e3 * float(np.median([s for _, s in samples[mode]]))
            total = coupling + stepping
            print(f"{worlds:>7} {mode:>9} {total:>9.3f} {coupling:>9.3f} {stepping:>8.3f} "
                  f"{worlds / total * 1e3:>14,.0f}")
        sim.close()

if __name__ == "__main__":
    main()
