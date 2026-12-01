# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Sampling MPC with nothing but the Sim API: random shooting over branched
worlds swings a torque-limited pendulum from hanging to upright. This is the
sketch in Documentation/PythonAPI.md; no planner library."""

import numpy as np

import steel_metal as sm


def swing_up(samples=256, horizon=40, iterations=240, max_torque=2.5, seed=0):
    """World 0 is the real system; worlds 1.. are rollouts branched from it."""
    sim = sm.Sim(sm.pendulum_chain(1, length=1.0), worlds=samples, dt=1 / 120, substeps=2)
    sim.set_state(np.full((samples, 1), np.pi / 2, np.float32))  # hanging down (q = 0 is horizontal)
    q, qd = sim.joint_q.numpy(), sim.joint_qd.numpy()
    upright = -np.pi / 2
    rng = np.random.default_rng(seed)
    plan = np.zeros(horizon, np.float32)  # the best sequence so far, shifted each step
    trace = []
    for _ in range(iterations):
        real = sim.snapshot(worlds=[0])
        sim.branch(0, np.arange(1, samples))  # every rollout starts from the real state
        noise = rng.normal(0.0, 1.5, (samples, horizon)).astype(np.float32)
        noise[0] = 0.0  # keep the previous plan as a candidate
        actions = np.clip(plan + noise, -max_torque, max_torque)
        cost = np.zeros(samples)
        for h in range(horizon):
            sim.step(joint_torque=actions[:, h:h + 1])
            error = np.angle(np.exp(1j * (q[:, 0] - upright)))  # wrapped angle error
            cost += error ** 2 + 0.01 * qd[:, 0] ** 2
        best = actions[np.argmin(cost)]
        sim.restore(real, worlds=[0])  # undo the rollout of world 0
        sim.step(joint_torque=best[0])  # apply the first action (world 0 is what counts)
        plan = np.append(best[1:], 0.0).astype(np.float32)
        trace.append(float(np.angle(np.exp(1j * (q[0, 0] - upright)))))
    sim.close()
    return np.array(trace)


def test_random_shooting_swings_the_pendulum_up():
    trace = swing_up()
    assert np.abs(trace[:20]).min() > 2.0  # it starts hanging, far from upright
    assert np.abs(trace[-30:]).max() < 0.25, trace[-30:]  # and ends balanced upright
