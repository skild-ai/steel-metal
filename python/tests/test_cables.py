# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

import math
import numpy as np
import pytest

import steel_metal as sm


def test_cable_axial_impulse_python():
    m, k, c, x0, F, dt = 2.0, 2000.0, 5.0, 0.05, 2.5, 0.01
    expected_v = dt * (F - k * x0) / (m + dt * c + dt * dt * k)
    expected_x = x0 + expected_v * dt

    link = sm.Link(
        joint="cable",
        parent=-1,
        mass=m,
        inertia=(1.0, 1.0, 1.0),
        cable_inextensible=False,
        cable_stiffness=(k, k, k, 0.0, 0.0, 0.0),
        cable_damping=(c, c, c, 0.0, 0.0, 0.0),
    )
    model = sm.Model(gravity=(0.0, 0.0, 0.0)).add_articulation([link])
    sim = sm.Sim(model, worlds=1, dt=dt, iterations=8)
    q = sim.joint_q.numpy().copy()
    q[0, 2] = x0
    sim.set_state(joint_q=q)
    tau = np.zeros((1, 6), dtype=np.float32)
    tau[0, 2] = F
    sim.step(joint_torque=tau)

    q_out = sim.joint_q.numpy()[0]
    qd_out = sim.joint_qd.numpy()[0]
    assert math.isclose(float(qd_out[2]), expected_v, abs_tol=1e-5)
    assert math.isclose(float(q_out[2]), expected_x, abs_tol=1e-5)


@pytest.mark.parametrize("inextensible", [False, True])
def test_cable_chain_cantilever_and_ground(inextensible):
    pts = [(i * 0.08, 0.0, 0.5) for i in range(6)]
    model = sm.cable_chain(
        pts,
        radius=0.012,
        density=1000.0,
        youngs_modulus=2e6,
        bend_damping=1e-4,
        inextensible=inextensible,
        pin_start=True,
        ground=sm.Ground(friction=0.6),
    )
    sim = sm.Sim(model, worlds=2, dt=1.0 / 240.0, iterations=16)
    q0 = sim.joint_q.numpy().copy()
    for _ in range(20):
        sim.step()
    q1 = sim.joint_q.numpy()
    assert np.all(np.isfinite(q1))
    assert np.max(np.abs(q1 - q0)) > 1e-4
    # Identical worlds produce identical trajectories
    np.testing.assert_allclose(q1[0], q1[1], atol=1e-6)
