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


@pytest.mark.parametrize("inextensible", [False, True])
def test_cable_chain_preserves_90_degree_bend(inextensible):
    pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
    model = sm.cable_chain(
        pts,
        radius=0.015,
        density=1000.0,
        bend_rigidity=2.0,
        twist_rigidity=2.0,
        stretch_rigidity=1e4,
        bend_damping=0.05,
        inextensible=inextensible,
        pin_start=True,
    )
    model = sm.Model(gravity=(0.0, 0.0, 0.0)).add_articulation(model.links)
    sim = sm.Sim(model, worlds=1, dt=1.0 / 120.0, iterations=12)

    def _end_of_seg1():
        p1 = sim.body_position.numpy()[0, 1, :3]
        qx, qy, qz, qw = sim.body_rotation.numpy()[0, 1]
        # Local +Z axis rotated by q1, half-length = 0.5
        zx = 2.0 * (qx * qz + qw * qy)
        zy = 2.0 * (qy * qz - qw * qx)
        zz = 1.0 - 2.0 * (qx * qx + qy * qy)
        return p1 + 0.5 * np.array([zx, zy, zz], dtype=np.float32)

    # Initial endpoints match the authored 90-degree L-shape.
    np.testing.assert_allclose(_end_of_seg1(), [1.0, 1.0, 0.0], atol=1e-4)

    # Unloaded rest shape under zero gravity retains the 90-degree bend.
    for _ in range(30):
        sim.step()
    np.testing.assert_allclose(_end_of_seg1(), [1.0, 1.0, 0.0], atol=1e-3)


def test_warm_start_on_elastic_span_with_two_end_closures():
    model = sm.cable_chain([(i * .08, 0., .8) for i in range(11)], radius=.012,
                           density=1000., youngs_modulus=2e6, bend_damping=1e-4,
                           stretch_damping=.1)
    for body, x, z in [(0, 0., -.04), (9, .8, .04)]:
        model.add_constraint(sm.Closure("ball", -1, body, sm.Pose((x, 0., .8)), sm.Pose((0., 0., z))))

    def span(mode, iterations, warm):
        with sm.Sim(model, 1, solve_mode=mode, contact_response="immediate", dt=1 / 720,
                    iterations=iterations, nesterov=True, closure_warmstart=warm,
                    contact_warmstart=False, max_rows_per_world=256) as sim:
            samples = []
            for _ in range(60):
                sim.step(12)
                samples.append(sim.body_position.numpy()[0, :, :3].copy())
            return np.stack(samples)

    reference = span("colored", 32, False)
    assert reference[:, 4, 2].min() < .76  # gravity loads the span
    for mode in ("serial", "colored"):
        np.testing.assert_allclose(span(mode, 2, True), reference, rtol=0, atol=5e-5)
