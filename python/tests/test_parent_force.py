# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Newton's body_parent_f observable: incoming parent-joint wrenches on the serial solver."""
import math

import numpy as np
import pytest

import steel_metal as sm

G = 9.81


def _sim(model, worlds=1, observables="body_parent_f"):
    return sm.Sim(model, worlds, nesterov=False, dt=1 / 240, iterations=32, observables=observables)


def test_hanging_chain_carries_the_weight_below_each_joint():
    links, mass = 3, 1.0
    with _sim(sm.pendulum_chain(links, mass=mass), worlds=2) as sim:
        q = np.zeros((2, links), np.float32)
        q[:, 0] = math.pi / 2  # straight down
        sim.set_state(q)
        sim.step(30)
        wrench = sim.body_parent_f.numpy()
        assert wrench.shape == (2, links, 6) and wrench.dtype == np.float32
        assert not wrench.flags.writeable
        expected = np.zeros((links, 6), np.float32)
        expected[:, 2] = [(links - i) * mass * G for i in range(links)]
        np.testing.assert_allclose(wrench, np.broadcast_to(expected, wrench.shape), atol=1e-4)


def test_ground_carries_half_of_a_lever_resting_on_its_tip():
    # A rod hinged 0.2 m above a frictionless ground falls onto a massless tip sphere.
    length, height, radius, mass = 0.5, 0.2, 0.05, 1.0
    rod = sm.Link(joint="revolute", parent_anchor=sm.Pose((0, 0, height)), axis=(0, 1, 0), mass=mass,
                  com=(length / 2, 0, 0), inertia=(1e-4, mass * length**2 / 12, mass * length**2 / 12), friction=0.0,
                  colliders=[sm.Collider(sm.Sphere(radius), pose=sm.Pose((length, 0, 0)))])
    model = sm.Model(gravity=(0, 0, -G), ground=sm.Ground(friction=0.0)).add_articulation([rod])
    with _sim(model, observables=("contact_f", "body_parent_f")) as sim:
        sim.step(480)
        drop = (height - radius) / length
        assert math.sin(sim.joint_q.numpy()[0, 0]) == pytest.approx(drop, abs=1e-3)
        contacts = sim.contact_forces
        sign = np.where(contacts["body_a"] == 0, 1.0, -1.0)[:, None]
        np.testing.assert_allclose((sign * contacts["force"]).sum(axis=0), [0, 0, mass * G / 2], atol=2e-3)
        # The hinge carries the other half, (L/2) cos(theta) behind the COM.
        lever = length / 2 * math.sqrt(1 - drop * drop)
        np.testing.assert_allclose(sim.body_parent_f.numpy()[0, 0], [0, 0, mass * G / 2, 0, lever * mass * G / 2, 0],
                                   atol=2e-3)


def test_requesting_the_wrench_leaves_the_motion_unchanged():
    finals = []
    for observables in ((), "body_parent_f"):
        with _sim(sm.pendulum_chain(3), worlds=2, observables=observables) as sim:
            sim.step(100)
            finals.append((sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy()))
    np.testing.assert_array_equal(finals[0][0], finals[1][0])
    np.testing.assert_array_equal(finals[0][1], finals[1][1])


def test_state_operations_keep_each_reading_with_its_world():
    # Three one-link pendulums: hanging, horizontal and in between.
    with _sim(sm.pendulum_chain(1), worlds=3) as sim:
        sim.set_state(np.array([[math.pi / 2], [0.0], [math.pi / 4]], np.float32))
        sim.step(2)
        view = sim.body_parent_f.numpy()  # held throughout, read before any further step
        stepped = view.copy()
        assert stepped[0, 0, 2] == pytest.approx(G, abs=1e-3)
        assert not np.array_equal(stepped[0], stepped[1]) and not np.array_equal(stepped[1], stepped[2])

        sim.branch(0, [1])
        np.testing.assert_array_equal(view, stepped[[0, 0, 2]])
        snap = sim.snapshot([2])
        sim.reset(np.array([False, True, False]))
        np.testing.assert_array_equal(view, [stepped[0], np.zeros_like(stepped[0]), stepped[2]])
        sim.restore(snap, [1])
        np.testing.assert_array_equal(view, stepped[[0, 2, 2]])
        sim.reset_history(np.array([False, False, True]))
        np.testing.assert_array_equal(view[2], 0)
        np.testing.assert_array_equal(view[:2], stepped[[0, 2]])
        sim.set_state(np.array([[0.3]], np.float32), worlds=[1])
        np.testing.assert_array_equal(view[1], 0)
        np.testing.assert_array_equal(view[0], stepped[0])

        sim.branch(0, [2])
        sim.step(1)
        np.testing.assert_array_equal(view[2], view[0])
        assert np.any(view[1] != 0)


def test_body_parent_f_needs_a_request_and_the_serial_solver():
    chain = sm.pendulum_chain(2)
    with _sim(chain, observables=()) as sim, pytest.raises(sm.InvalidArgumentError):
        sim.body_parent_f
    # The default preset is Newton's integration, so it publishes the forces.
    with sm.Sim(chain, 1, observables="body_parent_f") as sim:
        sim.step(1)
        assert np.isfinite(sim.body_parent_f.numpy()).all()
    with pytest.raises(sm.UnsupportedModelError, match="colored"):
        sm.Sim(chain, 1, solve_mode="colored", observables="body_parent_f")
