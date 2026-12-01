# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Contacts from the built-in narrow phase: a free box and a legged articulation on a ground plane."""

import numpy as np
import pytest

import steel_metal as sm
from test_controllers import quadruped


def test_free_box_falls_and_rests_on_the_ground():
    with sm.Sim(sm.free_box(half_extents=(0.1, 0.1, 0.05), height=0.4), worlds=4, substeps=4) as sim:
        for _ in range(120):
            sim.step()
        q = sim.joint_q.numpy()
        np.testing.assert_allclose(q[:, 2], 0.05, atol=5e-3)  # resting on its half height
        np.testing.assert_allclose(np.abs(sim.joint_qd.numpy()), 0.0, atol=2e-2)
        np.testing.assert_allclose(sim.body_position.numpy()[:, 0, :3], q[:, :3], atol=1e-6)


def test_box_without_ground_falls_through():
    model = sm.free_box(height=0.4)
    model.ground = None
    with sm.Sim(model, worlds=1, substeps=4) as sim:
        for _ in range(60):
            sim.step()
        assert sim.joint_q.numpy()[0, 2] < -0.5


def test_quadruped_stands_on_its_feet():
    with sm.Sim(quadruped(), worlds=8, substeps=4) as sim:
        for _ in range(240):  # 4 s
            sim.step()
        q = sim.joint_q.numpy()
        assert np.isfinite(q).all()
        assert (q[:, 2] > 0.38).all() and (q[:, 2] < 0.5).all(), q[:, 2]  # torso height
        legs = sim.body_position.numpy()[:, 1:, 2]
        assert (legs > 0.07).all()  # capsule centers stay above the plane
        np.testing.assert_array_equal(q, np.broadcast_to(q[0], q.shape))  # identical worlds, identical results


def test_shapes_are_validated():
    with pytest.raises(sm.InvalidArgumentError, match="shape_size"):
        sm.Sim(sm.Model().add_articulation([sm.Link(shape=sm.Sphere(-1.0))]), worlds=1)
    with pytest.raises(sm.InvalidArgumentError, match="restitution"):
        sm.Sim(sm.Model().add_articulation([sm.Link(shape=sm.Sphere(0.1), restitution=2.0)]), worlds=1)
