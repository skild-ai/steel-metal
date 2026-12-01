# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-world model parameters (domain randomization seam)."""

import numpy as np
import pytest

import steel_metal as sm
from test_controllers import quadruped


def drop(sim, steps=40):
    for _ in range(steps):
        sim.step()
    return sim.joint_q.numpy().copy()


def test_unit_parameters_change_nothing():
    model = quadruped()
    ones = sm.WorldParameters(link_mass_scale=np.ones((4, 9)), drive_gain_scale=np.ones((4, 14)))
    with sm.Sim(model, worlds=4, substeps=2) as plain, sm.Sim(model, worlds=4, substeps=2, world_parameters=ones) as same:
        np.testing.assert_array_equal(drop(plain), drop(same))


def test_seeded_parameters_are_reproducible_and_per_world():
    model = quadruped()
    a = sm.randomize(model, 4, seed=3, mass_scale=(0.5, 1.5), gain_scale=(0.2, 1.0), friction=(0.3, 1.0))
    b = sm.randomize(model, 4, seed=3, mass_scale=(0.5, 1.5), gain_scale=(0.2, 1.0), friction=(0.3, 1.0))
    np.testing.assert_array_equal(a.link_mass_scale, b.link_mass_scale)
    with sm.Sim(model, worlds=4, substeps=2, world_parameters=a) as sim:
        q = drop(sim, 120)
        assert np.isfinite(q).all()
        assert len({float(z) for z in q[:, 2]}) == 4  # the worlds now differ
        assert sim.world_parameters is a


def test_parameters_are_validated():
    model = sm.free_box()
    with pytest.raises(sm.InvalidArgumentError, match="link_mass_scale"):
        sm.Sim(model, worlds=2, world_parameters=sm.WorldParameters(link_mass_scale=np.zeros((2, 1))))
    with pytest.raises(sm.InvalidArgumentError, match="shape"):
        sm.Sim(model, worlds=2, world_parameters=sm.WorldParameters(link_friction=np.ones((3, 1))))
