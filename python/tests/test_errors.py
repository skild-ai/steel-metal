# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Solver failures and bad input surface as typed Python exceptions."""

import math

import numpy as np
import pytest

import steel_metal as sm

from conftest import LINKS, WORLDS


def test_non_finite_state_then_failed_until_set_state(sim):
    sim.joint_torque.numpy()[5, 0] = math.nan
    with pytest.raises(sm.NonFiniteStateError, match=r"worlds \[5\]"):
        sim.step()
    assert np.isnan(sim.joint_q.numpy()[5]).all()  # outputs show the failed state
    assert np.isfinite(sim.joint_q.numpy()[np.arange(WORLDS) != 5]).all()
    sim.joint_torque.numpy()[:] = 0.0
    with pytest.raises(sm.SimFailedError):
        sim.step()
    sim.set_state(np.zeros((WORLDS, LINKS), np.float32))
    sim.step()
    assert np.isfinite(sim.joint_q.numpy()).all()


def test_row_capacity_overflow():
    # Every joint starts on an active position limit: 4 limit rows per world.
    links = [sm.Link(parent=i - 1, parent_anchor=sm.Pose((0.25, 0, 0)) if i else sm.Pose(),
                     child_anchor=sm.Pose((-0.25, 0, 0)), axis=(0, 1, 0), inertia=(1e-4, 0.02, 0.02),
                     limits=(-0.01, 0.01)) for i in range(4)]
    with sm.Sim(sm.Model().add_articulation(links), worlds=2, max_rows_per_world=1) as sim:
        with pytest.raises(sm.RowCapacityError, match="row capacity exceeded in 2 of 2 worlds") as info:
            for _ in range(10):
                sim.step()
        err = info.value
        assert isinstance(err, sm.CapacityError)
        assert not isinstance(err, sm.NonFiniteStateError)
        assert err.affected_worlds == 2
        assert err.total_worlds == 2
        assert err.largest_demand is not None and err.largest_demand >= 4
        assert f"max_rows_per_world={err.largest_demand}" in str(err)
        with pytest.raises(sm.SimFailedError):
            sim.step()


def test_row_capacity_overflow_message_stays_short_for_many_worlds():
    links = [sm.Link(parent=i - 1, parent_anchor=sm.Pose((0.25, 0, 0)) if i else sm.Pose(),
                     child_anchor=sm.Pose((-0.25, 0, 0)), axis=(0, 1, 0), inertia=(1e-4, 0.02, 0.02),
                     limits=(-0.01, 0.01)) for i in range(4)]
    with sm.Sim(sm.Model().add_articulation(links), worlds=64, max_rows_per_world=1) as sim:
        with pytest.raises(sm.RowCapacityError) as info:
            for _ in range(10):
                sim.step()
        err = info.value
        message = str(err)
        assert isinstance(err, sm.CapacityError)
        assert err.affected_worlds == 64
        assert err.total_worlds == 64
        assert err.largest_demand is not None and err.largest_demand >= 4
        assert "in 64 of 64 worlds" in message and "and 60 more" in message
        assert f"max_rows_per_world={err.largest_demand}" in message
        assert len(message) < 400


def test_contact_pair_capacity_is_capacity_error_not_row_capacity_error():
    model = sm.Model(ground=sm.Ground())
    for k in range(2):
        model.add_articulation([
            sm.Link(joint="free", shape=sm.Sphere(0.05),
                    parent_anchor=sm.Pose((k * 0.2, 0.0, 0.049)), name=f"ball{k}")
        ])
    with sm.Sim(model, worlds=1, contacts="pipeline", max_contact_pairs_per_world=1) as sim:
        with pytest.raises(sm.CapacityError) as info:
            sim.step()
        assert not isinstance(info.value, sm.RowCapacityError)


@pytest.mark.parametrize("links, message", [
    ([sm.Link(parent=0)], "parent -1"),
    ([sm.Link(), sm.Link(parent=5)], "earlier link"),
    ([sm.Link(), sm.Link(joint="free", parent=0)], "free joints"),
    ([sm.Link(mass=-1.0)], "mass"),
    ([sm.Link(axis=(0.0, 0.0, 0.0))], "axis"),
    ([sm.Link(limits=(1.0, -1.0))], "limit_lower"),
    ([sm.Link(joint="fixed", passive_damping=1.0)], "passive"),
    ([sm.Link(), sm.Link(joint="ball", parent=0, passive_stiffness=12.0)], "no passive stiffness"),
])
def test_invalid_models_are_rejected(links, message):
    with pytest.raises(sm.InvalidArgumentError, match=message):
        sm.Sim(sm.Model().add_articulation(links), worlds=1)


def test_ball_passive_damping_is_accepted():
    sm.Sim(sm.Model().add_articulation([sm.Link(), sm.Link(joint="ball", parent=0, passive_damping=0.7)]),
           worlds=1).close()


def test_invalid_sim_arguments():
    model = sm.pendulum_chain(1)
    with pytest.raises(sm.InvalidArgumentError):
        sm.Sim(model, worlds=0)
    with pytest.raises(sm.InvalidArgumentError, match="dt"):
        sm.Sim(model, worlds=1, dt=0.0)
    with pytest.raises(sm.InvalidArgumentError, match="preset"):
        sm.Sim(model, worlds=1, preset="fastest")
    # The defaults are Newton's: there is no separate "newton" preset.
    with pytest.raises(sm.InvalidArgumentError, match='preset="default"'):
        sm.Sim(model, worlds=1, preset="newton")
    with pytest.raises(sm.InvalidArgumentError, match="no links"):
        sm.Sim(sm.Model(), worlds=1)


def test_invalid_step_inputs(sim):
    with pytest.raises(sm.InvalidArgumentError, match="unknown input"):
        sim.step(torque=np.zeros((WORLDS, LINKS)))
    with pytest.raises(sm.InvalidArgumentError):
        sim.step(joint_torque=np.zeros((WORLDS + 1, LINKS)))
    with pytest.raises(sm.InvalidArgumentError):
        sim.step(substeps=0)
    with pytest.raises(sm.InvalidArgumentError, match="reset mask"):
        sim.reset(np.ones(WORLDS + 2, bool))
    with pytest.raises(sm.InvalidArgumentError, match="must be finite"):
        sim.set_state(np.full((WORLDS, LINKS), np.nan, np.float32))
    with pytest.raises(sm.InvalidArgumentError, match="q has"):
        sim.set_state(np.zeros(3, np.float32))


def test_closed_sim_rejects_calls():
    sim = sm.Sim(sm.pendulum_chain(1), worlds=1)
    sim.close()
    with pytest.raises(sm.InvalidArgumentError, match="closed"):
        sim.step()
    with pytest.raises(sm.InvalidArgumentError, match="closed"):
        sim.joint_q.numpy()


def test_model_above_former_256_dof_limit():
    count = 257
    links = [sm.Link(parent=i - 1, joint="prismatic", axis=(1, 0, 0), mass=1,
                     inertia=(1, 1, 1), armature=1) for i in range(count)]
    model = sm.Model(gravity=(0, 0, 0)).add_articulation(links)
    with sm.Sim(model, worlds=1, dt=0.01) as sim:
        # Each joint carries its subtree mass under a common unit acceleration.
        effort = sim.joint_torque.numpy()[0]
        effort[:] = np.arange(count, 0, -1)
        effort[0] += 1  # root rotor
        sim.step(2)
        rate = sim.joint_qd.numpy()[0]
        np.testing.assert_allclose(rate[0], 0.02, atol=2e-4)
        np.testing.assert_allclose(rate[1:], 0, atol=2e-4)
