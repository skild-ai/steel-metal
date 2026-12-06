# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Stepping, world independence, determinism, masked reset and controls."""

import gc
import weakref

import numpy as np
import pytest

import steel_metal as sm

from conftest import LINKS, WORLDS


def rollout(sim, steps, torque=None):
    out = []
    for _ in range(steps):
        sim.step(joint_torque=torque)
        out.append(sim.joint_q.numpy().copy())
    return np.stack(out)


def test_shapes(sim):
    assert (sim.worlds, sim.coords_per_world, sim.dofs_per_world, sim.links_per_world) == (WORLDS, LINKS, LINKS, LINKS)
    assert sim.joint_q.shape == (WORLDS, LINKS)
    assert sim.joint_qd.shape == (WORLDS, LINKS)
    for name in sim.INPUTS:
        buffer = getattr(sim, name)
        expected = (WORLDS, LINKS, 6) if name == "body_wrench" else (WORLDS, LINKS)
        assert buffer.shape == expected, name
        assert buffer.writable, name
    assert not sim.joint_q.writable


def test_step_changes_state(sim):
    assert np.all(sim.joint_q.numpy() == 0)
    sim.step()
    assert sim.substep_count == 2
    assert sim.time == pytest.approx(2 / 240, rel=1e-6)
    q, qd = sim.joint_q.numpy(), sim.joint_qd.numpy()
    assert np.all(np.isfinite(q)) and np.abs(q).max() > 0
    assert np.abs(qd).max() > 0
    # The horizontal chain falls: the first joint rotates toward -z (positive about +y).
    rollout(sim, 20)
    assert sim.joint_q.numpy()[:, 0].min() > 0.1


def test_worlds_are_independent(sim):
    torque = np.zeros((WORLDS, LINKS), np.float32)
    torque[3, 1] = 5.0
    q = rollout(sim, 10, torque)
    others = [w for w in range(WORLDS) if w != 3]
    for w in others:  # identical inputs give bitwise identical worlds
        np.testing.assert_array_equal(q[:, w], q[:, 0])
    assert np.abs(q[:, 3] - q[:, 0]).max() > 1e-3


def test_deterministic_replay(sim):
    torque = np.linspace(-1, 1, WORLDS * LINKS, dtype=np.float32).reshape(WORLDS, LINKS)
    first = rollout(sim, 15, torque)
    sim.set_state(np.zeros((WORLDS, LINKS), np.float32))
    second = rollout(sim, 15, torque)
    np.testing.assert_array_equal(first, second)


def test_substeps_match_single_steps(sim):
    sim.step(substeps=4)
    batched = sim.joint_q.numpy().copy()
    sim.set_state(np.zeros((WORLDS, LINKS), np.float32))
    for _ in range(4):
        sim.step(substeps=1)
    np.testing.assert_allclose(sim.joint_q.numpy(), batched, rtol=0, atol=1e-6)


def test_masked_reset_restores_only_masked_worlds(sim):
    reference = rollout(sim, 3)  # trajectory from the reset state
    rollout(sim, 7)
    before_q = sim.joint_q.numpy().copy()
    before_qd = sim.joint_qd.numpy().copy()
    mask = np.zeros(WORLDS, bool)
    mask[[1, 4, 6]] = True

    sim.reset(mask)
    q, qd = sim.joint_q.numpy(), sim.joint_qd.numpy()
    assert np.all(q[mask] == 0) and np.all(qd[mask] == 0)  # visible immediately
    np.testing.assert_array_equal(q[~mask], before_q[~mask])
    np.testing.assert_array_equal(qd[~mask], before_qd[~mask])

    # Masked worlds replay the trajectory from the reset state (state and
    # solver history restored on the GPU); the others continue.
    after = rollout(sim, 3)
    np.testing.assert_array_equal(after[:, mask], reference[:, mask])
    assert np.abs(after[0][~mask] - before_q[~mask]).max() > 0


def test_reset_all_and_reset_state_from_set_state(sim):
    start = np.tile(np.array([0.3, -0.2, 0.1], np.float32), (WORLDS, 1))
    sim.set_state(start)
    np.testing.assert_array_equal(sim.joint_q.numpy(), start)
    rollout(sim, 5)
    assert np.abs(sim.joint_q.numpy() - start).max() > 1e-3
    sim.reset()
    np.testing.assert_array_equal(sim.joint_q.numpy(), start)
    np.testing.assert_array_equal(sim.joint_qd.numpy(), 0)
    assert sim.substep_count == 10  # reset does not rewind time; set_state does


def test_reset_does_not_touch_controls(sim):
    sim.joint_torque.numpy()[:] = 0.25
    sim.reset(np.ones(WORLDS, bool))
    assert np.all(sim.joint_torque.numpy() == 0.25)


def test_position_drive_tracks_target():
    model = sm.pendulum_chain(2, stiffness=200.0, damping=20.0)
    model.gravity = (0.0, 0.0, 0.0)
    with sm.Sim(model, worlds=2, substeps=4) as sim:
        target = np.array([[0.5, -0.25], [0.0, 0.0]], np.float32)
        sim.target_pos.numpy()[:] = target
        for _ in range(120):
            sim.step()
        np.testing.assert_allclose(sim.joint_q.numpy(), target, atol=1e-2)


def test_a_dropped_sim_is_freed_and_exported_views_keep_its_memory():
    sim = sm.Sim(sm.pendulum_chain(2), worlds=2)
    sim.step(4)
    view = sim.joint_q.numpy()
    expected = view.copy()
    sim_ref, native_ref = weakref.ref(sim), weakref.ref(sim._native)
    sim.close()
    del sim
    gc.collect()
    assert sim_ref() is None  # its own cached views no longer keep the Sim alive
    assert native_ref() is not None  # the exported view keeps the simulator's memory
    np.testing.assert_array_equal(view, expected)
    del view
    gc.collect()
    assert native_ref() is None  # the last view is gone: the native simulator is destroyed
