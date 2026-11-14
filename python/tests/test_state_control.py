"""Reset, state writes, branching, snapshots, failure policies, solve
configuration and pipelined steps, on a contact-rich model (bitwise checks)."""

import numpy as np
import pytest

import steel_metal as sm

mx = pytest.importorskip("mlx.core")

WORLDS = 6


@pytest.fixture(scope="module")
def box_sim():
    """Sliding boxes: friction anchors and warm starts carry history."""
    sim = sm.Sim(sm.free_box(half_extents=(0.1, 0.1, 0.05), height=0.05), worlds=WORLDS, substeps=2)
    yield sim
    sim.close()


def initialize(sim):
    """Full re-initialization: every box at rest height, sliding along +x."""
    q0 = np.tile(np.array([0, 0, 0.05, 0, 0, 0, 1], np.float32), (WORLDS, 1))
    qd0 = np.zeros((WORLDS, 6), np.float32)
    qd0[:, 0] = 1.0
    sim.set_state(q0, qd0)


@pytest.fixture
def boxes(box_sim):
    box_sim.joint_torque.numpy()[:] = 0
    initialize(box_sim)
    return box_sim


def rollout(sim, steps, **inputs):
    out = []
    for _ in range(steps):
        sim.step(**inputs)
        out.append(np.concatenate([sim.joint_q.numpy(), sim.joint_qd.numpy()], axis=1).copy())
    return np.stack(out)


def test_reset_is_immediate_and_replays(boxes):
    reference = rollout(boxes, 20)
    rollout(boxes, 7)
    before = boxes.joint_q.numpy().copy()
    mask = np.zeros(WORLDS, bool)
    mask[[2, 5]] = True
    boxes.reset(mask)
    for w in np.flatnonzero(mask):
        np.testing.assert_array_equal(boxes.joint_q.numpy()[w], np.float32([0, 0, 0.05, 0, 0, 0, 1]))
    np.testing.assert_array_equal(boxes.joint_q.numpy()[~mask], before[~mask])
    np.testing.assert_array_equal(boxes.joint_qd.numpy()[mask, 0], 1.0)  # the reset state, now
    after = rollout(boxes, 20)
    np.testing.assert_array_equal(after[:, mask], reference[:, mask])


def test_state_alone_is_not_enough_history_is(boxes):
    rollout(boxes, 15)
    q, qd = boxes.joint_q.numpy()[0].copy(), boxes.joint_qd.numpy()[0].copy()
    boxes.branch(0, [1, 2])
    boxes.set_state(q, qd, worlds=[3])  # same state, cleared history
    after = rollout(boxes, 30)
    np.testing.assert_array_equal(after[:, 1], after[:, 0])
    np.testing.assert_array_equal(after[:, 2], after[:, 0])
    assert not np.array_equal(after[:, 3], after[:, 0])


def test_branch_follows_the_unbranched_source(boxes):
    reference = rollout(boxes, 40)
    initialize(boxes)
    rollout(boxes, 10)
    boxes.branch(4, np.arange(WORLDS))
    after = rollout(boxes, 30)
    for w in range(WORLDS):
        np.testing.assert_array_equal(after[:, w], reference[10:, 4])


def test_snapshot_restore_replays_bitwise(boxes):
    rollout(boxes, 12)
    snap = boxes.snapshot()
    first = rollout(boxes, 25)
    rollout(boxes, 9)
    boxes.restore(snap)
    np.testing.assert_array_equal(rollout(boxes, 25), first)
    one = boxes.snapshot(worlds=[3])
    assert one.world_count == 1
    boxes.restore(one, worlds=np.ones(WORLDS, bool))
    spread = rollout(boxes, 5)
    np.testing.assert_array_equal(spread, np.broadcast_to(spread[:, 3:4], spread.shape))


def test_set_state_of_chosen_worlds_from_numpy_and_mlx(boxes):
    rollout(boxes, 5)
    others = boxes.joint_q.numpy()[[0, 1, 4, 5]].copy()
    q = np.array([[0.3, 0, 0.2, 0, 0, 0, 1], [0.6, 0, 0.3, 0, 0, 0, 1]], np.float32)
    boxes.set_state(q, worlds=[2, 3])
    np.testing.assert_array_equal(boxes.joint_q.numpy()[[2, 3]], q)
    np.testing.assert_array_equal(boxes.joint_qd.numpy()[[2, 3]], 0)
    np.testing.assert_array_equal(boxes.body_position.numpy()[[2, 3], 0, :3], q[:, :3])
    np.testing.assert_array_equal(boxes.joint_q.numpy()[[0, 1, 4, 5]], others)
    boxes.set_state(mx.array(q[::-1].copy()), mx.ones((2, 6)) * 0.5, worlds=np.array([2, 3]))
    np.testing.assert_array_equal(boxes.joint_q.numpy()[[2, 3]], q[::-1])
    np.testing.assert_array_equal(boxes.joint_qd.numpy()[[2, 3]], 0.5)


def test_rejected_state_writes_change_nothing(boxes):
    before = boxes.joint_q.numpy().copy()
    with pytest.raises(sm.InvalidArgumentError, match="quaternion"):
        boxes.set_state([0, 0, 0.1, 0, 0, 0, 2], worlds=[1])
    with pytest.raises(sm.InvalidArgumentError, match="non-finite"):
        boxes.set_state(mx.array([[0, 0, np.nan, 0, 0, 0, 1]], dtype=mx.float32), worlds=[1])
    with pytest.raises(sm.InvalidArgumentError, match="twice"):
        boxes.set_state([0, 0, 0.1, 0, 0, 0, 1], worlds=[1, 1])
    with pytest.raises(sm.InvalidArgumentError):
        boxes.set_state([0, 0, 0.1, 0, 0, 0, 1], worlds=[WORLDS])
    np.testing.assert_array_equal(boxes.joint_q.numpy(), before)


def test_per_world_reset_states(boxes):
    rng = np.random.default_rng(0)
    q0 = np.tile(np.array([0, 0, 0.05, 0, 0, 0, 1], np.float32), (WORLDS, 1))
    q0[:, 0] = rng.uniform(-1, 1, WORLDS)
    boxes.set_reset_state(q0)
    rollout(boxes, 3)
    assert not np.array_equal(boxes.joint_q.numpy(), q0)  # the live state is untouched by templates
    boxes.reset()
    np.testing.assert_array_equal(boxes.joint_q.numpy(), q0)
    np.testing.assert_array_equal(boxes.joint_qd.numpy(), 0)


def test_reset_history_keeps_state(boxes):
    rollout(boxes, 10)
    q = boxes.joint_q.numpy().copy()
    boxes.reset_history(np.ones(WORLDS, bool))
    np.testing.assert_array_equal(boxes.joint_q.numpy(), q)


def nan_torque(sim, world):
    torque = np.zeros(sim.joint_torque.shape, np.float32)
    torque[world, 2] = np.nan
    return torque


@pytest.mark.parametrize("policy", ["isolate", "reset"])
def test_failed_world_does_not_poison_the_batch(policy):
    model = sm.free_box(half_extents=(0.1, 0.1, 0.05), height=0.05)
    with sm.Sim(model, worlds=4, substeps=2, on_failure=policy) as sim, \
            sm.Sim(model, worlds=4, substeps=2) as reference:
        sim.step(joint_torque=nan_torque(sim, 2))
        reference.step()
        assert sim.last_step_failures.tolist() == [False, False, True, False]
        keep = [0, 1, 3]
        np.testing.assert_array_equal(sim.joint_q.numpy()[keep], reference.joint_q.numpy()[keep])
        if policy == "isolate":
            assert sim.failed.tolist() == [False, False, True, False]
            assert np.isnan(sim.joint_q.numpy()[2]).any()
            sim.step(joint_torque=0.0)  # keeps stepping
            sim.reset(sim.failed)
        else:
            assert not sim.failed.any()
            np.testing.assert_array_equal(sim.joint_q.numpy()[2], np.float32([0, 0, 0.05, 0, 0, 0, 1]))
        assert not sim.failed.any()
        assert np.isfinite(sim.joint_q.numpy()).all()


def test_strict_failure_recovers_by_resetting_only_the_failed_world():
    with sm.Sim(sm.free_box(half_extents=(0.1, 0.1, 0.05), height=0.05), worlds=3) as sim:
        with pytest.raises(sm.NonFiniteStateError):
            sim.step(joint_torque=nan_torque(sim, 1))
        with pytest.raises(sm.SimFailedError):
            sim.step(joint_torque=0.0)
        assert sim.failed.tolist() == [False, True, False]
        sim.reset(sim.failed)
        sim.step()


def test_solve_configuration():
    model = sm.free_box(half_extents=(0.1, 0.1, 0.05), height=0.05)
    with pytest.raises(sm.InvalidArgumentError, match="propagation"):
        sm.Sim(model, worlds=1, solve_mode="colored")  # Newton's ValueError
    with pytest.raises(sm.InvalidArgumentError, match="contact_response"):
        sm.Sim(model, worlds=1, contact_response="dense")
    for mode, response, preset in [("serial", "propagation", "newton"), ("colored", "propagation", "default")]:
        with sm.Sim(model, worlds=2, solve_mode=mode, contact_response=response, preset=preset) as sim:
            for _ in range(30):
                sim.step()
            np.testing.assert_allclose(sim.joint_q.numpy()[:, 2], 0.05, atol=5e-3)


def test_pipelined_steps_match_blocking_steps(boxes):
    actions = [mx.full((WORLDS, 6), 0.1 * i, dtype=mx.float32) for i in range(6)]
    start = boxes.snapshot()
    blocking = []
    for action in actions:
        boxes.step(joint_torque=action)
    blocking = boxes.joint_q.numpy().copy()
    boxes.restore(start)
    for action in actions:
        boxes.step(joint_torque=action, wait=False)
    boxes.synchronize()
    np.testing.assert_array_equal(boxes.joint_q.numpy(), blocking)
