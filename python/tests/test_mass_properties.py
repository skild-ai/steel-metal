# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Live mass, centre-of-mass and inertia-tensor edits (``Sim.set_body_mass_properties``).

An edit before the first step must reproduce, bitwise, a model loaded with the edited values. The
values are exact in float32, so the MJCF loader and the edit start from the same numbers.
"""
import numpy as np
import pytest

import steel_metal as sm
from steel_metal.backward_tape import BackwardTape

TILTED = (2.0, (0.125, -0.25, 0.0625), [[0.5, 0.0625, -0.03125], [0.0625, 0.375, 0.015625], [-0.03125, 0.015625, 0.25]])
SKEWED = (1.5, (-0.0625, 0.125, 0.25), [[0.25, -0.125, 0.0625], [-0.125, 0.5, 0.03125], [0.0625, 0.03125, 0.375]])
DIAGONAL = (1.0, (0.0, 0.0, 0.0), [[0.25, 0, 0], [0, 0.25, 0], [0, 0, 0.5]])
MIDDLE = (1.0, (0.25, 0.0, 0.0), [[0.01, 0, 0], [0, 0.03, 0], [0, 0, 0.03]])
PAYLOAD = (1.75, (0.3125, 0.0625, -0.03125), [[0.015625, 0.00390625, -0.001953125],
                                              [0.00390625, 0.0390625, 0.0009765625],
                                              [-0.001953125, 0.0009765625, 0.03125]])
BALL = (1.0, (0.0, 0.0, 0.0), [[0.004, 0, 0], [0, 0.005, 0], [0, 0, 0.006]])
TILTED_BALL = (2.0, (0.015625, 0.0078125, -0.0078125), [[0.0078125, 0.0009765625, -0.00048828125],
                                                         [0.0009765625, 0.005859375, 0.000244140625],
                                                         [-0.00048828125, 0.000244140625, 0.0048828125]])
BLOCK = (1.0, (0.0, 0.0, 0.0), [[0.01, 0, 0], [0, 0.02, 0], [0, 0, 0.03]])
LOADED_BLOCK = (2.5, (0.03125, -0.015625, 0.0078125), [[0.015625, 0, 0], [0, 0.03125, 0], [0, 0, 0.0390625]])


def inertial(props):
    mass, com, t = props
    if all(t[i][j] == 0 for i in range(3) for j in range(3) if i != j):
        tensor = 'diaginertia="%r %r %r"' % (t[0][0], t[1][1], t[2][2])
    else:
        tensor = 'fullinertia="%r %r %r %r %r %r"' % (t[0][0], t[1][1], t[2][2], t[0][1], t[0][2], t[1][2])
    return '<inertial pos="%r %r %r" mass="%r" %s/>' % (*com, mass, tensor)


def free_body(props, gravity=0.0, geom=""):
    ground = '<geom type="plane" size="0 0 1"/>' if geom else ""
    return (f'<mujoco><option gravity="0 0 {gravity}"/><worldbody>{ground}<body name="body" pos="0 0 1">'
            f'<freejoint/>{inertial(props)}{geom}</body></worldbody></mujoco>')


def arm(middle):
    hinge = '<joint name="{}" type="hinge" axis="{}"/>'
    return ('<mujoco><option gravity="0 0 -9.81"/><worldbody>'
            f'<body name="upper" pos="0 0 1">{hinge.format("j0", "0 1 0")}'
            f'{inertial((1.0, (0.25, 0.0, 0.0), [[0.01, 0, 0], [0, 0.02, 0], [0, 0, 0.02]]))}'
            f'<body name="middle" pos="0.5 0 0">{hinge.format("j1", "0 1 0")}{inertial(middle)}'
            f'<body name="hand" pos="0.5 0 0">{hinge.format("j2", "1 0 0")}'
            f'{inertial((0.5, (0.125, 0.0, 0.0), [[0.002, 0, 0], [0, 0.004, 0], [0, 0, 0.004]]))}'
            '</body></body></body></worldbody><actuator><position joint="j0" kp="80" kv="4"/>'
            '<position joint="j1" kp="40" kv="2"/><position joint="j2" kp="10" kv="1"/></actuator></mujoco>')


BOX = '<geom type="box" size="0.1 0.15 0.05"/>'
ARM_TARGETS = np.array([0.5, -0.75, 0.25], np.float32)
FREE_STATE = (np.array([0, 0, 1, 0, 0, 0, 1], np.float32), np.array([0.5, -0.25, 0.125, 1.5, -2.0, 3.0], np.float32))
DROP_STATE = (np.array([0, 0, 0.3, 0, 0, 0, 1], np.float32), np.array([0.5, 0, 0, 0, 0, 2.0], np.float32))


def load(tmp_path, name, text):
    path = tmp_path / f"{name}.xml"
    path.write_text(text)
    return sm.load(path)


def edit(sim, link, props, world=None):
    mass, com, tensor = props
    sim.set_body_mass_properties(link, mass=mass, com=com, inertia=np.array(tensor, np.float32), world=world)


def rollout(sim, steps, state=None, targets=None):
    if state is not None:
        sim.set_state(np.tile(state[0], sim.worlds), np.tile(state[1], sim.worlds))
    inputs = {} if targets is None else {"target_pos": np.tile(targets, (sim.worlds, 1))}
    rows = []
    for _ in range(steps):
        sim.step(1, **inputs)
        rotations = sim.body_rotation.numpy().reshape(sim.worlds, -1)
        rows.append(np.concatenate([sim.joint_q.numpy(), sim.joint_qd.numpy(), rotations], 1))
    return np.array(rows)


SCENARIOS = {
    # name: (base, edited link, edited values, reference, initial state, drive targets, Sim options)
    "tumbling into a rotated frame": (free_body(DIAGONAL), 0, TILTED, free_body(TILTED), FREE_STATE, None, {}),
    "tumbling between rotated frames": (free_body(SKEWED), 0, TILTED, free_body(TILTED), FREE_STATE, None, {}),
    "tumbling out of a rotated frame": (free_body(TILTED), 0, DIAGONAL, free_body(DIAGONAL), FREE_STATE, None, {}),
    "driven arm payload": (arm(MIDDLE), 1, PAYLOAD, arm(PAYLOAD), None, ARM_TARGETS, {}),
    "sphere on the ground": (free_body(BALL, -9.81, '<geom type="sphere" size="0.1"/>'), 0, TILTED_BALL,
                             free_body(TILTED_BALL, -9.81, '<geom type="sphere" size="0.1"/>'), DROP_STATE, None, {}),
    "box on the ground": (free_body(BLOCK, -9.81, BOX), 0, LOADED_BLOCK, free_body(LOADED_BLOCK, -9.81, BOX),
                          DROP_STATE, None, {}),
    "box on the ground, collision pipeline": (free_body(BLOCK, -9.81, BOX), 0, LOADED_BLOCK,
                                              free_body(LOADED_BLOCK, -9.81, BOX), DROP_STATE, None,
                                              {"contacts": "pipeline"}),
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_live_edit_matches_a_model_loaded_with_the_values(tmp_path, name):
    base, link, props, reference, state, targets, options = SCENARIOS[name]
    kw = dict(dt=0.005, **options)
    base, reference = load(tmp_path, "base", base), load(tmp_path, "ref", reference)
    with sm.Sim(base, 2, **kw) as edited, sm.Sim(base, 2, **kw) as untouched, sm.Sim(reference, 2, **kw) as ref:
        if state is not None:
            edited.set_state(np.tile(state[0], 2), np.tile(state[1], 2))
        edit(edited, link, props)
        a = rollout(edited, 150, None, targets)
        b = rollout(ref, 150, state, targets)
        np.testing.assert_array_equal(a, b)  # q, qd and the body rotations
        assert np.abs(a - rollout(untouched, 150, state, targets)).max() > 1e-3


def test_later_edits_use_the_turned_principal_frame(tmp_path):
    # Edits keep giving the loaded model's trajectory after the link's compiled frame has turned:
    # a second tensor, and a joint frame given in the authored link frame.
    kw = dict(dt=0.005)
    with sm.Sim(load(tmp_path, "base", arm(MIDDLE)), 2, **kw) as edited, \
            sm.Sim(load(tmp_path, "ref", arm(PAYLOAD)), 2, **kw) as ref:
        edit(edited, 1, (PAYLOAD[0], PAYLOAD[1], TILTED[2]))
        edit(edited, 1, PAYLOAD)
        for sim in (edited, ref):
            sim.update_link_frames(2, parent=sm.Pose((0.5, 0.0, 0.0625)), world=1)
        np.testing.assert_array_equal(rollout(edited, 100, None, ARM_TARGETS), rollout(ref, 100, None, ARM_TARGETS))
        # A turn after the frame update starts from the compiled frames, exact to float rounding.
        edit(edited, 1, (PAYLOAD[0], PAYLOAD[1], TILTED[2]), world=1)
        edit(edited, 1, PAYLOAD, world=1)
        np.testing.assert_allclose(rollout(edited, 100, None, ARM_TARGETS), rollout(ref, 100, None, ARM_TARGETS),
                                   rtol=0, atol=1e-5)


def test_editing_one_world_leaves_the_others_bitwise_unchanged(tmp_path):
    kw = dict(dt=0.005)
    base = load(tmp_path, "base", arm(MIDDLE))
    with sm.Sim(base, 3, **kw) as edited, sm.Sim(base, 3, **kw) as untouched, \
            sm.Sim(load(tmp_path, "ref", arm(PAYLOAD)), 3, **kw) as ref:
        edit(edited, 1, PAYLOAD, world=1)
        a, b, c = (rollout(s, 150, None, ARM_TARGETS) for s in (edited, untouched, ref))
        np.testing.assert_array_equal(a[:, [0, 2]], b[:, [0, 2]])
        np.testing.assert_array_equal(a[:, 1], c[:, 1])
        assert np.abs(a[:, 1] - b[:, 1]).max() > 1e-3


def pendulum(com_x):
    return sm.Model(gravity=(0, 0, -9.81)).add_articulation([
        sm.Link(joint="revolute", axis=(0, 1, 0), parent_anchor=sm.Pose((0, 0, 1)), mass=1.0,
                inertia=(1e-3, 1e-3, 1e-3), com=(com_x, 0, 0))])


def test_moving_the_com_outward_lengthens_the_pendulum_period():
    dt = 1e-3
    with sm.Sim(pendulum(0.25), 2, dt=dt) as sim:
        sim.set_body_mass_properties(0, com=(0.5, 0, 0), world=1)
        # Hanging is +pi/2 about y; start 0.1 rad short of it.
        sim.set_state(np.full((2, 1), np.pi / 2 - 0.1, np.float32))
        angles = []
        for _ in range(3000):
            sim.step(1)
            angles.append(sim.joint_q.numpy()[:, 0] - np.pi / 2)
        angles = np.array(angles)
    for world, length in ((0, 0.25), (1, 0.5)):
        a = angles[:, world]
        up = np.nonzero((a[:-1] < 0) & (a[1:] >= 0))[0]
        crossings = (up + 1 - a[up + 1] / (a[up + 1] - a[up])) * dt
        period = np.diff(crossings).mean()
        expected = 2 * np.pi * np.sqrt((1e-3 + length ** 2) / (9.81 * length))
        assert period == pytest.approx(expected, rel=0.01)


def test_an_off_axis_com_makes_a_free_body_turn_about_it():
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="free", mass=1.0, inertia=(0.01, 0.02, 0.03), angular_damping=0.)])
    with sm.Sim(model, 2, dt=1e-3) as sim:
        sim.set_body_mass_properties(0, com=(0.2, 0, 0), world=1)
        # Joint velocities are the COM's: no translation, 2 rad/s about z.
        sim.set_state(np.tile([0, 0, 1, 0, 0, 0, 1], 2), np.tile([0, 0, 0, 0, 0, 2.0], 2))
        sim.step(500)
        p, q = sim.body_position.numpy()[:, :, :3][:, 0], sim.body_rotation.numpy()[:, 0]
    # The COM stays at (0.2, 0, 1) while the body turns 2 rad/s * 0.5 s = 1 rad about it; without
    # the edit the origin stays put.
    x, y, z, w = q[1]
    rotated = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]) * 0.2
    np.testing.assert_allclose(p[1] + rotated, [0.2, 0, 1], atol=1e-4)
    np.testing.assert_allclose(np.arctan2(rotated[1], rotated[0]), 1.0, atol=1e-3)
    np.testing.assert_allclose(p[0], [0, 0, 1], atol=1e-6)


def test_invalid_values_raise_and_change_nothing(tmp_path):
    kw = dict(dt=0.005)
    base = load(tmp_path, "base", arm(MIDDLE))
    with sm.Sim(base, 2, **kw) as sim, sm.Sim(base, 2, **kw) as untouched:
        tensor = np.array(MIDDLE[2], np.float32)
        for kwargs in ({}, {"mass": 0.0}, {"mass": -1.0}, {"mass": np.nan}, {"mass": np.inf},
                       {"com": (0, np.nan, 0)}, {"com": (0, 0)}, {"inertia": np.diag([1, np.inf, 1])},
                       {"inertia": [[1, 0.5, 0], [0, 1, 0], [0, 0, 1]]}, {"inertia": np.diag([1, -1, 1])},
                       {"inertia": [[1, 2, 0], [2, 1, 0], [0, 0, 1]]}, {"inertia": np.zeros((3, 3))},
                       {"inertia": np.diag(tensor)}):
            with pytest.raises(sm.InvalidArgumentError):
                sim.set_body_mass_properties(1, **kwargs)
        for link, world in ((3, None), (-1, None), (1, 2)):
            with pytest.raises(sm.InvalidArgumentError):
                sim.set_body_mass_properties(link, mass=2.0, world=world)
        np.testing.assert_array_equal(rollout(sim, 60, None, ARM_TARGETS), rollout(untouched, 60, None, ARM_TARGETS))


def test_unrepresentable_edits_are_unsupported(tmp_path):
    kw = dict(dt=0.005)
    box = load(tmp_path, "box", free_body(BLOCK, -9.81, BOX))
    with sm.Sim(box, 1, **kw) as sim, sm.Sim(box, 1, **kw) as untouched:
        # The built-in box cannot follow turned principal axes.
        with pytest.raises(sm.UnsupportedModelError, match="principal axes"):
            sim.set_body_mass_properties(0, mass=2.0, inertia=np.array(TILTED[2], np.float32))
        np.testing.assert_array_equal(rollout(sim, 60, DROP_STATE), rollout(untouched, 60, DROP_STATE))


def test_colored_takes_mass_and_moments_and_keeps_the_com():
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="free", mass=1., inertia=(1., 2., 3.), com=(0.1, 0, 0), angular_damping=0.)])
    with sm.Sim(model, 2, solve_mode="colored", dt=.01) as sim, \
            sm.Sim(model, 2, solve_mode="colored", dt=.01) as reference:
        sim.set_body_mass_properties(0, mass=2., com=(0.1, 0, 0), inertia=np.diag([2., 3., 6.]), world=1)
        reference.set_body_inertia(0, mass=2., inertia=(2., 3., 6.), world=1)
        with pytest.raises(sm.UnsupportedModelError, match="centre of mass"):
            sim.set_body_mass_properties(0, com=(0.2, 0, 0))
        with pytest.raises(sm.UnsupportedModelError, match="principal axes"):
            sim.set_body_mass_properties(0, inertia=np.array(TILTED[2], np.float32))
        for s in (sim, reference):
            s.step(5, body_wrench=[2., 0., 0., 0., 0., 3.])
        np.testing.assert_array_equal(sim.joint_qd.numpy(), reference.joint_qd.numpy())
        np.testing.assert_array_equal(sim.joint_q.numpy(), reference.joint_q.numpy())


def test_colored_takes_a_tensor_that_is_diagonal_in_the_current_axes(tmp_path):
    # An isotropic tensor is diagonal in any axes, including the tilted ones the body was loaded with.
    model = load(tmp_path, "tilted", free_body(TILTED))
    kw = dict(solve_mode="colored", dt=.01)
    with sm.Sim(model, 2, **kw) as sim, sm.Sim(model, 2, **kw) as reference:
        sim.set_body_mass_properties(0, inertia=np.eye(3, dtype=np.float32), world=1)
        reference.set_body_inertia(0, mass=TILTED[0], inertia=(1., 1., 1.), world=1)
        for s in (sim, reference):
            s.set_state(np.tile(FREE_STATE[0], 2), np.tile(FREE_STATE[1], 2))
            s.step(5)
        np.testing.assert_array_equal(sim.joint_qd.numpy(), reference.joint_qd.numpy())
        np.testing.assert_array_equal(sim.joint_q.numpy(), reference.joint_q.numpy())


def hinge():
    return sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="revolute", axis=(0, 1, 0), mass=1.0, inertia=(1.0, 1.0, 1.0), angular_damping=0.)])


@pytest.mark.parametrize("edit_inertia", [
    lambda sim, w: sim.set_body_inertia(0, mass=1.0, inertia=(2.0, 2.0, 2.0), world=w),
    lambda sim, w: sim.set_body_mass_properties(0, com=(1.0, 0, 0), world=w),
], ids=["set_body_inertia", "set_body_mass_properties"])
def test_an_edit_in_the_middle_of_an_interval_refreshes_the_edited_worlds_at_the_next_step(edit_inertia):
    # Both edits double the moment about the axis of worlds 1-3 one step into a 12-step interval:
    # 1 N m for 0.01 s then turns them at 0.005 rad/s, and the unedited world 0 at 0.01 rad/s.
    with sm.Sim(hinge(), 4, dt=0.001, update_mass_matrix_interval=12) as sim:
        sim.step(1)
        for world in (1, 2, 3):
            edit_inertia(sim, world)
        sim.step(10, joint_torque=np.ones((4, 1), np.float32))
        qd = sim.joint_qd.numpy()[:, 0]
    assert qd[0] == pytest.approx(0.01, rel=1e-4)
    np.testing.assert_allclose(qd[1:], 0.005, rtol=1e-4)


@pytest.mark.parametrize("copy", ["branch", "restore"])
def test_copied_history_refreshes_the_mass_factor_of_an_edited_world(copy):
    # Worlds 1-3 carry their COM 1 m off the axis (2 kg m^2 about it), world 0 on it (1 kg m^2).
    # World 0's state and history copied into world 1 must not bring world 0's mass factor along:
    # 1 N m for 0.01 s then turns world 1 at 0.005 rad/s like world 3, not at 0.01 rad/s.
    with sm.Sim(hinge(), 4, dt=0.001, update_mass_matrix_interval=12) as sim:
        for world in (1, 2, 3):
            sim.set_body_mass_properties(0, com=(1.0, 0, 0), world=world)
        sim.step(1)
        if copy == "branch":
            sim.branch(0, [1])
        else:
            sim.restore(sim.snapshot([0]), [1])
        sim.step(10, joint_torque=np.ones((4, 1), np.float32))
        qd = sim.joint_qd.numpy()[:, 0]
    assert qd[0] == pytest.approx(0.01, rel=1e-4)
    assert qd[3] == pytest.approx(0.005, rel=1e-4)
    np.testing.assert_array_equal(qd[[1, 2]], qd[[3, 3]])


def test_copied_history_keeps_the_cadence_when_the_worlds_match():
    # Identical worlds: a branch or restore leaves the factor schedule alone, so the target replays
    # the source bitwise.
    with sm.Sim(hinge(), 3, dt=0.001, update_mass_matrix_interval=12) as sim:
        for world in range(3):
            sim.set_body_mass_properties(0, com=(1.0, 0, 0), world=world)
        sim.step(3, joint_torque=np.array([[1.0], [0.5], [0.25]], np.float32))
        snapshot = sim.snapshot([0])
        sim.branch(0, [1])
        sim.restore(snapshot, [2])
        sim.step(10, joint_torque=np.ones((3, 1), np.float32))
        q, qd = sim.joint_q.numpy(), sim.joint_qd.numpy()
    np.testing.assert_array_equal(q[1:], q[[0, 0]])
    np.testing.assert_array_equal(qd[1:], qd[[0, 0]])


def test_a_tape_spanning_an_edit_records_the_edited_model_but_cannot_chain_across_it(tmp_path):
    # A sliding sphere whose tensor turns its link frame in world 1 only. Tapes keep nothing in link
    # frames, so a tape made before the edit records and differentiates as one made after it. Any
    # edit clears world 1's contact warm starts (and a turn its friction anchors), so the tapes
    # before and after it no longer form one rollout: chaining them raises instead of carrying
    # stale impulse and anchor gradients, also when only the mass and centre of mass change.
    geom = '<geom type="sphere" size="0.1" friction="0.5"/>'
    base = load(tmp_path, "base", free_body(BALL, -9.81, geom))
    kw = dict(solve_mode="serial", contacts="auto", dt=0.005, iterations=64)
    sliding = (np.tile([0, 0, 0.0995, 0, 0, 0, 1], 2).astype(np.float32),
               np.tile([0.5, 0, 0, 0, 0, 2.0], 2).astype(np.float32))
    seed_q = np.tile(np.array([0.3, -0.2, 0.1, 0.05, -0.04, 0.02], np.float32), (2, 1))
    seed_qd = np.tile(np.array([1.0, 0.5, -0.25, 0.1, 0.2, -0.3], np.float32), (2, 1))
    with sm.Sim(base, 2, **kw) as reused, sm.Sim(base, 2, **kw) as fresh, sm.Sim(base, 2, **kw) as untouched, \
            sm.Sim(base, 2, **kw) as massed:
        tapes = {}
        for name, sim in (("reused", reused), ("fresh", fresh), ("untouched", untouched), ("massed", massed)):
            tapes[name] = [sim.backward_tape()] + ([sim.backward_tape()] if name != "fresh" else [])
            sim.set_state(*sliding)
            tapes[name][0].step(1)
        for sim in (reused, fresh):
            edit(sim, 0, TILTED_BALL, world=1)
        massed.set_body_mass_properties(0, mass=2.5, com=(0.01, 0.0, 0.0), world=1)
        tapes["fresh"].append(fresh.backward_tape())
        for name in tapes:
            tapes[name][1].step(1)
        np.testing.assert_array_equal(reused.joint_q.numpy(), fresh.joint_q.numpy())
        np.testing.assert_array_equal(reused.joint_qd.numpy(), fresh.joint_qd.numpy())
        a = tapes["reused"][1].backward(seed_q, seed_qd)
        b = tapes["fresh"][1].backward(seed_q, seed_qd)
        for key in a:
            assert np.all(np.isfinite(a[key])), key
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        assert np.abs(a["qd"][1] - a["qd"][0]).max() > 1e-3

        BackwardTape.backward_sequence(tapes["untouched"], seed_q, seed_qd)
        for name in ("reused", "fresh", "massed"):
            with pytest.raises(sm.UnsupportedModelError, match="consecutive endpoint tapes"):
                BackwardTape.backward_sequence(tapes[name], seed_q, seed_qd)


@pytest.mark.parametrize("change", ["edit", "branch", "restore"])
def test_changing_one_world_leaves_a_moving_neighbour_bitwise_unchanged(tmp_path, change):
    # With a mass-factor interval of 12, a change to world 1 in the middle of an interval refreshes
    # world 1's factor only: the driven arms in worlds 0 and 2 keep stepping bitwise as in a batch
    # where world 1 was left alone. Branch and restore copy world 2 (MIDDLE) onto world 1 (PAYLOAD).
    kw = dict(dt=0.005, update_mass_matrix_interval=12)
    base = load(tmp_path, "base", arm(MIDDLE))
    with sm.Sim(base, 3, **kw) as sim, sm.Sim(base, 3, **kw) as control:
        if change != "edit":
            for s in (sim, control):
                edit(s, 1, PAYLOAD, world=1)
        np.testing.assert_array_equal(rollout(sim, 3, None, ARM_TARGETS), rollout(control, 3, None, ARM_TARGETS))
        snapshot = sim.snapshot([2])
        np.testing.assert_array_equal(rollout(sim, 2, None, ARM_TARGETS), rollout(control, 2, None, ARM_TARGETS))
        if change == "edit":
            edit(sim, 1, PAYLOAD, world=1)
        elif change == "branch":
            sim.branch(2, [1])
        else:
            sim.restore(snapshot, [1])
        a, b = rollout(sim, 30, None, ARM_TARGETS), rollout(control, 30, None, ARM_TARGETS)
        assert np.abs(a[:, 0] - a[0, 0]).max() > 1e-2  # the neighbour is moving
        np.testing.assert_array_equal(a[:, [0, 2]], b[:, [0, 2]])
        assert np.abs(a[:, 1] - b[:, 1]).max() > 1e-3


def same_rotation(a, b, atol):
    # Unit quaternions q and -q are the same rotation.
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    np.testing.assert_allclose(np.abs((a * b).sum(axis=1)), 1.0, rtol=0, atol=atol)


def test_body_rotation_reports_the_link_frame_after_a_per_world_tensor_edit(tmp_path):
    # The same pose reads the same in every world, whatever tensor a world's link carries, and
    # the COM edit does not move the reported link origin.
    with sm.Sim(load(tmp_path, "diagonal", free_body(DIAGONAL)), 2) as sim:
        sim.set_body_mass_properties(0, mass=2.0, com=TILTED[1], inertia=np.array(TILTED[2], np.float32), world=1)
        q, rotations = sim.joint_q.numpy(), sim.body_rotation.numpy()[:, 0]
        np.testing.assert_array_equal(q[1], q[0])
        np.testing.assert_allclose(rotations[1], rotations[0], rtol=0, atol=1e-6)
        np.testing.assert_allclose(rotations, [[0, 0, 0, 1]] * 2, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(sim.body_position.numpy()[1], sim.body_position.numpy()[0])


@pytest.mark.parametrize("solve_mode", ["serial", "colored"])
def test_body_rotation_of_a_tumbling_body_is_its_link_orientation(tmp_path, solve_mode):
    # A free body's link orientation is its joint quaternion. An edited tensor and one loaded from
    # the file both put the body on tilted principal axes; body_rotation still reports the link.
    kw = dict(solve_mode=solve_mode, dt=0.005)
    with sm.Sim(load(tmp_path, "ref", free_body(TILTED)), 2, **kw) as loaded:
        sims = [loaded]
        if solve_mode == "serial":
            sims.append(sm.Sim(load(tmp_path, "base", free_body(DIAGONAL)), 2, **kw))
            edit(sims[1], 0, TILTED)
        try:
            for sim in sims:
                sim.set_state(np.tile(FREE_STATE[0], 2), np.tile(FREE_STATE[1], 2))
                for _ in range(3):
                    sim.step(20)
                    same_rotation(sim.body_rotation.numpy()[:, 0], sim.joint_q.numpy()[:, 3:7], 2e-6)
            if len(sims) == 2:
                np.testing.assert_array_equal(sims[1].body_rotation.numpy(), loaded.body_rotation.numpy())
        finally:
            for sim in sims[1:]:
                sim.close()
