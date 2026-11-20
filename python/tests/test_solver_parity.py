"""Physical and layout checks through the installed C/Python entry points."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

import steel_metal as sm


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_deep_chain_transmits_torque_through_160_hinges(mode):
    depth, dt, spacing = 160, .005, .015
    axis = (0., 0., 1.)
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="revolute", parent=i - 1, axis=axis, mass=1,
                inertia=(1., 1., 1.), armature=0., angular_damping=0.,
                parent_anchor=sm.Pose(position=(0., 0., spacing)),
                shape=sm.Sphere(.005) if i == depth - 1 else None)
        for i in range(depth)
    ])
    torque = np.zeros(depth, dtype=np.float32)
    torque[::13] = .75
    torque[-1] = -1.
    # The hinges share one axis. Each link's absolute angular acceleration is
    # its applied joint torque minus its child's, divided by its unit inertia.
    omega = (torque - np.r_[torque[1:], np.float32(0)]) * dt
    joint_speed = np.diff(omega, prepend=np.float32(0))
    with sm.Sim(model, 1, solve_mode=mode, dt=dt, preset="newton") as sim:
        sim.step(1, joint_torque=torque[None, :])
        np.testing.assert_allclose(sim.joint_qd.numpy()[0], joint_speed, atol=2e-5)
        np.testing.assert_allclose(sim.joint_q.numpy()[0], joint_speed * dt, atol=2e-7)
        np.testing.assert_allclose(sim.body_position.numpy()[0, -1, :3], (0., 0., depth * spacing), atol=5e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_contact_supports_the_tip_of_a_160_joint_chain(mode):
    depth, dt, gravity = 160, .005, 9.81
    model = sm.Model(gravity=(0, 0, -gravity), ground=sm.Ground()).add_articulation([
        sm.Link(joint="prismatic", parent=i - 1, axis=(0., 0., 1.), mass=1., armature=0.,
                parent_anchor=sm.Pose(position=(0., 0., .1 if i == 0 else 0.)),
                shape=sm.Sphere(.1) if i == depth - 1 else None)
        for i in range(depth)
    ])
    with sm.Sim(model, 1, solve_mode=mode, dt=dt, preset="newton",
                contact_regularization=0., observables=("contact_f",)) as sim:
        sim.step(4)
        # The freely extending joints let every other body fall. The ground
        # supports exactly the mass of the distal sphere.
        expected = np.zeros(depth)
        expected[0], expected[-1] = -4 * dt * gravity, 4 * dt * gravity
        np.testing.assert_allclose(sim.joint_qd.numpy()[0], expected, atol=6e-5)
        assert sim.body_position.numpy()[0, -1, 2] == pytest.approx(.1, abs=1e-5)
        contacts = sim.contact_forces
        assert len(contacts["force"]) == 1
        assert depth - 1 in (contacts["body_a"][0], contacts["body_b"][0])
        sign = 1 if contacts["body_a"][0] == depth - 1 else -1
        np.testing.assert_allclose(sign * contacts["force"][0], [0., 0., gravity], atol=.003)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_d6_independent_axes_and_layout(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="d6", name="carriage", joint_name="stage",
                linear_axes=[sm.JointAxis((1, 0, 0), limits=(-.03, .03))],
                angular_axes=[sm.JointAxis((0, 0, 1), limits=(-.05, .05))],
                shape=sm.Sphere(.01)),
        sm.Link(joint="revolute", parent=0, joint_name="tip", mass=.1),
    ])
    with sm.Sim(model, 1, solve_mode=mode, dt=.005, iterations=12) as sim:
        assert model.dof_count == 3
        assert sim.dof_slice("stage") == slice(0, 2)
        assert sim.dof_slice("tip") == slice(2, 3)
        load = np.array([[2, -2, 0]], dtype=np.float32)
        for _ in range(100):
            sim.step(1, joint_torque=load)
        x, angle = sim.joint_q.numpy()[0, :2]
        assert .025 <= x <= .032
        assert -.053 <= angle <= -.040


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_closure_sleep_and_force_wake(mode):
    model = sm.Model(gravity=(0, 0, 0))
    for i in range(3):
        model.add_articulation([sm.Link(joint="free", parent_anchor=sm.Pose(position=(i, 0., 0.)),
                                        shape=sm.Sphere(.05))])
    model.add_constraint(sm.Closure("ball", 0, 1, sm.Pose(position=(.5, 0, 0)), sm.Pose(position=(-.5, 0, 0))))
    with sm.Sim(model, 1, solve_mode=mode, dt=.01, sleeping=True, sleep_steps=2) as sim:
        for _ in range(4):
            sim.step(1)
        np.testing.assert_array_equal(sim.body_awake, [[True, True, False]])
        force = np.zeros((1, 18), dtype=np.float32)
        force[0, 12] = 2
        sim.step(1, joint_torque=force)
        np.testing.assert_array_equal(sim.body_awake, [[True, True, True]])


def test_d6_bad_axis_rejected_before_stepping():
    model = sm.Model().add_articulation([sm.Link(joint="d6", linear_axes=[sm.JointAxis((0, 0, 0))])])
    with pytest.raises(sm.InvalidArgumentError, match="direction"):
        sm.Sim(model, 1)


@pytest.mark.parametrize("law", ["fixed_normal", "bisection", "bisection_desaxce", "bisection_de_saxce", "coulomb_newton"])
def test_python_contact_law_and_tensile_force(law):
    model = sm.Model(gravity=(0, 0, .5), ground=sm.Ground(adhesion=2.0))
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), inertia=(.1, .1, .1),
                                    parent_anchor=sm.Pose(position=(0, 0, .1)))])
    with sm.Sim(model, 1, dt=.005, friction_law=law, preset="newton", contact_regularization=0) as sim:
        for _ in range(40):
            sim.step(1)
        assert abs(float(sim.body_position.numpy()[0, 0, 2]) - .1) < .001


def test_colored_reports_its_propagation_response_and_rejects_explicit_immediate():
    model = sm.Model().add_articulation([sm.Link(joint="free", shape=sm.Sphere(.05))])
    with sm.Sim(model, 1, solve_mode="colored", contact_response="propagation") as sim:
        assert sim.contact_response == "propagation"
        sim.step(1)
    with pytest.raises(sm.InvalidArgumentError, match="requires the propagation"):
        sm.Sim(model, 1, solve_mode="colored", contact_response="immediate")


def test_propagation_option_requires_propagation_dispatch():
    model = sm.Model().add_articulation([sm.Link(joint="free", shape=sm.Sphere(.05))])
    with pytest.raises(sm.InvalidArgumentError, match="propagation"):
        sm.Sim(model, 1, propagation_same_articulation_rows=True)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_same_articulation_propagation_from_python_stops_approaching_sliders(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="fixed"),
        sm.Link(joint="prismatic", parent=0, axis=(1, 0, 0), mass=1., armature=0.,
                parent_anchor=sm.Pose(position=(-.1, 0., 0.)), shape=sm.Sphere(.1)),
        sm.Link(joint="prismatic", parent=0, axis=(1, 0, 0), mass=1., armature=0.,
                parent_anchor=sm.Pose(position=(.1, 0., 0.)), shape=sm.Sphere(.1)),
    ])
    with sm.Sim(model, 1, solve_mode=mode, contact_response="propagation",
                preset="newton", dt=.005, observables=("contact_f",),
                propagation_same_articulation_rows=True) as sim:
        sim.set_state(np.zeros((1, 2), np.float32), np.array([[.5, -.5]], np.float32))
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy(), [[0., 0.]], atol=2e-4)
        # A 0.5 N s contact impulse brings each 1 kg slider to rest.
        measured = sim.contact_forces["force"]
        assert len(measured) == 1
        assert abs(float(measured[0, 0])) == pytest.approx(100., abs=.1)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_scene_folder_load_preserves_d6_layout(mode):
    folder = Path(__file__).resolve().parents[2] / "Tests" / "SteelSceneIOTests" / "Fixtures" / "d6"
    model = sm.load(folder)
    with sm.Sim(model, 1, solve_mode=mode) as sim:
        assert model.dof_count == sim.dofs_per_world
        assert len(sim.links) == 4
        sim.step(3)
        assert np.isfinite(sim.joint_q.numpy()).all()


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_mimic_and_nesterov_from_programmatic_model(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="revolute", name="a", joint_name="a", axis=(0, 0, 1), armature=.1, shape=sm.Sphere(.05)),
        sm.Link(joint="revolute", name="b", joint_name="b", parent=0, axis=(0, 0, 1), armature=.1),
    ])
    model.add_constraint(sm.Mimic(1, 0, .15, -.5))
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", nesterov=True, dt=.005) as sim:
        for _ in range(60):
            sim.step(1)
        leader, follower = sim.joint_q.numpy()[0]
        assert abs(follower + .5 * leader - .15) < .002


def test_sleep_transition_step_matches_modes():
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="free", shape=sm.Sphere(.05))])
    masks = {}
    for mode in ("serial", "colored"):
        with sm.Sim(model, 1, solve_mode=mode, dt=1/256, sleeping=True, sleep_steps=4) as sim:
            flags = []
            for step in range(8):
                force = np.zeros((1, 6), dtype=np.float32)
                if step == 5:
                    force[0, 0] = 3
                sim.step(1, joint_torque=force)
                flags.append(bool(sim.body_awake[0, 0]))
            masks[mode] = flags
    assert masks["serial"] == masks["colored"] == [True, True, True, False, False, True, True, True]


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_contact_observation_balances_weight(mode):
    model = sm.Model(ground=sm.Ground()).add_articulation([
        sm.Link(joint="free", mass=2, inertia=(.1, .1, .1), shape=sm.Sphere(.1),
                parent_anchor=sm.Pose(position=(0, 0, .1)))])
    with sm.Sim(model, 1, solve_mode=mode, observables=["contact_f"], preset="newton",
                contact_regularization=0, dt=1/240) as sim:
        for _ in range(80):
            sim.step(1)
        contacts = sim.contact_forces
        assert len(contacts) > 0
        sign = np.where(contacts["body_a"] == 0, 1, -1)
        total = np.sum(sign[:, None] * contacts["force"], axis=0)
        np.testing.assert_allclose(total, [0, 0, 19.62], atol=.35)
        assert sim.contact_f.shape == (len(contacts), 6)
        with pytest.raises(sm.InvalidArgumentError, match="body_parent_f"):
            _ = sim.body_parent_f


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_fixed_joint_reaction_from_python(mode):
    model = sm.Model().add_articulation([
        sm.Link(joint="fixed", mass=2, inertia=(.2, .2, .2), shape=sm.Sphere(.05))])
    with sm.Sim(model, 1, solve_mode=mode, observables="body_parent_f") as sim:
        sim.step(1)
        wrench = sim.body_parent_f
        assert wrench.shape == (1, 1, 6)
        np.testing.assert_allclose(wrench[0,0], [0, 0, 19.62, 0, 0, 0], atol=.002)


def test_colored_independent_world_state_and_masked_reset():
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1))])
    with sm.Sim(model, 4, solve_mode="colored", dt=.01, sleeping=True, sleep_steps=2) as sim:
        initial = np.zeros((4, 7), np.float32)
        initial[:, 6] = 1
        initial[:, 0] = [0, 5, -2, 20]
        sim.set_state(initial)
        force = np.zeros((4, 6), np.float32)
        force[1, 0], force[3, 1] = 10, -20
        for _ in range(5):
            sim.step(1, joint_torque=force)
        np.testing.assert_array_equal(sim.body_awake[:, 0], [False, True, False, True])
        before = sim.joint_q.numpy().copy()
        assert before[1, 0] > initial[1, 0]
        assert before[3, 1] < 0
        sim.reset([False, True, False, False])
        after = sim.joint_q.numpy().copy()
        np.testing.assert_array_equal(after[[0, 2, 3]], before[[0, 2, 3]])
        np.testing.assert_array_equal(after[1], initial[1])
        np.testing.assert_array_equal(sim.body_awake[:, 0], [False, True, False, True])


def test_colored_rejects_invalid_reset_template_atomically():
    model = sm.Model().add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1))])
    with sm.Sim(model, 2, solve_mode="colored") as sim:
        initial = sim.joint_q.numpy().copy()
        invalid = initial.copy()
        invalid[0, 0] = 7
        invalid[1, 6] = 0
        with pytest.raises(sm.InvalidArgumentError, match="quaternion"):
            sim.set_reset_state(invalid)
        sim.reset()
        np.testing.assert_array_equal(sim.joint_q.numpy(), initial)
        sim.set_reset_state(invalid[:1], worlds=[0])
        sim.reset([True, False])
        np.testing.assert_array_equal(sim.joint_q.numpy()[0], invalid[0])

@pytest.mark.parametrize("response", [None, "propagation"])
def test_scene_preset_preserves_authored_colored_mode(tmp_path, response):
    source = Path(__file__).resolve().parents[2] / "Tests" / "SteelSceneIOTests" / "Fixtures" / "d6"
    shutil.copytree(source, tmp_path / "scene")
    path = tmp_path / "scene" / "scene.json"
    scene = json.loads(path.read_text())
    scene.setdefault("solver", {}).update(solve_mode="colored", enable_sleeping=True)
    if response is not None:
        scene["solver"]["articulated_contact_response"] = response
    path.write_text(json.dumps(scene))
    model = sm.load(path)
    with sm.Sim(model, 1, preset="scene") as sim:
        assert sim.solve_mode == model.preferred_solve_mode == "colored"
        assert sim.contact_response == "propagation"
        assert sim.body_awake.shape == (1, len(sim.links))
        sim.step(3)
        assert np.isfinite(sim.joint_q.numpy()).all()


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_prescribed_platform_supports_sleep_and_wakes_on_motion(mode):
    model = sm.Model().add_articulation([
        sm.Link(joint="free", kinematic=True, shape=sm.Box((1, 1, .1)))])
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", dt=1/240,
                sleeping=True, sleep_steps=8) as sim:
        q = np.zeros((1, 14), np.float32)
        q[0, [6, 13]] = 1
        q[0, 9] = .2
        sim.set_state(q)
        for _ in range(50):
            sim.step(1)
        np.testing.assert_array_equal(sim.body_awake[0], [True, False])
        q = sim.joint_q.numpy().copy()
        v = np.zeros((1, 12), np.float32)
        v[0, 0] = .02
        sim.set_state(q, v)
        for _ in range(20):
            sim.step(1)
        np.testing.assert_array_equal(sim.body_awake[0], [True, True])


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_mimic_edits_survive_reset_in_each_world(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="revolute", axis=(0, 0, 1), armature=.1, shape=sm.Sphere(.03)),
        sm.Link(joint="revolute", parent=0, axis=(0, 0, 1), armature=.1)])
    model.add_constraint(sm.Mimic(1, 0, offset=.1, enabled=False))
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.005) as sim:
        assert (sim.mimic_rows, sim.loop_closures) == (1, 0)
        sim.step(4)
        np.testing.assert_allclose(sim.joint_q.numpy(), 0, atol=1e-6)
        sim.update_mimic(0, offset=.12, scale=-.5, enabled=False)
        sim.step(8)
        np.testing.assert_allclose(sim.joint_q.numpy(), 0, atol=1e-6)
        sim.update_mimic(0, enabled=True)
        sim.reset([True, False])
        for _ in range(40):
            sim.step(1)
        q = sim.joint_q.numpy()
        np.testing.assert_allclose(q[:, 1] + .5 * q[:, 0], [.12, .12], atol=.002)
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_mimic(0, offset=float("nan"))


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_loop_moves_anchor_and_releases(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="free", shape=sm.Sphere(.02))])
    model.add_constraint(sm.Closure("ball", -1, 0, parent_frame=sm.Pose((.03, 0, 0)), enabled=False))
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.005) as sim:
        assert (sim.mimic_rows, sim.loop_closures) == (0, 1)
        sim.step(4)
        np.testing.assert_allclose(sim.joint_q.numpy()[:, 0], 0, atol=.0001)
        sim.update_loop_closure(0, parent_anchor=(.04, 0, 0), enabled=True)
        for _ in range(50):
            sim.step(1)
        np.testing.assert_allclose(sim.joint_q.numpy()[:, 0], [.04, .04], atol=.001)
        sim.update_loop_closure(0, enabled=False)
        sim.reset()
        sim.step(4)
        np.testing.assert_allclose(sim.joint_q.numpy()[:, 0], 0, atol=.001)
        sim.update_loop_closure(0, enabled=True)
        for _ in range(50):
            sim.step(1)
        np.testing.assert_allclose(sim.joint_q.numpy()[:, 0], [.04, .04], atol=.001)

@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_reference_sleep_requires_actual_support_in_zero_gravity(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="free", shape=sm.Sphere(.02))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", sleeping=True, sleep_steps=2) as sim:
        sim.step(4)
        assert sim.body_awake[0, 0]


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_reference_fixed_root_island_sleeps_at_half_second(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="fixed"), sm.Link(joint="revolute", parent=0, shape=sm.Sphere(.04))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", sleeping=True, dt=.125) as sim:
        observed = []
        for _ in range(5):
            sim.step(1)
            observed.append(bool(sim.body_awake[0, 1]))
        assert observed == [True, True, True, False, False]


def test_bilateral_preelimination_on_two_roots_in_one_articulation():
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="prismatic", axis=(1, 0, 0), armature=.1),
        sm.Link(joint="prismatic", parent=-1, axis=(1, 0, 0), armature=.1)])
    model.add_constraint(sm.Mimic(1, 0, offset=.1, scale=2))
    with sm.Sim(model, 2, preset="newton", bilateral_preelimination=True, bilateral_include_mimics=True,
                dt=1/240) as sim:
        sim.step(60)
        q = sim.joint_q.numpy()
        np.testing.assert_allclose(q[:, 1] - 2 * q[:, 0], .1, atol=.002)
