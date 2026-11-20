"""Physical and layout checks through the installed C/Python entry points."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

import steel_metal as sm


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_imported_equality_enable_validates_projection(tmp_path, mode):
    file = tmp_path / "equalities.xml"
    file.write_text("""<mujoco><worldbody><body name="arm"><joint name="a"/><geom type="sphere" size=".15"/>
        <body name="tip" pos="0 0 .5"><joint name="b"/><geom type="sphere" size=".1"/></body></body>
        </worldbody><equality><joint joint1="a" joint2="b"/><joint joint1="a" active="false"/></equality></mujoco>""")
    with sm.Sim(sm.load(file), 1, solve_mode=mode) as sim:
        assert sim.imported_equality_count == 2
        assert sim.mimic_rows == 1
        sim.set_imported_equality_enabled(0, False)
        sim.set_imported_equality_enabled(0, True)
        sim.set_imported_equality_enabled(1, False)
        with pytest.raises(sm.UnsupportedModelError, match="matching Newton"):
            sim.set_imported_equality_enabled(1, True)
        sim.step()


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


def test_colored_history_reset_preserves_published_state_forces_controls_and_clock():
    model = sm.Model(gravity=(0, 0, -10), ground=sm.Ground()).add_articulation([
        sm.Link(joint="free", shape=sm.Sphere(.1), parent_anchor=sm.Pose((0, 0, .1)))])
    with sm.Sim(model, 2, solve_mode="colored", preset="newton", dt=.01, observables=["contact_f"]) as sim:
        sim.step(4, joint_torque=np.zeros((2, 6), np.float32))
        q, v = sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy()
        positions, t = sim.body_position.numpy().copy(), sim.time
        forces = sim.contact_forces.copy()
        assert len(forces["force"]) == 2
        sim.joint_torque.numpy()[1, 0] = 1.
        sim.reset_history([True, False, False])
        np.testing.assert_array_equal(sim.joint_q.numpy(), q)
        np.testing.assert_array_equal(sim.joint_qd.numpy(), v)
        np.testing.assert_array_equal(sim.body_position.numpy(), positions)
        np.testing.assert_array_equal(sim.contact_forces, forces)
        assert sim.time == t
        assert sim.joint_torque.numpy()[1, 0] == 1.
        with pytest.raises(sm.InvalidArgumentError):
            sim.reset_history([True, False, False, False])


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


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("budget,gap,expected", [(0, 0., .02), (1, 0., 0.), (1, -float("inf"), .02)])
def test_contact_friction_position_budget_and_gap(mode, budget, gap, expected):
    model = sm.Model(gravity=(2, 0, -10), ground=sm.Ground(friction=.5))
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), friction=.5,
                                    parent_anchor=sm.Pose(position=(0., 0., .1)),
                                    inertia=(1., 1., 1.), armature=0.)])
    with sm.Sim(model, 1, dt=.01, preset="newton", solve_mode=mode, iterations=2,
                contact_warmstart=False, friction_anchor_beta=0., contact_friction_position_iterations=budget,
                contact_friction_gap_max=gap) as sim:
        sim.step(1)
        velocity = sim.joint_qd.numpy()[0]
        # Friction constrains the bottom witness; rolling may move the center.
        assert velocity[0] - .1 * velocity[4] == pytest.approx(expected, abs=2e-5)
        assert velocity[2] == pytest.approx(0., abs=2e-5)


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("prescribed", [0, 1])
def test_prescribed_joint_preserves_input_and_dynamic_neighbor_responds(mode, prescribed):
    # Two parallel unit-mass sliders. A prescribed root leaves the tip with
    # unit response. Holding the child's relative DOF makes the root carry both masses.
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="prismatic", parent=j-1, mass=1., armature=0., axis=(1., 0., 0.),
                kinematic=(j == prescribed)) for j in range(2)])
    with sm.Sim(model, 1, dt=.01, solve_mode=mode, preset="newton") as sim:
        q = np.array([[.2, .3]], dtype=np.float32)
        qd = np.zeros((1, 2), dtype=np.float32)
        qd[0, prescribed] = .4
        sim.set_state(q, qd)
        torque = np.full((1, 2), 2., dtype=np.float32)
        torque[0, prescribed] = -50.
        sim.step(2, joint_torque=torque)
        final_qd = sim.joint_qd.numpy()[0]
        assert final_qd[prescribed] == pytest.approx(.4, abs=1e-7)
        assert sim.joint_q.numpy()[0, prescribed] == pytest.approx(q[0, prescribed], abs=1e-7)
        assert final_qd[1 - prescribed] == pytest.approx(.04 if prescribed == 0 else .02, abs=1e-6)


def test_d6_bad_axis_rejected_before_stepping():
    model = sm.Model().add_articulation([sm.Link(joint="d6", linear_axes=[sm.JointAxis((0, 0, 0))])])
    with pytest.raises(sm.InvalidArgumentError, match="direction"):
        sm.Sim(model, 1)



@pytest.mark.parametrize("mode,contacts", [("serial", "built-in"), ("serial", "pipeline"), ("colored", "auto")])
def test_unallocated_shape_material_features_leave_the_body_free(mode, contacts):
    model = sm.Model(gravity=(0., 0., .5), ground=sm.Ground())
    model.add_articulation([sm.Link(joint="free", mass=1., shape=sm.Sphere(.1),
                                    parent_anchor=sm.Pose((0., 0., .1)))])
    with sm.Sim(model, 1, solve_mode=mode, contacts=contacts, preset="newton", dt=.005,
                contact_regularization=0) as sim:
        with pytest.raises(sm.UnsupportedModelError, match="(?i)adhesion"):
            sim.update_shape_material(0, adhesion=2.)
        with pytest.raises(sm.UnsupportedModelError, match="(?i)angular"):
            sim.update_shape_material(0, contact_dimension=6, rolling_friction=.003)
        with pytest.raises(sm.UnsupportedModelError, match="(?i)torsion"):
            sim.update_shape_material(0, min_torsional_patch_radius=.2)
        sim.step(20)
        assert sim.body_position.numpy()[0, 0, 2] > .102


@pytest.mark.parametrize("mode,contacts", [("serial", "built-in"), ("serial", "pipeline"), ("colored", "auto")])
def test_live_adhesion_releases_one_payload_and_survives_reset(mode, contacts):
    model = sm.Model(gravity=(0., 0., .5), ground=sm.Ground())
    model.add_articulation([sm.Link(joint="free", mass=1., shape=sm.Sphere(.1), adhesion=2.,
                                    inertia=(.004, .004, .004), parent_anchor=sm.Pose((0., 0., .1)))])
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, preset="newton", dt=.005,
                contact_regularization=0) as sim:
        def heights():
            for _ in range(10):
                sim.step(10)
            return sim.body_position.numpy()[:, 0, 2].copy()
        np.testing.assert_allclose(heights(), [.1, .1], atol=.001)
        sim.update_shape_material(0, world=1, adhesion=0.)
        held, released = heights()
        assert abs(held - .1) < .001
        assert released - held > .05
        sim.reset([False, True])
        assert heights()[1] > .15
        sim.update_shape_material(0, world=1, adhesion=2.)
        sim.reset()
        np.testing.assert_allclose(heights(), [.1, .1], atol=.001)


@pytest.mark.parametrize("mode,contacts", [("serial", "built-in"), ("serial", "pipeline"), ("colored", "auto")])
def test_live_angular_contact_dimension_and_coefficients(mode, contacts):
    # Frictionless sliding isolates the spin and rolling torques. For each active axis,
    # |delta omega| = mu * 10 N * .1 s / .004 kg m^2.
    model = sm.Model(gravity=(0., 0., -10.), ground=sm.Ground(friction=0.))
    model.add_articulation([sm.Link(joint="free", mass=1., shape=sm.Sphere(.1), friction=0.,
                                    contact_dimension=6, torsional_friction=0., rolling_friction=0., angular_damping=0.,
                                    inertia=(.004, .004, .004), parent_anchor=sm.Pose((0., 0., .1)))])
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, preset="newton", dt=.005,
                contact_regularization=0, iterations=16) as sim:
        q = sim.joint_q.numpy().copy()
        qd = np.zeros((2, 6), np.float32)
        qd[:, 3] = 4.
        qd[:, 5] = 5.

        def rates():
            sim.reset()
            sim.set_state(q, qd)
            sim.step(20)
            return sim.joint_qd.numpy()[:, [3, 5]].copy()

        sim.update_shape_material(0, torsional_friction=.002, rolling_friction=.003, contact_dimension=3)
        np.testing.assert_allclose(rates(), [[4., 5.], [4., 5.]], atol=.02)
        sim.update_shape_material(0, world=1, contact_dimension=4)
        np.testing.assert_allclose(rates(), [[4., 5.], [4., 4.5]], atol=.025)
        sim.update_shape_material(0, world=1, contact_dimension=6)
        np.testing.assert_allclose(rates(), [[4., 5.], [3.25, 4.5]], atol=.025)
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_shape_material(0, world=1, rolling_friction=.004, adhesion=-1.)
        np.testing.assert_allclose(rates(), [[4., 5.], [3.25, 4.5]], atol=.025)
        sim.update_shape_material(0, world=1, torsional_friction=0., rolling_friction=.001)
        np.testing.assert_allclose(rates(), [[4., 5.], [3.75, 5.]], atol=.025)


@pytest.mark.parametrize("law", ["fixed_normal", "bisection", "bisection_desaxce", "bisection_de_saxce", "coulomb_newton"])
def test_python_contact_law_and_tensile_force(law):
    model = sm.Model(gravity=(0, 0, .5), ground=sm.Ground(adhesion=2.0))
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), inertia=(.1, .1, .1),
                                    parent_anchor=sm.Pose(position=(0, 0, .1)))])
    with sm.Sim(model, 1, dt=.005, friction_law=law, preset="newton", contact_regularization=0) as sim:
        for _ in range(40):
            sim.step(1)
        assert abs(float(sim.body_position.numpy()[0, 0, 2]) - .1) < .001


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_body_wrench_wakes_one_world_and_adds_to_free_joint_force(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="free", mass=2., inertia=(2., 2., 2.), angular_damping=0.)])
    with sm.Sim(model, 2, solve_mode=mode, dt=.01, sleeping=True, sleep_steps=2) as sim:
        for _ in range(4):
            sim.step(1)
        np.testing.assert_array_equal(sim.body_awake, [[False], [False]])
        assert sim.body_wrench.shape == (2, 1, 6)
        sim.body_wrench.numpy()[1, 0] = [4., 0., 0., 0., 0., 2.]
        tau = np.zeros((2, 6), np.float32)
        tau[1, 1] = 2.
        sim.step(1)
        expected = np.array([[0.] * 6, [.02, 0., 0., 0., 0., .01]])
        np.testing.assert_allclose(sim.joint_qd.numpy(), expected, atol=2e-6)
        np.testing.assert_array_equal(sim.body_awake, [[False], [True]])
        sim.step(1, joint_torque=tau)
        combined = 2 * expected + tau * .005
        np.testing.assert_allclose(sim.joint_qd.numpy(), combined, atol=2e-6)
        sim.step(1, body_wrench=0., joint_torque=0.)
        np.testing.assert_allclose(sim.joint_qd.numpy(), combined, atol=2e-6)


@pytest.mark.parametrize("mode,contacts", [("serial", "pipeline"), ("colored", "auto")])
def test_live_geometry_retires_only_edited_contact_history(mode, contacts):
    model = sm.Model(ground=sm.Ground(), gravity=(0., 0., -10.))
    for x in (0., 1.):
        model.add_articulation([sm.Link(joint="free", parent_anchor=sm.Pose((x, 0., .1)), shape=sm.Sphere(.1))])
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, preset="newton", dt=1/240,
                contact_matching="latest", contact_matching_pos_threshold=.002) as sim:
        sim.step()
        sim.step()
        before = sim.contact_matches["current"]
        assert len(before) == 4 and np.all(before["previous_index"] >= 0)
        # This displacement is inside the point matching radius. A fresh identity must result from the edit.
        sim.update_shape_geometry(0, pose=sm.Pose((.0001, 0., 0.)), world=1)
        sim.step()
        now = sim.contact_matches["current"]
        assert len(now) == 4
        touched = (now["world"] == 1) & ((now["shape_a"] == 0) | (now["shape_b"] == 0))
        assert np.count_nonzero(touched) == 1
        assert now["previous_index"][touched].item() == -1
        assert np.all(now["previous_index"][~touched] >= 0)


@pytest.mark.parametrize("mode,contacts", [("serial", "pipeline"), ("colored", "auto")])
def test_live_collider_variant_pose_and_reset(mode, contacts):
    model = sm.Model(ground=sm.Ground(), gravity=(0., 0., -10.))
    # Bound the escape velocity when inserting 14 cm of new geometry into the ground.
    # The settled slider height then measures the rotated extent, independent of the transient.
    model.add_articulation([sm.Link(joint="prismatic", axis=(0., 0., 1.), max_depenetration_speed=.25,
                                    parent_anchor=sm.Pose(position=(0., 0., .3)), shape=sm.Sphere(.1))])
    model.add_articulation([sm.Link(joint="fixed", parent_anchor=sm.Pose(position=(4., 0., 2.)),
                                    shape=sm.Box((.20, .04, .03)))])
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, preset="newton", dt=1/240, iterations=12) as sim:
        for _ in range(40):
            sim.step(4)
        np.testing.assert_allclose(sim.body_position.numpy()[:, 0, 2], .1, atol=.001)
        state, clock = sim.joint_q.numpy().copy(), sim.time
        h = 2 ** -.5
        frame = sm.Pose(position=(0., 0., -.04), rotation=(0., h, 0., h))
        sim.update_shape_geometry(0, pose=frame, source=(1, 0), world=1)
        np.testing.assert_array_equal(sim.joint_q.numpy(), state)
        assert sim.time == clock
        sim.step(1)
        assert sim.joint_qd.numpy()[1, 0] > .1
        # The 20 cm axis is now vertical and its centre is 4 cm below the slider.
        for _ in range(90):
            sim.step(4)
        np.testing.assert_allclose(sim.body_position.numpy()[:, 0, 2], [.10, .24], atol=.001)
        sim.reset()
        for _ in range(45):
            sim.step(4)
        np.testing.assert_allclose(sim.body_position.numpy()[:, 0, 2], [.10, .24], atol=.001)
        # A pose-only edit keeps the box in the selected world and restores its 3 cm vertical extent.
        sim.update_shape_geometry(0, pose=sm.Pose(), world=1)
        for _ in range(45):
            sim.step(4)
        np.testing.assert_allclose(sim.body_position.numpy()[:, 0, 2], [.10, .03], atol=.001)


@pytest.mark.parametrize("mode,contacts", [("serial", "built-in"), ("serial", "pipeline"), ("colored", "auto")])
def test_live_shape_friction_stays_world_local_and_survives_reset(mode, contacts):
    model = sm.Model(gravity=(2, 0, -10), ground=sm.Ground(friction=0.))
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), friction=0., inertia=(1., 1., 1.),
                                    parent_anchor=sm.Pose(position=(0., 0., .1)))])
    with sm.Sim(model, 2, dt=.01, preset="newton", solve_mode=mode, contacts=contacts,
                iterations=4, friction_anchor_beta=0.) as sim:
        sim.step(1)
        q = sim.joint_q.numpy()
        before = q.copy(), sim.time
        sim.update_shape_material(0, friction=2., world=1)
        np.testing.assert_array_equal(q, before[0])
        assert sim.time == before[1]
        sim.step(1)
        assert sim.joint_qd.numpy()[0, 0] > .038
        assert sim.joint_qd.numpy()[1, 0] < .003
        sim.reset()
        sim.step(1)
        assert sim.joint_qd.numpy()[0, 0] > .019
        assert sim.joint_qd.numpy()[1, 0] < .002
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_shape_material(-1, restitution=2.)
        sim.update_shape_material(-1, friction=2.)
        sim.reset()
        sim.step(1)
        assert max(sim.joint_qd.numpy()[:, 0]) < .002


@pytest.mark.parametrize("mode,contacts", [("serial", "built-in"), ("serial", "pipeline"), ("colored", "auto")])
def test_live_shape_restitution_changes_the_next_impact(mode, contacts):
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0., restitution=0.))
    model.add_articulation([sm.Link(joint="free", mass=1., shape=sm.Sphere(.1), restitution=0.,
                                    inertia=(1., 1., 1.), parent_anchor=sm.Pose(position=(0., 0., .1)))])
    with sm.Sim(model, 2, dt=.005, solve_mode=mode, contacts=contacts, preset="newton") as sim:
        q = sim.joint_q.numpy().copy()
        qd = sim.joint_qd.numpy().copy()
        qd[:, 2] = -2.
        sim.set_state(q, qd)
        sim.update_shape_material(0, restitution=1., world=1)
        sim.step(1)
        assert abs(sim.joint_qd.numpy()[0, 2]) < .03
        assert sim.joint_qd.numpy()[1, 2] > .45


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("initially_kinematic", [False, True])
def test_change_prescription_reverses_response_without_losing_state(mode, initially_kinematic):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="prismatic", axis=(0, 1, 0), mass=1.),
        sm.Link(parent=0, joint="prismatic", axis=(1, 0, 0), mass=2., armature=1., kinematic=initially_kinematic)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01, update_mass_matrix_interval=100) as sim:
        sim.step(1, joint_torque=[[1., 0.], [1., 0.]])
        held_q, held_qd, t = sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy(), sim.time
        sim.set_body_kinematic(1, True, world=1)
        assert sim.time == t
        np.testing.assert_array_equal(held_q, sim.joint_q.numpy())
        np.testing.assert_array_equal(held_qd, sim.joint_qd.numpy())
        sim.step(1, joint_torque=[[0., 3.], [0., 3.]])
        qd = sim.joint_qd.numpy().copy()
        assert qd[0, 1] == pytest.approx(0 if initially_kinematic else .01, abs=1e-6)
        assert qd[1, 1] == pytest.approx(0., abs=1e-6)
        sim.update_joint_dof(1, armature=4., world=1)
        sim.set_body_kinematic(1, False, world=1)
        sim.step(1)
        assert sim.joint_qd.numpy()[1, 1] == pytest.approx(.005, abs=1e-6)
        sim.reset()
        sim.step(1, joint_torque=[[0., 3.], [0., 3.]])
        assert sim.joint_qd.numpy()[1, 1] == pytest.approx(.005, abs=1e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_cross_articulation_closure_parent_release_requires_prescribed_response(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="prismatic"), sm.Link(parent=0, joint="prismatic", axis=(1, 0, 0), kinematic=True)])
    model.add_articulation([sm.Link(joint="free")]).add_constraint(sm.Closure("ball", 1, 2))
    with sm.Sim(model, 1, solve_mode=mode, preset="newton") as sim:
        sim.step(1)
        before = sim.joint_q.numpy().copy(), sim.time
        with pytest.raises(sm.SteelError, match="prescribed parent"):
            sim.set_body_kinematic(1, False)
        np.testing.assert_array_equal(sim.joint_q.numpy(), before[0])
        assert sim.time == before[1]


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_promoting_initially_elided_kinematic_free_body_is_rejected(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="free", kinematic=True)])
    # Newton retains a full response if no other articulation responds in the world.
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", dt=.01) as sim:
        sim.set_body_kinematic(0, False)
        sim.step(1, joint_torque=[[1., 0., 0., 0., 0., 0.]])
        assert sim.joint_qd.numpy()[0, 0] == pytest.approx(.01, abs=1e-5)
    model.add_articulation([sm.Link(joint="revolute")])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton") as sim:
        with pytest.raises(sm.SteelError, match="response-elided"):
            sim.set_body_kinematic(0, False)


@pytest.mark.parametrize("mode,contacts", [("serial", "built-in"), ("serial", "pipeline"), ("colored", "auto")])
def test_live_prescription_released_link_contacts_existing_ground(mode, contacts):
    model = sm.Model(gravity=(0, 0, -10), ground=sm.Ground()).add_articulation([
        sm.Link(joint="fixed"),
        sm.Link(parent=0, joint="prismatic", axis=(0, 0, 1), parent_anchor=sm.Pose((0, 0, .25)),
                kinematic=True, shape=sm.Sphere(.1))])
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, preset="newton", dt=.01) as sim:
        sim.step(2)
        sim.set_body_kinematic(1, False, world=1)
        for _ in range(2):
            sim.step(25)
        z = sim.body_position.numpy()[:, 1, 2]
        assert z[0] == pytest.approx(.25, abs=1e-5)
        assert z[1] == pytest.approx(.1, abs=.004)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_change_body_gravity_after_factor_keeps_untouched_replica(mode):
    model = sm.Model(gravity=(0, 0, -10)).add_articulation([sm.Link(joint="prismatic")])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01, update_mass_matrix_interval=100) as sim:
        sim.step(1)
        sim.set_body_gravity(0, False, world=1)
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [-.2, -.1], atol=1e-5)
        sim.set_body_gravity(0, True, world=1)
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [-.3, -.2], atol=1e-5)


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("floating_tree", [False, True])
def test_live_free_frames_match_fresh_rotated_anchor_after_step_and_reset(tmp_path, mode, floating_tree):
    parent = sm.Pose((.2, -.1, .3), (0., 0., 2. ** -.5, 2. ** -.5))
    child = sm.Pose((-.04, .03, .02), (.5, 0., 0., 3. ** .5 / 2))
    def make(p, c):
        links = [sm.Link(joint="free", parent_anchor=p, child_anchor=c, mass=1.,
                         inertia=(.1, .15, .2), com=(.03, -.02, .01))]
        if floating_tree:
            links.append(sm.Link(joint="revolute", parent=0, mass=.2,
                                 parent_anchor=sm.Pose((.2, 0., 0.)), axis=(0., 1., 0.)))
        return sm.Model(gravity=(0., 0., -2.)).add_articulation(links)

    # These collisionless source scenes were exported from the pinned Newton solver with
    # independent parent/child frames. Their step samples use a 0.7 N parent-X effort.
    name = "rotated_free_tree" if floating_tree else "rotated_free_root"
    data = json.loads((Path(__file__).parent / "fixtures" / f"{name}.json").read_text())
    (tmp_path / "scene.json").write_text(json.dumps(data))
    (tmp_path / "scene.bin").write_bytes(b"")
    opts = dict(solve_mode=mode, preset="newton", dt=1 / 240, iterations=8)
    with sm.Sim(make(sm.Pose(), sm.Pose()), 2, **opts) as live, sm.Sim(sm.load(tmp_path), 1, **opts) as fresh:
        effort = np.zeros((1, fresh.dofs_per_world), dtype=np.float32)
        effort[0, 0] = .7
        fresh.step(1, joint_torque=effort)
        np.testing.assert_allclose(fresh.joint_q.numpy()[0], data["info"]["step_q"], atol=8e-6)
        np.testing.assert_allclose(fresh.joint_qd.numpy()[0], data["info"]["step_qd"], atol=8e-6)
        expected_xyz = np.asarray(data["info"]["step_body_q"])[:, :3]
        np.testing.assert_allclose(fresh.body_position.numpy()[0, :, :3], expected_xyz, atol=3e-6)
        q = live.joint_q.numpy()[:1].copy()
        q[0, :7] = (.07, -.05, .4, 0., 0., 0., 1.)
        rate = np.zeros((1, live.dofs_per_world), dtype=np.float32)
        rate[0, :6] = (.3, -.2, .1, .4, -.3, .2)
        live.set_state(np.repeat(q, 2, axis=0), np.repeat(rate, 2, axis=0))
        # Consume a step before editing and keep its joint coordinates and generalized velocity.
        live.step()
        start_q = live.joint_q.numpy()[1:2].copy()
        start_v = live.joint_qd.numpy()[1:2].copy()
        live.update_link_frames(0, parent=parent, child=child, world=1)
        fresh.set_state(start_q, start_v)
        for reset in (False, True):
            if reset:
                fresh.set_state(q, rate)
                live.reset([False, True])
            for sim in (live, fresh):
                sim.joint_torque.numpy()[:, 0] = .7
                sim.step(8)
            for field in ("joint_q", "joint_qd", "body_position", "body_rotation"):
                np.testing.assert_allclose(getattr(live, field).numpy()[1], getattr(fresh, field).numpy()[0],
                                           rtol=2e-5, atol=5e-5, err_msg=field)
            assert np.linalg.norm(live.body_position.numpy()[0, 0, :3]
                                  - live.body_position.numpy()[1, 0, :3]) > .1


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_changed_joint_frames_and_com_match_fresh_factor_off_cadence(mode):
    # Newton's notify-model-changed regression changes the child anchor after the first factor.
    # The analytic hinge response also checks the parallel-axis shift after a selected COM edit.
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="revolute", mass=2., inertia=(.25, .25, .25))])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01, update_mass_matrix_interval=100) as sim:
        sim.step(1)
        q, qd, time = sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy(), sim.time
        sim.update_link_frames(0, parent=sm.Pose((.1, 0, 0)), child=sm.Pose((-.5, 0, 0)), com=(.25, 0, 0), world=1)
        assert sim.time == time
        np.testing.assert_array_equal(q, sim.joint_q.numpy())
        np.testing.assert_array_equal(qd, sim.joint_qd.numpy())
        for _ in range(2):
            sim.step(1, joint_torque=1.)
            rates = sim.joint_qd.numpy()[:, 0]
            np.testing.assert_allclose(rates, [.01 / .25, .01 / (.25 + 2 * .75 ** 2)], atol=1e-5)
            assert sim.body_position.numpy()[1, 0, 0] == pytest.approx(.6, abs=1e-4)
            sim.reset()


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_body_drag_and_speed_caps_follow_free_root_motion(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="free", inertia=(1., 1., 1.))])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01) as sim:
        q = sim.joint_q.numpy().copy()
        rates = np.tile([2., -.5, 0., 0., 0., 4.], (2, 1))
        sim.set_state(q, rates)
        sim.update_body_motion(0, linear_damping=2., angular_damping=3., world=1)
        sim.step(1)
        baseline = sim.joint_qd.numpy()[0].copy()
        np.testing.assert_allclose(sim.joint_qd.numpy()[1], [1.96, -.49, 0., 0., 0., 3.88], atol=2e-5)
        assert baseline[0] == pytest.approx(2.)
        sim.update_body_motion(0, linear_damping=0., angular_damping=0., max_linear_speed=1., max_angular_speed=.75, world=1)
        sim.set_state(q, rates)
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy()[1], [1., -.5, 0., 0., 0., .75], atol=3e-5)
        np.testing.assert_allclose(sim.joint_qd.numpy()[0], baseline, atol=2e-5)
        sim.reset()
        sim.set_state(q, rates)
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy()[1, [0, 5]], [1., .75], atol=3e-5)
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_body_motion(0, linear_damping=-1., max_linear_speed=.1, world=1)
        sim.update_body_motion(0, max_linear_speed=np.inf, max_angular_speed=0., world=1)
        sim.set_state(q, rates)
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy()[1], rates[1], atol=2e-5)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_body_correction_cap_limits_next_contact(mode):
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground()).add_articulation([
        sm.Link(joint="free", mass=1., shape=sm.Sphere(.1), parent_anchor=sm.Pose((0, 0, .08)))])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01) as sim:
        sim.update_body_motion(0, max_depenetration_speed=.05, world=1)
        sim.step(1)
        speed = sim.joint_qd.numpy()[:, 2]
        assert speed[0] > .15
        assert speed[1] == pytest.approx(.05, abs=3e-5)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_first_live_spring_and_speed_cap_match_the_authored_force(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="prismatic", mass=2.)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01, update_mass_matrix_interval=100) as sim:
        sim.set_state([[1.], [1.]], [[.5], [.5]])
        sim.update_joint_dof(0, passive_stiffness=4., passive_damping=.5, spring_reference=.25, world=1)
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [.5, .5 - .01 * (4 * .75 + .5 * .5) / 2], atol=1e-5)
        sim.update_joint_dof(0, passive_stiffness=0, passive_damping=0, world=1)
        sim.set_joint_limits(0, velocity=.1, world=1)
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [.5, .1], atol=1e-5)


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("explicit", [False, True])
def test_first_live_drive_respects_the_original_effort_cap(mode, explicit):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="prismatic", mass=2., effort_limit=.2, clamp_explicit_drive_effort=explicit)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01) as sim:
        sim.step(1)
        sim.update_joint_dof(0, stiffness=10., world=1)
        sim.set_joint_limits(0, velocity=2., world=1)
        sim.step(1, target_pos=1.)
        qd = sim.joint_qd.numpy()[:, 0]
        assert qd[0] == pytest.approx(0., abs=1e-7)
        assert qd[1] == pytest.approx(.001, abs=2e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("augmented", [False, True], ids=["rows", "augmented"])
@pytest.mark.parametrize("initial_cap", [5., float("inf")], ids=["bounded", "initially_unbounded"])
def test_live_drive_effort_limit_matches_pinned_newton(mode, augmented, initial_cap):
    # Pinned SolverSteel 8e248b6, test_limits_drives._build_slider on Warp CPU.
    # Each sample starts at rest after editing joint_effort_limit on the same solver.
    unbounded = .454993963 if augmented else .454993904
    per_newton = .003699138 if augmented else .003968255
    reference = 5 * per_newton if np.isfinite(initial_cap) else unbounded
    model = sm.Model(gravity=(0., 0., 0.)).add_articulation([
        sm.Link(joint="prismatic", axis=(1., 0., 0.), mass=2., armature=.1, stiffness=400., damping=15.,
                effort_limit=initial_cap, clamp_explicit_drive_effort=augmented)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=1/120, iterations=16,
                update_mass_matrix_interval=100) as sim:
        sim.step(1)
        sim.set_joint_limits(0, effort=1., world=1)
        sim.step(1, target_pos=.3, target_vel=.2)
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [reference, per_newton], atol=1e-6)
        # Finite positive caps bound the drive, while zero, negative and infinity release it.
        for cap, expected in [(0., unbounded), (float("inf"), unbounded), (-2., unbounded), (2., 2 * per_newton)]:
            q, qd, clock = sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy(), sim.time
            sim.set_joint_limits(0, effort=cap, world=1)
            np.testing.assert_array_equal(sim.joint_q.numpy(), q)
            np.testing.assert_array_equal(sim.joint_qd.numpy(), qd)
            assert sim.time == clock
            sim.reset()
            sim.step(1)
            np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [reference, expected], atol=1e-6)
        with pytest.raises(sm.InvalidArgumentError):
            sim.set_joint_limits(0, effort=float("nan"))
        sim.set_joint_limits(0, effort=1.)
        sim.reset()
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [per_newton, per_newton], atol=1e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("kind", ["slider", "hinge", "linear", "angular"])
def test_live_joint_axis_matches_pinned_newton_wrench(mode, kind):
    # Pinned 8e248b6 CPU, 1/240 s from rest at nonzero coordinates; the axes of one
    # running solver change between samples. Read back the body's full position or rotation.
    samples = {
        "linear": [
            ([0.001190476, -0.000793651], [0.170004964, -0.130003303, 0.0]),
            ([0.001353928, -0.000291706], [0.093519635, -0.101981342, -0.025495335]),
            ([0.00161111, 1.2189e-05], [0.081617765, -0.161268979, -0.005732208]),
        ],
        "angular": [
            ([0.002739919, 0.003821452], [0.084724113, -0.064711787, -0.005514158, 0.994285583]),
            ([0.001192912, 0.003466718], [0.059952103, -0.085535556, -0.022026576, 0.994285822]),
            ([-0.000488211, 0.003503092], [0.044424146, -0.096602976, -0.009460792, 0.99428612]),
        ],
        "hinge": [
            ([0.002777778], [0.084903449, 0.0, 0.0, 0.99638921]),
            ([0.004406152], [0.049954802, 0.066606395, 0.016651599, 0.996388912]),
            ([-0.000201592], [0.078952856, -0.02960732, 0.009869107, 0.996389687]),
        ],
        "slider": [
            ([0.001190476], [0.170004964, 0.0, 0.0]),
            ([0.000466943], [0.100020386, 0.133360505, 0.033340126]),
            ([0.001614551], [0.158103034, -0.059288643, 0.019762879]),
        ],
    }[kind]
    d6 = kind in ("linear", "angular")
    if d6:
        axes = [sm.JointAxis((1, 0, 0), armature=.1), sm.JointAxis((0, 1, 0), armature=.1)]
        args = {"joint": "d6", f"{kind}_axes": axes}
    else:
        args = {"joint": "revolute" if kind == "hinge" else "prismatic", "axis": (1, 0, 0), "armature": .1}
    link = sm.Link(mass=2., inertia=(.35, .56, .72), **args)
    model = sm.Model(gravity=(0., 0., 0.)).add_articulation([link])
    direction1, direction2 = (.6, .8, .2), (.8, -.3, .1)
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=1/240, iterations=16,
                update_mass_matrix_interval=100) as sim:
        start = np.array([[.17, -.13] if d6 else [.17]] * 2, dtype=np.float32)
        sim.set_state(start, np.zeros_like(start))
        sim.step(1)
        for i, (dof, direction) in enumerate([(int(d6), direction1), (0, direction2)], start=1):
            q, v, time = sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy(), sim.time
            sim.set_joint_axis(dof, direction, world=1)
            np.testing.assert_array_equal(sim.joint_q.numpy(), q)
            np.testing.assert_array_equal(sim.joint_qd.numpy(), v)
            assert sim.time == time
            if i == 2:
                sim.reset()
            sim.step(1, body_wrench=[.6, -.4, 1., .3, .7, -.5])
            actual_pose = (sim.body_rotation.numpy()[:, 0, :] if kind in ("angular", "hinge")
                           else sim.body_position.numpy()[:, 0, :3])
            for world, index in ((0, 0), (1, i)):
                qd, pose = samples[index]
                np.testing.assert_allclose(sim.joint_qd.numpy()[world], qd, atol=2e-6)
                np.testing.assert_allclose(actual_pose[world], pose, atol=3e-6)
        with pytest.raises(sm.InvalidArgumentError):
            sim.set_joint_axis(0, [0., 0., 0.])


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_scalar_limits_stop_only_the_selected_replica(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="prismatic", axis=(1., 0., 0.), velocity_limit=3.)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01) as sim:
        sim.set_joint_limits(0, lower=-.1, upper=.02, velocity=.3, world=1)
        for _ in range(50):
            sim.step(1, joint_torque=8.)
        q = sim.joint_q.numpy().copy()
        assert q[0, 0] > .4
        assert q[1, 0] == pytest.approx(.02, abs=.003)
        sim.set_joint_limits(0, upper=float("inf"), velocity=.2, world=1)
        for _ in range(20):
            sim.step(1)
        assert sim.joint_q.numpy()[1, 0] > .035
        assert sim.joint_qd.numpy()[1, 0] == pytest.approx(.2, abs=.002)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_dof_properties_refresh_without_reset(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="prismatic", axis=(1., 0., 0.), mass=2., inertia=(1., 1., 1.),
                armature=1., stiffness=1., damping=.5, passive_damping=.1)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01) as sim:
        sim.step(1, joint_torque=3., target_pos=0.)
        q, qd = sim.joint_q.numpy(), sim.joint_qd.numpy()
        before = q.copy(), qd.copy(), sim.time
        sim.update_joint_dof(0, armature=5., stiffness=4., damping=.8, passive_damping=.1, world=1)
        np.testing.assert_array_equal(q, before[0])
        np.testing.assert_array_equal(qd, before[1])
        assert before[2] == sim.time
        sim.step(1)
        for w, (inertia, ke, kd) in enumerate([(3., 1., .5), (7., 4., .8)]):
            # Augmented drive implicit in the predictor; the small passive viscous term is explicit.
            v = before[1][w, 0]
            dv = .01 * (3. - ke * (before[0][w, 0] + .01 * v) - (kd + .1) * v) / (inertia + .01 * kd + .0001 * ke)
            assert qd[w, 0] == pytest.approx(v + dv, abs=3e-5)
        sim.update_joint_dof(0, stiffness=0., damping=0., passive_stiffness=2., spring_reference=.4)
        sim.reset()
        sim.step(1, joint_torque=0.)
        np.testing.assert_allclose(qd[:, 0], [.008 / 3., .008 / 7.], atol=2e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_inertia_refreshes_only_selected_world_and_keeps_state(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="free", mass=1., inertia=(1., 1., 1.), angular_damping=0.)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01) as sim:
        positions = sim.joint_q.numpy()
        velocity = sim.joint_qd.numpy()
        sim.step(1, body_wrench=[2., 0., 0., 0., 0., 3.])
        before = positions.copy(), velocity.copy(), sim.time
        sim.set_body_inertia(0, mass=2., inertia=(2., 3., 6.), world=1)
        np.testing.assert_array_equal(positions, before[0])
        np.testing.assert_array_equal(velocity, before[1])
        assert sim.time == before[2]
        with pytest.raises(sm.InvalidArgumentError):
            sim.set_body_inertia(0, mass=3., inertia=(1., -1., 1.), world=0)
        sim.step(1)
        np.testing.assert_allclose(velocity[:, [0, 5]] - before[1][:, [0, 5]],
                                   [[.02, .03], [.01, .005]], atol=3e-6)
        sim.reset()
        sim.step(1)
        np.testing.assert_allclose(velocity[:, [0, 5]], [[.02, .03], [.01, .005]], atol=3e-6)
        sim.set_body_inertia(0, mass=4., inertia=(2., 3., 3.))
        before = velocity.copy()
        sim.step(1)
        np.testing.assert_allclose(velocity[:, [0, 5]] - before[:, [0, 5]],
                                   [[.005, .01], [.005, .01]], atol=3e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_full_inertia_on_imported_rotated_free_root(tmp_path, mode):
    # The source already needs a principal-frame rebase. Its free parent and child frames
    # are also independently rotated. Both matrices below are in the original link frame.
    data = json.loads((Path(__file__).parent / "fixtures" / "rotated_free_root.json").read_text())
    data["gravity"] = [0., 0., 0.]
    data["bodies"]["inertia"][0] = [.18, .065, .01, .065, .29, .02, .01, .02, .34]
    (tmp_path / "scene.json").write_text(json.dumps(data))
    (tmp_path / "scene.bin").write_bytes(b"")
    edited = [[.27, -.09, .015], [-.09, .19, .03], [.015, .03, .24]]
    # Pinned SolverSteel 8e248b6 (Warp CPU), from rest under a world torque at COM.
    # The second row applies BODY_INERTIAL_PROPERTIES to the live tensor before stepping.
    reference = [[-.003518405, -.007310812, .014273550], [-.018111819, -.013010181, .032856137]]
    with sm.Sim(sm.load(tmp_path), 2, solve_mode=mode, preset="newton", dt=1 / 240,
                update_mass_matrix_interval=100) as sim:
        sim.step(1)
        q = sim.joint_q.numpy().copy()
        time = sim.time
        sim.set_body_inertia(0, mass=1., inertia=edited, world=1)
        for invalid in ([[1., .3, 0.], [0., 1., 0.], [0., 0., 1.]],
                        [[1., 2., 0.], [2., 1., 0.], [0., 0., 1.]]):
            with pytest.raises(sm.InvalidArgumentError):
                sim.set_body_inertia(0, mass=1., inertia=invalid, world=1)
        np.testing.assert_array_equal(sim.joint_q.numpy(), q)
        assert sim.time == time
        sim.step(1, body_wrench=[0., 0., 0., .6, -.4, 1.])
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 3:], reference, atol=3e-6)
        sim.reset()
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 3:], reference, atol=3e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_full_inertia_on_diagonal_hinge(mode):
    axis = 2. ** -.5
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="revolute", axis=(axis, axis, 0.), mass=1., inertia=(1., 1., 1.))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", dt=.01, update_mass_matrix_interval=100) as sim:
        sim.step(1)
        sim.set_body_inertia(0, mass=1., inertia=[[2., .5, 0.], [.5, 3., 0.], [0., 0., 4.]])
        sim.step(1, joint_torque=3.)
        # The hinge moment is axis.T I axis = 3 kg m².
        np.testing.assert_allclose(sim.joint_qd.numpy(), [[.01]], atol=2e-6)
        sim.set_body_inertia(0, mass=1., inertia=(1., 1., 1.))
        sim.step(1)
        np.testing.assert_allclose(sim.joint_qd.numpy(), [[.04]], atol=2e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_distal_body_wrench_accelerates_hinge_about_link_com(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="revolute", axis=(0., 0., 1.), mass=1., inertia=(1., 1., 1.)),
        sm.Link(joint="fixed", parent=0, parent_anchor=sm.Pose(position=(.5, 0., 0.)),
                com=(.5, 0., 0.), mass=2., inertia=(2., 2., 2.))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", dt=.01) as sim:
        sim.step(1, body_wrench=[[0.] * 6, [0., 6., 0., 0., 0., 4.]])
        np.testing.assert_allclose(sim.joint_qd.numpy(), [[.02]], atol=2e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_local_world_gravity_drives_free_and_articulated_bodies_after_reset(mode):
    model = sm.Model(gravity=(0., 0., 0.))
    model.add_articulation([sm.Link(joint="free", mass=1.)])
    model.add_articulation([sm.Link(joint="prismatic", axis=(0, 1, 0), mass=1.)])
    model.add_articulation([sm.Link(joint="fixed", mass=2.)])
    model.add_articulation([sm.Link(joint="prismatic", axis=(1, 0, 0), mass=1., gravity_scale=0.)])
    initial = np.array([[0., -4., 0.], [0., 0., 9.], [-3., 0., 0.]], np.float32)
    with sm.Sim(model, 3, solve_mode=mode, dt=.01, preset="newton", observables="body_parent_f",
                world_parameters=sm.WorldParameters(gravity=initial)) as sim:
        def check(gravity):
            sim.step(1)
            qd = sim.joint_qd.numpy()
            np.testing.assert_allclose(qd[:, :3], gravity * .01, atol=2e-6)
            np.testing.assert_allclose(qd[:, 6], gravity[:, 1] * .01, atol=2e-6)
            np.testing.assert_allclose(qd[:, 7], 0., atol=2e-6)
            np.testing.assert_allclose(sim.body_parent_f[:, 2, :3], -2 * gravity, atol=2e-4)

        check(initial)
        sim.set_gravity([1., 2., 3.], world=1)
        sim.reset()
        updated = initial.copy()
        updated[1] = (1., 2., 3.)
        check(updated)
        sim.set_gravity([4., 0., 0.])
        sim.reset()
        check(np.tile([4., 0., 0.], (3, 1)))


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_local_gravity_edit_wakes_only_changed_world(mode):
    model = sm.Model(gravity=(0., 0., 0.)).add_articulation([sm.Link(joint="free")])
    with sm.Sim(model, 2, solve_mode=mode, dt=.01, sleeping=True, sleep_steps=2) as sim:
        for _ in range(4):
            sim.step(1)
        np.testing.assert_array_equal(sim.body_awake, [[False], [False]])
        sim.set_gravity([2., 0., 0.], world=1)
        sim.step(1)
        np.testing.assert_array_equal(sim.body_awake, [[False], [True]])
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [0., .02], atol=2e-6)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_load_selected_newton_world_as_independent_model(tmp_path, mode):
    import json
    import shutil

    folder = Path(__file__).resolve().parents[2] / "Conformance" / "golden" / "multi_world"
    scene = json.loads((folder / "scene.json").read_text())
    # Give world 2 a different kinematic tree while keeping the original flat Newton state.
    scene["joints"]["parent"][8] = -1
    scene["joints"]["articulation"][8] = 100
    (tmp_path / "scene.json").write_text(json.dumps(scene))
    shutil.copyfile(folder / "scene.bin", tmp_path / "scene.bin")
    model = sm.load(tmp_path, world=2)
    with sm.Sim(model, 1, solve_mode=mode, preset="newton") as sim:
        sim.step(1)
        assert sim.links_per_world == 3
        assert np.isfinite(sim.joint_qd.numpy()).all()
    with pytest.raises(sm.InvalidArgumentError, match="local world"):
        sm.load(tmp_path, world=4)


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


@pytest.mark.parametrize("mode,source", [("serial","built-in"), ("serial","pipeline"), ("colored","auto")])
def test_speculative_gate_matches_newton_closing_speed_and_gap(mode, source):
    # Cases mirror Newton's tests/test_speculative_contacts.py. A static inflated gap
    # would accept diverging pairs. Adding the two gaps would accept case five.
    cases = [(10., .3, 0., .02, .25, 1), (-10., .3, 0., .02, .25, 0),
             (0., .3, 0., .02, .25, 0), (10., .3, 0., .005, .25, 0),
             (1., .33, .05, .05, .25, 0), (1., .33, .05, .15, .25, 1),
             (10., .3, 0., .02, .04, 0), (-10., .28, .05, .02, 0., 1)]
    for speed, separation, gap, dt, cap, expected in cases:
        model = sm.Model(gravity=(0.,0.,0.))
        for x in (0.,separation):
            model.add_articulation([sm.Link(joint="free", colliders=[sm.Collider(sm.Sphere(.1),gap=gap)],
                                            parent_anchor=sm.Pose((x,0.,0.)))])
        with sm.Sim(model, 1, dt=dt, solve_mode=mode, contacts=source, preset="newton",
                    speculative_contact_gap_max=cap, contact_matching="latest") as sim:
            velocity = np.zeros_like(sim.joint_qd.numpy())
            velocity[0,0] = speed
            sim.set_state(sim.joint_q.numpy().copy(), velocity)
            sim.step()
            assert len(sim.contact_matches["current"]) == expected, (speed,separation,gap,dt,cap)


@pytest.mark.parametrize("mode,source", [("serial","built-in"), ("serial","pipeline"), ("colored","auto")])
def test_rotating_box_predicts_only_the_approaching_edge(mode, source):
    model = sm.Model(gravity=(0.,0.,0.),ground=sm.Ground(gap=0.)).add_articulation([
        sm.Link(joint="free",colliders=[sm.Collider(sm.Box((.3,.12,.1)),gap=0.)],
                parent_anchor=sm.Pose((0.,0.,.12)))])
    with sm.Sim(model,1,dt=.04,solve_mode=mode,contacts=source,preset="newton",speculative_contact_gap_max=.05,
                observables=["contact_f"]) as sim:
        velocity = np.zeros_like(sim.joint_qd.numpy())
        velocity[0,4] = 3.
        sim.set_state(sim.joint_q.numpy().copy(),velocity)
        sim.step()
        contacts = sim.contact_forces
        assert len(contacts) == 2
        np.testing.assert_allclose(contacts["point"][:,0], .3, atol=1e-5)


@pytest.mark.parametrize("mode", ["serial","colored"])
def test_predictive_terrain_bounds_contacts_and_rejects_departure(mode):
    model = sm.Model(gravity=(0.,0.,0.), heightfields=[sm.Heightfield(np.zeros((6,6)),(1.,1.),gap=0.)])
    model.add_articulation([sm.Link(joint="free", colliders=[sm.Collider(sm.Box((.60,.61,.075)),gap=0.)],
                                    parent_anchor=sm.Pose((.13,.12,.095)))])
    capacity = {"max_contact_pairs_per_world":256,"max_rows_per_world":1024} if mode == "serial" else {}
    for speed, reduced, bounds in [(3.,True,(0,0)),(-3.,False,(8,256)),(-3.,True,(1,7))]:
        with sm.Sim(model,1,dt=.01,solve_mode=mode,preset="newton",speculative_contact_gap_max=.05,
                    reduce_heightfield_contacts=reduced,body_pair_reduction=False,contact_matching="latest",**capacity) as sim:
            velocity = np.zeros_like(sim.joint_qd.numpy())
            velocity[0,2] = speed
            sim.set_state(sim.joint_q.numpy().copy(),velocity)
            sim.step()
            count = len(sim.contact_matches["current"])
            assert bounds[0] <= count <= bounds[1], (speed,reduced,count)


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("settings, message", [
    ({"contact_matching_body_frame": True}, "contact_matching_body_frame"),
    ({"contact_matching_pos_threshold": .02}, "contact_matching_pos_threshold"),
    ({"contact_matching_normal_dot_threshold": .9}, "contact_matching_normal_dot_threshold"),
    ({"contact_matching": "latest", "contact_matching_pos_threshold": 1e30}, "contact_matching_pos_threshold"),
    ({"contact_matching": "latest", "contact_matching_pos_threshold": 1e-100}, "contact_matching_pos_threshold"),
    ({"body_pair_reduction": False, "body_pair_cell_size": .5}, "body_pair_cell_size"),
])
def test_contact_preparation_rejects_inactive_or_unrepresentable_settings(mode, settings, message):
    model = sm.Model().add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1))])
    with pytest.raises(sm.InvalidArgumentError, match=message):
        sm.Sim(model, 1, solve_mode=mode, **settings)


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("matching", ["latest", "sticky"])
def test_geometric_match_reports_persistence_and_reset(mode, matching):
    model = sm.Model(ground=sm.Ground(), gravity=(0., 0., 0.)).add_articulation([
        sm.Link(joint="free", shape=sm.Box((.1, .1, .1)), parent_anchor=sm.Pose((0., 0., .1)))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", contact_matching=matching,
                contact_matching_body_frame=True, contact_warmstart=True, body_pair_reduction=False) as sim:
        sim.step()
        first = sim.contact_matches
        assert len(first["new"]) >= 3 and not len(first["broken"])
        sim.step()
        second = sim.contact_matches
        assert not len(second["new"]) and not len(second["broken"])
        assert sorted(second["current"]["previous_index"].tolist()) == list(range(len(first["current"])))
        sim.reset_history()
        sim.step()
        assert sim.contact_matches["current"]["previous_index"].tolist() == [-1] * len(first["current"])


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_geometric_matching_can_follow_two_translating_bodies(mode):
    model = sm.Model(gravity=(0., 0., 0.))
    for z in (0., .19999):
        model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), parent_anchor=sm.Pose((0.,0.,z)))])
    for body_frame, expected in [(False, -2), (True, 0)]:
        with sm.Sim(model, 1, dt=.01, solve_mode=mode, preset="newton", contact_matching="latest",
                    contact_matching_body_frame=body_frame) as sim:
            q = sim.joint_q.numpy().copy()
            qd = np.zeros_like(sim.joint_qd.numpy())
            qd[0,[0,6]] = 1.
            sim.set_state(q, qd)
            sim.step()
            assert sim.contact_matches["current"]["previous_index"].tolist() == [-1]
            sim.step()
            assert sim.contact_matches["current"]["previous_index"].tolist() == [expected]


@pytest.mark.parametrize("source", ["built-in", "pipeline"])
def test_geometric_matching_preserves_world_history_across_branch_and_restore(source):
    model = sm.Model(gravity=(0.,0.,0.), ground=sm.Ground()).add_articulation([
        sm.Link(joint="free", shape=sm.Box((.1,.1,.1)), parent_anchor=sm.Pose((0.,0.,.1)))])
    with sm.Sim(model, 2, contacts=source, preset="newton", contact_matching="latest") as sim:
        sim.step()
        sim.step()
        snap = sim.snapshot(worlds=[0])
        sim.reset_history([False, True])
        sim.step()
        contacts = sim.contact_matches["current"]
        assert np.all(contacts["previous_index"][contacts["world"] == 0] >= 0)
        assert np.all(contacts["previous_index"][contacts["world"] == 1] == -1)
        sim.restore(snap, worlds=[1])
        sim.step()
        assert np.all(sim.contact_matches["current"]["previous_index"] >= 0)
        sim.reset_history([True,False])
        sim.branch(1, [0])
        sim.step()
        assert np.all(sim.contact_matches["current"]["previous_index"] >= 0)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_compound_body_reduction_keeps_material_boundaries(mode):
    positions = [(-.2,-.2), (.2,-.2), (.2,.2), (-.2,.2), (0.,0.)]
    def count(grouped, middle):
        model = sm.Model(ground=sm.Ground()).add_articulation([sm.Link(joint="free", parent_anchor=sm.Pose((0.,0.,.097)),
            colliders=[sm.Collider(sm.Sphere(.1), pose=sm.Pose((x,y,0.)), friction=middle if i==4 else .1)
                       for i,(x,y) in enumerate(positions)])])
        with sm.Sim(model, 1, solve_mode=mode, preset="newton", body_pair_cell_size=2. if grouped else None, body_pair_reduction=grouped,
                    observables=["contact_f"]) as sim:
            sim.step()
            return len(sim.contact_forces)
    assert (count(False,.1), count(True,.1), count(True,.3)) == (5, 4, 5)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_compound_material_splits_and_rejoins_selected_world(mode):
    positions = [(-.2,-.2), (.2,-.2), (.2,.2), (-.2,.2), (0.,0.)]
    model = sm.Model(gravity=(0.,0.,-10.), ground=sm.Ground()).add_articulation([
        sm.Link(joint="free", mass=1., parent_anchor=sm.Pose((0.,0.,.1)),
                colliders=[sm.Collider(sm.Sphere(.1), pose=sm.Pose((x,y,0.)), friction=.1)
                           for x,y in positions])])
    with sm.Sim(model,2,solve_mode=mode,preset="newton",body_pair_reduction=True,body_pair_cell_size=2.,
                iterations=32,dt=.002,contact_matching="latest",observables=["contact_f"]) as sim:
        def forces(counts):
            sim.step()
            rows = sim.contact_forces
            for w, count in enumerate(counts):
                hits = rows[rows["world"] == w]
                assert len(hits) == count
                assert np.abs(hits["force"][:,2]).sum() == pytest.approx(10.,rel=.02)
        forces([4,4])
        sim.update_shape_material(0,4,friction=.3,world=1)
        forces([4,5])
        matches = sim.contact_matches["current"]
        assert (matches["previous_index"][matches["world"] == 0] >= 0).all()
        sim.update_shape_material(0,4,restitution=.4)
        forces([5,5])
        sim.update_shape_material(0,4,restitution=0.)
        forces([4,5])
        sim.update_shape_material(0,4,friction=.1,world=1)
        forces([4,4])


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_heightfield_reduction_preserves_large_support_patch(mode):
    field = sm.Heightfield(np.zeros((6,6)), (1.,1.))
    model = sm.Model(gravity=(0.,0.,-10.), heightfields=[field]).add_articulation([
        sm.Link(joint="free", shape=sm.Box((.60,.61,.075)), parent_anchor=sm.Pose((.13,.12,.07499)))])
    def measure(reduced, grouped):
        capacity = {"max_contact_pairs_per_world": 256, "max_rows_per_world": 1024} if mode == "serial" else {}
        with sm.Sim(model,1, dt=.005, solve_mode=mode, preset="newton", iterations=20, observables=["contact_f"],
                    reduce_heightfield_contacts=reduced, body_pair_reduction=grouped, body_pair_cell_size=2. if grouped else None, **capacity) as sim:
            sim.step()
            c = sim.contact_forces
            assert set(np.where(c["body_a"] == 0, c["shape_b"], c["shape_a"])) == {1}
            load = np.sum(np.where(c["body_a"] == 0, 1., -1.) * c["force"][:,2])
            return len(c), np.ptp(c["point"][:,:2], axis=0), load
    raw, footprint, load = measure(False, False)
    kept, reduced_footprint, reduced_load = measure(True, False)
    assert 8 < kept < raw
    np.testing.assert_allclose(reduced_footprint, footprint, atol=2e-4)
    np.testing.assert_allclose([load, reduced_load], 10.08, atol=.003)
    grouped, _, _ = measure(True, True)
    assert grouped == kept


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_heightfield_variant_moves_all_prisms_and_the_reduction_grid(mode):
    destination = sm.Pose((4., -2., .2), (0., 0., 2**-.5, 2**-.5))
    donor = sm.Pose((12., 0., 0.))
    heights = np.zeros((4, 4))
    copied = np.full((4, 4), .08)
    def observe(edit):
        shape = sm.Heightfield(heights if edit else copied, (.6, .6), pose=sm.Pose() if edit else destination)
        model = sm.Model(gravity=(0., 0., -10.), heightfields=[shape, sm.Heightfield(copied, (.6, .6), pose=donor)])
        model.add_articulation([sm.Link(joint="free", shape=sm.Box((.40, .38, .075)),
                                        parent_anchor=sm.Pose((4.07, -1.95, .355)))])
        budgets = {"max_contact_pairs_per_world": 128, "max_rows_per_world": 512} if mode == "serial" else {}
        with sm.Sim(model, 1, dt=.005, solve_mode=mode, preset="newton", iterations=20,
                    contacts="pipeline" if mode == "serial" else "auto", observables=["contact_f"], **budgets) as sim:
            if edit:
                sim.update_shape_geometry(-1, 0, source=(-1, 1), pose=destination)
            sim.step()
            contacts = sim.contact_forces
            support = np.sum(np.where(contacts["body_a"] == 0, 1., -1.) * contacts["force"][:, 2])
            return len(contacts), np.ptp(contacts["point"][:, :2], axis=0), support
    expected, expected_span, expected_load = observe(False)
    actual, span, load = observe(True)
    assert expected > 4 and actual == expected
    np.testing.assert_allclose(span, expected_span, atol=3e-5)
    np.testing.assert_allclose(load, expected_load, atol=.002)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_heightfield_keeps_cell_diagonal_pose_and_outer_edge(mode):
    # One tilted and one level triangle in the first cell. Rotate their normals into world space.
    origin = np.array([4., -2., 1.])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    field = sm.Heightfield([[0., .4, .4], [0., 0., .4]], (1., 1.),
                           pose=sm.Pose(tuple(origin), (0., 0., 2**-.5, 2**-.5)))
    model = sm.Model(heightfields=[field], gravity=(0., 0., 0.))
    normal = np.array([-.4, .2, 1.])
    normal /= np.linalg.norm(normal)
    points = [([-.35, -.6, .18], normal), ([-.75, .4, 0.], [0., 0., 1.]), ([1.4, 0., .4], [0., 0., 1.])]
    for point, n in points:
        inside = np.array(point) + .096 * np.array(n)
        model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1),
                                        parent_anchor=sm.Pose(tuple(origin + rotation @ inside)))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", observables=["contact_f"]) as sim:
        sim.step()
        contacts = sim.contact_forces
        bodies = np.maximum(contacts["body_a"], contacts["body_b"])
        assert set(bodies.tolist()) == {0, 1}
        terrain_ids = np.where(contacts["body_a"] < 0, contacts["shape_a"], contacts["shape_b"])
        assert terrain_ids.tolist() == [3] * len(bodies)
        for body in (0, 1):
            reported = contacts["normal"][bodies == body]
            np.testing.assert_allclose(np.abs(reported @ (rotation @ points[body][1])), 1., atol=.006)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_small_shared_heightfield_supports_a_box_over_two_seconds(mode):
    field = sm.Heightfield(np.zeros((3, 3)), (.5, .5), pose=sm.Pose((4., -2., 0.)))
    model = sm.Model(heightfields=[field]).add_articulation([
        sm.Link(joint="free", shape=sm.Box((.29, .30, .075)), parent_anchor=sm.Pose((4.13, -1.88, .066)))
    ])
    capacity = dict(max_contact_pairs_per_world=64, max_rows_per_world=256) if mode == "serial" else {}
    with sm.Sim(model, 1, preset="newton", solve_mode=mode, dt=1/240, iterations=10,
                reduce_heightfield_contacts=False, observables=["contact_f"], **capacity) as sim:
        sim.step()
        assert len(sim.contact_forces["force"]) > 0
        for _ in range(60):
            sim.step(substeps=8)
            position = sim.body_position.numpy()[0, 0, :3]
            np.testing.assert_allclose(position[:2], [4.13, -1.88], atol=.025)
            assert .065 < position[2] < .085
        assert np.linalg.norm(sim.joint_qd.numpy()) < .15


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_runtime_contact_gate_changes_the_next_step_without_reset(mode):
    model = sm.Model(gravity=(0., 0., 0.), ground=sm.Ground(gap=.02))
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), gap=.02,
                                    parent_anchor=sm.Pose((0., 0., .11)))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", observables="contact_f",
                contact_gap_gate=.005, contact_friction_gap_max=.001) as sim:
        sim.step()
        assert len(sim.contact_forces) == 0
        before = sim.joint_q.numpy().copy()
        clock = sim.time
        sim.update_step_settings(contact_gap_gate=.025, contact_friction_gap_max=-.001, baumgarte=.3,
                                 relaxation=1.1, velocity_drive_mode="active", contact_speculative_scale=.6,
                                 contact_warmstart_decay=.7, restitution_velocity_threshold=.2, warn_constraint_overflow=False)
        assert not sim.warn_constraint_overflow
        np.testing.assert_array_equal(sim.joint_q.numpy(), before)
        assert sim.time == clock
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_step_settings(contact_gap_gate=.002, contact_friction_gap_max=None, warn_constraint_overflow=True)
        assert not sim.warn_constraint_overflow
        sim.step()
        assert len(sim.contact_forces) == 1
        sim.update_step_settings(contact_gap_gate=.001)
        sim.step()
        assert len(sim.contact_forces) == 0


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


@pytest.mark.parametrize("mode, contacts", [("serial", "built-in"), ("serial", "pipeline"), ("colored", "auto")])
def test_each_shape_sets_its_own_contact_generation_distance(mode, contacts):
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(gap=.002))
    for x, gap in [(0, .025), (2, .004)]:
        model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1),
                                        parent_anchor=sm.Pose((x, 0, .12)), gap=gap)])
    with sm.Sim(model, 1, solve_mode=mode, contacts=contacts, preset="newton", observables=["contact_f"]) as sim:
        sim.step()
        found = sim.contact_forces
        assert len(found) == 1
        assert {found["body_a"][0], found["body_b"][0]} == {-1, 0}


@pytest.mark.parametrize("mode, contacts", [("serial", "pipeline"), ("colored", "auto")])
@pytest.mark.parametrize("predictive", [False, True])
def test_live_collider_gap_and_margin_affect_different_physical_surfaces(mode, contacts, predictive):
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(gap=.001, margin=.004))
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), gap=.001,
                                    parent_anchor=sm.Pose((0, 0, .12)))])
    options = {"speculative_contact_gap_max": .005} if predictive else {}
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, dt=.005, preset="newton",
                observables=["contact_f"], **options) as sim:
        sim.step()
        assert not len(sim.contact_forces)
        sim.update_shape_geometry(0, gap=.025, world=1)
        sim.step()
        rows = sim.contact_forces
        np.testing.assert_array_equal(rows["world"], [1])
        np.testing.assert_allclose(rows["force"], 0, atol=1e-5)
        np.testing.assert_allclose(sim.joint_qd.numpy(), 0, atol=1e-6)
        sim.update_shape_geometry(0, gap=.001)
        sim.step()
        assert not len(sim.contact_forces)
        sim.update_shape_geometry(0, margin=.025, world=1)
        sim.step()
        rows = sim.contact_forces
        np.testing.assert_array_equal(rows["world"], [1])
        assert abs(rows["force"][0, 2]) > 2
        assert sim.joint_qd.numpy()[1, 2] == pytest.approx(.36000013, abs=2e-4)
        # Nonzero settled clearances come from the two surface offsets. A gap alone cannot support them.
        sim.set_gravity((0, 0, -10))
        for _ in range(140):
            sim.step()
        np.testing.assert_allclose(sim.body_position.numpy()[:, 0, 2], [.104, .129], atol=.0004)
        np.testing.assert_allclose(np.abs(sim.contact_forces["force"][:, 2]), [10, 10], atol=.03)
        # Reset restores the uninflated spawn pose and preserves the selected world's edited surface.
        sim.reset()
        sim.set_gravity((0, 0, 0))
        sim.step()
        np.testing.assert_array_equal(sim.contact_forces["world"], [1])


@pytest.mark.parametrize("mode, contacts", [("serial", "pipeline"), ("colored", "auto")])
def test_predictive_contact_reaches_offset_surfaces_before_geometric_surfaces(mode, contacts):
    model = sm.Model(gravity=(0, 0, 0))
    for x in (0., .145):
        model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.01), gap=0,
                                        parent_anchor=sm.Pose((x, 0, 0)))])
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, dt=.005, preset="newton",
                speculative_contact_gap_max=.09, contact_matching="latest") as sim:
        for body in (0, 1):
            sim.update_shape_geometry(body, margin=.02, world=1)
        v = np.zeros_like(sim.joint_qd.numpy())
        v[:, 0] = 18
        sim.set_state(sim.joint_q.numpy().copy(), v)
        sim.step()
        # Raw clearance is 125 mm. The offset surfaces in world 1 are only 85 mm apart.
        np.testing.assert_array_equal(sim.contact_matches["current"]["world"], [1])


@pytest.mark.parametrize("mode, contacts", [("serial", "pipeline"), ("colored", "auto")])
def test_signed_collider_distances_suppress_a_shallow_overlap(mode, contacts):
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(gap=.001, margin=.004))
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), gap=.001,
                                    parent_anchor=sm.Pose((0, 0, .095)))])
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, dt=.005, preset="newton", observables=["contact_f"]) as sim:
        for change in ({"gap": -.02}, {"gap": .001, "margin": -.015}):
            sim.reset()
            sim.update_shape_geometry(0, world=1, **change)
            sim.step()
            np.testing.assert_array_equal(sim.contact_forces["world"], [0])
            np.testing.assert_allclose(sim.joint_qd.numpy()[:, 2], [.36000028, 0], atol=2e-4)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_rectangular_plane_has_an_edge_and_two_sides(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="fixed", shape=sm.Plane(.4, .5))])
    for x, z in [(0., .099), (.7, .099), (0., -.099)]:
        model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), parent_anchor=sm.Pose((x, 0, z)))])
    model.filter((1, 0), (3, 0))
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", observables=["contact_f"], dt=1/240) as sim:
        sim.step()
        found = sim.contact_forces
        assert len(found) == 2
        assert {tuple(sorted((row["body_a"], row["body_b"]))) for row in found} == {(0, 1), (0, 3)}


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_infinite_plane_with_local_transform_supports_body_far_from_origin(mode):
    wall = sm.Collider(sm.Plane(), pose=sm.Pose((2, 0, 0), (0, 2**-.5, 0, 2**-.5)))
    model = sm.Model(gravity=(-10, 0, 0)).add_articulation([sm.Link(joint="fixed", colliders=[wall])])
    model.add_articulation([sm.Link(joint="free", mass=1, shape=sm.Sphere(.1),
                                    parent_anchor=sm.Pose((2.1, 3_000_000, 0)))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", observables=["contact_f"], dt=1/240) as sim:
        for _ in range(16):
            sim.step()
        found = sim.contact_forces
        assert len(found) == 1
        sign = 1 if found["body_a"][0] == 1 else -1
        np.testing.assert_allclose(sign * found["force"][0], [10, 0, 0], atol=.3)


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
        c = contacts[0]
        world, a, b, feature = (int(c[field]) for field in ("world", "shape_a", "shape_b", "feature"))
        assert a >= 0 and b >= 0 and a != b
        slots = [[world, b, a, feature], [world, a, b, feature ^ 0x40000000], [world, a, b, feature]]
        indexed = sim.indexed_contact_forces(slots)
        np.testing.assert_array_equal(indexed[:, 3:], 0.)
        np.testing.assert_allclose(indexed[:, :3], [-c["force"], [0., 0., 0.], c["force"]], atol=1e-6)
        with pytest.raises(sm.InvalidArgumentError, match="body_parent_f"):
            _ = sim.body_parent_f


@pytest.mark.parametrize("mode,contacts", [("serial", "built-in"), ("serial", "pipeline"), ("colored", "auto")])
def test_live_articulated_patch_radius_controls_spin_per_world(mode, contacts):
    model = sm.Model(ground=sm.Ground(friction=.5, min_torsional_patch_radius=.05), gravity=(0, 0, -10)).add_articulation([
        sm.Link(joint="free", angular_damping=0),
        sm.Link(joint="fixed", parent=0, shape=sm.Sphere(.1), friction=.5,
                min_torsional_patch_radius=.2, angular_damping=0)])
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, preset="newton", dt=.01) as sim:
        q = np.tile([0., 0., .1, 0., 0., 0., 1.], (2, 1)).astype(np.float32)
        qd = np.tile([0., 0., 0., 0., 0., 3.], (2, 1)).astype(np.float32)

        def spin_after_contact(radii):
            sim.reset()
            sim.set_state(q, qd)
            sim.step()
            # Load impulse = 2 kg * 10 m/s² * .01 s, friction .5 and spin inertia 2 kg m².
            np.testing.assert_allclose(sim.joint_qd.numpy()[:, 5], 3. - .05 * np.asarray(radii), atol=.0003)

        spin_after_contact([.2, .2])
        sim.update_shape_material(1, world=1, min_torsional_patch_radius=.4)
        spin_after_contact([.2, .4])
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_shape_material(1, world=1, min_torsional_patch_radius=-.1, friction=0.)
        spin_after_contact([.2, .4])
        sim.update_shape_material(1, min_torsional_patch_radius=0.)
        spin_after_contact([.05, .05])
        sim.update_shape_material(-1, min_torsional_patch_radius=0.)
        spin_after_contact([0., 0.])
        sim.update_shape_material(1, world=0, min_torsional_patch_radius=.1)
        spin_after_contact([.1, 0.])


@pytest.mark.parametrize("option,reason", [
    ({"contact_warmstart": True}, "warmstart"),
    ({"velocity_iterations": 1}, "velocity_iterations"),
    ({"contact_compliance": True}, "torsion"),
    ({"row_schedule": "phased"}, "row_schedule"),
])
@pytest.mark.parametrize("self_rows", [False, True])
def test_colored_torsion_rejects_incompatible_configuration(option, reason, self_rows):
    model = sm.Model(ground=sm.Ground()).add_articulation([
        sm.Link(joint="free"),
        sm.Link(joint="fixed", parent=0, shape=sm.Sphere(.1), min_torsional_patch_radius=.2)])
    with pytest.raises(sm.SteelError, match=reason):
        sm.Sim(model, 1, solve_mode="colored", preset="newton", contact_response="propagation",
               propagation_same_articulation_rows=self_rows, **option)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_torsion_rejects_free_only_and_unrepresentable_radius(mode):
    for radius, reason in [(.2, "articulated contact partner"), (1e-80, "float32")]:
        model = sm.Model(ground=sm.Ground()).add_articulation([
            sm.Link(joint="free", shape=sm.Sphere(.1), min_torsional_patch_radius=radius)])
        with pytest.raises(sm.SteelError, match=reason):
            sm.Sim(model, 1, solve_mode=mode, preset="newton")


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_torsion_capacity_loss_raises_even_with_warnings_disabled(mode):
    model = sm.Model(ground=sm.Ground()).add_articulation([
        sm.Link(joint="free"),
        sm.Link(joint="fixed", parent=0, shape=sm.Sphere(.1), min_torsional_patch_radius=.2)])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", contact_response="propagation",
                propagation_constraint_max=1, warn_constraint_overflow=False) as sim:
        sim.set_state([[0., 0., .1, 0., 0., 0., 1.]], [[0., 0., 0., 0., 0., 3.]])
        with pytest.raises(sm.CapacityError, match="capacity"):
            sim.step()


def test_colored_torsion_on_two_links_requires_self_contact_propagation():
    # Two approaching sliders. The second sphere can also spin around the contact normal.
    def model(radius, support=0.):
        return sm.Model(gravity=(0, 0, 0), ground=sm.Ground(min_torsional_patch_radius=support)).add_articulation([
            sm.Link(joint="fixed", parent_anchor=sm.Pose(position=(0., 0., 1.))),
            sm.Link(joint="prismatic", parent=0, axis=(1, 0, 0), parent_anchor=sm.Pose(position=(-.1, 0., 0.)),
                    shape=sm.Sphere(.1), friction=.5, min_torsional_patch_radius=radius),
            sm.Link(joint="prismatic", parent=0, axis=(1, 0, 0), parent_anchor=sm.Pose(position=(.1, 0., 0.))),
            sm.Link(joint="revolute", parent=2, axis=(1, 0, 0), shape=sm.Sphere(.1), friction=.5, angular_damping=0)])
    options = dict(solve_mode="colored", contact_response="propagation", preset="newton", dt=.005)
    for edited in (False, True):
        with sm.Sim(model(0., .2) if edited else model(.2), 1, **options) as sim:
            sim.set_state([[-.1, .1, 0.]], [[0., 0., 1.]])
            if edited:
                sim.update_shape_material(1, min_torsional_patch_radius=.2)
            sim.step()  # The links can collide, but are separated.
            sim.set_state([[0., 0., 0.]], [[.5, -.5, 1.]])
            with pytest.raises(sm.UnsupportedModelError, match="propagation_same_articulation_rows"):
                sim.step()
    for radius in (0., .2):
        with sm.Sim(model(radius), 1, propagation_same_articulation_rows=True, **options) as sim:
            sim.set_state([[0., 0., 0.]], [[.5, -.5, 1.]])
            sim.step()
            # The relative speed is 1 m/s, reduced mass 2/3 kg, and rotor inertia 1 kg m².
            assert sim.joint_qd.numpy()[0, 2] == pytest.approx(1. - radius * .5 * (2./3.), abs=.001)


def test_colored_torsion_rejects_a_mixed_persistent_patch():
    model = sm.Model(ground=sm.Ground(friction=.5), gravity=(0, 0, -10)).add_articulation([
        sm.Link(joint="free", angular_damping=0),
        sm.Link(joint="fixed", parent=0, angular_damping=0, colliders=[
            sm.Collider(sm.Sphere(.1), sm.Pose(position=(0., 0., .1)), friction=.5, min_torsional_patch_radius=.2),
            sm.Collider(sm.Sphere(.1), sm.Pose(position=(.02, 0., .1)), friction=.5)])])
    with sm.Sim(model, 1, solve_mode="colored", preset="newton", dt=.01, friction_anchor_beta=.2) as sim:
        sim.set_state([[0., 0., -.00001, 0., 0., 0., 1.]], [[0., 0., 0., 0., 0., 1.]])
        with pytest.raises(sm.UnsupportedModelError, match="patch mixes contacts"):
            sim.step()


@pytest.mark.parametrize("anchors", [0., .2])
def test_colored_torsion_spends_each_contact_planes_own_load(anchors):
    # Each corner contact passes through the moving body's COM. Normal and tangential
    # impulses cannot change its spin, so the measured contact forces predict both spin rates.
    def spin(x_radius, z_radius):
        model = sm.Model(gravity=(-10, 0, -10)).add_articulation([
            sm.Link(joint="fixed", colliders=[
                sm.Collider(sm.Box((.02, 1., 1.)), sm.Pose(position=(-.02, 0, 0)), group=1, friction=.5,
                            min_torsional_patch_radius=x_radius),
                sm.Collider(sm.Box((1., 1., .02)), sm.Pose(position=(0, 0, -.02)), group=2, friction=.5,
                            min_torsional_patch_radius=z_radius)])]).add_articulation([
            sm.Link(joint="free", angular_damping=0),
            sm.Link(joint="fixed", parent=0, angular_damping=0, colliders=[
                sm.Collider(sm.Sphere(.1), sm.Pose(position=(.1, 0, 0)), group=1, friction=.5),
                sm.Collider(sm.Sphere(.1), sm.Pose(position=(0, 0, .1)), group=2, friction=.5)])])
        with sm.Sim(model, 1, solve_mode="colored", preset="newton", friction_anchor_beta=anchors,
                    dt=.01, iterations=32, contact_friction_position_iterations=1, observables="contact_f") as sim:
            sim.set_state([[0., 0., 0., 0., 0., 0., 1.]], [[0., 0., 0., 1., 0., 1.]])
            sim.step()
            forces = {int(c["shape_a"]): c["force"] for c in sim.contact_forces}
            assert set(forces) == {0, 1}
            for shape, axis, radius in [(0, 0, x_radius), (1, 2, z_radius)]:
                force = forces[shape]
                remaining = .5 * abs(force[axis]) - np.linalg.norm(np.delete(force, axis))
                assert remaining > 5.  # Both contact planes have load to spend on spin.
                # dt=.01 s and combined spin inertia=2 kg m².
                expected = 1. - radius * remaining * .01 / 2.
                assert sim.joint_qd.numpy()[0, 3 + axis] == pytest.approx(expected, abs=2e-4)

    for radii in [(0., 0.), (.2, 0.), (0., .2), (.2, .2)]:
        spin(*radii)


@pytest.mark.parametrize("contacts", ["built-in", "pipeline"])
def test_authored_torsion_radius_on_welded_sphere(contacts):
    model = sm.Model(ground=sm.Ground(friction=.5), gravity=(0, 0, -10)).add_articulation([
        sm.Link(joint="free", angular_damping=0),
        sm.Link(joint="fixed", parent=0, shape=sm.Sphere(.1), friction=.5,
                min_torsional_patch_radius=.2, angular_damping=0)])
    with sm.Sim(model, 1, preset="newton", dt=.01, contacts=contacts) as sim:
        sim.set_state([[0, 0, .1, 0, 0, 0, 1]], [[0, 0, 0, 0, 0, 3]])
        sim.step(1)
        # Two unit masses and unit inertias. m*g*dt * mu * radius / I = .01.
        assert sim.joint_qd.numpy()[0, 5] == pytest.approx(2.99, abs=.0003)


@pytest.mark.parametrize("mode,contacts,override", [("serial", "built-in", None), ("serial", "pipeline", .1),
                                                    ("colored", "auto", None)])
def test_free_spin_uses_shape_material_or_explicit_override(mode, contacts, override):
    model = sm.Model(ground=sm.Ground(torsional_friction=.2), gravity=(0, 0, -10)).add_articulation([
        sm.Link(joint="free", shape=sm.Sphere(.1), angular_damping=0, torsional_friction=.05)])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", dt=.01, contacts=contacts,
                free_rigid_torsional_friction=override) as sim:
        sim.set_state([[0, 0, .1, 0, 0, 0, 1]], [[0, 0, 0, 0, 0, 3]])
        sim.step(1)
        radius = .2 if override is None else override
        assert sim.joint_qd.numpy()[0, 5] == pytest.approx(3 - radius * .1, abs=.0003)


def test_compliance_requires_per_contact_material_arrays_in_serial():
    model = sm.Model(ground=sm.Ground()).add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1))])
    with pytest.raises(sm.UnsupportedModelError, match="per-contact hydroelastic material arrays"):
        sm.Sim(model, 1, preset="newton", contact_compliance=True)
    with sm.Sim(model, 1, solve_mode="colored", preset="newton", contact_compliance=True) as sim:
        sim.step(1)
        assert np.isfinite(sim.joint_qd.numpy()).all()
    with pytest.raises(sm.InvalidArgumentError, match="contact_friction_position_iterations"):
        sm.Sim(model, 1, solve_mode="colored", preset="newton", contact_compliance=True,
               contact_friction_position_iterations=0)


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


@pytest.mark.parametrize("mode, contacts", [("serial", "pipeline"), ("colored", "auto")])
def test_live_prescribed_support_margin_wakes_only_affected_replica(mode, contacts):
    model = sm.Model(gravity=(0, 0, -10)).add_articulation([
        sm.Link(joint="free", kinematic=True, shape=sm.Box((.5, .5, .1)))])
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), parent_anchor=sm.Pose((0, 0, .2)))])
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, preset="newton", dt=.005,
                iterations=16, sleeping=True, sleep_steps=10) as sim:
        for _ in range(40):
            sim.step(1)
        np.testing.assert_array_equal(sim.body_awake[:, 1], [False, False])
        initial_q = sim.joint_q.numpy()[0].copy()
        initial_qd = sim.joint_qd.numpy()[0].copy()
        sim.update_shape_geometry(0, margin=.025, world=1)
        sim.step(1)
        np.testing.assert_array_equal(sim.body_awake[:, 1], [False, True])
        assert sim.joint_qd.numpy()[1, 8] > .2
        for _ in range(120):
            sim.step(1)
        np.testing.assert_array_equal(sim.body_awake[:, 1], [False, False])
        assert sim.joint_q.numpy()[1, 9] == pytest.approx(.225, abs=.0005)
        np.testing.assert_array_equal(sim.joint_q.numpy()[0], initial_q)
        np.testing.assert_array_equal(sim.joint_qd.numpy()[0], initial_qd)
        sim.update_shape_geometry(0, margin=.025)
        sim.step(1)
        np.testing.assert_array_equal(sim.body_awake[:, 1], [True, False])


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
        # The authored pin stays on the body origin when one replica's COM moves.
        sim.update_link_frames(0, com=(.025, 0, 0), world=1)
        sim.update_loop_closure(0, parent_anchor=(.04, 0, 0), child_anchor=(0, 0, 0), enabled=True)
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
@pytest.mark.parametrize("joint", ["free", "prismatic"])
def test_selected_loop_latch_holds_other_replica_under_gravity(mode, joint):
    # Free and articulated endpoints exercise the separate rigid and dense loop layouts.
    model = sm.Model(gravity=(0, 0, -10)).add_articulation([
        sm.Link(joint=joint, axis=(0, 0, 1), shape=sm.Sphere(.02))])
    model.add_constraint(sm.Closure("ball", -1, 0))
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.005) as sim:
        sim.step(4)
        sim.update_loop_closure(0, enabled=False, world=1)
        # A subsequent broadcast changes the attachment but retains each latch's enable flag.
        sim.update_loop_closure(0, parent_anchor=(0, 0, .03))
        for _ in range(40):
            sim.step(1)
        def check_drop():
            z = sim.body_position.numpy()[:, 0, 2]
            assert z[0] == pytest.approx(.03, abs=.001)
            assert z[1] < -.18
        check_drop()
        sim.reset()
        for _ in range(40):
            sim.step(1)
        check_drop()
        sim.update_loop_closure(0, enabled=True, world=1)
        for _ in range(60):
            sim.step(1)
        np.testing.assert_allclose(sim.body_position.numpy()[:, 0, 2], [.03, .03], atol=.001)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_selected_mimic_coefficients_and_enable_survive_broadcast_and_reset(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="revolute", axis=(0, 0, 1), armature=.1, shape=sm.Sphere(.03)),
        sm.Link(joint="revolute", parent=0, axis=(0, 0, 1), armature=.1)])
    model.add_constraint(sm.Mimic(1, 0, offset=.1))
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.005) as sim:
        sim.update_mimic(0, offset=-.25, enabled=False, world=1)
        sim.update_mimic(0, scale=-.5)
        for _ in range(40):
            sim.step(1)
        q = sim.joint_q.numpy()
        np.testing.assert_allclose(q[:, 1] + .5 * q[:, 0], [.1, 0], atol=.002)
        sim.update_mimic(0, enabled=True, world=1)
        sim.reset()
        for _ in range(40):
            sim.step(1)
        q = sim.joint_q.numpy()
        np.testing.assert_allclose(q[:, 1] + .5 * q[:, 0], [.1, -.25], atol=.002)
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_mimic(0, world=2)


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


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("armature", [0, 9])
def test_free_armature_at_impact_and_parent_wrench(mode, armature):
    # Newton's plastic impact: 1 kg falls at 1 m/s, stopped over 0.01 s.
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation([
        sm.Link(joint="free", shape=sm.Sphere(.1), mass=1, armature=armature, friction=0, angular_damping=0)])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", iterations=32, dt=.01,
                observables=["body_parent_f", "contact_f"]) as sim:
        sim.set_state([[0, 0, .0999, 0, 0, 0, 1]], [[0, 0, -1, 0, 0, 0]])
        sim.step(1)
        vz = sim.joint_qd.numpy()[0, 2]
        assert abs(vz) < .005
        force = abs(sim.contact_forces["force"][:, 2].sum())
        assert force == pytest.approx(100 * (1 + armature), rel=.005)
        assert sim.body_parent_f[0, 0, 2] == pytest.approx(-armature * (vz + 1) / .01, abs=.05)


def test_colored_first_free_armature_edit_survives_prescription_and_world_reset():
    model = sm.Model(gravity=(0.,0.,0.)).add_articulation([
        sm.Link(joint="free",mass=2.,inertia=(3.,4.,5.),angular_damping=0.)])
    rotor = np.array([1.,3.,5.,2.,4.,6.])
    physical = np.array([2.,2.,2.,3.,4.,5.])
    wrench = np.array([2.,4.,6.,3.,2.,5.])
    dt = .001
    with sm.Sim(model,2,dt=dt,solve_mode="colored",preset="newton",observables=["body_parent_f"]) as sim:
        def accelerate():
            sim.step(1, body_wrench=np.broadcast_to(wrench,(2,1,6)))
            return sim.joint_qd.numpy().copy() / dt
        np.testing.assert_allclose(accelerate(), np.tile(wrench/physical,(2,1)), atol=.0005)
        sim.reset()
        sim.set_body_kinematic(0,True,world=1)
        for dof, value in enumerate(rotor):
            sim.update_joint_dof(dof,armature=value,world=1)
        prescribed = accelerate()
        np.testing.assert_allclose(prescribed[1],0.,atol=.0005)
        sim.set_body_kinematic(0,False,world=1)
        sim.reset()
        actual = accelerate()
        np.testing.assert_allclose(actual[0],wrench/physical,atol=.0005)
        np.testing.assert_allclose(actual[1],wrench/(physical+rotor),atol=.0005)
        np.testing.assert_allclose(sim.body_parent_f[1,0],-rotor*actual[1],atol=.0005)


def test_colored_first_free_armature_edit_changes_impact_force():
    model = sm.Model(gravity=(0.,0.,0.),ground=sm.Ground(friction=0.)).add_articulation([
        sm.Link(joint="free",shape=sm.Sphere(.1),mass=1.,armature=0.,friction=0.,angular_damping=0.)])
    with sm.Sim(model,1,dt=.01,solve_mode="colored",preset="newton",iterations=32,observables=["contact_f"]) as sim:
        def impact():
            sim.set_state([[0,0,.0999,0,0,0,1]], [[0,0,-1,0,0,0]])
            sim.step()
            return abs(sim.contact_forces["force"][:,2].sum())
        assert impact() == pytest.approx(100.,rel=.005)
        for dof in range(6):
            sim.update_joint_dof(dof,armature=9.)
        assert impact() == pytest.approx(1000.,rel=.005)


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize(("angular_armature", "expected"), [
    ((0, 0, 0), (95.91179, -40.810078, 29.92397)),
    ((.01, .03, .07), (95.045395, -44.59657, 26.974087)),
])
def test_free_gyroscopic_predictor_matches_newton_with_external_torque(mode, angular_armature, expected):
    # Pinned Newton 8e248b6, _gyroscopic_velocity on Warp CPU. The explicit
    # Euler kick injects energy into this asymmetric rotor within one step.
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="free", mass=1, inertia=(.07, .11, .15),
                armature=(0, 0, 0, *angular_armature), angular_damping=0)])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", dt=1/120) as sim:
        velocity = np.array([[0, 0, 0, 90, -55, 20]], dtype=np.float32)
        sim.set_state(sim.joint_q.numpy().copy(), velocity)
        torque = np.array([[[0, 0, 0, 1.5, .2, -1.1]]], dtype=np.float32)
        sim.step(1, body_wrench=torque)
        np.testing.assert_allclose(sim.joint_qd.numpy()[0, 3:], expected, rtol=2e-5, atol=.0003)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_free_armature_anisotropic_wrench_and_effort(mode):
    arm = np.array([1, 3, 5, 2, 4, 6], dtype=np.float32)
    physical = np.array([2, 2, 2, 3, 4, 5], dtype=np.float32)
    effort = np.array([1, 2, 3, 2, 1, 3], dtype=np.float32)
    wrench = np.array([2, -1, 1, -1, 2, 1], dtype=np.float32)
    dt = .001
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="free", mass=2, inertia=(3, 4, 5), armature=arm, com=(.03, -.02, .01), angular_damping=0)])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", dt=dt, observables=["body_parent_f"]) as sim:
        sim.step(1, joint_torque=effort.reshape(1, 6), body_wrench=wrench.reshape(1, 1, 6))
        acceleration = (effort + wrench) / (physical + arm)
        np.testing.assert_allclose(sim.joint_qd.numpy()[0] / dt, acceleration, atol=.0005)
        np.testing.assert_allclose(sim.body_parent_f[0, 0], effort - arm * acceleration, atol=.0005)


def test_ordered_articulated_contact_repeats_across_anchored_steps():
    # Two sibling sliders have joint friction and simultaneous ground patches.
    model = sm.Model(gravity=(0, 0, -9.8), ground=sm.Ground(friction=.8))
    links = [sm.Link(joint="free", mass=2, inertia=(.12, .12, .12),
                     parent_anchor=sm.Pose((0, 0, .099)), shape=sm.Box((.1, .1, .1)))]
    for x in [-.5, .5]:
        links.append(sm.Link(joint="prismatic", parent=0, axis=(1, 0, 0),
                             parent_anchor=sm.Pose((x, 0, 0)), mass=1, inertia=(.1, .1, .1),
                             shape=sm.Box((.1, .1, .1)), joint_friction=.2))
    model.add_articulation(links)

    def replay():
        with sm.Sim(model, 1, solve_mode="colored", contact_response="propagation", preset="newton",
                    deterministic="run_to_run", friction_anchor_beta=.2, contact_warmstart=True,
                    observables=["contact_f"]) as sim:
            velocities = sim.joint_qd.numpy().copy()
            velocities[0, :3] = [.7, .15, -.3]
            velocities[0, 6:] = [.5, -.5]
            sim.set_state(sim.joint_q.numpy().copy(), velocities)
            trace = []
            for _ in range(6):
                sim.step()
                rows = sim.contact_forces
                assert np.any(np.linalg.norm(rows["force"], axis=1) > 0)
                trace.append((sim.joint_qd.numpy().tobytes(), rows["force"].tobytes()))
            return trace

    assert replay() == replay()


@pytest.mark.parametrize(("mode", "response", "family"), [
    ("serial", "immediate", "free_body"), ("serial", "propagation", "propagation"),
    ("colored", "propagation", "propagation"),
])
@pytest.mark.parametrize("limited", [False, True])
def test_run_to_run_repeats_states_and_keeps_first_contact(mode, response, family, limited):
    model = sm.Model(gravity=(0, 0, -10), ground=sm.Ground(friction=.5))
    for i in range(3):
        model.add_articulation([sm.Link(joint="free", parent_anchor=sm.Pose((i * 2., 0., .099)),
            mass=1., inertia=(.1, .1, .1), friction=.4, shape=sm.Sphere(.1))])
    capacities = {f"{family}_constraint_max": 3} if limited else {}

    def replay():
        records = []
        with sm.Sim(model, 1, solve_mode=mode, contact_response=response, preset="newton", dt=.005,
                    deterministic="run_to_run", friction_anchor_beta=0., contact_warmstart=True,
                    warn_constraint_overflow=False, observables=["contact_f"], **capacities) as sim:
            assert sim.deterministic == "run_to_run"
            velocity = sim.joint_qd.numpy().copy()
            velocity[0, 0::6] = [1., -1., .5]
            velocity[0, 2::6] = -.5
            sim.set_state(sim.joint_q.numpy().copy(), velocity)
            for step in range(5):
                sim.step()
                qd = sim.joint_qd.numpy().copy()
                contact = sim.contact_forces
                records.append((sim.joint_q.numpy().tobytes(), qd.tobytes(),
                                tuple(contact[name].tobytes() for name in contact.dtype.names)))
                if step == 0:
                    assert qd[0, 2] > -.1
                    if limited:
                        # Only the first sphere's complete normal/tangent block fits.
                        assert np.all(qd[0, [8, 14]] < -.5)
                    else:
                        assert np.all(qd[0, [8, 14]] > -.1)
        return records

    assert replay() == replay()


@pytest.mark.parametrize(("mode", "response", "family"), [
    ("serial", "immediate", "free_body"), ("colored", "propagation", "propagation"),
])
def test_family_capacity_snapshot_reset_and_watermarks(mode, response, family):
    model = sm.free_box(height=.099)
    with sm.Sim(model, 2, preset="newton", solve_mode=mode, contact_response=response, row_watermark=True,
                friction_anchor_beta=0., warn_constraint_overflow=False, **{f"{family}_constraint_max": 3}) as sim:
        q = sim.joint_q.numpy().copy()
        q[1, 2] += 2
        sim.set_state(q)
        with pytest.raises(RuntimeError, match="snapshot_constraint_status"):
            sim.check_constraint_capacity(snapshot=True)
        sim.snapshot_constraint_status()
        sim.step()
        sim.check_constraint_capacity(snapshot=True)
        np.testing.assert_array_equal(sim.constraint_overflow, [True, False, False])
        with pytest.raises(sm.CapacityError, match="dropped contacts or constraint rows"):
            sim.check_constraint_capacity()
        marks = sim.constraint_row_watermarks()
        assert len(marks) == 16
        assert marks[f"{family}_high_water"] == 3
        assert marks[f"{family}_raw_high_water"] > 3
        assert marks[f"{family}_overflow_excess_high_water"] == marks[f"{family}_raw_high_water"] - 3
        assert marks[f"{family}_dropped_contact_rows_high_water"] > 0
        assert marks[f"{family}_overflow_world_steps"] == 1
        assert marks["contact_high_water"] >= 2
        sim.warn_constraint_overflow = True
        assert sim.warn_constraint_overflow
        sim.snapshot_constraint_status()
        sim.reset()
        sim.check_constraint_capacity()
        with pytest.raises(sm.CapacityError):
            sim.check_constraint_capacity(snapshot=True)
        sim.reset()
        sim.check_constraint_capacity(snapshot=True)
        assert sim.constraint_row_watermarks() == marks


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_family_capacity_drops_dense_drive_and_warns_once(mode, capfd):
    model = sm.Model(gravity=(0, 0, 0))
    for axis in range(2):
        model.add_articulation([sm.Link(joint="prismatic", axis=(0, 0, 1),
            parent_anchor=sm.Pose((2 * axis, 0, 0)), stiffness=100., effort_limit=10.)])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", articulation_constraint_max=1,
                row_watermark=True, warn_constraint_overflow=False) as sim:
        sim.warn_constraint_overflow = True
        sim.step(target_pos=np.ones((1, 2), np.float32))
        sim.step()
        assert capfd.readouterr().out.count("Steel articulation constraint-row overflow") == 1
        rates = sim.joint_qd.numpy()[0]
        assert (rates != 0).sum() == 1
        marks = sim.constraint_row_watermarks()
        assert marks["articulation_high_water"] == 1
        assert marks["articulation_raw_high_water"] == 2
        assert marks["articulation_dropped_contact_rows_high_water"] == 0
        assert marks["articulation_overflow_world_steps"] == 2


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_joint_friction_under_load(mode):
    # The 1 kg horizontal slider carries 10 N on its bearing and starts with load-dependent friction enabled.
    model = sm.Model(gravity=(0, 0, -10)).add_articulation([
        sm.Link(joint="prismatic", mass=1., axis=(1., 0., 0.), joint_friction_load_coefficient=.01)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=1/256, iterations=16) as sim:
        sim.set_joint_friction(0, load_coefficient=0.)
        sim.step(1)
        sim.joint_torque.numpy()[:, 0] = 2.
        for dry, coefficient, held in [(0., .4, True), (0., .05, False), (3., 0., True), (0., 0., False)]:
            sim.set_joint_friction(0, friction=dry, load_coefficient=coefficient, world=1)
            sim.reset()
            sim.step(8)
            v = sim.joint_qd.numpy()[:, 0]
            assert v[0] == pytest.approx(2 * 8 / 256, abs=1e-6)
            # Transmitted linear load has orthogonal axial effort and support against gravity.
            if held:
                assert abs(v[1]) < 1e-5
            elif coefficient > 0:
                assert v[1] == pytest.approx((2 - coefficient * np.hypot(2, 10)) * 8 / 256, abs=2e-5)
            else:
                assert v[1] == pytest.approx(v[0], abs=1e-6)
        with pytest.raises(sm.InvalidArgumentError):
            sim.set_joint_friction(0, load_coefficient=-1., world=1)
    initially_dry = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="prismatic")])
    with sm.Sim(initially_dry, 1, solve_mode=mode, preset="newton") as sim:
        with pytest.raises(sm.UnsupportedModelError, match="zero at construction"):
            sim.set_joint_friction(0, load_coefficient=.1)
