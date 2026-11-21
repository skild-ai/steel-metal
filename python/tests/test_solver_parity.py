"""Solver settings, model construction and runtime behavior through the Python API."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

import steel_metal as sm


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
def test_programmatic_d6_names_and_axis_order(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="d6", joint_name="stage",
                linear_axes=[sm.JointAxis((1, 0, 0))],
                angular_axes=[sm.JointAxis((0, 0, 1))]),
        sm.Link(joint="revolute", parent=0, joint_name="tip", mass=.1),
    ])
    with sm.Sim(model, 1, solve_mode=mode, dt=.005) as sim:
        assert model.dof_count == 3
        assert sim.dof_slice("stage") == slice(0, 2)
        assert sim.dof_slice("tip") == slice(2, 3)
        sim.step(joint_torque=[[2., -2., 0.]])
        linear, angular = sim.joint_qd.numpy()[0, :2]
        assert linear > 0 and angular < 0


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



def test_d6_bad_axis_rejected_before_stepping():
    model = sm.Model().add_articulation([sm.Link(joint="d6", linear_axes=[sm.JointAxis((0, 0, 0))])])
    with pytest.raises(sm.InvalidArgumentError, match="direction"):
        sm.Sim(model, 1)



@pytest.mark.parametrize("law", ["fixed_normal", "bisection", "bisection_desaxce", "coulomb_newton"])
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


@pytest.mark.parametrize("mode,contacts", [("serial", "built-in"), ("colored", "auto")])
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
def test_changed_joint_frames_match_fresh_factor_off_cadence(mode):
    # Newton's notify-model-changed regression changes the child anchor after the first factor.
    # The analytic hinge response checks the parallel-axis shift of the selected world.
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="revolute", mass=2., inertia=(.25, .25, .25))])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01, update_mass_matrix_interval=100) as sim:
        sim.step(1)
        q, qd, time = sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy(), sim.time
        sim.update_link_frames(0, parent=sm.Pose((.1, 0, 0)), child=sm.Pose((-.5, 0, 0)), world=1)
        assert sim.time == time
        np.testing.assert_array_equal(q, sim.joint_q.numpy())
        np.testing.assert_array_equal(qd, sim.joint_qd.numpy())
        for _ in range(2):
            sim.step(1, joint_torque=1.)
            rates = sim.joint_qd.numpy()[:, 0]
            np.testing.assert_allclose(rates, [.01 / .25, .01 / (.25 + 2 * .5 ** 2)], atol=1e-5)
            assert sim.body_position.numpy()[1, 0, 0] == pytest.approx(.6, abs=1e-4)
            sim.reset()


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
        sim.update_joint_dof(0, effort=1., world=1)
        sim.step(1, target_pos=.3, target_vel=.2)
        np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [reference, per_newton], atol=1e-6)
        # Finite positive caps bound the drive, while zero, negative and infinity release it.
        for cap, expected in [(0., unbounded), (float("inf"), unbounded), (-2., unbounded)]:
            sim.update_joint_dof(0, effort=cap, world=1)
            sim.reset()
            sim.step(1)
            np.testing.assert_allclose(sim.joint_qd.numpy()[:, 0], [reference, expected], atol=1e-6)
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_joint_dof(0, effort=float("nan"))


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_dof_properties_refresh_without_reset(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="prismatic", axis=(1., 0., 0.), mass=2., inertia=(1., 1., 1.),
                armature=1., stiffness=1., damping=.5, passive_damping=.1)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=.01) as sim:
        sim.step(1, joint_torque=3., target_pos=0.)
        q, qd = sim.joint_q.numpy(), sim.joint_qd.numpy()
        before = q.copy(), qd.copy(), sim.time
        sim.update_joint_dof(0, armature=5., stiffness=4., damping=.8, world=1)
        np.testing.assert_array_equal(q, before[0])
        np.testing.assert_array_equal(qd, before[1])
        assert before[2] == sim.time
        sim.step(1)
        # Updated drive and armature change only the selected world's response.
        assert 0 < qd[1, 0] - before[1][1, 0] < qd[0, 0] - before[1][0, 0]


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


@pytest.mark.parametrize("mode,source", [("serial","built-in"), ("colored","auto")])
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


@pytest.mark.parametrize("settings, message", [
    ({"contact_matching_body_frame": True}, "contact_matching_body_frame"),
    ({"contact_matching": "latest", "contact_matching_pos_threshold": 1e-100}, "contact_matching_pos_threshold"),
    ({"body_pair_reduction": False, "body_pair_cell_size": .5}, "body_pair_cell_size"),
])
def test_contact_preparation_rejects_inactive_or_unrepresentable_settings(settings, message):
    model = sm.Model().add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1))])
    with pytest.raises(sm.InvalidArgumentError, match=message):
        sm.Sim(model, 1, **settings)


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
def test_runtime_iterations_change_the_next_step_without_reset(mode):
    model = sm.Model(gravity=(0., 0., -10.), ground=sm.Ground())
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1), parent_anchor=sm.Pose((0., 0., .099)))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", iterations=8) as sim:
        sim.step()
        before = sim.joint_q.numpy().copy()
        clock = sim.time
        sim.update_step_settings(iterations=2)
        np.testing.assert_array_equal(sim.joint_q.numpy(), before)
        assert sim.time == clock
        sim.step()
        assert np.isfinite(sim.joint_q.numpy()).all()
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_step_settings(iterations=0)
        with pytest.raises(TypeError):
            sim.update_step_settings(baumgarte=.3)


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


@pytest.mark.parametrize("mode, contacts", [("serial", "pipeline"), ("colored", "auto")])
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
        sim.step(4)
        contacts = sim.contact_forces
        assert len(contacts) > 0
        assert np.any(contacts["force"][:, 2] != 0)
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


@pytest.mark.parametrize("mode,option,reason", [
    ("serial", {"contact_warmstart": True}, "warmstart"),
    ("colored", {"velocity_iterations": 1}, "velocity_iterations"),
    ("colored", {"contact_compliance": True}, "torsion"),
    ("colored", {"row_schedule": "phased"}, "row_schedule"),
])
def test_torsion_rejects_incompatible_configuration(mode, option, reason):
    model = sm.Model(ground=sm.Ground()).add_articulation([
        sm.Link(joint="free"),
        sm.Link(joint="fixed", parent=0, shape=sm.Sphere(.1), min_torsional_patch_radius=.2)])
    with pytest.raises(sm.SteelError, match=reason):
        sm.Sim(model, 1, solve_mode=mode, preset="newton", contact_response="propagation", **option)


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
                propagation_constraint_max=1) as sim:
        sim.set_state([[0., 0., .1, 0., 0., 0., 1.]], [[0., 0., 0., 0., 0., 3.]])
        with pytest.raises(sm.CapacityError, match="capacity"):
            sim.step()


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

@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_scene_overflow_warning_key_is_accepted_and_ignored(tmp_path, mode):
    source = Path(__file__).resolve().parents[2] / "Tests" / "SteelSceneIOTests" / "Fixtures" / "d6"
    shutil.copytree(source, tmp_path / "scene")
    path = tmp_path / "scene" / "scene.json"
    scene = json.loads(path.read_text())
    scene["solver"] = {"solve_mode": mode, "warn_constraint_overflow": False}
    path.write_text(json.dumps(scene))
    with sm.Sim(sm.load(path), 1, preset="scene") as sim:
        sim.step()
        assert not sim.constraint_overflow.any()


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


def test_reference_sleep_requires_actual_support_in_zero_gravity():
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="free", shape=sm.Sphere(.02))])
    with sm.Sim(model, 1, preset="newton", sleeping=True, sleep_steps=2) as sim:
        sim.step(4)
        assert sim.body_awake[0, 0]


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_reference_fixed_root_island_sleeps_at_half_second(mode):
    model = sm.Model(gravity=(0, 0, 0)).add_articulation([
        sm.Link(joint="fixed"), sm.Link(joint="revolute", parent=0, shape=sm.Sphere(.04))])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", sleeping=True, dt=.125) as sim:
        sim.step(3)
        assert sim.body_awake[0, 1]
        sim.step()
        assert not sim.body_awake[0, 1]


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
def test_run_to_run_setting_keeps_first_contact_at_capacity(mode, response, family):
    model = sm.Model(gravity=(0, 0, -10), ground=sm.Ground())
    for i in range(2):
        model.add_articulation([sm.Link(joint="free", parent_anchor=sm.Pose((i * 2., 0., .099)),
                                       shape=sm.Sphere(.1))])
    velocity = np.zeros((1, 12), dtype=np.float32)
    velocity[0, 2::6] = -.5

    def step_at_capacity():
        with sm.Sim(model, 1, solve_mode=mode, contact_response=response, preset="newton",
                    deterministic="run_to_run", friction_anchor_beta=0.,
                    **{f"{family}_constraint_max": 3}) as sim:
            assert sim.deterministic == "run_to_run"
            sim.set_state(sim.joint_q.numpy().copy(), velocity)
            sim.step()
            return sim.joint_qd.numpy().copy()

    rates = step_at_capacity()
    np.testing.assert_array_equal(rates, step_at_capacity())
    supported, dropped = rates[0, 2::6]
    assert supported > -.1 and dropped < -.5


@pytest.mark.parametrize(("mode", "response", "family"), [
    ("serial", "immediate", "free_body"), ("colored", "propagation", "propagation"),
])
def test_family_capacity_snapshot_and_reset(mode, response, family):
    model = sm.free_box(height=.099)
    with sm.Sim(model, 2, preset="newton", solve_mode=mode, contact_response=response,
                friction_anchor_beta=0., **{f"{family}_constraint_max": 3}) as sim:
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
        sim.snapshot_constraint_status()
        sim.reset()
        sim.check_constraint_capacity()
        with pytest.raises(sm.CapacityError):
            sim.check_constraint_capacity(snapshot=True)
        sim.reset()
        sim.check_constraint_capacity(snapshot=True)


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_family_capacity_drops_dense_drive(mode):
    model = sm.Model(gravity=(0, 0, 0))
    for axis in range(2):
        model.add_articulation([sm.Link(joint="prismatic", axis=(0, 0, 1),
            parent_anchor=sm.Pose((2 * axis, 0, 0)), stiffness=100., effort_limit=10.)])
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", articulation_constraint_max=1) as sim:
        sim.step(target_pos=np.ones((1, 2), np.float32))
        sim.step()
        rates = sim.joint_qd.numpy()[0]
        assert (rates != 0).sum() == 1
        assert sim.constraint_overflow[0]


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_live_joint_friction(mode):
    # The 1 kg horizontal slider carries 10 N on its bearing with a 0.01 load-dependent coefficient.
    model = sm.Model(gravity=(0, 0, -10)).add_articulation([
        sm.Link(joint="prismatic", mass=1., axis=(1., 0., 0.), joint_friction_load_coefficient=.01)])
    with sm.Sim(model, 2, solve_mode=mode, preset="newton", dt=1/256, iterations=16) as sim:
        sim.step(1)
        sim.joint_torque.numpy()[:, 0] = 2.
        reference = None
        for dry, held in [(3., True), (0., False)]:
            sim.update_joint_dof(0, friction=dry, world=1)
            sim.reset()
            sim.step(8)
            v = sim.joint_qd.numpy()[:, 0]
            reference = v[0] if reference is None else reference
            assert v[0] == pytest.approx(reference, abs=1e-6) and v[0] > 0
            assert abs(v[1]) < 1e-5 if held else 0 < v[1] <= v[0] + 1e-6
        with pytest.raises(sm.InvalidArgumentError):
            sim.update_joint_dof(0, friction=-1., world=1)