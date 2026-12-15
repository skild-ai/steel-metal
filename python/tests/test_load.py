# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Loading URDF, MJCF and USDA files through libSteelC's native importers."""

from pathlib import Path

import numpy as np
import pytest

import steel_metal as sm

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "Tests" / "AssetsTests" / "Fixtures"


def test_urdf_names_layout_and_report():
    model = sm.load(FIXTURES / "two_link_arm.urdf", fixed_base=True)
    assert isinstance(model, sm.NativeModel)
    assert model.link_names == ["base", "upper_arm", "forearm"]
    assert model.joint_names == ["world_to_base", "shoulder", "elbow"]
    assert model.dof_count == 2
    ignored = [e for e in model.import_report if e.kind == "ignored"]
    assert any("transmission" in e.element for e in ignored)
    sim = sm.Sim(model, worlds=2, dt=1 / 240)
    assert sim.dof_slice("shoulder") == slice(0, 1)
    assert sim.dof_slice("elbow") == slice(1, 2)
    sim.set_targets({"shoulder": 0.5})
    for _ in range(240):
        sim.step()
    q = sim.joint_q.numpy()
    assert np.all(np.isfinite(q))
    assert abs(q[0, 0] - 0.5) < 0.05          # the position drive reached its target
    assert np.array_equal(q[0], q[1])          # worlds are independent copies


def test_urdf_scale_and_floating_base():
    one = sm.Sim(sm.load(FIXTURES / "two_link_arm.urdf"), worlds=1)
    two = sm.Sim(sm.load(FIXTURES / "two_link_arm.urdf", scale=2.0), worlds=1)
    # Free base at the origin: the forearm sits twice as high.
    z1 = one.body_position.numpy()[0, 2, 2]
    z2 = two.body_position.numpy()[0, 2, 2]
    assert z2 == pytest.approx(2 * z1, rel=1e-5)
    assert one.coord_slice("world_to_base") == slice(0, 7)   # a free base: 7 coordinates


@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("gear", [2, -3, 0])
@pytest.mark.parametrize("drive,kp", [('position kp="100"', 100), ("velocity", 0)])
def test_mjcf_geared_joint_drive(tmp_path, mode, gear, drive, kp):
    path = tmp_path / "geared.xml"
    path.write_text(f"""<mujoco><option gravity="0 0 0"/><worldbody>
      <body name="slider" pos="0 0 2">
        <joint name="j" type="slide" axis="1 0 0"/>
        <geom type="sphere" size=".1" mass="1"/>
      </body></worldbody><actuator>
      <{drive} joint="j" kv="4" gear="{gear}" forcerange="-100 100"/>
      </actuator></mujoco>""")
    dt = 0.01
    with sm.Sim(sm.load(path), worlds=1, solve_mode=mode, dt=dt) as sim:
        sim.set_state([[0.1]], [[0.2]])
        sim.step(1)
        # Implicit Euler for a 1 kg mass. The transmission scales both gain terms twice.
        k, d = kp * gear**2, 4 * gear**2
        expected = (0.2 - dt * k * 0.1) / (1 + dt * d + dt**2 * k)
        assert sim.joint_qd.numpy()[0, 0] == pytest.approx(expected, abs=2e-6)
        if gear:
            assert sim.links[0].effort_limit == pytest.approx(100 * abs(gear))


def test_mjcf_biped_with_mesh_feet_steps_on_contacts():
    model = sm.load(FIXTURES / "hopper.xml")
    assert "left_knee" in model.joint_names and "torso" in model.link_names
    sim = sm.Sim(model, worlds=1, dt=1 / 240)
    for _ in range(240):
        sim.step()
    torso = sim.body_position.numpy()[0, model.link_names.index("torso")]
    assert np.all(np.isfinite(torso))
    assert torso[2] > 0.3                      # standing on its feet, not through the floor


def test_usda_rigid_bodies_and_drive():
    model = sm.load(FIXTURES / "pendulum_and_cube.usda")
    assert model.link_names == ["base", "link", "box"]
    sim = sm.Sim(model, worlds=1, dt=1 / 240)
    for _ in range(480):
        sim.step()
    box = sim.body_position.numpy()[0, 2]
    assert box[2] == pytest.approx(0.05, abs=0.01)   # landed on the plane
    assert sim.joint("hinge").q[0, 0] > 0.05         # the drive lifts the link


def test_errors_name_the_element(tmp_path):
    missing = tmp_path / "missing.urdf"
    missing.write_text("<robot name='x'><link name='a'><collision><geometry>"
                       "<mesh filename='nowhere.stl'/></geometry></collision></link></robot>")
    with pytest.raises(sm.AssetError) as error:
        sm.load(missing)
    assert error.value.element == "robot/link[@name='a']/collision[0]/geometry/mesh"

    unknown = tmp_path / "unknown.urdf"
    # Give both links valid volume so validation reaches the unknown joint type.
    volume = "<collision><geometry><box size='1 1 1'/></geometry></collision>"
    unknown.write_text(f"<robot name='x'><link name='a'>{volume}</link><link name='b'>{volume}</link>"
                       "<joint name='spin' type='screw'><parent link='a'/><child link='b'/></joint></robot>")
    with pytest.raises(sm.AssetError, match="screw") as error:
        sm.load(unknown)
    assert error.value.element == "robot/joint[@name='spin']"

    broken = tmp_path / "broken.xml"
    broken.write_text("<mujoco><worldbody></mujoco>")
    with pytest.raises(sm.AssetError, match="malformed"):
        sm.load(broken)

    with pytest.raises(sm.NotAvailableError, match="no importer"):
        sm.load(tmp_path / "mesh.obj")


def test_unsupported_features_are_typed_and_lenient_reports_them(tmp_path):
    path = tmp_path / "mimic.urdf"
    path.write_text("""<robot name='m'>
      <link name='a'><inertial><mass value='1'/><inertia ixx='0.01' iyy='0.01' izz='0.01' ixy='0' ixz='0' iyz='0'/></inertial></link>
      <link name='b'><inertial><mass value='1'/><inertia ixx='0.01' iyy='0.01' izz='0.01' ixy='0' ixz='0' iyz='0'/></inertial></link>
      <link name='c'><inertial><mass value='1'/><inertia ixx='0.01' iyy='0.01' izz='0.01' ixy='0' ixz='0' iyz='0'/></inertial></link>
      <joint name='j1' type='continuous'><parent link='a'/><child link='b'/></joint>
      <joint name='j2' type='continuous'><parent link='b'/><child link='c'/><mimic joint='j1'/></joint>
    </robot>""")
    assert not any(e.attribute == "mimic" for e in sm.load(path).import_report)
    # The follower must refer to a different joint with a scalar coordinate.
    path.write_text(path.read_text().replace("<mimic joint='j1'/>", "<mimic joint='j2'/>"))
    with pytest.raises(sm.UnsupportedFeatureError) as error:
        sm.load(path)
    assert error.value.element == "joints[2] (j2).mimic"
    assert isinstance(error.value, sm.UnsupportedModelError)
    model = sm.load(path, lenient=True)
    assert any(e.kind == "approximated" and e.attribute == "mimic" for e in model.import_report)


def test_links_added_to_a_loaded_model_join_its_description():
    model = sm.load(FIXTURES / "two_link_arm.urdf", fixed_base=True)
    before = model.link_count
    model.add_articulation([sm.Link(joint="free", name="box", joint_name="box", mass=0.5,
                                    inertia=(1.6e-3,) * 3, shape=sm.Box((0.07, 0.07, 0.07)),
                                    parent_anchor=sm.Pose((0.45, -0.3, 0.07)))])
    assert model.link_count == before + 1
    assert model.link_names[-1] == "box"
    sim = sm.Sim(model, worlds=1, dt=1 / 240)
    for _ in range(120):
        sim.step()
    assert sim.joint("box").q[0, 2] == pytest.approx(0.07, abs=0.01)   # resting on the ground


def test_free_armature_on_a_link_added_to_a_loaded_model():
    model = sm.load(FIXTURES / "two_link_arm.urdf", fixed_base=True)
    model.add_articulation([sm.Link(joint="free", name="box", mass=1., inertia=(.01, .01, .01),
                                    armature=(0., 0., 0., 0., 0., .09), shape=sm.Box((.05, .05, .05)),
                                    parent_anchor=sm.Pose((2., 2., 1.)))])
    with sm.Sim(model, 1, dt=1 / 240) as sim:
        box = next(l for l in sim.links if l.name == "box")
        torque = np.zeros((1, sim.dofs_per_world), np.float32)
        torque[0, box.dofs.stop - 1] = 1.
        sim.step(1, joint_torque=torque)
        # One newton metre about z against the body's 0.01 plus the 0.09 armature.
        assert sim.joint_qd.numpy()[0, box.dofs.stop - 1] == pytest.approx(10. / 240, rel=.05)


ROTATED_INERTIA_URDF = """<robot name="tilted">
  <link name="base"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="arm"><inertial><origin xyz="0.1 0.02 -0.03"/><mass value="1.5"/>
    <inertia ixx="0.02" iyy="0.03" izz="0.04" ixy="0.006" ixz="-0.004" iyz="0.003"/></inertial></link>
  <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/>
    <origin xyz="0 0 1" rpy="0.2 0 0"/><axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="100" velocity="100"/></joint>
</robot>
"""


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_link_frame_edits_on_a_loaded_model_use_its_description_frames(tmp_path, mode):
    # The arm's inertia is not axis-aligned, so Steel compiles it in a rotated principal frame.
    # Writing back the authored frames must leave the model unchanged.
    path = tmp_path / "tilted.urdf"
    path.write_text(ROTATED_INERTIA_URDF)
    with sm.Sim(sm.load(path, fixed_base=True), 2, solve_mode=mode, dt=1 / 240) as sim:
        arm = next(l for l in sim.links if l.name == "arm")
        target = np.full((2, 1), .8, np.float32)
        sim.step(1, target_pos=target)
        sim.update_link_frames(arm.index, parent=sm.Pose((0., 0., 1.), _rpy_quaternion(.2, 0., 0.)),
                               child=sm.Pose(), world=1)
        for _ in range(3):
            sim.step(20, target_pos=target)
        q = sim.joint_q.numpy()
        assert abs(q[0, arm.coords.start]) > .2
        np.testing.assert_allclose(q[1], q[0], atol=1e-5)
        np.testing.assert_allclose(sim.body_position.numpy()[1], sim.body_position.numpy()[0], atol=1e-5)
        np.testing.assert_allclose(sim.body_rotation.numpy()[1], sim.body_rotation.numpy()[0], atol=1e-5)


def _rpy_quaternion(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2),
                              np.cos(yaw / 2), np.sin(yaw / 2))
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


UNCONVERTED_EQUALITY_MJCF = """<mujoco><worldbody><body name="arm"><joint name="hinge" type="hinge"/>
<geom type="sphere" size=".1"/><body name="tip" pos="1 0 0"><joint name="slider" type="slide"/>
<geom type="sphere" size=".1"/></body></body></worldbody>
<equality><tendon tendon1="cable"/><joint joint1="slider" joint2="hinge"/></equality></mujoco>
"""


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_unconverted_active_mjcf_equality_is_left_disabled_when_lenient(tmp_path, mode):
    path = tmp_path / "equality.xml"
    path.write_text(UNCONVERTED_EQUALITY_MJCF)
    model = sm.load(path, lenient=True)
    assert any(e.element == "equalities[0]" for e in model.import_report)
    with sm.Sim(model, 1, solve_mode=mode) as sim:
        sim.step(1)
        assert np.isfinite(sim.joint_q.numpy()).all()
    with pytest.raises(sm.UnsupportedFeatureError, match="equalities\\[0\\]"):
        sm.Sim(sm.load(path), 1, solve_mode=mode)


def test_add_body_helper_composes_prop_with_loaded_asset():
    model = sm.load(FIXTURES / "two_link_arm.urdf", fixed_base=True)
    model.add_body(sm.Box((0.05, 0.05, 0.05)), mass=0.5, position=(0.4, 0.0, 0.2), name="cube")
    assert model.link_names[-1] == "cube"
    with pytest.raises(ValueError, match="cannot auto-compute inertia"):
        model.add_body(sm.Cone(0.1, 0.05), mass=0.5)
    with sm.Sim(model, worlds=4, dt=1 / 60) as sim:
        sim.set_targets({"shoulder": 0.5})
        for _ in range(10):
            sim.step()
        q = sim.joint_q.numpy()
        assert q.shape == (4, 9)
        assert np.all(np.isfinite(q))


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_mjcf_reference_preserves_the_authored_pose(tmp_path, mode):
    # Newton uses displacement from ref. At rest MuJoCo and Newton keep both authored frames.
    path = tmp_path / "reference.xml"
    path.write_text("""<mujoco><option gravity="0 0 0"/><worldbody>
      <body name="slider" pos="1 0 2">
        <joint name="slide" type="slide" axis="1 0 0" ref=".25" range=".2 .3" stiffness="100" springref=".25"/>
        <geom type="sphere" size=".1" mass="1"/>
        <body name="arm" pos="0 0 1">
          <joint name="hinge" type="hinge" axis="1 0 0" ref="60" range="30 90" stiffness="10" springref="60"/>
          <geom type="sphere" size=".1" mass="1"/>
        </body>
      </body></worldbody></mujoco>""")
    with sm.Sim(sm.load(path), worlds=1, solve_mode=mode, dt=.01) as sim:
        sim.step(1)
        np.testing.assert_allclose(sim.body_position.numpy()[0, :, :3], [[1, 0, 2], [1, 0, 3]], atol=1e-6)
        np.testing.assert_allclose(sim.body_rotation.numpy()[0], [[0, 0, 0, 1]] * 2, atol=1e-6)
        np.testing.assert_allclose(sim.joint_q.numpy(), 0, atol=1e-6)
        np.testing.assert_allclose(sim.links[0].limits, [-.05, .05], atol=1e-6)
        np.testing.assert_allclose(sim.links[1].limits, [-np.pi/6, np.pi/6], atol=1e-6)
