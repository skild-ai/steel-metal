# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Check opt-in signed contact probes against independent Steel steps."""

from functools import partial

import numpy as np
import pytest
import steel_metal as sm

from backward_fixtures import basis, mlx_vjp, scene, serial, sphere, state
from closed_form_contacts import sphere_step

pytest.importorskip("mlx.core")
from steel_metal.contact_fd import ContactProbeBatch


simulator = partial(serial, iterations=12, contacts="pipeline")


def drop_sphere():
    return sphere(gravity=(0, 0, -9.81), friction=1, linear_damping=0)


def signed_sphere_states(q, v, gap, speed):
    worlds = len(q)
    poses = np.tile(q, (9, 1, 1))
    rates = np.tile(v, (9, 1, 1))
    poses[1:3, :, 2] += np.array([-gap, gap])[:, None]
    for axis in range(3):
        rates[3 + 2 * axis:5 + 2 * axis, :, axis] += np.array([-speed, speed])[:, None]
    return poses.reshape(9 * worlds, -1), rates.reshape(9 * worlds, -1)


def impulse_columns(velocities, widths):
    """Extract signed columns and subtract the free incoming velocity identity."""
    columns = ((velocities[2::2] - velocities[1::2]) / (2 * np.asarray(widths)[:, None, None])).transpose(1, 0, 2)
    columns[:, 1:, :3] -= np.eye(3)
    return columns


@pytest.mark.parametrize("gap,speed", [(1e-4, .02), (2.5e-5, .005)])
def test_sphere_fd_across_detector_touchdown_and_coulomb_kink(gap, speed):
    # Include both signs of slip and the velocity where the tangent sticks at its limit.
    load = 2 * (.04 + 9.81 * .005)
    mobility = .5 + .0995**2 / .1
    kink = load * mobility
    fixtures = [
        (.14, 0, 0), (.10401, -1, 0), (.10405, -1, 0), (.10401, 1, 0),
        (.099, 0, .005), (.099, 0, .5), (.099, 0, -.5),
        (.099, 0, kink - 2 * speed), (.099, 0, kink), (.099, 0, kink + 2 * speed),
    ]
    sweep = [(.1 + center + k * .000021, vz, 0)
             for center in (0, .004) for vz in (-1, 1) for k in range(-9, 10)]
    q = np.zeros((len(fixtures) + len(sweep), 7), "f")
    v = np.zeros((len(q), 6), "f")
    q[:, 2], v[:, 2], v[:, 0] = np.asarray(fixtures + sweep).T
    q[:, 6] = 1
    worlds = len(q)
    widths = [gap, speed, speed, speed]
    with (
        simulator(drop_sphere(), worlds * 9, contact_probe_kernels=True) as scratch,
        simulator(drop_sphere(), worlds * 9) as hard,
    ):
        probes = ContactProbeBatch(scratch, worlds, ["sole"], gap=gap, speed=speed)
        scratch.set_state(np.tile(q, (9, 1)), np.tile(v, (9, 1)))
        q_signed, v_signed = signed_sphere_states(q, v, gap, speed)
        hard.set_state(q_signed, v_signed)
        scratch.step(1)
        hard.step(1)
        for a, b in zip(state(scratch), state(hard), strict=True):
            np.testing.assert_array_equal(a[:worlds].view("u4"), b[:worlds].view("u4"))
        solved = state(hard)[1].reshape(9, worlds, 6)
        columns = np.asarray(probes.columns())
        np.testing.assert_allclose(columns, impulse_columns(solved, widths), rtol=.003, atol=.1)
        size = len(fixtures)
        exact = sphere_step(q_signed[:, 2] - np.float32(.1), v_signed).reshape(9, worlds, 6)
        np.testing.assert_allclose(solved[:, :size], exact[:, :size], rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(columns[:size], impulse_columns(exact, widths)[:size],
                                   rtol=.004, atol=.025)
        np.testing.assert_allclose(columns[7:10, 1, 0], [-.5 / mobility, -.25 / mobility, 0], atol=.002)
        np.testing.assert_allclose(columns[[7, 9], 3, 0], [0, 1], atol=.002)
        loaded = set(scratch.contact_forces["world"])
        assert 1 not in loaded and worlds + 1 in loaded and 2 * worlds + 1 not in loaded
        assert (worlds + 2 in loaded) == (gap > .00005)


@pytest.mark.parametrize("dt,iterations,nesterov", [(.005, 12, False), (.02, 8, True)])
def test_warm_probe_columns_match_hard_signed_forces(dt, iterations, nesterov):
    settings = dict(dt=dt, iterations=iterations, nesterov=nesterov, contact_warmstart=True,
                    friction_anchor_beta=.2)
    q, v = [0, 0, .099, 0, 0, 0, 1], [.12, -.03, 0, 0, 0, 0]
    speed = .02
    with (
        simulator(drop_sphere(), 9, contact_probe_kernels=True, **settings) as scratch,
        simulator(drop_sphere(), 7, **settings) as hard,
    ):
        probes = ContactProbeBatch(scratch, 1, ["sole"], speed=speed)
        for sim in (scratch, hard):
            sim.set_state(np.tile(q, (sim.worlds, 1)), np.tile(v, (sim.worlds, 1)))
        for _ in range(12):
            scratch.step(1)
            hard.step(1)
            np.testing.assert_array_equal(state(scratch)[1][0].view("u4"), state(hard)[1][0].view("u4"))
        assert np.any(hard.contact_forces["force"][:, 2])
        wrench = np.zeros(hard.body_wrench.shape, "f")
        wrench[1::2, 0, :3] = -2 * speed / dt * np.eye(3)
        wrench[2::2, 0, :3] = 2 * speed / dt * np.eye(3)
        hard.step(1, body_wrench=wrench)
        scratch.step(1)
        rates = state(hard)[1]
        expected = (rates[2::2] - rates[1::2]) / (2 * speed)
        expected[:, :3] -= np.eye(3)
        np.testing.assert_allclose(np.asarray(probes.columns())[0, 1:], expected, rtol=.003, atol=.002)


@pytest.mark.parametrize(("branched", "worlds"), [(False, 1), (True, 3), (False, 15)],
                         ids=["dense-chain", "sparse-tree", "scratch-crosses-dense-cutoff"])
def test_probe_nominal_matches_grouped_articulated_mass_across_refreshes(branched, worlds):
    # The ordinary step assembles a 35-DOF mass in a threadgroup. The FD
    # batch must finish the same factor before it is copied to its probe lanes.
    links = [sm.Link(joint="prismatic", parent=i - 1, axis=(0, 0, 1), armature=.25,
                     name=f"slider{i}", shape=sm.Sphere(.1) if i == 34 else None)
             for i in range(35)]
    if branched:
        # Two branches and a hinge exercise the sparse factor's rotational mass terms.
        links[18] = sm.Link(joint="revolute", parent=3, axis=(0, 1, 0), armature=.25,
                            parent_anchor=sm.Pose((.12, 0, 0)), com=(.08, 0, 0))
    model = scene(*links, ground=sm.Ground(), gravity=(0, 0, -9.81))
    with (simulator(model, 9 * worlds, update_mass_matrix_interval=2, contact_probe_kernels=True) as scratch,
          simulator(model, worlds, update_mass_matrix_interval=2) as hard):
        probes = ContactProbeBatch(scratch, worlds, ["slider34"])
        pose = np.zeros((worlds, 35), "f")
        pose[:, 0] = .099
        torque = np.linspace(-1, 1, 35, dtype="f") + .01 * np.arange(worlds, dtype="f")[:, None]
        for sim in (scratch, hard):
            sim.set_state(np.tile(pose, (sim.worlds // worlds, 1)))
        for _ in range(3):
            for sim in (scratch, hard):
                sim.step(1, joint_torque=np.tile(torque, (sim.worlds // worlds, 1)))
            for actual, expected in zip(state(scratch), state(hard), strict=True):
                np.testing.assert_array_equal(actual[:worlds].view("u4"), expected.view("u4"))
            assert np.isfinite(np.asarray(probes.columns())).all()


def test_probe_lanes_rebuild_after_edits_during_held_oblique_foot_segment(monkeypatch):
    monkeypatch.setenv("STEEL_LAYOUT", "simd")
    contacts = [sm.Collider(sm.Sphere(.05), sm.Pose((x, y, -.094)), friction=1)
                for x in (-.075, .085) for y in (-.034, .024)]
    foot = sm.Link(name="sole", joint="free", inertia=(.08, .10, .12), colliders=contacts)
    model = scene(foot, ground=sm.Ground(friction=1), gravity=(0, 0, -9.81))
    q = np.array([[0, 0, .144, .025, -.012, 0, np.sqrt(1 - .025**2 - .012**2)]], "f")
    v = np.array([[.1, .2, -.6, .04, .03, -.02]], "f")
    with (
        simulator(model, 9, contact_probe_kernels=True, contact_warmstart=True) as scratch,
        simulator(model, 9, contact_probe_kernels=True, contact_warmstart=True) as clean,
        simulator(model, 1, contact_warmstart=True) as ordinary,
    ):
        probes = ContactProbeBatch(scratch, 1, ["sole"])
        reference = ContactProbeBatch(clean, 1, ["sole"])
        for sim in (scratch, clean):
            sim.set_state(np.tile(q, (probes.lanes, 1)), np.tile(v, (probes.lanes, 1)))
        ordinary.set_state(q, v)
        for sim in (scratch, clean):
            sim.set_contact_refresh_substeps(4)
        for count in (4, 1, 4):
            poisoned = np.tile(q, (probes.lanes - 1, 1))
            poisoned[:, 2] = .5
            scratch.set_state(poisoned, np.tile(v, (len(poisoned), 1)), worlds=list(range(1, 9)))
            scratch.step(count)
            clean.step(count)
            np.testing.assert_array_equal(np.asarray(probes.velocity).view("u4"),
                                          np.asarray(reference.velocity).view("u4"))
            for _ in range(count):
                ordinary.step(1)
            for a, b in zip(state(scratch), state(ordinary), strict=True):
                np.testing.assert_array_equal(a[:1].view("u4"), b.view("u4"))


@pytest.mark.parametrize("surface", ["imported_plane", "vertical_wall", "wall_gap"])
def test_probe_columns_on_fixed_terrain(surface, tmp_path):
    if surface == "imported_plane":
        xml = tmp_path / "foot.xml"
        xml.write_text("""<mujoco><worldbody>
          <body name="terrain"><geom type="plane" size="1 1 .01"/></body>
          <body name="sole"><freejoint/><geom type="sphere" size=".1" mass="2"/></body>
        </worldbody></mujoco>""")
        model = sm.load(xml)
        q, v = np.array([[0, 0, .099, 0, 0, 0, 1]], "f"), np.zeros((1, 6), "f")
        channel, width, expected = 0, 1e-4, -40.
        poses, rates = np.tile(q, (3, 1)), np.tile(v, (3, 1))
        poses[:, 2] += [0, -width, width]
    else:
        model = scene(sm.Link(joint="fixed", shape=sm.Box((.1, .5, .5)), friction=0,
                              parent_anchor=sm.Pose((-.1, 0, 0))))
        model.add_articulation([sm.Link(name="sole", joint="prismatic", axis=(1, 0, 0),
                                       mass=2, shape=sm.Box((.08, .06, .06)), friction=0)])
        q, v = np.array([[.079]], "f"), np.array([[-.7]], "f")
        channel, width, expected = 1, .02, -1.
        poses, rates = np.tile(q, (3, 1)), v + np.array([[0], [-width], [width]], "f")
        if surface == "wall_gap":
            channel, width, expected = 0, 1e-4, -40.
            poses = q + np.array([[0], [-width], [width]], "f")
            rates = np.tile(v, (3, 1))
    with simulator(model, 9, contact_probe_kernels=True) as scratch, simulator(model, 3) as hard:
        directions = [(1, 0, 0)] if surface == "wall_gap" else None
        probes = ContactProbeBatch(scratch, 1, ["sole"], gap_directions=directions)
        scratch.set_state(np.tile(q, (9, 1)), np.tile(v, (9, 1)))
        hard.set_state(poses, rates)
        scratch.step(1)
        hard.step(1)
        for a, b in zip(state(scratch), state(hard), strict=True):
            np.testing.assert_array_equal(a[0].view("u4"), b[0].view("u4"))
        speed = state(hard)[1]
        slope = (speed[2] - speed[1]) / (2 * width)
        if channel:
            slope[0] -= 1
        output = 2 if surface == "imported_plane" else 0
        np.testing.assert_allclose(slope[output], expected, atol=.015)
        np.testing.assert_allclose(np.asarray(probes.columns())[0, channel], slope, atol=.015)


def two_support_foot(*, wall=False):
    names = ("left", "right")
    root = sm.Link(joint="free", mass=1, inertia=(.05,) * 3, linear_damping=0, angular_damping=0)
    feet = [sm.Link(parent=0, name=name, joint="fixed", parent_anchor=sm.Pose((0, x, 0) if wall else (x, 0, 0)),
                    mass=.5, inertia=(.01,) * 3, friction=0, shape=sm.Sphere(.05))
            for name, x in zip(names, (-.08, .08), strict=True)]
    if not wall:
        return scene(root, *feet, ground=sm.Ground(friction=0), gravity=(0, 0, -9.81)), names
    model = scene(root, *feet, gravity=(-9.81, 0, 0))
    model.add_articulation([sm.Link(name="wall", joint="fixed", shape=sm.Box((.1, .5, .5)),
                                    parent_anchor=sm.Pose((-.1, 0, 0)), friction=0)])
    return model, names


@pytest.mark.parametrize("spin", [0, 18], ids=["load_transfer", "rotating_pose_cotangent"])
def test_two_support_fd_replaces_contact_response_once(spin):
    model, names = two_support_foot()
    q = np.array([[0, 0, .049, 0, 0, 0, 1]], "f")
    v = np.array([[0, 0, 0, 0, 0, spin]], "f")
    with simulator(model, 17, contact_probe_kernels=True) as scratch, simulator(model, 1) as hard:
        probes = ContactProbeBatch(scratch, 1, names)
        scratch.set_state(np.tile(q, (17, 1)), np.tile(v, (17, 1)))
        hard.set_state(q, v)
        tape = hard.backward_tape([(name, (0, 0, 0), .05) for name in names], finite_difference=True)
        tape.step(1)
        scratch.step(1)
        correction = probes.correction(tape)
        zero, rate = np.zeros_like(v), basis(v, 2)
        if not spin:
            columns = np.asarray(probes.columns())[0]
            np.testing.assert_allclose(columns[[0, 4]][:, [2, 4]], [[-20, -250], [-20, 250]],
                                       rtol=.005, atol=.05)
            got = mlx_vjp(tape, zero, rate, support_difference=correction)[:2, 0, 2]
            expected = []
            for field, width in [(0, 1e-4), (1, .02)]:
                rates = []
                for sign in (1, -1):
                    perturbed = [q.copy(), v.copy()]
                    perturbed[field][0, 2] += sign * width
                    hard.set_state(*perturbed)
                    hard.step(1)
                    rates.append(state(hard)[1][0, 2])
                expected.append((rates[0] - rates[1]) / (2 * width))
            np.testing.assert_allclose(got, expected, rtol=.003, atol=.01)
        else:
            omega = state(hard)[1][0, 3:].astype(float)
            direction = np.array([1., .2, -.3])
            # Left-trivialized derivative of normalize([dt * omega / 2, 1]).
            r = omega * hard.dt / 2
            pullback = hard.dt * (direction - np.cross(r, direction)) / (1 + r @ r)
            pose, rate = zero.copy(), zero.copy()
            pose[0, 3:], rate[0, 3:] = direction, pullback

            def change(pose_seed, rate_seed):
                return (mlx_vjp(tape, pose_seed, rate_seed, support_difference=correction)
                        - mlx_vjp(tape, pose_seed, rate_seed))

            actual = change(pose, zero)
            assert np.max(np.abs(actual)) > 1e-4
            np.testing.assert_allclose(actual, change(zero, rate), atol=2e-6, rtol=1e-4)


def test_wall_gap_replaces_the_horizontal_pose_cotangent():
    model, names = two_support_foot(wall=True)
    q = np.array([[.049, 0, 0, 0, 0, 0, 1]], "f")
    v = np.array([[-.7, 0, 0, 0, 0, 0]], "f")
    with (
        simulator(model, 17, contact_probe_kernels=True) as scratch,
        simulator(model, 1) as nominal,
        simulator(model, 3) as hard,
    ):
        fd = ContactProbeBatch(scratch, 1, names, gap_directions=[(1, 0, 0)] * 2)
        scratch.set_state(np.tile(q, (17, 1)), np.tile(v, (17, 1)))
        nominal.set_state(q, v)
        poses = np.tile(q, (3, 1))
        poses[1:, 0] += [-1e-4, 1e-4]
        hard.set_state(poses, np.tile(v, (3, 1)))
        sites = [(name, (0, 0, 0), .05) for name in names]
        tape = nominal.backward_tape(sites, box=((-.1, 0, 0), (.1, .5, .5)), finite_difference=True)
        tape.step(1)
        scratch.step(1)
        hard.step(1)
        actual = mlx_vjp(tape, np.zeros_like(v), basis(v, 0), support_difference=fd.correction(tape))
        solved = state(hard)[1]
        slope = (solved[2, 0] - solved[1, 0]) / 2e-4
        assert slope < -1
        np.testing.assert_allclose(actual[0, 0, 0], slope, rtol=.004, atol=.02)


def test_invalid_probe_configuration():
    with simulator(drop_sphere(), 9, contact_probe_kernels=True) as scratch:
        with pytest.raises(ValueError, match="world count"):
            ContactProbeBatch(scratch, 2, ["sole"])
        with pytest.raises(ValueError, match="distinct"):
            ContactProbeBatch(scratch, 1, ["sole", "sole"])
        with pytest.raises(sm.SteelError, match="widths"):
            ContactProbeBatch(scratch, 1, ["sole"], gap=0)
    with simulator(drop_sphere(), 9) as hard, pytest.raises(sm.SteelError, match="probe library"):
        ContactProbeBatch(hard, 1, ["sole"])
