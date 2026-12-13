# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Articulation, drive, integration and tape regressions for the serial VJP."""

import numpy as np
import pytest
import steel_metal as sm

from backward_fixtures import DT, assert_state, basis, mlx_vjp, record, scene, serial, signed, state


def test_only_endpoint_api_is_exposed():
    from steel_metal import _native

    assert {kind.name for kind in _native.BackwardBuffer} == {"ROOT_QUATERNIONS", "EXECUTED_RESPONSE"}
    for name in ("steel_backward_create_scene", "steel_fd_sim_create", "steel_backward_get_normal_impulses",
                 "steel_backward_get_contact_residuals", "steel_backward_apply", "steel_backward_finish_batch"):
        assert not hasattr(_native.lib, name)
    with serial(sm.pendulum_chain(2), 1, dt=.002) as sim:
        assert not hasattr(sim, "backward_batch")
        for keyword in ("probes", "band", "friction", "plane_height", "box", "contact_barrier_energy", "finite_difference"):
            with pytest.raises(TypeError, match=keyword):
                sim.backward_tape(**{keyword: None})
        tape = sim.backward_tape()
        assert not hasattr(tape, "contact_solve_diagnostics")
        assert not hasattr(tape, "normal_impulses")
        seed = np.ones((1, 2), dtype="f")
        with pytest.raises(TypeError, match="grad_normal_impulse"):
            tape.backward(seed, seed, grad_normal_impulse=None)
        with pytest.raises(sm.InvalidArgumentError, match="completed"):
            tape.backward(seed, seed)
        tape.step(1)
        gradients, residuals = tape.backward(seed, seed, return_solver_residuals=True)
        assert gradients["joint_torque"].shape == (1, 2)
        assert residuals["adjoint_relative"].shape == (1, 1)
        tape.close()
        with pytest.raises(sm.InvalidArgumentError, match="completed"):
            tape.backward(seed, seed)


@pytest.mark.parametrize("links", [9, 35])
def test_grouped_effective_mass_pullback(links):
    # Both sides of a 32-lane group, with off-diagonal articulated coupling.
    with serial(sm.pendulum_chain(links, stiffness=0.8, damping=0.03), 3, dt=.002) as sim:
        q = np.tile(np.linspace(-.2, .2, links, dtype="f"), (3, 1))
        v = np.tile(np.linspace(.1, -.1, links, dtype="f"), (3, 1))
        direction = np.sin(np.arange(links) + .5).astype("f")
        seed = np.tile(np.cos(np.arange(links) + .25).astype("f"), (3, 1))
        sim.set_state(q, v)
        tape = record(sim)
        grad = tape.backward(np.zeros_like(q), seed)["joint_torque"][0]
        sim.set_state(q, v)
        width = .1
        sim.step(joint_torque=np.array([0 * direction, width * direction, -width * direction]))
        realized = signed(state(sim)[1], width)[0] @ seed[0]
        np.testing.assert_allclose(grad @ direction, realized, rtol=.02, atol=3e-5)


@pytest.mark.parametrize("links", [16, 35])
def test_mlx_endpoint_pullback_matches_native(links):
    pytest.importorskip("mlx.core")

    with serial(sm.pendulum_chain(links), 3, dt=.002) as sim:
        rng = np.random.default_rng(17)
        pose, rate, qseed, vseed = rng.normal(0, .2, (4, 3, links)).astype("f")
        sim.set_state(pose, rate)
        tape = record(sim)
        small = mlx_vjp(tape, qseed, vseed)
        native = np.stack(list(tape.backward(qseed, vseed).values()))
        np.testing.assert_allclose(small, native, rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize("steps", [1, 4])
def test_free_swing_control_pullback_and_tape_reuse(steps):
    with serial(sm.pendulum_chain(2, stiffness=0.8, damping=0.03), 2, dt=.002) as sim:
        q = np.tile([.3, -.4], (2, 1)).astype("f")
        v = np.tile([.45, -.6], (2, 1)).astype("f")
        pose, rate = np.eye(2, dtype="f"), np.array([[.2, 1], [1, .2]], "f")
        direction = np.tile([.7, -.2], (2, 1)).astype("f")
        sim.set_state(q, v)
        tape = record(sim, steps)
        grad = tape.backward(pose, rate)
        for channel in ("joint_torque", "target_pos", "target_vel"):
            losses = []
            for sign in (1, -1):
                sim.set_state(q, v)
                sim.step(steps, **{channel: sign * .1 * direction})
                p, u = state(sim)
                losses.append((p * pose + u * rate).sum(axis=1))
            np.testing.assert_allclose((grad[channel] * direction).sum(1),
                                       (losses[0] - losses[1]) / .2, rtol=.04, atol=3e-6)
            sim.set_inputs(**{channel: 0})
        np.testing.assert_array_equal(tape.backward(pose, rate)["joint_torque"], grad["joint_torque"])


@pytest.mark.parametrize("active", [True, False], ids=["active", "saturated"])
def test_capped_revolute_drive_and_gravity(active):
    dt, mass, arm, inertia = DT, 1.2, .4, .025
    kp, kd, angle = 80., 2., .6
    motor = sm.Link(joint="revolute", axis=(0, 1, 0), com=(arm, 0, 0), mass=mass,
                    inertia=(inertia,) * 3, stiffness=kp, damping=kd, effort_limit=1.5)
    with serial(scene(motor, gravity=(0, 0, -9.81)), 3, iterations=12) as sim:
        epsilon = .001
        q = np.array([[angle], [angle + epsilon], [angle - epsilon]], "f")
        sim.set_state(q)
        tape = record(sim, target_pos=angle + (.01 if active else 1.0))
        seed = np.ones_like(q)
        grad = tape.backward(0 * seed, seed)
        effective = inertia + mass * arm**2 + active * dt * (kd + dt * kp)
        expected_q = dt * (-mass * 9.81 * arm * np.sin(angle) - active * kp) / effective
        np.testing.assert_allclose([signed(state(sim)[1], epsilon)[0, 0], grad["q_tangent"][0, 0]],
                                   expected_q, rtol=.001, atol=1e-4)
        for name, expected in {
            "target_pos": active * dt * kp / effective,
            "target_vel": active * dt * kd / effective,
            "qd": 1 - active * dt * (kd + dt * kp) / effective,
            "joint_torque": dt / effective,
        }.items():
            np.testing.assert_allclose(grad[name][0], expected, atol=1e-4, rtol=.001)


@pytest.mark.parametrize("gap,beta", [(.002, 1.), (-.001, .2)])
def test_joint_stop_transfers_pitch_to_parent(gap, beta):
    model = scene(sm.Link(joint="revolute", inertia=(.4,) * 3),
                  sm.Link(joint="revolute", parent=0, inertia=(.1,) * 3, limits=(0, 2)))
    q = np.zeros((3, 2), "f")
    q[:, 1] = gap + np.array([0, 1e-4, -1e-4])
    v = np.tile([0, -1], (3, 1)).astype("f")
    with serial(model, 3, iterations=12) as sim:
        sim.set_state(q, v)
        tape = record(sim)
        measured = signed(state(sim)[1], 1e-4)[0]
        for axis, transfer in enumerate((-.2, 1.)):
            seed = basis(v, axis)
            grad = tape.backward(0 * seed, seed)
            np.testing.assert_allclose([measured[axis], grad["q_tangent"][0, 1]],
                                       -transfer * beta / DT, rtol=.001)
            np.testing.assert_allclose(grad["qd"][0, 1], .2 if axis == 0 else 0, atol=1e-4)


@pytest.mark.parametrize("joints", [7, 17, 35, 65])
def test_dense_chain_matches_known_mass_matrix(joints):
    inertia = np.linspace(.08, .19, joints)
    armature = np.linspace(.35, .62, joints)
    links = [sm.Link(parent=i - 1, axis=(0, 1, 0), inertia=(float(m),) * 3,
                     armature=float(a)) for i, (m, a) in enumerate(zip(inertia, armature, strict=True))]
    upstream = np.tril(np.ones((joints, joints)))
    mass = upstream.T @ (inertia[:, None] * upstream) + np.diag(armature)
    torque, seed = np.random.default_rng(joints).uniform(-1, 1, (2, 3, joints)).astype("f")
    epsilon = .01
    with serial(scene(*links), 6, iterations=12) as sim:
        tape = record(sim, joint_torque=epsilon * np.concatenate((torque, -torque)))
        rate = state(sim)[1]
        np.testing.assert_allclose((rate[:3] - rate[3:]) / (2 * epsilon),
                                   DT * np.linalg.solve(mass, torque.T).T, rtol=2e-4, atol=3e-7)
        seed = np.tile(seed, (2, 1))
        np.testing.assert_allclose(tape.backward(0 * seed, seed)["joint_torque"],
                                   DT * np.linalg.solve(mass, seed.T).T, rtol=2e-4, atol=3e-7)


@pytest.mark.parametrize("joint", ["ball", "d6"])
def test_multiaxis_pendulum_signed_pose_rate_and_torque(joint):
    axes = {} if joint == "ball" else dict(linear_axes=[sm.JointAxis((0, 0, 1))],
                                          angular_axes=[sm.JointAxis((1, 0, 0)), sm.JointAxis((0, 1, 0))])
    link = sm.Link(joint=joint, mass=2, inertia=(.2, .3, .35), com=(.2, -.1, .12), **axes)
    with serial(scene(link, gravity=(0, 0, -9.81)), 7) as sim:
        q, _ = state(sim)
        if joint == "d6":
            q[:] = [.12, .28, -.32]
        v = np.tile([.3, -.21, .17], (7, 1)).astype("f")
        tau = np.tile([.1, -.18, .4], (7, 1)).astype("f")
        direction, width = np.array([.4, -.3, .9], "f"), .002
        delta = width * direction
        v[1:3] += [delta, -delta]
        tau[3:5] += [delta, -delta]
        if joint == "ball":
            scalar = np.sqrt(1 - delta @ delta / 4)
            q[5:7] = [[*(delta / 2), scalar], [*(-delta / 2), scalar]]
        else:
            q[5:7] += [delta, -delta]
        sim.set_state(q, v)
        tape = record(sim, joint_torque=tau)
        seed = np.tile([.8, .2, -.3], (7, 1)).astype("f")
        grad = tape.backward(0 * seed, seed)
        measured = signed(state(sim)[1] @ seed[0], width)
        predicted = [grad[field][0] @ direction for field in ("qd", "joint_torque", "q_tangent")]
        np.testing.assert_allclose(predicted, measured, atol=3e-5, rtol=.006)


def test_grouped_two_root_snapshots_and_damped_integration():
    pytest.importorskip("mlx.core")
    from steel_metal.backward_mlx import MLXRecording

    dt = .02
    model = scene(sm.Link(joint="revolute"))
    for i in range(2):
        model.add_articulation([sm.Link(name=f"root_{i}", joint="free", mass=1 + i,
                                        inertia=(1,) * 3, angular_damping=2)])
    with serial(model, 3, dt=dt) as sim:
        q, v = state(sim)
        q[:, 8] = 2
        v[:, 4:7] = [[0, 0, 0], [.001, 0, 0], [-.001, 0, 0]]
        v[:, 10:13] = [0, .4, 0]
        sim.set_state(q, v)
        start = sim.snapshot()
        hard = []
        for _ in range(2):
            sim.step(1)
            hard.append(state(sim))
        sim.restore(start)
        tapes = [sim.backward_tape() for _ in range(2)]
        tapes[0].step_sequence(tapes)
        assert_state(sim, hard[-1])
        for tape, (pose, _) in zip(tapes, hard, strict=True):
            np.testing.assert_array_equal(MLXRecording.grouped_root(tape),
                                          np.stack([pose[:, 4:8], pose[:, 11:15]], axis=1))
        tape = tapes[0]
        seed = basis(v, 4)
        pose = tape.backward(seed, 0 * seed)
        rate = tape.backward(0 * seed, seed)
        angle = 2 * np.arctan2(hard[0][0][:, 4], hard[0][0][:, 7])
        np.testing.assert_allclose([signed(angle, .001)[0], pose["qd"][0, 4],
                                    pose["joint_torque"][0, 4] / dt], dt, atol=2e-6)
        np.testing.assert_allclose(rate["qd"][0, [0, 4, 10]], [0, 1 - 2 * dt, 0], atol=2e-6)
        np.testing.assert_allclose(mlx_vjp(tape, seed, 0 * seed),
                                   np.stack(list(pose.values())), rtol=2e-5, atol=1e-6)


def test_distal_torque_through_floating_branched_tree():
    links = [sm.Link(joint="free", angular_damping=0)]
    for x, y in ((-.3, -.18), (.3, -.18), (-.3, .18), (.3, .18)):
        parent = 0
        for anchor, axis in [((x, y, 0), (0, 1, 0)), ((0, 0, -.18), (1, 0, 0)),
                             ((0, 0, -.18), (0, 0, 1))]:
            links.append(sm.Link(joint="revolute", parent=parent, axis=axis, parent_anchor=sm.Pose(anchor),
                                 com=(.02, .01, -.09), inertia=(.04, .05, .02), mass=.7))
            parent = len(links) - 1
    with serial(scene(*links, gravity=(0, 0, -9.81)), 3) as sim:
        q, v = state(sim)
        q[:, 7:] = .25
        torque = np.zeros_like(v)
        torque[:, -1] = [0, .02, -.02]
        sim.set_state(q, v)
        tape = record(sim, joint_torque=torque)
        expected = signed(state(sim)[1], .02)[0]
        assert np.max(np.abs(expected[:-1])) > .001
        for axis, slope in enumerate(expected):
            seed = basis(v, axis)
            np.testing.assert_allclose(tape.backward(0 * seed, seed)["joint_torque"][0, -1],
                                       slope, atol=6e-5, rtol=.003)


def quaternion_product(a, b):
    return np.concatenate((
        a[..., 3:] * b[..., :3] + b[..., 3:] * a[..., :3] + np.cross(a[..., :3], b[..., :3]),
        a[..., 3:] * b[..., 3:] - np.sum(a[..., :3] * b[..., :3], axis=-1, keepdims=True),
    ), axis=-1)


@pytest.mark.parametrize("speed,sign,angular_drag", [
    (0., 1., 0.),
    (4., -1., .4),
    (22., 1., None),
])
def test_asymmetric_free_body_drift_vjp(speed, sign, angular_drag):
    """Check the Euler step against finite differences of every state and effort component."""
    options = {} if angular_drag is None else {"angular_damping": angular_drag}
    link = sm.Link(name="rotor", joint="free", mass=1.8, inertia=(.12, .29, .37),
                   com=(.04, -.06, .09),
                   parent_anchor=sm.Pose(rotation=(0., .6, 0., .8)),
                   child_anchor=sm.Pose(position=(.02, .035, -.05), rotation=(.6, 0., 0., .8)), **options)
    dt = .025
    with serial(scene(link), 37, dt=dt, preset="default") as sim:
        q, v = state(sim)
        rotation = sign * np.array([.25, -.36, .11, .81])
        q[:, 3:7] = rotation / np.linalg.norm(rotation)
        v[:, :3] = [.5, -.3, .2]
        v[:, 3:] = speed * np.array([.42, -.67, .61])
        effort = np.zeros_like(v)
        if speed:
            effort[:] = [.4, -.2, .7, .8, .4, -.5]
        widths = [.001, .003, .015]
        for group, h in enumerate(widths):
            for axis in range(6):
                plus = 1 + 2 * (group * 6 + axis)
                for row, delta in [(plus, h), (plus + 1, -h)]:
                    if group == 0 and axis >= 3:
                        inc = np.zeros(4)
                        inc[axis - 3], inc[3] = np.sin(delta / 2), np.cos(delta / 2)
                        q[row, 3:] = quaternion_product(inc, q[row, 3:])
                    else:
                        (q, v, effort)[group][row, axis] += delta
        sim.set_state(q, v)
        tape = record(sim, joint_torque=effort)
        q1, v1 = state(sim)
        a, b = q1[1::2, 3:].astype("d"), q1[2::2, 3:].astype("d")
        delta = quaternion_product(a, b * [-1, -1, -1, 1])
        angle = 2 * np.arctan2(np.linalg.norm(delta[:, :3], axis=1), delta[:, 3])
        rotvec = delta[:, :3] * np.divide(angle, np.linalg.norm(delta[:, :3], axis=1),
                                           out=np.full_like(angle, 2.), where=angle != 0)[:, None]
        pose_delta = np.column_stack((q1[1::2, :3] - q1[2::2, :3], rotvec))
        rate_delta = v1[1::2] - v1[2::2]
        for i in range(12):
            pose = basis(v, i % 6) if i < 6 else 0 * v
            rate = basis(v, i % 6) if i >= 6 else 0 * v
            gradients = tape.backward(pose, rate)
            measured = (pose_delta @ pose[0] + rate_delta @ rate[0]) / np.repeat(2 * np.array(widths), 6)
            actual = np.concatenate([gradients[field][0] for field in ("q_tangent", "qd", "joint_torque")])
            np.testing.assert_allclose(actual, measured, atol=.004, rtol=.012, err_msg=f"output {i}")
        seed = np.broadcast_to(np.arange(1, 7, dtype="f"), v.shape).copy()
        np.testing.assert_allclose(mlx_vjp(tape, seed, -seed), np.stack(list(tape.backward(seed, -seed).values())),
                                   atol=5e-5, rtol=3e-5)


def test_two_rigid_drifts_in_a_held_control_interval():
    link = sm.Link(name="first", joint="free", mass=1.1, inertia=(.12, .29, .37), angular_damping=.1)
    model = scene(link)
    model.add_articulation([sm.Link(name="second", joint="free", mass=.8, inertia=(.1, .18, .24))])
    with serial(model, 3, dt=.02, preset="default") as sim:
        q, v = state(sim)
        v[:, 3:6] = [-7, 3, 4]
        v[:, 9:12] = [4, -5, 8]
        sim.set_state(q, v)
        direction = np.zeros(12, dtype="f")
        direction[9:] = [.5, -1, .7]
        h = .025
        tau = np.stack([0 * direction, h * direction, -h * direction])
        tape = record(sim, steps=3, joint_torque=tau)
        seed = np.zeros_like(v)
        seed[:, 9:] = [1, -.3, .4]
        rate = state(sim)[1]
        grad = tape.backward(0 * v, seed)["joint_torque"][0]
        fd = (rate[1] - rate[2]) @ seed[0] / (2 * h)
        assert abs(fd) > .05
        np.testing.assert_allclose(grad @ direction, fd, atol=.001, rtol=.003)
        np.testing.assert_array_equal(grad[:6], 0)
        np.testing.assert_allclose(mlx_vjp(tape, 0 * v, seed)[4, 0], grad, atol=5e-5, rtol=3e-5)


@pytest.mark.parametrize("fixed_first", [True, False])
def test_loaded_hinge_angle_derivative_with_fixed_articulation(fixed_first):
    # The fixed plane and the free root share a DOF start when the plane comes first.
    plane = [sm.Link(joint="fixed", shape=sm.Plane(), friction=.7)]
    arm = [
        sm.Link(joint="free", mass=1.5, inertia=(.16, .13, .2)),
        sm.Link(parent=0, joint="revolute", axis=(0, 1, 0), mass=1, inertia=(.03, .04, .05),
                com=(.2, 0, -.08), friction=.7,
                colliders=[sm.Collider(sm.Sphere(.1), sm.Pose((.4, .06, -.18)))]),
    ]
    first, second = (plane, arm) if fixed_first else (arm, plane)
    model = scene(*first, gravity=(0, 0, -9.81)).add_articulation(second)
    with serial(model, 5, dt=.01, iterations=128, contacts="pipeline", body_pair_reduction=True) as sim:
        q, v = state(sim)
        q[:] = [0, 0, .405, 0, 0, 0, 1, .4]
        v[:] = [.8, 1.2, -1, .3, -.7, .55, 1.25]
        widths = np.array([.0005, .002])
        q[1::2, -1] += widths
        q[2::2, -1] -= widths
        sim.set_state(q, v)
        tape = record(sim)
        assert tape.method == "implicit_endpoint"
        contacts = sim.contact_forces
        np.testing.assert_array_equal(np.sort(contacts["world"]), np.arange(5))
        assert np.all(np.linalg.norm(contacts["force"], axis=1) > 1)
        measured = signed(state(sim)[1][:, -1], widths)
        gradient = tape.backward(0 * v, basis(v, -1))["q_tangent"][0, -1]
        np.testing.assert_allclose(gradient, measured, rtol=.001, atol=.001)


@pytest.mark.parametrize("preset", ["default"])
@pytest.mark.parametrize("coupled", [False, True])
def test_bilateral_force_transfer_through_recorded_iterations(preset, coupled):
    model = sm.Model(gravity=(0, 0, 0))
    masses = [1., 1.3, .7] if coupled else [1., 1.]
    for d, mass in enumerate(masses):
        model.add_articulation([sm.Link(name=f"rail{d}", joint="prismatic", axis=(1, 0, 0), mass=mass)])
    model.add_constraint(sm.Closure("fixed", 0, 1))
    if coupled:
        model.add_constraint(sm.Mimic(2, 1, scale=-.7))
    n = len(masses)
    with serial(model, 1 + 6*n, dt=.01, iterations=8, preset=preset, nesterov=True) as sim:
        q, v = state(sim)
        # Nonzero states exercise the recorded restart branch.
        q[:] = np.linspace(.001, .002, n)
        v[:] = np.linspace(.08, .12, n)
        tau = np.zeros_like(v)
        widths = [.00005, .0005, .05]
        for family, (array, width) in enumerate(zip((q, v, tau), widths)):
            for d in range(n):
                w = 1 + 2 * (family*n + d)
                array[w, d] += width
                array[w+1, d] -= width
        sim.set_state(q, v)
        tape = record(sim, joint_torque=tau)
        q1, v1 = state(sim)
        for output in range(n):
            e = basis(v, output)
            for pose, rate, expected in [(e, 0*e, q1), (0*e, e, v1)]:
                grad = tape.backward(pose, rate)
                native = np.stack(list(grad.values()))
                np.testing.assert_allclose(mlx_vjp(tape, pose, rate), native, rtol=2e-5, atol=2e-5)
                for family, field in enumerate(("q_tangent", "qd", "joint_torque")):
                    start = 1 + 2*family*n
                    fd = (expected[start:start+2*n:2, output] - expected[start+1:start+2*n:2, output]) / (2*widths[family])
                    np.testing.assert_allclose(grad[field][0], fd, rtol=.005, atol=3e-4)
                    if output == 1 and field == "joint_torque" and expected is v1:
                        assert abs(fd[0]) > .001


@pytest.mark.parametrize("initial_speed", [0., .4], ids=["sticking", "sliding"])
def test_euler_passive_joint_with_dry_friction(initial_speed):
    model = scene(sm.Link(joint="revolute", inertia=(.05, .05, .05),
                          passive_damping=.03, joint_friction=.02))
    with serial(model, 3, dt=.01, iterations=8) as sim:
        q, v = state(sim)
        v.fill(initial_speed)
        width = .004
        sim.set_state(q, v)
        tape = record(sim, 3, joint_torque=np.array([[0.], [width], [-width]], dtype="f"))
        assert tape.method == "implicit_endpoint"
        speed = state(sim)[1]
        seed = np.ones_like(v)
        native = tape.backward(0 * seed, seed)
        expected = signed(speed, width)[0, 0]
        if initial_speed == 0:
            assert abs(expected) < 2e-6
        else:
            assert expected > .5
        np.testing.assert_allclose(native["joint_torque"][0, 0], expected, atol=2e-5, rtol=.001)
        np.testing.assert_allclose(mlx_vjp(tape, 0 * seed, seed), np.stack(list(native.values())),
                                   atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("dt,rate", [(.01, 1.), (.025, 18.)])
def test_euler_chain_state_and_effort_vjp(dt, rate):
    # Eccentric masses couple the joints and give a configuration-dependent kick.
    model = scene(sm.Link(joint="revolute", axis=(0, 0, 1), inertia=(.1,)*3, mass=1., armature=.006),
                  sm.Link(parent=0, joint="revolute", parent_anchor=sm.Pose((.5, 0, 0)),
                          axis=(0, 0, 1), com=(.3, 0, 0), inertia=(.05,)*3, mass=.6, armature=.013),
                  gravity=(0, -3., 0))
    with serial(model, 13, dt=dt, iterations=8) as sim:
        q, v = state(sim)
        q[:] = [.41, -.67]
        v[:] = rate * np.array([.77, -.53])
        u = np.empty_like(v)
        u[:] = [.6, -.3]
        widths = [.001, .001*rate, .05]
        for family, (array, h) in enumerate(zip((q, v, u), widths)):
            for d in range(2):
                w = 1 + 2*(2*family + d)
                array[w, d] += h
                array[w+1, d] -= h
        sim.set_state(q, v)
        tape = record(sim, joint_torque=u)
        q1, v1 = state(sim)
        for k in range(2):
            e = basis(v, k)
            for pose, speed, output in [(e, 0*e, q1), (0*e, e, v1)]:
                g = tape.backward(pose, speed)
                np.testing.assert_allclose(mlx_vjp(tape, pose, speed), np.stack(list(g.values())), atol=3e-5, rtol=2e-5)
                for j, key in enumerate(("q_tangent", "qd", "joint_torque")):
                    w = 1 + 4*j
                    fd = (output[w:w+4:2, k] - output[w+1:w+4:2, k]) / (2*widths[j])
                    np.testing.assert_allclose(g[key][0], fd, atol=.0015, rtol=.01)


@pytest.mark.parametrize("limits", [(-np.inf, np.inf), (-4., 4.)])
def test_euler_chain_through_four_steps(limits):
    # The finite bounds stay inactive throughout this rollout.
    model = scene(
        sm.Link(joint="revolute", axis=(0, 0, 1), mass=1, inertia=(.1,) * 3, armature=.006),
        sm.Link(parent=0, joint="revolute", parent_anchor=sm.Pose((.5, 0, 0)),
                axis=(0, 0, 1), mass=.6, com=(.3, 0, 0), inertia=(.05,) * 3, armature=.013, limits=limits),
        gravity=(0, -3, 0),
    )
    with serial(model, 13, dt=.025, iterations=8, contact_response="immediate") as sim:
        q, v = state(sim)
        q[:] = [.41, -.67]
        v[:] = [2.31, -1.59]
        u = np.full_like(v, [.6, -.3])
        widths = [.0015, .01, .05]
        for family, (values, h) in enumerate(zip((q, v, u), widths)):
            for d in range(2):
                plus = 1 + 4 * family + 2 * d
                values[plus, d] += h
                values[plus + 1, d] -= h
        sim.set_state(q, v)
        tape = record(sim, steps=4, joint_torque=u)
        assert tape.method == "implicit_endpoint"
        pose, rate = state(sim)
        for axis in range(2):
            seed = basis(v, axis)
            for qp, vp, observed in [(seed, 0 * seed, pose), (0 * seed, seed, rate)]:
                grad = tape.backward(qp, vp)
                np.testing.assert_allclose(mlx_vjp(tape, qp, vp), np.stack(list(grad.values())),
                                           rtol=3e-5, atol=2e-5)
                for family, field in enumerate(("q_tangent", "qd", "joint_torque")):
                    start = 1 + 4 * family
                    fd = signed(observed[start-1:start+4], widths[family])[:, axis]
                    np.testing.assert_allclose(grad[field][0], fd, rtol=.003, atol=.0005)


@pytest.mark.parametrize("speed", [1., 12.])
def test_euler_floating_tree_pullback(speed):
    model = scene(sm.Link(name="base", joint="free", mass=1.3, com=(.12,-.08,.09), inertia=(.18,.29,.36),
                          angular_damping=.3, parent_anchor=sm.Pose((.3,-.1,.05), (0,0,.6,.8))),
                  sm.Link(parent=0, joint="revolute", axis=(0,1,0), parent_anchor=sm.Pose((.3,.1,-.2)),
                          mass=.8, com=(.19,.06,-.04), inertia=(.07,.12,.16), armature=.012, limits=(-4., 4.)),
                  gravity=(.3,-2.,-7.))
    n = 7
    direction = np.array([.2,-.3,.1,.4,-.5,.2,.6])
    with serial(model, 6*n+1, dt=.013, iterations=8) as sim:
        q, v = state(sim)
        q[:] = [.1,.12,-.2, .12,-.52,.24,.81, .62]
        q[:, 3:7] /= np.linalg.norm(q[0,3:7])
        v[:] = speed*direction
        u = np.empty_like(v)
        u[:] = direction[::-1]
        widths = [.002, .002*speed, .06]
        for family, (array, h) in enumerate(zip((q,v,u), widths)):
            for k in range(n):
                first = 1+2*(family*n+k)
                for w, delta in [(first,h),(first+1,-h)]:
                    if family == 0 and 3 <= k < 6:
                        inc = np.zeros(4)
                        inc[k-3], inc[3] = np.sin(delta/2), np.cos(delta/2)
                        q[w,3:7] = quaternion_product(inc, q[w,3:7])
                    else:
                        array[w,k+int(family==0 and k>=6)] += delta
        sim.set_state(q, v)
        tape = record(sim, joint_torque=u)
        assert tape.method == "implicit_endpoint"
        pose, vel = state(sim)
        a, b = pose[1::2,3:7].astype("d"), pose[2::2,3:7].astype("d")
        delta = quaternion_product(a, b*[-1,-1,-1,1])
        sine = np.linalg.norm(delta[:,:3],axis=1)
        ratio = np.divide(2*np.arctan2(sine, delta[:,3]), sine, out=np.full_like(sine,2), where=sine!=0)
        dq = np.column_stack((pose[1::2,:3]-pose[2::2,:3],delta[:,:3]*ratio[:,None],pose[1::2,7]-pose[2::2,7]))
        for k in range(n):
            e = basis(v,k)
            for qp,vp,measured in [(e,0*e,dq),(0*e,e,vel[1::2]-vel[2::2])]:
                g = tape.backward(qp,vp)
                np.testing.assert_allclose(mlx_vjp(tape, qp,vp), np.stack(list(g.values())), rtol=2e-5,atol=2e-5)
                for f,key in enumerate(("q_tangent","qd","joint_torque")):
                    fd = measured[f*n:(f+1)*n,k]/(2*widths[f])
                    np.testing.assert_allclose(g[key][0], fd, rtol=.012,atol=.0015,err_msg=f"out {k} {key}")


@pytest.mark.parametrize("warm", [False, True])
def test_weld_and_mimic_equilibrium_through_four_steps(warm):
    # A single sweep retains a substantial dependence on the incoming closure impulse.
    # The equilibrium adjoint does not differentiate that finite-iteration transient.
    model = sm.Model(gravity=(0, 0, 0))
    for i, mass in enumerate((1., 1.3, .7)):
        model.add_articulation([sm.Link(name=str(i), joint="prismatic", axis=(1, 0, 0), mass=mass)])
    model.add_constraint(sm.Closure("fixed", 0, 1))
    model.add_constraint(sm.Mimic(2, 1, scale=-.7))
    with serial(model, 19, dt=.01, iterations=12, nesterov=True, preset="default", contact_warmstart=warm) as sim:
        q, v = state(sim)
        q[:] = [.001, .0015, .002]
        v[:] = [.08, .1, .12]
        u = np.zeros_like(v)
        widths = [.00005, .0005, .05]
        for group, (array, h) in enumerate(zip((q, v, u), widths)):
            for axis in range(3):
                row = 1 + 6*group + 2*axis
                array[row, axis] += h
                array[row+1, axis] -= h
        sim.set_state(q, v)
        tape = record(sim, steps=4, joint_torque=u)
        q1, v1 = state(sim)
        for pose, rate, measured in [(basis(v, 0), 0*v, q1[:, 0]), (0*v, basis(v, 1), v1[:, 1])]:
            g = tape.backward(pose, rate)
            np.testing.assert_allclose(mlx_vjp(tape, pose, rate), np.stack(list(g.values())), rtol=3e-5, atol=3e-5)
            for j, key in enumerate(("q_tangent", "qd", "joint_torque")):
                first = 1 + 6*j
                fd = (measured[first:first+6:2]-measured[first+1:first+6:2])/(2*widths[j])
                np.testing.assert_allclose(g[key][0], fd, rtol=.003, atol=.0004)


def narrow_support(width=1.):
    # Six closely spaced contacts and a loaded joint limit leave dependent rows.
    points = [(-.12, -.005), (-.11, -.005), (-.10, .005),
              (.135, -.005), (.15, .0055), (.145, .005)]
    sole = sm.Link(joint="free", mass=6, inertia=(.012, .026, .023),
                   colliders=[sm.Collider(sm.Sphere(.1), sm.Pose((x, width*y, 0)), friction=1) for x, y in points])
    hinge = sm.Link(parent=0, joint="revolute", axis=(0, 1, 0), limits=(-.1, .1),
                    mass=.5, inertia=(.011, .01, .03), com=(.1, 0, 0))
    return scene(sole, hinge, gravity=(0, 0, -9.81), ground=sm.Ground(friction=1))


def foot_with_pads(offsets, copies=1):
    colliders = [sm.Collider(sm.Sphere(.1), sm.Pose((x, 0, 0)), friction=.8) for x in offsets]
    foot = sm.Link(joint="free", mass=6, inertia=(.08, .12, .09), colliders=colliders)
    hinge = sm.Link(parent=0, joint="revolute", axis=(0, 1, 0), mass=.5,
                    inertia=(.011, .01, .03), com=(.1, 0, 0))
    model = sm.Model(gravity=(0, 0, -9.81), ground=sm.Ground(friction=.8))
    for _ in range(copies):
        model.add_articulation([foot, hinge])
    return model


def rolling_foot_state(sim, copies=1):
    q, v = state(sim)
    coords, speeds = q.reshape(-1, copies, 8), v.reshape(-1, copies, 7)
    coords[:] = [0, 0, .09611014, 0, -.001221737, 0, .999999225, .04178711]
    coords[:, :, 0] = np.arange(copies)
    speeds[:] = [.41368318, -.15155131, -.54979432, .06715582, .12178233, -.10709897, .20856442]
    return q, v


@pytest.mark.parametrize("steps", [1, 2])
def test_cached_mlx_columns_follow_regularization(steps):
    mx = pytest.importorskip("mlx.core")
    from steel_metal.backward_mlx import MLXRecording

    with serial(foot_with_pads((.09, .105)), 1, dt=.01, iterations=4, nesterov=True,
                max_rows_per_world=96, max_contact_pairs_per_world=4) as sim:
        q, v = rolling_foot_state(sim)
        sim.set_state(q, v)
        tape = sim.backward_tape()
        tape.step(steps)
        recording = MLXRecording(tape)
        seed = np.ones_like(v)
        previous = None
        for value in (0, .03, 0):
            tape.implicit_regularization = value
            reference = tape.backward(0 * v, seed)["qd"]
            actual = np.asarray(recording.backward(mx.array(0 * v), mx.array(seed)))[1]
            np.testing.assert_allclose(actual, reference, atol=3e-5, rtol=2e-4)
            if previous is not None:
                assert not np.allclose(reference, previous)
            previous = reference


def test_interval_inherits_implicit_regularization_on_allocation_and_growth():
    with serial(foot_with_pads((.09, .105)), 1, dt=.01, iterations=4, nesterov=True,
                max_rows_per_world=96, max_contact_pairs_per_world=4) as sim:
        q, v = rolling_foot_state(sim)
        tape = sim.backward_tape(implicit_regularization=.01)
        for count, value in [(2, .01), (3, .03)]:
            sim.set_state(q, v)
            tape.step(substeps=count)
            assert [step.implicit_regularization for step in tape.substeps] == [value] * count
            # Compare constructing with the setting to updating an existing recording.
            seed = np.ones_like(v)
            recorded = tape.backward(0 * v, seed)["qd"]
            tape.implicit_regularization = 0
            assert not np.allclose(tape.backward(0 * v, seed)["qd"], recorded)
            tape.implicit_regularization = value
            np.testing.assert_array_equal(tape.backward(0 * v, seed)["qd"], recorded)
            tape.implicit_regularization = .03
        tape.close()


@pytest.mark.parametrize("lateral", [-.6, .6])
def test_sliding_pad_retains_lateral_response(lateral):
    # Disable anchors so each pad has its own load. Even when one normal
    # releases in the adjoint, the recorded step still applied sliding friction.
    model = foot_with_pads((.09, .105))
    with serial(model, 5, dt=.01, iterations=4, nesterov=True, contact_warmstart=True,
                max_rows_per_world=96, max_contact_pairs_per_world=4, friction_anchor_beta=0,
                speculative_contact_gap_max=.004) as sim:
        q, v = rolling_foot_state(sim)
        widths = np.array([.001, .0005])
        v[:, 1] = lateral
        v[1::2, 1] += widths
        v[2::2, 1] -= widths
        sim.set_state(q, v)
        tape = record(sim)
        contacts = sim.contact_forces
        pads = contacts[contacts["world"] == 0]
        assert len(pads) == 2
        pad = pads[np.argmin(np.abs(pads["force"][:, 2]))]
        force = pad["force"]
        assert abs(force[2]) > 0
        np.testing.assert_allclose(np.linalg.norm(force[:2]), .8 * abs(force[2]), rtol=1e-4)
        _, final_speed = state(sim)
        # The lighter pad is moving away from the ground at the recorded witness.
        arm = pad["point"] - q[0, :3]
        assert final_speed[0, 2] + np.cross(final_speed[0, 3:6], arm)[2] > 0
        hard = signed(final_speed[:, 1], widths)
        response = tape.backward(0 * v, basis(v, 1))["qd"][0, 1]
        np.testing.assert_allclose(hard[0], hard[1], atol=2e-4)
        np.testing.assert_allclose(response, hard, atol=.005)


@pytest.mark.parametrize("copies", [1, 12, 20, 41])
def test_separating_support_at_four_sweeps(copies):
    # Two nearby contact points carry unequal loads as a sliding foot rolls off.
    model = foot_with_pads((.09, .105), copies)
    # Exercise a single SIMD group, the larger cached block and the sparse fallback (>80 normals).
    with serial(model, 5, dt=.01, iterations=4, nesterov=True, contact_warmstart=True,
                max_rows_per_world=max(96, 8 * copies), max_contact_pairs_per_world=4 * copies,
                speculative_contact_gap_max=.004) as sim:
        q, v = rolling_foot_state(sim, copies)
        widths = np.array([.001, .0005])
        v[1::2, 2] += widths
        v[2::2, 2] -= widths
        sim.set_state(q, v)
        tape = record(sim)
        _, final_speed = state(sim)
        hard = signed(final_speed[:, 4], widths)
        pitch = tape.backward(0 * v, basis(v, 4))["qd"][0, 2]
        np.testing.assert_allclose(hard[0], hard[1], atol=.005)
        np.testing.assert_allclose(pitch, hard, rtol=.04)
        # The recorded endpoint alone determines release, independently of the loss seed.
        scaled = tape.backward(0 * v, -2 * basis(v, 4))["qd"][0, 2]
        np.testing.assert_allclose(scaled, -2 * pitch, rtol=5e-5)


def test_sticking_support_at_four_sweeps():
    # Load a tilted three-pad sole, then perturb the vertical force while it
    # sticks. Releasing one support incorrectly turns that force into pitch.
    with serial(foot_with_pads((-.045, 0, .045)), 5, dt=.01, iterations=4, nesterov=True,
                contact_warmstart=True, max_rows_per_world=64, speculative_contact_gap_max=.004) as sim:
        q, v = state(sim)
        q[:, 2], q[:, 4], q[:, 6] = .1001, -.00824, np.sqrt(1 - .00824**2)
        v[:, 0], v[:, 2], v[:, 4] = -.072, -.103, .568
        sim.set_state(q, v)
        sim.step(3)
        widths = np.array([.4, .2])
        force = np.zeros_like(v)
        force[1::2, 2], force[2::2, 2] = widths, -widths
        tape = record(sim, joint_torque=force)
        hard = signed(state(sim)[1][:, 4], widths)
        pitch = tape.backward(0 * v, basis(v, 4))["joint_torque"][0, 2]
        np.testing.assert_allclose(hard[0], hard[1], atol=1e-5)
        np.testing.assert_allclose(pitch, hard, atol=2e-5)


def test_loaded_narrow_support_adjoint_scales_with_loss():
    model = narrow_support()
    with serial(model, 1, dt=.02, iterations=8, nesterov=True, contact_warmstart=True,
                max_rows_per_world=64, speculative_contact_gap_max=.004) as sim:
        q = np.array([[0, 0, .1002, 0, 0, 0, 1, -.1006]], dtype="f")
        v = np.array([[-.030292306, .013025875, -.04, .127116129,
                       -.131977782, .017676258, -.150805458]], dtype="f")
        seed = np.array([[-.073110536, .933380306, -.974522471, -.897976220,
                          .00462716026, 1.48283839, .746810794]], dtype="f")
        sim.set_state(q, v)
        tape = record(sim)
        assert tape.method == "implicit_endpoint"
        contacts = sim.contact_forces
        normal_force = np.abs(np.sum(contacts["force"] * contacts["normal"], axis=1))
        assert np.count_nonzero(normal_force > 1) >= 4
        reference, residuals = tape.backward(0 * seed, seed, return_solver_residuals=True)
        assert residuals["adjoint_relative"][0, 0] < 1e-4
        for scale in (.1, 10.):
            scaled = tape.backward(0 * seed, scale * seed)
            for key in ("q_tangent", "qd", "joint_torque"):
                np.testing.assert_allclose(scaled[key] / scale, reference[key], rtol=5e-4, atol=4e-5)


def test_narrow_support_reports_roundoff_acceptance():
    # With the transverse spacing reduced, the smallest retained QR pivot is
    # about 2.4 times the rank cutoff. The strict check rejects this loss seed.
    with serial(narrow_support(.12), 1, dt=.02, iterations=8, nesterov=True, contact_warmstart=True,
                max_rows_per_world=64, speculative_contact_gap_max=.004, friction_law="fixed_normal",
                contact_regularization=0, contact_compliance=False) as sim:
        q = np.array([[0, 0, .100057304, 0, 0, 0, 1, -.100779973]], dtype="f")
        v = np.array([[-.0849107355, -.0673083365, .0162897203, .136003211,
                       -.128887162, .0110652121, -.211445183]], dtype="f")
        seed = np.array([[-.0982371196, .621723235, -2.13721633, -1.26359439,
                          .399922997, 1.67427170, .392310441]], dtype="f")
        sim.set_state(q, v)
        gradients, report = record(sim).backward(0*seed, seed, return_solver_residuals=True)
        assert report["roundoff_accepted"][0, 0]
        assert report["adjoint_relative"][0, 0] < 1e-4
        assert all(np.isfinite(field).all() for field in gradients.values())


@pytest.mark.parametrize("pairs", [1, 32, 72])
def test_drive_pullback_through_both_sides_of_contact(pairs):
    model = sm.Model(gravity=(0, 0, 0))
    for pair in range(pairs):
        for side, mass in enumerate((1.4, .8)):
            origin = (.6 * (pair % 10) + .199 * side, .6 * (pair // 10), 0)
            model.add_articulation([sm.Link(joint="prismatic", axis=(1, 0, 0), parent_anchor=sm.Pose(origin),
                                            mass=mass, shape=sm.Sphere(.1), friction=0, joint_friction=.0001,
                                            stiffness=50, damping=3, effort_limit=10)])
    with serial(model, 5, dt=.01, contacts="pipeline", max_contact_pairs_per_world=pairs + 4,
                max_rows_per_world=8 * pairs + 8) as sim:
        q, v = state(sim)
        v[:] = np.tile([.13, .05], pairs)
        sim.set_state(q, v)
        width = .001
        target = np.zeros_like(v)
        target[1, ::2], target[2, ::2] = width, -width
        target[3, 1::2], target[4, 1::2] = width, -width
        tape = record(sim, target_pos=target)
        assert tape.method == "implicit_endpoint" and len(sim.contact_forces) == 5 * pairs
        fd = signed(state(sim)[1], width)
        for side in range(2):
            seed = np.zeros_like(v)
            seed[:, side::2] = 1
            impact = tape.backward(0 * v, seed)["target_pos"][0].reshape(pairs, 2)
            # Both motors affect either slider through their shared contact.
            assert np.all(impact[:, 1 - side] > .01)
            np.testing.assert_allclose(impact, fd[:, side::2].T, rtol=.004, atol=2e-5)


@pytest.mark.parametrize("closures", [26, 27, 120])
def test_redundant_closures_across_factor_capacities(closures):
    masses = (1., 1.3)
    model = sm.Model(gravity=(0, 0, 0))
    for mass in masses:
        model.add_articulation([sm.Link(joint="prismatic", axis=(1, 0, 0), mass=mass)])
    # Each ball emits three active rows. These systems span local QR (78),
    # device QR (81) and CGLS (360) with rank-one mechanical mobility.
    for _ in range(closures):
        model.add_constraint(sm.Closure("ball", 0, 1))
    dt = .01
    with serial(model, 3, dt=dt, iterations=12, nesterov=True, preset="default", max_rows_per_world=384) as sim:
        q, v = state(sim)
        v[:] = [.2, -.15]
        sim.set_state(q, v)
        u = np.zeros_like(v)
        width = .05
        u[1, 0], u[2, 0] = width, -width
        tape = record(sim, 2, joint_torque=u)
        speed = state(sim)[1][:, 1]
        seed = basis(v, 1)
        expected = 2 * dt / sum(masses)
        measured = signed(speed, width)[0]
        gradient = tape.backward(0 * seed, seed)["joint_torque"][0, 0]
        np.testing.assert_allclose([gradient, measured], expected, rtol=.001, atol=2e-5)


@pytest.mark.parametrize("width", [0.001, 0.01])
def test_stationary_floating_hinge_preserves_roll_rate_gradient(width):
    model = scene(sm.Link(name="base", joint="free", mass=1.3, inertia=(.18, .29, .36)),
                  sm.Link(parent=0, joint="revolute", axis=(0, 1, 0), mass=.8,
                          com=(.17, .02, 0), inertia=(.07, .12, .16)))
    with serial(model, 3, dt=.02) as sim:
        q, v = state(sim)
        v[1, 3], v[2, 3] = width, -width
        sim.set_state(q, v)
        tape = record(sim)
        q1, _ = state(sim)
        delta = quaternion_product(q1[1, 3:7].astype("d"), q1[2, 3:7] * [-1, -1, -1, 1])
        fd = np.arctan2(delta[0], delta[3]) / width
        assert .019 < fd < .021
        pose = basis(v, 3)
        for slope in (tape.backward(pose, 0*v)["qd"][0, 3], mlx_vjp(tape, pose, 0*v)[1, 0, 3]):
            np.testing.assert_allclose(slope, fd, atol=2e-5)


def test_independent_euler_articulations_share_a_world():
    rotor = sm.Link(name="rotor", joint="free", mass=1.1, inertia=(.12, .29, .37))
    chain = [
        sm.Link(name="hinge", joint="revolute", axis=(0, 0, 1), mass=.8, inertia=(.12, .11, .1)),
        sm.Link(name="tip", parent=0, joint="revolute", axis=(0, 1, 0), parent_anchor=sm.Pose((.3, .1, 0)),
                com=(.15, .02, .04), mass=.7, inertia=(.07, .08, .09))]
    model = scene(rotor)
    model.add_articulation(chain)
    with serial(model, 5, dt=.02) as sim:
        q, v = state(sim)
        q[:, -2:] = [.32, -.17]
        v[:, 3:] = [3.1, -.9, 2.7, 1.2, -2.3]
        u = np.zeros_like(v)
        h = .025
        for pair, axis in enumerate([4, 7]):
            u[1+2*pair, axis] = h
            u[2+2*pair, axis] = -h
        sim.set_state(q, v)
        tape = record(sim, joint_torque=u)
        _, rate = state(sim)
        for pair, axis in enumerate([4, 7]):
            seed = basis(v, axis)
            measured = (rate[1::2, axis] - rate[2::2, axis]) / (2*h)
            assert abs(measured[pair]) > .005
            for g in (tape.backward(0*v, seed)["joint_torque"], mlx_vjp(tape, 0*v, seed)[4]):
                np.testing.assert_allclose(g[0, [4, 7]], measured, atol=2e-5, rtol=.002)

        # At the same state, each disconnected articulation must also have its
        # single-articulation pose, speed and control derivatives in the combined VJP.
        pose_seed = np.broadcast_to(np.linspace(-.4, .7, 8, dtype="f"), v.shape).copy()
        speed_seed = np.broadcast_to(np.linspace(.3, -.6, 8, dtype="f"), v.shape).copy()
        combined = tape.backward(pose_seed, speed_seed)
        metal = mlx_vjp(tape, pose_seed, speed_seed)
        for isolated, coords, dofs in [(scene(rotor), slice(0, 7), slice(0, 6)),
                                        (scene(*chain), slice(7, 9), slice(6, 8))]:
            with serial(isolated, 5, dt=.02) as single:
                single.set_state(q[:, coords], v[:, dofs])
                only = record(single, joint_torque=u[:, dofs])
                reference = only.backward(pose_seed[:, dofs], speed_seed[:, dofs])
                for i, (key, values) in enumerate(reference.items()):
                    np.testing.assert_allclose(combined[key][:, dofs], values, rtol=2e-5, atol=2e-6)
                    np.testing.assert_allclose(metal[i, :, dofs], values, rtol=2e-5, atol=2e-6)


def test_held_weld_accepts_list_and_double_precision_seeds():
    model = scene(sm.Link(name="a", joint="prismatic", axis=(1, 0, 0)))
    model.add_articulation([sm.Link(name="b", joint="prismatic", axis=(1, 0, 0))])
    model.add_constraint(sm.Closure("fixed", 0, 1))
    with serial(model, 1, dt=.01, iterations=2, contact_warmstart=True) as sim:
        tape = record(sim, steps=2)
        assert tape.method == "implicit_endpoint"
        pose = np.array([[.4, -.3]], dtype="f")
        speed = np.array([[.7, .2]], dtype="f")
        expected = tape.backward(pose, speed)
        for q, v in [(pose.tolist(), speed.tolist()), (pose.astype("d"), speed.astype("d"))]:
            for key, value in tape.backward(q, v).items():
                assert value.dtype == np.float32
                np.testing.assert_array_equal(value, expected[key])


@pytest.mark.parametrize("steps,effort_limit", [(1, .02), (3, 100.)])
def test_executed_linked_joint_stop(steps, effort_limit):
    model = scene(sm.Link(joint="revolute", inertia=(.1,) * 3, armature=.006, stiffness=40,
                          damping=3, effort_limit=effort_limit),
                  sm.Link(parent=0, joint="revolute", parent_anchor=sm.Pose((.5, 0, 0)),
                          mass=.6, inertia=(.05,) * 3, com=(.3, 0, 0), armature=.013,
                          limits=(-.6, np.inf)))
    with serial(model, 21, dt=.01, iterations=8, nesterov=True) as sim:
        q, v = state(sim)
        q[:] = [.41, -.67]
        v[:] = [2.31, -1.59]
        pos, vel, effort = (np.zeros_like(v) for _ in range(3))
        pos[:, 0] = .53
        widths = [.004, .004, .002, .02, .04]
        for channel, values in enumerate([q, v, pos, vel, effort]):
            for dof in range(2):
                row = 1 + 4 * channel + 2 * dof
                values[row, dof] += widths[channel]
                values[row + 1, dof] -= widths[channel]
        sim.set_state(q, v)
        tape = record(sim, steps, target_pos=pos, target_vel=vel, joint_torque=effort)
        pose, rate = state(sim)
        # Step the underlying solver once more before reading the saved gradient.
        sim.step(1)
        seed = np.broadcast_to([.7, -.3], v.shape).astype("f").copy()
        for endpoint, qseed, vseed in [(pose, seed, 0*v), (rate, 0*v, seed)]:
            native = np.stack(list(tape.backward(qseed, vseed).values()))
            external = mlx_vjp(tape, qseed, vseed)
            np.testing.assert_allclose(external, native, rtol=.0001, atol=.00002)
            values = endpoint @ seed[0]
            expected = (values[1::2] - values[2::2]).reshape(5, 2) / (2*np.array(widths)[:,None])
            np.testing.assert_allclose(native[:, 0], expected, rtol=.007, atol=.00007)

@pytest.mark.parametrize("constraint", ["ball", "revolute", "fixed", "mimic"])
@pytest.mark.parametrize("warm", [False, True])
def test_linked_constraint_pose_and_rate_against_hard_steps(constraint, warm):
    model = scene(sm.Link(joint="revolute", axis=(0, 1, 0), inertia=(.08, .11, .06),
                          com=(.08, .02, 0), armature=.03),
                  sm.Link(parent=0, joint="revolute", axis=(0, 0, 1), mass=.8,
                          parent_anchor=sm.Pose((.28, 0, .06)),
                          com=(.07, .01, .02), inertia=(.03, .05, .04), armature=.01))
    if constraint == "mimic":
        model.add_constraint(sm.Mimic(1, 0, .05, -.7))
    else:
        model.add_constraint(sm.Closure(constraint, -1, 1, sm.Pose((.36, .03, .08)), sm.Pose((.08, .03, .02))))
    with serial(model, 9, dt=.005, iterations=8, nesterov=True,
                contact_warmstart=warm) as sim:
        q, v = state(sim)
        q[:] = [.04, -.06]
        v[:] = [.45, -.3]
        widths = [.0006, .003]
        for channel, values in enumerate((q, v)):
            for axis in range(2):
                plus = 1 + 4*channel + 2*axis
                values[plus, axis] += widths[channel]
                values[plus+1, axis] -= widths[channel]
        sim.set_state(q, v)
        tape = record(sim, 2)
        q1, v1 = state(sim)
        seed = np.broadcast_to([.7, -.3], v.shape).astype("f").copy()
        for endpoint, qs, vs in [(q1, seed, v*0), (v1, v*0, seed)]:
            native = np.stack(list(tape.backward(qs, vs).values()))
            np.testing.assert_allclose(mlx_vjp(tape, qs, vs), native, rtol=2e-4, atol=2e-5)
            signals = endpoint @ seed[0]
            slope = ((signals[1::2] - signals[2::2]).reshape(2, 2)
                     / (2*np.asarray(widths)[:, None]))
            np.testing.assert_allclose(native[:2, 0], slope, rtol=.012, atol=.0012)


@pytest.mark.parametrize("steps", [1, 2])
def test_linked_contact_tape_uses_the_recorded_solver_rows(steps):
    model = scene(
        sm.Link(joint="revolute", axis=(0, 1, 0), inertia=(.02, .04, .08),
                parent_anchor=sm.Pose((0, 0, .28)), com=(.07, -.02, .04), armature=.015),
        sm.Link(joint="revolute", parent=0, axis=(0, 1, 0), mass=.7,
                inertia=(.01, .02, .03), com=(.02, -.015, .04), armature=.009,
                parent_anchor=sm.Pose((.32, 0, 0)), child_anchor=sm.Pose((-.15, 0, 0)),
                shape=sm.Sphere(.12), friction=.55),
        ground=sm.Ground(friction=.55),
    )
    with serial(model, 5, contacts="pipeline", dt=.005, iterations=8,
                nesterov=True, friction_law="fixed_normal") as sim:
        q, v = state(sim)
        q[:] = [.39, -.08]
        v[:] = [.8, -.3]
        sim.set_state(q, v)
        sim.step(1)
        torque = np.zeros_like(v)
        width = .005
        for d in range(2):
            torque[1 + 2*d, d] = width
            torque[2 + 2*d, d] = -width
        tape = record(sim, steps, joint_torque=torque)
        seed = np.broadcast_to([.7, -.3], v.shape).astype("f").copy()
        velocity = state(sim)[1]
        native = tape.backward(0 * seed, seed)
        np.testing.assert_allclose(mlx_vjp(tape, 0 * seed, seed), np.stack(list(native.values())),
                                   rtol=2e-4, atol=2e-5)
        fd = signed(velocity @ seed[0], width)
        assert np.linalg.norm(fd) > .01
        np.testing.assert_allclose(native["joint_torque"][0], fd, rtol=.01, atol=.0001)


@pytest.mark.parametrize("passive_damping,joint_friction", [(0., 0.), (.03, .02)])
def test_warm_contact_sequence_transfers_load_to_an_articulated_joint(
    monkeypatch, passive_damping, joint_friction,
):
    # Tilt the root onto one support edge so both torque directions affect the motion.
    # One forward step establishes warm history before recording.
    friction = .35
    model = scene(
        sm.Link(joint="free", shape=sm.Box((.15, .08, .05)), inertia=(.015, .025, .03), friction=friction),
        sm.Link(parent=0, joint="revolute", axis=(0, 1, 0), parent_anchor=sm.Pose((.13, 0, 0)),
                child_anchor=sm.Pose((-.08, 0, 0)), shape=sm.Sphere(.05), mass=.6,
                inertia=(.003, .006, .007), armature=.008, friction=friction,
                passive_damping=passive_damping, joint_friction=joint_friction),
        gravity=(0, 0, -9.81), ground=sm.Ground(friction=friction),
    )
    with serial(model, 5, contacts="pipeline", dt=.005, iterations=12,
                nesterov=True, friction_law="fixed_normal", contact_warmstart=True) as sim:
        q, v = state(sim)
        q[:, 2] = .0495
        q[:, [4, 6]] = [np.sin(.025), np.cos(.025)]
        sim.set_state(q, v)
        sim.step(1)
        width = .01
        torque = np.zeros_like(v)
        for i, dof in enumerate([4, 6]):
            torque[1 + 2*i, dof] = width
            torque[2 + 2*i, dof] = -width
        tape = record(sim, 2, joint_torque=torque)
        seed = np.broadcast_to([.4, .31, .7, .2, .6, .7, -.9], v.shape).astype("f").copy()
        values = state(sim)[1] @ seed[0]
        np.testing.assert_allclose((values[1::2] - values[0]) / width, (values[0] - values[2::2]) / width,
                                   rtol=.05, atol=.0002)
        realized = signed(values, width)
        assert np.all(np.abs(realized) > .005)
        native = tape.backward(0*seed, seed)
        np.testing.assert_allclose(native["joint_torque"][0, [4, 6]], realized, rtol=.065, atol=2e-5)
        assert all(step.backward_gpu_seconds > 0 for step in tape.substeps)
        expected = np.stack(list(native.values()))
        np.testing.assert_allclose(mlx_vjp(tape, 0*seed, seed), expected,
                                   atol=2e-5, rtol=1e-4)

        import mlx.core as mx
        from steel_metal import _native
        from steel_metal.backward_mlx import EndpointReverseCursor, MLXRecording

        recording = MLXRecording(tape)
        vseed = mx.array(seed)
        with monkeypatch.context() as patch:
            def dense_columns(_):
                pytest.fail("an immediate MLX adjoint must apply only the requested endpoint seed")

            patch.setattr(MLXRecording, "_sequence_columns", staticmethod(dense_columns))
            np.testing.assert_allclose(recording.apply(mx.zeros_like(vseed), vseed), expected,
                                       atol=2e-5, rtol=1e-4)

        def pull(vseed):
            return recording.backward(mx.zeros_like(vseed), vseed)
        np.testing.assert_allclose(mx.compile(pull)(mx.array(seed)), expected, atol=2e-5, rtol=1e-4)
        # The recorded map is linear in its seed, also inside an MLX gradient graph.
        gradient = mx.grad(lambda v: mx.sum(pull(v)[4]))(mx.array(seed))
        np.testing.assert_allclose(mx.sum(gradient * mx.array(seed)), expected[4].sum(), atol=2e-5)

        # The intermediate pose has a loss of its own. History from the final
        # velocity loss must still reach the first control across this pause.
        last_seed = mx.zeros_like(vseed)
        terminal = MLXRecording.apply_sequence([recording], last_seed, vseed)
        middle = MLXRecording.apply_sequence([MLXRecording(tape.substeps[0])], vseed, last_seed)
        # Start at the second plane of an MLX allocation, then read both
        # substep outputs after their packed GPU buffer has left the call.
        from steel_metal import _dlpack
        from steel_metal.backward_mlx import _metal_endpoint_vjp

        planes = mx.stack([vseed, last_seed, vseed])
        mx.eval(planes)
        shifted = planes[1:]
        mx.eval(shifted)
        assert _dlpack.metal_span(shifted)[1] > 0
        packed_cursor = EndpointReverseCursor([tape])
        packed = _metal_endpoint_vjp(shifted, 2, _native.lib.steel_backward_cursor_apply_metal,
                                     packed_cursor._handle, 0, 2)
        packed_cursor.close()
        np.testing.assert_allclose(packed, terminal, atol=2e-5, rtol=1e-4)
        host = EndpointReverseCursor([tape])
        with pytest.raises(ValueError, match="float32"):
            host.apply_host(0, 2, np.zeros((2, *seed.shape), np.float64))
        np.testing.assert_array_equal(host.apply_host(0, 2, np.asarray(shifted)), np.asarray(packed))
        host.close()
        cursor = EndpointReverseCursor([tape])
        with pytest.raises(sm.UnsupportedModelError, match="next unchanged reverse interval"):
            cursor.apply(0, 1, vseed, vseed)
        last = cursor.apply(1, 1, last_seed, vseed)
        first = cursor.apply(0, 1, last[0, 0] + vseed, last[0, 1])
        np.testing.assert_allclose(last, terminal[1:], atol=2e-5, rtol=1e-4)
        np.testing.assert_allclose(first, terminal[:1] + middle, atol=2e-5, rtol=1e-4)
        with pytest.raises(sm.UnsupportedModelError, match="next unchanged reverse interval"):
            cursor.apply(0, 1, vseed, vseed)
        cursor.close()
        host = EndpointReverseCursor([tape])
        last_host = host.apply_host(1, 1, np.asarray(shifted))
        first_host = host.apply_host(0, 1, np.stack([last_host[0, 0] + seed, last_host[0, 1]]))
        np.testing.assert_array_equal(first_host, np.asarray(first))
        # The returned first interval stays valid after reusing the cursor's scratch.
        np.testing.assert_array_equal(last_host, np.asarray(last))
        host.close()

        stale = EndpointReverseCursor([tape])
        tape.step(2, joint_torque=torque)
        with pytest.raises(sm.UnsupportedModelError, match="next unchanged reverse interval"):
            stale.apply(1, 1, vseed, vseed)
        stale.close()



@pytest.mark.parametrize("steps", [2, 5])
def test_translating_an_entire_contact_trajectory_preserves_final_slip(steps):
    model = scene(
        sm.Link(joint="prismatic", axis=(1, 0, 0), mass=.1, inertia=(.01, .01, .01)),
        sm.Link(parent=0, joint="prismatic", axis=(0, 0, 1), mass=1, inertia=(.01, .01, .01),
                shape=sm.Sphere(.1), friction=.8),
        sm.Link(parent=1, joint="revolute", axis=(0, 1, 0), mass=.1, inertia=(.01, .01, .01),
                armature=.01),
        ground=sm.Ground(friction=.8), gravity=(0, 0, -9.81),
    )
    with serial(model, 3, contacts="pipeline", dt=.005, iterations=4, nesterov=True,
                friction_anchor_beta=.3, friction_law="fixed_normal", contact_warmstart=True) as sim:
        q, v = state(sim)
        shift = .0002
        q[:, 0] = [0, shift, -shift]
        q[:, 1] = .0998
        v[:, 0] = .0001
        sim.set_state(q, v)
        torque = np.zeros_like(v)
        torque[:, 0] = .1
        tape = record(sim, steps, joint_torque=torque)
        pose, rate = state(sim)
        seed = np.zeros_like(v)
        seed[:, 0] = 1
        for endpoint, qbar, vbar, expected in [(pose, seed, 0*seed, 1.), (rate, 0*seed, seed, 0.)]:
            fd = (endpoint[1, 0] - endpoint[2, 0]) / (2 * shift)
            np.testing.assert_allclose(fd, expected, atol=2e-5)
            native = tape.backward(qbar, vbar)
            np.testing.assert_allclose(native["q_tangent"][0, 0], fd, atol=2e-5)
            np.testing.assert_allclose(mlx_vjp(tape, qbar, vbar),
                                       np.stack(list(native.values())), atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("substeps", [1, 2, 5])
def test_opt_in_solver_residuals_match_the_taped_world_and_seed(substeps):
    model = scene(
        sm.Link(joint="free", shape=sm.Box((.15, .08, .05)), inertia=(.015, .025, .03), friction=.35),
        sm.Link(parent=0, joint="revolute", axis=(0, 1, 0), parent_anchor=sm.Pose((.13, 0, 0)),
                child_anchor=sm.Pose((-.08, 0, 0)), shape=sm.Sphere(.05), mass=.6,
                inertia=(.003, .006, .007), armature=.008, friction=.35),
        gravity=(0, 0, -9.81), ground=sm.Ground(friction=.35),
    )
    with serial(model, 2, contacts="pipeline", iterations=2, nesterov=True,
                friction_law="fixed_normal") as sim:
        q, v = state(sim)
        q[:, 2] = [.046, 1]
        v[:, :3] = [.1, .03, -.1]
        sim.set_state(q, v)
        tape = record(sim, substeps)
        seed = np.broadcast_to([.4, .31, .7, .2, .6, .7, -.9], v.shape).astype("f")
        assert tape.method == "implicit_endpoint"
        ordinary = tape.backward(0 * seed, seed)
        gradients, report = tape.backward(0 * seed, seed, return_solver_residuals=True)
        for key in ordinary:
            np.testing.assert_allclose(gradients[key], ordinary[key], rtol=2e-5, atol=1e-6)
        assert set(report) == {"normal_m_s", "tangent_m_s", "angular_rad_s", "adjoint_relative", "roundoff_accepted"}
        for values in report.values():
            assert values.shape == (substeps, 2)
            assert np.isfinite(values).all() and (values >= 0).all()
        for name in ("normal_m_s", "tangent_m_s", "angular_rad_s"):
            np.testing.assert_array_equal(report[name][:, 1], 0)
        assert report["normal_m_s"][:, 0].max() > 1e-5
        assert report["tangent_m_s"][:, 0].max() > 1e-5
        assert report["adjoint_relative"].max() < 1e-2
        _, zero = tape.backward(0 * seed, 0 * seed, return_solver_residuals=True)
        for name in ("normal_m_s", "tangent_m_s", "angular_rad_s"):
            np.testing.assert_array_equal(zero[name], report[name])
        np.testing.assert_array_equal(zero["adjoint_relative"], 0)
