"""Independent one-step finite differences on the serial Newton solver."""

import numpy as np
import pytest
import steel_metal as sm


def mul(a, b):
    """Hamilton product, xyzw."""
    return np.r_[
        a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]),
        a[3] * b[3] - a[:3] @ b[:3],
    ]


def left_delta(q, reference):
    dq = mul(q, reference * [-1, -1, -1, 1])
    return np.sign(dq[3]) * 2 * dq[:3]


def unit_quat(vector):
    angle = np.linalg.norm(vector)
    return np.r_[np.sinc(angle / (2 * np.pi)) * vector / 2, np.cos(angle / 2)]


def test_two_floating_roots_after_fixed_arm():
    """One world contains a fixed arm and two free bodies at different DOF offsets."""
    scene = sm.Model(gravity=(0, 0, 0)).add_articulation([sm.Link(joint="revolute")])
    for mass in (1, 3):
        scene.add_articulation([sm.Link(joint="free", mass=mass, angular_damping=2)])
    dt, eps = 0.04, 0.0008
    with sm.Sim(scene, 5, dt=dt, preset="newton", solve_mode="serial") as sim:
        q = sim.joint_q.numpy().copy()
        v = np.zeros_like(sim.joint_qd.numpy())
        pose_axis = np.array([0.4, -0.2, 0.7])
        rate_axis = np.array([0.1, 0.8, -0.2])
        for k, (qc, vc) in enumerate(((4, 4), (11, 10)), 1):
            reference = unit_quat(np.array([-0.6, 0.2, 0.8]) / k)
            q[:, qc : qc + 4] = reference
            v[:, vc : vc + 3] = np.array([4.0, -3.0, 2.0]) * k
            for row, sign in ((1, 1), (2, -1)):
                q[row, qc : qc + 4] = mul(unit_quat(sign * eps * pose_axis), reference)
                v[row + 2, vc : vc + 3] += sign * eps * rate_axis
        sim.set_state(q, v)
        tape = sim.backward_proxy(free_motion=True)
        tape.step(1)
        import mlx.core as mx
        from steel_metal.proxy_mlx import MLXRecording

        recording = MLXRecording(tape)
        end = sim.joint_q.numpy().copy()
        zero = np.zeros_like(v)
        for qc, vc, other in ((4, 4, 10), (11, 10, 4)):
            seed = zero.copy()
            g = np.array([-0.3, 0.7, 0.5])
            seed[:, vc : vc + 3] = g
            result = tape.backward(seed, zero)
            mlx = recording.backward(
                mx.array(seed), mx.array(zero), mx.zeros((5, 0)), mx.zeros((5, 0, 3))
            )
            for i, field in enumerate(("q_tangent", "qd")):
                np.testing.assert_allclose(np.asarray(mlx[i]), result[field], atol=2e-6)
            dq = np.stack(
                [left_delta(row[qc : qc + 4], end[0, qc : qc + 4]) for row in end]
            )
            for field, axis, pair in (
                ("q_tangent", pose_axis, (1, 2)),
                ("qd", rate_axis, (3, 4)),
            ):
                measured = g @ (dq[pair[0]] - dq[pair[1]]) / (2 * eps)
                grad = result[field][0]
                np.testing.assert_allclose(
                    grad[vc : vc + 3] @ axis, measured, rtol=0.008, atol=0.00012
                )
                np.testing.assert_allclose(grad[other : other + 3], 0, atol=1e-7)
                assert abs(grad[0]) < 1e-7
        tape.close()


def finite_difference_velocity(scene, pose, velocity, directions, output, **options):
    eps = 0.001
    worlds = 1 + 2 * len(directions)
    with sm.Sim(
        scene,
        worlds,
        dt=0.01,
        substeps=1,
        solve_mode="serial",
        preset="newton",
        observables="contact_f",
        contacts="pipeline",
        iterations=32,
        **options,
    ) as sim:
        q = np.tile(np.asarray(pose, dtype="f"), (worlds, 1))
        v = np.tile(np.asarray(velocity, dtype="f"), (worlds, 1))
        for i, direction in enumerate(directions):
            v[2 * i + 1] += eps * direction
            v[2 * i + 2] -= eps * direction
        sim.set_state(q, v)
        tape = sim.backward_proxy(contact_geometry=True)
        tape.step(1)
        y = sim.joint_qd.numpy().copy()[:, output]
        seed = np.zeros_like(v)
        seed[:, output] = 1
        predicted = np.asarray(directions) @ tape.backward(seed * 0, seed)["qd"][0]
        measured = (y[1::2] - y[2::2]) / (2 * eps)
        np.testing.assert_allclose(predicted, measured, atol=0.002, rtol=0.008)
        tape.close()
        return y[0], measured


@pytest.mark.parametrize("mode", ["roll", "spin", "articulated_spin"])
@pytest.mark.parametrize("sticking", [True, False])
@pytest.mark.parametrize("rotation_sign", [1, -1])
def test_angular_friction(mode, sticking, rotation_sign):
    material = {"friction": 0.5, "restitution": 0}
    angular = {
        "roll": {"rolling_friction": 0.03},
        "spin": {"torsional_friction": 0.03},
        "articulated_spin": {"min_torsional_patch_radius": 0.06},
    }[mode]
    link = sm.Link(joint="free", mass=1, inertia=(0.5,) * 3, angular_damping=0)
    if mode == "articulated_spin":
        links = [
            link,
            sm.Link(
                joint="fixed", parent=0, shape=sm.Sphere(0.1), **angular, **material
            ),
        ]
    else:
        links = [
            sm.Link(
                joint="free",
                shape=sm.Sphere(0.1),
                mass=1,
                inertia=(0.5,) * 3,
                angular_damping=0,
                **angular,
                **material,
            )
        ]
    scene = sm.Model(
        gravity=(0, 0, 0), ground=sm.Ground(friction=0.5)
    ).add_articulation(links)
    v = np.zeros(6)
    v[2] = -0.8
    output = 4 if mode == "roll" else 5
    v[output] = rotation_sign * (0.006 if sticking else 2.0)
    if mode == "roll":
        v[0] = 0.1 * v[4]  # initially no tangential slip at the witness
        if not sticking:
            v[3] = -0.7  # exercise the transverse derivative of the rolling disk
    if mode == "articulated_spin" and not sticking:
        v[0] = 0.08  # part of the torsional budget is spent on tangential impulse
    axes = np.eye(6)[[2, 3, 4, 5, 0]]
    y, derivative = finite_difference_velocity(
        scene, [0, 0, 0.1, 0, 0, 0, 1], v, axes, output
    )
    if sticking:
        assert abs(y) < 2e-4
        assert np.max(abs(derivative)) < 0.002
    else:
        assert abs(v[output] - y) > 0.01 and abs(derivative[0]) > 0.01
        if mode == "articulated_spin":
            assert abs(derivative[-1]) > 0.01


def test_two_fixed_actuators_push_shared_payload():
    scene = sm.Model(gravity=(0, 0, 0))
    for y in [-0.18, 0.18]:
        scene.add_articulation(
            [
                sm.Link(
                    joint="prismatic",
                    axis=(1, 0, 0),
                    mass=1,
                    parent_anchor=sm.Pose(position=(-0.15, y, 0)),
                    shape=sm.Sphere(0.05),
                    friction=0,
                )
            ]
        )
    scene.add_articulation(
        [
            sm.Link(
                joint="free",
                mass=2,
                inertia=(0.12,) * 3,
                shape=sm.Box((0.1, 0.28, 0.1)),
                friction=0,
                angular_damping=0,
            )
        ]
    )
    q = [0, 0, 0, 0, 0, 0, 0, 0, 1]
    v = [1, 1, 0, 0, 0, 0, 0, 0]
    velocity, derivative = finite_difference_velocity(
        scene, q, v, np.eye(8)[[0, 1, 2]], 2
    )
    assert velocity > 0.1
    assert min(derivative[:2]) > 0.1
    np.testing.assert_allclose(derivative[:2], [0.25, 0.25], atol=0.003)


@pytest.mark.parametrize(
    "floating", [True, False], ids=["four_leg_tree", "fixed_seven_joint_arm"]
)
def test_actuator_torque_through_tree(floating):
    """Control-to-velocity sensitivity through a branched tree or a serial chain."""
    links = [sm.Link(joint="free", angular_damping=0)] if floating else []
    chains = [3] * 4 if floating else [7]
    for branch, length in enumerate(chains):
        parent = 0 if floating else -1
        for j in range(length):
            anchor = (
                (0.3 * (-1) ** branch, 0.18 * (-1) ** (branch // 2), 0)
                if floating and j == 0
                else (0, 0, -0.18)
            )
            links.append(
                sm.Link(
                    joint="revolute",
                    parent=parent,
                    axis=((0, 1, 0), (1, 0, 0), (0, 0, 1))[j % 3],
                    parent_anchor=sm.Pose(anchor),
                    com=(0.02, 0.01, -0.09),
                    inertia=(0.04, 0.05, 0.02),
                    mass=0.7,
                )
            )
            parent = len(links) - 1
    scene = sm.Model(gravity=(0, 0, -9.81)).add_articulation(links)
    with sm.Sim(scene, 3, dt=0.005, preset="newton", solve_mode="serial") as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 7 if floating else 0 :] = 0.25
        v = np.zeros_like(sim.joint_qd.numpy())
        sim.set_state(q, v)
        drive = np.zeros_like(v)
        drive[1, -1], drive[2, -1] = 0.02, -0.02
        tape = sim.backward_proxy(free_motion=True)
        tape.step(1, joint_torque=drive)
        out = sim.joint_qd.numpy().copy()
        measured = (out[1] - out[2]) / 0.04
        for d in range(v.shape[1]):
            seed = np.zeros_like(v)
            seed[:, d] = 1
            np.testing.assert_allclose(
                tape.backward(seed * 0, seed)["joint_torque"][0, -1],
                measured[d],
                atol=6e-5,
                rtol=0.003,
            )
        assert max(abs(measured[:-1])) > 0.001
        tape.close()


def test_two_seven_joint_arms_transfer_motion_to_payload():
    """Two fixed-base planar arms touch opposite ends of the same box face."""
    scene = sm.Model(gravity=(0, 0, 0))
    for x in (-0.18, 0.18):
        links = []
        for j in range(7):
            links.append(
                sm.Link(
                    joint="revolute",
                    parent=j - 1,
                    parent_anchor=sm.Pose(
                        (x - 0.30, -0.15, 0) if j == 0 else (0.04, 0, 0)
                    ),
                    axis=(0, 0, 1),
                    mass=0.5,
                    inertia=(0.02,) * 3,
                    com=(0.02, 0, 0),
                    colliders=[
                        sm.Collider(sm.Sphere(0.05), sm.Pose((0.06, 0, 0)), friction=0)
                    ]
                    if j == 6
                    else [],
                )
            )
        scene.add_articulation(links)
    scene.add_articulation(
        [
            sm.Link(
                joint="free",
                mass=2,
                inertia=(0.12,) * 3,
                shape=sm.Box((0.28, 0.1, 0.1)),
                friction=0,
                angular_damping=0,
            )
        ]
    )
    q = np.zeros(21)
    q[-1] = 1
    v = np.zeros(20)
    v[[0, 7]] = 2
    speed, slopes = finite_difference_velocity(
        scene, q, v, np.eye(20)[[0, 6, 7, 13, 15]], 15
    )
    assert speed > 0.01
    assert min(slopes[:4]) > 0.001
    np.testing.assert_allclose(slopes[:2], slopes[2:4], atol=0.001)


def test_torsion_pose_gradient_at_tilted_rotor():
    """Rotating the rotor axis changes its response to the same world spin moment."""
    slopes = []
    for radius in (0, 0.12):
        model = sm.Model(
            gravity=(0, 0, 0), ground=sm.Ground(friction=0.5)
        ).add_articulation(
            [
                sm.Link(joint="prismatic", axis=(1, 0, 0)),
                sm.Link(joint="prismatic", parent=0, axis=(0, 1, 0)),
                sm.Link(joint="prismatic", parent=1, axis=(0, 0, 1)),
                sm.Link(joint="revolute", parent=2, axis=(0, 1, 0), inertia=(0.3,) * 3),
                sm.Link(
                    joint="revolute",
                    parent=3,
                    axis=(0, 0, 1),
                    mass=0.7,
                    inertia=(0.2,) * 3,
                    shape=sm.Sphere(0.01),
                    friction=0.5,
                    min_torsional_patch_radius=radius,
                ),
            ]
        )
        with sm.Sim(
            model,
            3,
            dt=0.01,
            preset="newton",
            solve_mode="serial",
            iterations=32,
            contacts="pipeline",
            observables="contact_f",
        ) as sim:
            eps = 0.002
            q = np.tile([0, 0, 0.01, 0.65, 0.0], (3, 1)).astype("f")
            q[:, 3] += [0, eps, -eps]
            v = np.tile([0, 0, -0.8, 0, 2.0], (3, 1)).astype("f")
            sim.set_state(q, v)
            tape = sim.backward_proxy(contact_geometry=True)
            tape.step(1)
            out = sim.joint_qd.numpy().copy()[:, 4]
            seed = np.zeros_like(v)
            seed[:, 4] = 1
            predicted = tape.backward(seed * 0, seed)["q_tangent"][0, 3]
            measured = (out[1] - out[2]) / (2 * eps)
            np.testing.assert_allclose(predicted, measured, rtol=0.02, atol=0.002)
            slopes.append(measured)
            tape.close()
    assert abs(slopes[1] - slopes[0]) > 0.01
