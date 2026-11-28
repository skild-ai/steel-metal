"""Closed-form isolated checks for the one-step articulated free-motion Metal tape."""

import numpy as np
import pytest
import steel_metal as sm


def test_free_root_uses_undamped_velocity_for_pose():
    dt, damping, inertia = 0.01, 7.0, 0.2
    body = sm.Link(joint="free", inertia=(inertia,) * 3, angular_damping=damping)
    scene = sm.Model(gravity=(0, 0, 0)).add_articulation([body])
    with sm.Sim(
        scene, 3, dt=dt, substeps=1, preset="newton", solve_mode="serial"
    ) as sim:
        q = sim.joint_q.numpy().copy()
        v = np.zeros((3, 6), "f")
        eps = 0.001
        v[:, 4] = [0, eps, -eps]
        sim.set_state(q, v)
        tape = sim.backward_proxy(free_motion=True)
        tape.step(1)
        z = np.zeros_like(v)
        seed = z.copy()
        seed[:, 4] = 1
        angle = 2 * np.arctan2(sim.joint_q.numpy()[:, 4], sim.joint_q.numpy()[:, 6])
        rate = sim.joint_qd.numpy()[:, 4]
        for output, g, expected in [
            (angle, tape.backward(seed, z), dt),
            (rate, tape.backward(z, seed), 1 - damping * dt),
        ]:
            np.testing.assert_allclose(
                [(output[1] - output[2]) / (2 * eps), g["qd"][0, 4]],
                expected,
                rtol=1e-5,
            )
            np.testing.assert_allclose(
                g["joint_torque"][0, 4], expected * dt / inertia, rtol=1e-5
            )
        tape.close()


@pytest.mark.parametrize("target", [0.01, 1.0])
def test_bounded_motor_and_gravity(target):
    mx = pytest.importorskip("mlx.core")
    from steel_metal.proxy_mlx import MLXRecording

    dt, mass, arm, inertia = 0.005, 1.2, 0.4, 0.025
    kp, kd, limit = 80.0, 2.0, 1.5
    q = 0.6
    body = sm.Link(
        joint="revolute",
        axis=(0, 1, 0),
        com=(arm, 0, 0),
        mass=mass,
        inertia=(inertia,) * 3,
        stiffness=kp,
        damping=kd,
        effort_limit=limit,
    )
    scene = sm.Model(gravity=(0, 0, -9.81)).add_articulation([body])
    with sm.Sim(
        scene,
        5,
        dt=dt,
        preset="newton",
        substeps=1,
        solve_mode="serial",
        observables="contact_f",
    ) as sim:
        pose = np.full((5, 1), q, "f")
        eps = 0.001
        perturbed = pose + np.array([[0], [eps], [-eps], [eps / 2], [-eps / 2]], "f")
        sim.set_state(perturbed)
        # A remote probe allows native/MLX comparisons for the same contact-free step.
        tape = sim.backward_proxy(
            [(0, (0, 0, 0), 0)], plane_height=-100.0, free_motion=True
        )
        tape.step(1, target_pos=q + target)
        vel = sim.joint_qd.numpy()[:, 0].copy()
        seed = np.ones_like(pose)
        native = tape.backward(0 * seed, seed)
        rec = MLXRecording(tape)
        actual = np.array(
            rec.backward(
                mx.zeros((5, 1)), mx.ones((5, 1)), mx.zeros((5, 1)), mx.zeros((5, 1, 3))
            )
        )
        for i, k in enumerate(
            ("q_tangent", "qd", "target_pos", "target_vel", "joint_torque")
        ):
            np.testing.assert_allclose(actual[i], native[k], rtol=1e-5, atol=1e-6)
        active = target == 0.01
        H = inertia + mass * arm**2 + active * dt * (kd + dt * kp)
        dq = dt * (-mass * 9.81 * arm * np.sin(q) - active * kp) / H
        np.testing.assert_allclose(native["q_tangent"][0], dq, rtol=0.001, atol=0.0001)
        np.testing.assert_allclose(
            [(vel[1] - vel[2]) / (2 * eps), (vel[3] - vel[4]) / eps],
            dq,
            rtol=0.001,
            atol=0.0001,
        )
        np.testing.assert_allclose(
            native["target_pos"][0], active * dt * kp / H, rtol=0.001, atol=0.0001
        )
        np.testing.assert_allclose(
            native["qd"][0], 1 - active * dt * (kd + dt * kp) / H, rtol=0.001
        )
        np.testing.assert_allclose(native["joint_torque"][0], dt / H, rtol=0.001)
        tape.close()


@pytest.mark.parametrize(("gap", "beta"), [(0.002, 1.0), (-0.001, 0.2)])
def test_joint_stop_transfers_pitch_to_parent(gap, beta):
    import mlx.core as mx
    from steel_metal.proxy_mlx import MLXRecording

    # Two coaxial joints, H12/H11=0.1/0.5. Momentum in the first
    # coordinate is conserved while the second reaches its lower stop.
    dt = 0.005
    scene = sm.Model(gravity=(0, 0, 0)).add_articulation(
        [
            sm.Link(joint="revolute", inertia=(0.4,) * 3),
            sm.Link(joint="revolute", parent=0, inertia=(0.1,) * 3, limits=(0.0, 2.0)),
        ]
    )
    eps = 0.0001
    q = np.zeros((5, 2), "f")
    q[:, 1] = gap + eps * np.array([0, 1, -1, 0.5, -0.5])
    v = np.zeros_like(q)
    v[:, 1] = -1
    with sm.Sim(
        scene, 5, dt=dt, substeps=1, preset="newton", solve_mode="serial"
    ) as sim:
        sim.set_state(q, v)
        tape = sim.backward_proxy(free_motion=True)
        tape.step(1)
        recording = MLXRecording(tape)
        velocity = sim.joint_qd.numpy().copy()
        for k, gain in enumerate([-0.2, 1.0]):
            z = np.zeros_like(q)
            seed = z.copy()
            seed[:, k] = 1
            g = tape.backward(z, seed)
            mlx_g = recording.backward(
                mx.array(z), mx.array(seed), mx.zeros((5, 0)), mx.zeros((5, 0, 3))
            )
            np.testing.assert_allclose(
                np.asarray(mlx_g[0]), g["q_tangent"], rtol=1e-5, atol=1e-6
            )
            expected = -gain * beta / dt
            fd = (velocity[1, k] - velocity[2, k]) / (2 * eps)
            np.testing.assert_allclose([fd, g["q_tangent"][0, 1]], expected, rtol=0.001)
            np.testing.assert_allclose(
                g["qd"][0, 1], 0.2 if k == 0 else 0.0, atol=0.0001
            )
        tape.close()


@pytest.mark.parametrize("joints", [7, 17, 35, 65])
def test_coaxial_chain_impulse_and_pullback(joints):
    # Each body spins about the same fixed axis at its COM. Its angular speed
    # is the sum of all upstream joint speeds. This gives a dense known mass
    # matrix, including for widths above and below the cooperative kernel.
    inertia = np.linspace(0.08, 0.19, joints)
    armature = np.linspace(0.35, 0.62, joints)
    links = [
        sm.Link(
            parent=i - 1,
            axis=(0, 1, 0),
            inertia=(float(moment),) * 3,
            armature=float(armature[i]),
        )
        for i, moment in enumerate(inertia)
    ]
    upstream = np.tril(np.ones((joints, joints)))
    mass = upstream.T @ (inertia[:, None] * upstream) + np.diag(armature)
    rng = np.random.default_rng(joints)
    torques = rng.uniform(-1, 1, (3, joints)).astype("f")
    seeds = rng.uniform(-1, 1, (3, joints)).astype("f")
    dt, epsilon = 0.005, 0.01
    scene = sm.Model(gravity=(0, 0, 0)).add_articulation(links)
    with sm.Sim(
        scene, 6, dt=dt, substeps=1, preset="newton", solve_mode="serial"
    ) as sim:
        tape = sim.backward_proxy(free_motion=True)
        tape.step(1, joint_torque=epsilon * np.concatenate((torques, -torques)))
        velocity = sim.joint_qd.numpy()
        signed = (velocity[:3] - velocity[3:]) / (2 * epsilon)
        expected = dt * np.linalg.solve(mass, torques.T).T
        np.testing.assert_allclose(signed, expected, rtol=2e-4, atol=3e-7)
        seed = np.tile(seeds, (2, 1))
        gradient = tape.backward(np.zeros_like(seed), seed)["joint_torque"]
        expected_vjp = dt * np.linalg.solve(mass, seed.T).T
        np.testing.assert_allclose(gradient, expected_vjp, rtol=2e-4, atol=3e-7)
        tape.close()
