"""Local derivatives of Steel's solved contact rows and grouped capture parity."""

import numpy as np
import pytest
import steel_metal as sm


def sphere_model():
    return sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=1)).add_articulation(
        [
            sm.Link(
                joint="free",
                mass=2,
                inertia=(0.008,) * 3,
                shape=sm.Sphere(0.1),
                friction=1,
                restitution=0,
                angular_damping=0,
            )
        ]
    )


def test_sticking_and_sliding_native_and_mlx():
    mx = pytest.importorskip("mlx.core")
    from steel_metal.proxy_mlx import MLXRecording

    with sm.Sim(
        sphere_model(),
        2,
        dt=0.005,
        substeps=1,
        preset="newton",
        solve_mode="serial",
        contacts="pipeline",
        observables="contact_f",
    ) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 2] = 0.1
        v = np.zeros((2, 6), "f")
        v[:, 0], v[:, 2] = [0.02, 8.0], -0.8
        sim.set_state(q, v)
        tape = sim.backward_proxy(contact_rows=True)
        tape.step(1)
        zeros = np.zeros_like(v)
        seed = zeros.copy()
        seed[:, 4] = 1
        native = tape.backward(zeros, seed)["qd"]
        # In stick the point speed cancels. In slip, tangential impulse scales
        # with the normal load. Both generate pitch about the actual witness.
        np.testing.assert_allclose(
            native[:, [0, 2]], [[1 / 0.14, 0], [0, -25]], atol=0.002
        )
        mlx = MLXRecording(tape).backward(
            mx.array(zeros), mx.array(seed), mx.zeros((2, 0)), mx.zeros((2, 0, 3))
        )
        np.testing.assert_allclose(np.asarray(mlx[1]), native, atol=1e-5)
        tape.close()


def test_grouped_tapes_preserve_state_and_reverse_composition():
    pytest.importorskip("mlx.core")
    from steel_metal.proxy_mlx import MLXRecording

    with sm.Sim(
        sphere_model(),
        2,
        dt=0.005,
        substeps=4,
        preset="newton",
        solve_mode="serial",
        contacts="pipeline",
        observables="contact_f",
    ) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 2] = [0.101, 0.14]
        v = np.zeros((2, 6), "f")
        v[:, 0] = [0.02, 2.0]
        v[:, 2] = -1
        grouped = [sim.backward_proxy(contact_rows=True) for _ in range(4)]
        split = [sim.backward_proxy(contact_rows=True) for _ in range(4)]
        sim.set_state(q, v)
        poses = []
        for tape in split:
            tape.step(1)
            poses.append(sim.joint_q.numpy()[:, 3:7].copy())
        expected = (sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy())
        sim.set_state(q, v)
        grouped[0].step_sequence(grouped)
        np.testing.assert_array_equal(sim.joint_q.numpy(), expected[0])
        np.testing.assert_array_equal(sim.joint_qd.numpy(), expected[1])
        for i, tape in enumerate(grouped):
            np.testing.assert_array_equal(
                np.asarray(MLXRecording.grouped_root(tape)), poses[i]
            )

        def compose(tapes):
            dq = np.ones_like(v)
            dv = 2 * np.ones_like(v)
            for tape in reversed(tapes):
                inputs = tape.backward(dq, dv)
                dq, dv = inputs["q_tangent"], inputs["qd"]
            return np.stack((dq, dv))

        np.testing.assert_allclose(
            compose(grouped), compose(split), rtol=1e-6, atol=1e-6
        )
        for tape in grouped + split:
            tape.close()


@pytest.mark.parametrize(
    ("height", "velocity_slope"), [(0.099, -40.0), (0.101, -200.0)]
)
def test_normal_position_bias_on_either_side_of_tangency(height, velocity_slope):
    with sm.Sim(
        sphere_model(),
        3,
        dt=0.005,
        substeps=1,
        preset="newton",
        solve_mode="serial",
        contacts="pipeline",
        observables="contact_f",
    ) as sim:
        q = sim.joint_q.numpy().copy()
        eps = 0.00005
        q[:, 2] = height + eps * np.array([0, 1, -1])
        v = np.zeros((3, 6), "f")
        v[:, 2] = -1
        sim.set_state(q, v)
        tape = sim.backward_proxy(contact_rows=True)
        tape.step(1)
        seed = np.zeros_like(v)
        seed[:, 2] = 1
        actual = (sim.joint_qd.numpy()[1, 2] - sim.joint_qd.numpy()[2, 2]) / (2 * eps)
        predicted = tape.backward(0 * seed, seed)["q_tangent"][0, 2]
        np.testing.assert_allclose([actual, predicted], velocity_slope, rtol=0.002)
        tape.close()


@pytest.mark.parametrize("axis,angle", [("yaw", 0.0), ("pitch", 0.5)])
def test_rotating_eccentric_loaded_sphere(axis, angle):
    """Yaw rotates the reaction moment. Pitch also changes the constraint velocity."""
    mx = pytest.importorskip("mlx.core")
    from steel_metal.proxy_mlx import MLXRecording

    mass, inertia, lever, radius = 2.0, 0.008, 0.08, 0.1
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation(
        [
            sm.Link(
                joint="free",
                com=(-lever, 0, 0),
                mass=mass,
                inertia=(inertia,) * 3,
                angular_damping=0,
                shape=sm.Sphere(radius),
                friction=0,
                restitution=0,
            )
        ]
    )
    with sm.Sim(
        model,
        5,
        dt=0.005,
        preset="newton",
        solve_mode="serial",
        contacts="pipeline",
        observables="contact_f",
    ) as sim:
        eps = np.array([0, 0.005, -0.005, 0.0025, -0.0025], dtype="f")
        q = sim.joint_q.numpy().copy()
        q[:, 2] = radius
        coord = 5 if axis == "yaw" else 4
        q[:, coord] = np.sin((angle + eps) / 2)
        q[:, 6] = np.cos((angle + eps) / 2)
        v = np.zeros((5, 6), "f")
        v[:, 2] = -0.8
        seed = np.zeros_like(v)
        pose_direction = np.zeros(6)
        pose_direction[coord] = 1
        if axis == "yaw":
            seed[:, 3] = 1
            exact = 0.8 * lever / (inertia / mass + lever**2)
            pose_direction[1] = -lever
        else:
            v[:, 4] = 1.3
            seed[:, 4] = 1
            arm, derivative = lever * np.cos(angle), -lever * np.sin(angle)
            effective = 1 / mass + arm**2 / inertia
            impulse = (0.8 + arm * v[0, 4]) / effective
            impulse_derivative = (
                derivative * (v[0, 4] - 2 * arm * impulse / inertia) / effective
            )
            exact = -(derivative * impulse + arm * impulse_derivative) / inertia
            # The tape uses COM tangents. Keeping the sphere center fixed moves its offset COM.
            pose_direction[0] = lever * np.sin(angle)
            pose_direction[2] = arm
        sim.set_state(q, v)
        tape = sim.backward_proxy(contact_geometry=True)
        tape.step(1)
        readout = (sim.joint_qd.numpy() * seed).sum(1)
        measured = (readout[[1, 3]] - readout[[2, 4]]) / (2 * eps[[1, 3]])
        gradients = tape.backward(0 * seed, seed)["q_tangent"]
        view = MLXRecording(tape)
        mlx = view.backward(
            mx.array(0 * seed), mx.array(seed), mx.zeros((5, 0)), mx.zeros((5, 0, 3))
        )
        np.testing.assert_allclose(measured, exact, rtol=0.004, atol=0.001)
        np.testing.assert_allclose(
            gradients[0] @ pose_direction, exact, rtol=0.001, atol=0.001
        )
        np.testing.assert_allclose(np.asarray(mlx[0]), gradients, rtol=1e-5, atol=1e-5)
        tape.close()


def test_contact_response_time_matches_implicit_spring_damper():
    dt = 0.005
    tau = 0.005
    with sm.Sim(
        sphere_model(),
        2,
        dt=dt,
        preset="newton",
        solve_mode="serial",
        contacts="pipeline",
        observables="contact_f",
    ) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 2] = [0.099, 0.101]
        v = np.zeros((2, 6), "f")
        v[:, 2] = -1
        sim.set_state(q, v)
        sim.step(1)
        expected = sim.joint_qd.numpy().copy()
        sim.set_state(q, v)
        tape = sim.backward_proxy(contact_geometry=True, contact_response_time=tau)
        tape.step(1)
        np.testing.assert_array_equal(sim.joint_qd.numpy(), expected)
        seed = np.zeros_like(v)
        seed[:, 2] = 1
        gradients = tape.backward(0 * seed, seed)
        rate = dt / tau
        fraction = (rate**2 + 2 * rate) / (1 + rate**2 + 2 * rate)
        slope = np.minimum(np.array([0.2, 1]) / dt, 1 / (dt + 2 * tau))
        np.testing.assert_allclose(gradients["qd"][:, 2], 1 - fraction, atol=2e-6)
        np.testing.assert_allclose(
            gradients["q_tangent"][:, 2], -fraction * slope, atol=2e-4
        )
        tape.close()
