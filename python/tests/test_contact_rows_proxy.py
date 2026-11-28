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
        tape = sim.backward_proxy()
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
        grouped = [sim.backward_proxy() for _ in range(4)]
        split = [sim.backward_proxy() for _ in range(4)]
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
        tape = sim.backward_proxy()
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
        tape = sim.backward_proxy()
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


@pytest.mark.parametrize("extra_dofs,worlds", [(0, 2), (29, 24)])
def test_coulomb_normal_matches_scalar_barrier_at_positive_and_negative_gap(extra_dofs, worlds):
    dt = 0.005
    energy = 1e-5
    model = sphere_model()
    # A 35-DOF tape must retain the same mass response as the isolated sphere.
    for j in range(extra_dofs):
        model.add_articulation([sm.Link(name=f"rotor_{j}", joint="revolute", inertia=(0.1,) * 3)])
    with sm.Sim(
        model,
        worlds,
        dt=dt,
        preset="newton",
        solve_mode="serial",
        contacts="pipeline",
        observables="contact_f",
    ) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 2] = np.resize([0.099, 0.101], worlds)
        v = np.zeros((worlds, sim.dofs_per_world), "f")
        v[:, 2] = np.resize([-1.0, -0.2], worlds)
        sim.set_state(q, v)
        sim.step(1)
        expected = sim.joint_qd.numpy().copy()
        sim.set_state(q, v)
        tape = sim.backward_proxy()
        tape.step(1)
        np.testing.assert_array_equal(sim.joint_qd.numpy(), expected)
        seed = np.zeros_like(v)
        seed[:, 2] = 1
        gradients = tape.backward(0 * seed, seed)
        # A single frictionless normal obeys lambda * (b + a*lambda) = energy.
        # Differentiate its positive quadratic root. The gap target transitions
        # smoothly from penetration recovery to the speculative-contact slope.
        mass = 2.0
        mobility = 1 / mass
        gap = q[:, 2].astype(float) - float(np.float32(0.1))
        width = dt * np.sqrt(mobility * energy)
        soft = width * (np.logaddexp(0, gap / width) - np.log(2))
        bias = v[:, 2] + (0.2 * gap + 0.8 * soft) / dt
        root = np.sqrt(bias**2 + 4 * mobility * energy)
        velocity = 0.5 * (1 + bias / root)
        slope = (0.2 + 0.8 / (1 + np.exp(-gap / width))) / dt
        np.testing.assert_allclose(gradients["qd"][:, 2], velocity, atol=3e-6)
        np.testing.assert_allclose(gradients["q_tangent"][:, 2], (velocity - 1) * slope, atol=.002)
        tape.close()


def test_motor_and_support_approach_the_converged_derivative_over_pgs_sweeps():
    dt, stiffness = 0.005, 1e6
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation(
        [
            sm.Link(joint="prismatic", axis=(0, 0, 1), mass=9, inertia=(0.02,) * 3),
            sm.Link(
                joint="prismatic",
                parent=0,
                axis=(0, 0, 1),
                mass=1,
                inertia=(0.01,) * 3,
                shape=sm.Sphere(0.1),
                friction=0,
                restitution=0,
                stiffness=stiffness,
                effort_limit=1e5,
            ),
        ]
    )
    # The free inverse mass moves both coordinates. Each normal-row update removes the
    # common foot velocity and feeds the same fraction of the correction back into the motor.
    inverse_mass = np.linalg.inv([[10.0, 1.0], [1.0, 1.0]])
    motor = np.array([0.0, 1.0])
    normal = np.array([1.0, 1.0])
    normal_mass = normal @ inverse_mass @ normal
    motor_diagonal = motor @ inverse_mass @ motor + 1 / (dt**2 * stiffness)
    coupling = normal @ inverse_mass @ motor
    fraction = coupling**2 / (normal_mass * motor_diagonal)
    first = (
        inverse_mass @ (motor - normal * coupling / normal_mass) / (dt * motor_diagonal)
    )
    targets = np.array([[0, 0.09495], [0, 0.095], [0, 0.09505]], "f")
    with sm.Sim(
        model,
        3,
        dt=dt,
        preset="newton",
        contacts="pipeline",
        observables="contact_f",
        friction_anchor_beta=0.0,
        contact_regularization=0.0,
    ) as sim:
        tape = sim.backward_proxy()
        for sweeps in (1, 12, 96):
            sim.set_iterations(sweeps)
            sim.set_state(
                np.tile([0.0, 0.099], (3, 1)).astype("f"),
                np.tile([-0.3, -0.7], (3, 1)).astype("f"),
            )
            tape.step(1, target_pos=targets)
            velocity = sim.joint_qd.numpy().copy()
            measured = (velocity[2] - velocity[0]) / (targets[2, 1] - targets[0, 1])
            finite = first * (1 - fraction**sweeps) / (1 - fraction)
            np.testing.assert_allclose(measured, finite, rtol=3e-4, atol=1e-2)
        seed = np.tile([0.0, 1.0], (3, 1)).astype("f")
        predicted = tape.backward(0 * seed, seed)["target_pos"][1, 1]
        np.testing.assert_allclose(predicted, finite[1], rtol=3e-4)
        tape.close()


def test_batched_solved_drive_records_both_gains_across_world_boundaries():
    pytest.importorskip("mlx.core")
    from steel_metal.proxy_mlx import MLXRecording

    n_motors, worlds = 29, 24
    links = [sm.Link(joint="free", mass=10, shape=sm.Sphere(0.1), friction=0)]
    for i in range(n_motors):
        links.append(
            sm.Link(
                joint="prismatic",
                parent=0,
                axis=(1, 0, 0),
                name=f"slider_{i}",
                armature=1,
                stiffness=16,
                damping=1,
                effort_limit=1,
            )
        )
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation(
        links
    )
    with sm.Sim(
        model,
        worlds,
        dt=0.005,
        preset="newton",
        contacts="pipeline",
        observables="contact_f",
    ) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 2] = np.where(np.arange(worlds) % 2, 0.098, 0.4)
        v = np.zeros((worlds, 6 + n_motors), dtype=np.float32)
        targets = np.zeros_like(v)
        tape = sim.backward_proxy()
        for phase in range(4):
            # Each 35-DOF world crosses a SIMD boundary. Its row count varies with contact.
            # Small targets stay inside the effort bound, large targets saturate by a wide margin.
            saturated = (
                np.arange(worlds)[:, None] + np.arange(n_motors) + phase
            ) % 4 == 0
            targets[:, 6:] = np.where(saturated, 10, 0.001)
            sim.set_state(q, v)
            tape.step(1, target_pos=targets)
            gains = np.asarray(MLXRecording(tape).buffers[6])[:, 6:, :2]
            expected = (~saturated)[..., None] * np.array([16, 1], dtype=np.float32)
            np.testing.assert_array_equal(gains, expected)
        tape.close()


@pytest.mark.parametrize("angle", [0.65, 2.33])
def test_sliding_friction_direction_on_anisotropic_rails(angle):
    mu, radius, multiplier = 0.6, 0.48, 0.8
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=mu)).add_articulation(
        [
            sm.Link(joint="prismatic", axis=(1, 0, 0), mass=6, inertia=(0.01,) * 3),
            sm.Link(
                joint="prismatic", parent=0, axis=(0, 1, 0), mass=1, inertia=(0.01,) * 3
            ),
            sm.Link(
                joint="prismatic",
                parent=1,
                axis=(0, 0, 1),
                mass=2,
                inertia=(0.01,) * 3,
                shape=sm.Sphere(0.1),
                friction=mu,
                restitution=0,
            ),
        ]
    )
    # Moving the x rail carries all three masses. Moving y carries the last two.
    mobility = np.array([1 / 9, 1 / 3])
    normal_mass = 2
    impulse = radius * np.array([np.cos(angle), np.sin(angle)])
    # Choose an incident velocity with a known sliding impulse and positive disk multiplier.
    incident = np.r_[-(mobility + multiplier) * impulse, -radius / (mu * normal_mass)]
    outgoing = np.r_[-multiplier * impulse, 0]
    # Differentiate (K + multiplier I) impulse = -v_t and |impulse| = -mu m_z v_z.
    system = np.block(
        [
            [np.diag(mobility + multiplier), impulse[:, None]],
            [impulse[None], np.zeros((1, 1))],
        ]
    )
    d_impulse = np.linalg.solve(system, np.diag([-1, -1, -radius * mu * normal_mass]))[
        :2
    ]
    expected = np.eye(3)
    expected[:2] += mobility[:, None] * d_impulse
    expected[2] = 0

    epsilons = (0.001, 0.004)
    perturbations = [
        sign * eps * axis for eps in epsilons for axis in np.eye(3) for sign in (-1, 1)
    ]
    velocity = np.asarray(
        incident + np.vstack([np.zeros(3), *perturbations]), dtype="f"
    )
    with sm.Sim(
        model,
        len(velocity),
        dt=0.005,
        substeps=1,
        preset="newton",
        contacts="pipeline",
        observables="contact_f",
    ) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 2] = 0.1
        sim.set_state(q, velocity)
        sim.step(1)
        hard = sim.joint_qd.numpy().copy()
        np.testing.assert_allclose(hard[0], outgoing, atol=2e-6)
        for offset, eps in enumerate(epsilons):
            pairs = hard[1 + 6 * offset : 7 + 6 * offset].reshape(3, 2, 3)
            measured = (pairs[:, 1] - pairs[:, 0]).T / (2 * eps)
            np.testing.assert_allclose(measured, expected, atol=2e-4)
        sim.set_state(q, velocity)
        tape = sim.backward_proxy()
        try:
            tape.step(1)
            np.testing.assert_array_equal(sim.joint_qd.numpy(), hard)
            for axis in range(3):
                seed = np.zeros_like(velocity)
                seed[:, axis] = 1
                np.testing.assert_allclose(
                    tape.backward(0 * seed, seed)["qd"][0], expected[axis], atol=5e-5
                )
        finally:
            tape.close()
