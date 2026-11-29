"""Short signed hard-Steel checks for the default scene contact pullback."""

import ctypes
import warnings

import numpy as np
import pytest
import steel_metal as sm

from test_contact_branches import DT, rail_foot, simulator


@pytest.mark.parametrize("steps", [2, 3, 4])
def test_box_anchor_translation_before_and_after_birth(steps):
    from steel_metal.proxy_mlx import MLXRecording
    import mlx.core as mx

    offsets = np.array([0, 5e-5, -5e-5, 2.5e-5, -2.5e-5], np.float32)
    worlds = len(offsets)
    model = rail_foot([sm.Collider(sm.Box((0.12, 0.08, 0.1)), friction=1)])
    q = np.tile([0, 0.09995], (worlds, 1)).astype("f")
    v = np.zeros_like(q)
    seed = np.zeros_like(q)
    seed[:, 0] = 1
    with simulator(model, worlds, friction_anchor_beta=0.2) as sim:
        q[:, 0] = offsets
        sim.set_state(q, v)
        sim.step(steps)
        reference = [x.numpy().copy() for x in (sim.joint_q, sim.joint_qd)]
        sim.set_state(q, v)
        tape = sim.backward_proxy()
        tape.step(steps)
        for x, expected in zip((sim.joint_q, sim.joint_qd), reference):
            np.testing.assert_array_equal(x.numpy(), expected)
        measured = (reference[1][1::2, 0] - reference[1][2::2, 0]) / (2 * offsets[1::2])
        np.testing.assert_allclose(measured, 0, atol=0.001)
        np.testing.assert_allclose(
            tape.backward(v, seed)["q_tangent"][:, 0], 0, atol=3e-4
        )
        records = [MLXRecording(t) for t in tape.substeps]
        gpu = MLXRecording.backward_sequence(records, mx.array(v), mx.array(seed))
        np.testing.assert_allclose(np.asarray(gpu[0][0])[:, 0], 0, atol=3e-4)
        # Disturb the active coordinate after an identical anchor has formed.
        q[:, 0] = 0
        sim.set_state(q, v)
        birth = sim.backward_proxy()
        birth.step()
        view = np.ctypeslib.as_array(
            (ctypes.c_float * q.size).from_address(sim.joint_q.address)
        )
        view.reshape(q.shape)[:, 0] += offsets
        retained = sim.backward_proxy()
        retained.step(steps - 1)
        vx = sim.joint_qd.numpy()[:, 0]
        signed = (vx[1::2] - vx[2::2]) / (2 * offsets[1::2])
        exact = -(0.2 / DT) * 0.8 ** (steps - 2)
        np.testing.assert_allclose(signed, exact, rtol=0.015)
        np.testing.assert_allclose(
            retained.backward(v, seed)["q_tangent"][0, 0], signed, rtol=0.075
        )


def test_sphere_gap_sweep_default_detector_and_forward_parity():
    from steel_metal.proxy_mlx import MLXRecording

    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation(
        [
            sm.Link(
                joint="prismatic",
                axis=(0, 0, 1),
                mass=1,
                shape=sm.Sphere(0.1),
                friction=0,
                restitution=0,
            )
        ]
    )
    gap = np.array([-0.001, 0.001, 0.003, 0.008, 0.09], dtype="f")
    n = len(gap) * 2
    q = (0.1 + np.tile(gap, 2))[:, None]
    v = np.repeat([-1.0, 1.0], len(gap)).astype("f")[:, None]
    with simulator(model, n) as sim:
        sim.set_state(q, v)
        sim.step(1)
        hard = [x.numpy().copy() for x in (sim.joint_q, sim.joint_qd)]
        sim.set_state(q, v)
        tape = sim.backward_proxy()
        tape.step(1)
        diagnostics = tape.contact_solve_diagnostics
        assert diagnostics["residual"].shape == (1, n)
        assert np.all(diagnostics["residual"] <= 1e-4)
        assert not np.any(diagnostics["damped"])
        for x, expected in zip((sim.joint_q, sim.joint_qd), hard):
            np.testing.assert_array_equal(x.numpy(), expected)
        rows = np.asarray(MLXRecording(tape).buffers[7])[:, 0, 0]
        assert rows[2] == 3 and rows[4] == 0
        grad = tape.backward(0 * v, 0 * v + 1)
        # An approaching near miss can provide a contact slope; separating
        # and remote bodies approach the free-flight derivative.
        assert grad["q_tangent"][2, 0] < -1
        np.testing.assert_allclose(grad["qd"][-5:], 1, atol=0.003)
        np.testing.assert_allclose(grad["qd"][4], 1, atol=1e-7)


def test_contact_barrier_override_changes_only_the_backward_response():
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation([
        sm.Link(joint="prismatic", axis=(0, 0, 1), mass=1, shape=sm.Sphere(0.1), friction=0),
    ])
    q = np.array([[0.108]], dtype=np.float32)
    v = np.zeros_like(q)
    seed = np.ones_like(q)
    states, gradients = [], []
    with simulator(model, 1) as sim:
        for energy in (1e-5, 1e-3):
            sim.set_state(q, v)
            tape = sim.backward_proxy(contact_barrier_energy=energy)
            tape.step(1)
            states.append((sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy()))
            gradients.append(float(tape.backward(v, seed)["q_tangent"][0, 0]))
        np.testing.assert_array_equal(*states)
        assert gradients[1] < gradients[0] < 0
        with pytest.raises(sm.UnsupportedModelError, match="positive contact barrier energy"):
            sim.backward_proxy(contact_barrier_energy=0)


@pytest.mark.parametrize("joint", ["ball", "d6"])
def test_multiaxis_pendulum_wrench_and_rate(joint):
    # Three independent axes and an eccentric load exercise the orientation
    # dependence of inertia and gravity. Signed differences run in hard Steel.
    axes = (
        {}
        if joint == "ball"
        else {
            "linear_axes": [sm.JointAxis((0, 0, 1))],
            "angular_axes": [sm.JointAxis((1, 0, 0)), sm.JointAxis((0, 1, 0))],
        }
    )
    model = sm.Model().add_articulation(
        [
            sm.Link(
                joint=joint,
                mass=2.0,
                inertia=(0.2, 0.3, 0.35),
                com=(0.2, -0.1, 0.12),
                **axes,
            )
        ]
    )
    with sm.Sim(model, 7, dt=DT, substeps=1, preset="newton") as sim:
        n = sim.dofs_per_world
        q = sim.joint_q.numpy().copy()
        if joint == "d6":
            q[:] = [0.12, 0.28, -0.32]
        v = np.tile([0.3, -0.21, 0.17], (7, 1)).astype("f")
        tau = np.tile([0.1, -0.18, 0.4], (7, 1)).astype("f")
        direction = np.array([0.4, -0.3, 0.9], "f")
        width = 0.002
        v[1] += width * direction
        v[2] -= width * direction
        tau[3] += width * direction
        tau[4] -= width * direction
        if joint == "ball":
            delta = direction * width / 2
            for idx, sgn in [(5, 1), (6, -1)]:
                q[idx] = [*(sgn * delta), np.sqrt(1 - delta @ delta)]
        else:
            q[5] += width * direction
            q[6] -= width * direction
        sim.set_state(q, v)
        tape = sim.backward_proxy()
        tape.step(1, joint_torque=tau)
        out = sim.joint_qd.numpy().copy()
        seed = np.tile([0.8, 0.2, -0.3], (7, 1)).astype("f")
        grad = tape.backward(0 * seed, seed)
        for i, field in [(1, "qd"), (3, "joint_torque"), (5, "q_tangent")]:
            numerical = (out[i] - out[i + 1]) @ seed[0] / (2 * width)
            np.testing.assert_allclose(
                grad[field][0] @ direction, numerical, atol=3e-5, rtol=0.006
            )


def test_history_reset_is_world_local_and_unrecorded_birth_is_fixed():
    model = rail_foot([sm.Collider(sm.Box((0.12, 0.08, 0.1)), friction=1)])
    with simulator(model, 2, friction_anchor_beta=0.2) as sim:
        q = np.tile([0, 0.09995], (2, 1)).astype("f")
        seed = np.tile([1, 0], (2, 1)).astype("f")
        sim.set_state(q, 0 * q)
        sim.step(1)
        t = sim.backward_proxy()
        t.step(1)
        np.testing.assert_allclose(
            t.backward(0 * seed, seed)["q_tangent"][:, 0], -40, atol=0.4
        )
        sim.reset_history(np.array([True, False]))
        t.step(1)
        g = t.backward(0 * seed, seed)["q_tangent"][:, 0]
        np.testing.assert_allclose(g, [0, -40], atol=0.4)


def test_held_interval_uses_ordinary_contact_detection_schedule():
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation(
        [
            sm.Link(
                joint="prismatic",
                axis=(0, 0, 1),
                mass=1,
                shape=sm.Sphere(0.1),
                friction=0,
                restitution=0,
            )
        ]
    )
    with simulator(model, 5) as sim:
        pose = np.array([[0.102], [0.104], [0.108], [0.115], [0.121]], "f")
        speed = np.full_like(pose, -1)
        sim.set_state(pose, speed)
        sim.step(4)
        reference = [a.numpy().copy() for a in (sim.joint_q, sim.joint_qd)]
        sim.set_state(pose, speed)
        tape = sim.backward_proxy()
        tape.step(4)
        for key, expected in zip((sim.joint_q, sim.joint_qd), reference):
            np.testing.assert_array_equal(key.numpy(), expected)


def test_live_material_reaches_shadow_detector_before_and_after_creation():
    model = rail_foot([sm.Collider(sm.Sphere(0.1), friction=1)])
    with simulator(model, 2, friction_anchor_beta=0) as sim:
        q = np.tile([0, 0.099], (2, 1)).astype("f")
        v = np.tile([2, -0.8], (2, 1)).astype("f")
        seed = np.tile([1, 0], (2, 1)).astype("f")
        sim.update_shape_material(-1, friction=0)
        sim.update_shape_material(1, friction=0)
        sim.set_state(q, v)
        t = sim.backward_proxy()
        t.step(1)
        np.testing.assert_allclose(t.backward(0 * seed, seed)["qd"][:, 1], 0, atol=1e-6)
        sim.update_shape_material(1, friction=1, world=1)
        sim.set_state(q, v)
        t.step(1)
        grad = t.backward(0 * seed, seed)["qd"][:, 1]
        assert abs(grad[0]) < 1e-6 and grad[1] > 0.1


def test_anisotropic_free_box_near_plane():
    # Compare separate linear, angular and force directions on the same
    # moderately spinning box. Its hard integrator uses a Cayley gyro update.
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation(
        [
            sm.Link(
                joint="free",
                mass=2,
                inertia=(0.04, 0.06, 0.095),
                shape=sm.Box((0.09, 0.12, 0.08)),
                angular_damping=0,
                friction=0,
                restitution=0,
            )
        ]
    )
    with simulator(model, 7) as sim:
        for height in (0.3, 0.0795):
            q = sim.joint_q.numpy().copy()
            q[:] = [0, 0, height, 0, 0, 0, 1]
            v = np.tile([0.1, 0, -0.5, 0.8, -0.6, 0.75], (7, 1)).astype("f")
            tau = np.zeros_like(v)
            direction = np.array([0.08, -0.1, 0.3, 0.4, -0.2, 0.7], "f")
            eps = 0.002
            for a, i in ((v, 1), (tau, 3)):
                a[i] += eps * direction
                a[i + 1] -= eps * direction
            q[5, 2] += eps * 0.1
            q[6, 2] -= eps * 0.1
            sim.set_state(q, v)
            t = sim.backward_proxy()
            t.step(1, joint_torque=tau)
            out = sim.joint_qd.numpy().copy()
            seed = np.tile([0.2, -0.1, 0.4, 0.1, 0.3, 0.2], (7, 1)).astype("f")
            grad = t.backward(0 * seed, seed)
            for i, key in [(1, "qd"), (3, "joint_torque")]:
                measured = (out[i] - out[i + 1]) @ seed[0] / (2 * eps)
                np.testing.assert_allclose(
                    grad[key][0] @ direction, measured, atol=8e-5, rtol=0.015
                )
            measured = (out[5] - out[6]) @ seed[0] / (0.2 * eps)
            np.testing.assert_allclose(
                grad["q_tangent"][0, 2], measured, atol=0.003, rtol=0.02
            )


def test_box_edge_uses_shape_witness_without_authored_probes():
    from test_backward_proxy import foot_model
    from steel_metal.proxy_mlx import MLXRecording

    with simulator(foot_model(box=True), 3) as sim:
        q = np.array([[0.518, 0.014], [-0.518, 0.014], [0.58, 0.014]], "f")
        v = np.array([[-0.8, -0.7], [0.8, -0.7], [-0.8, -0.7]], "f")
        sim.set_state(q, v)
        sim.step(1)
        ref = [a.numpy().copy() for a in (sim.joint_q, sim.joint_qd)]
        sim.set_state(q, v)
        tape = sim.backward_proxy()
        tape.step(1)
        rows = np.asarray(MLXRecording(tape).buffers[7])[:, 0, 0]
        np.testing.assert_array_equal(rows, [3, 3, 0])
        for a, b in zip((sim.joint_q, sim.joint_qd), ref):
            np.testing.assert_array_equal(a.numpy(), b)
        dv = np.tile([0, 1], (3, 1)).astype("f")
        g = tape.backward(0 * dv, dv)["q_tangent"][:, 0]
        assert g[0] < -1 and g[1] > 1
        np.testing.assert_allclose(g[0], -g[1], rtol=1e-4)
        np.testing.assert_allclose(g[2], 0, atol=1e-8)


def test_friction_anchor_birth_preserves_global_yaw_of_planted_box():
    model = sm.Model(ground=sm.Ground(friction=1)).add_articulation(
        [
            sm.Link(
                joint="free",
                mass=2,
                inertia=(0.05, 0.05, 0.05),
                shape=sm.Box((0.13, 0.09, 0.08)),
                friction=1,
                angular_damping=0,
                restitution=0,
            )
        ]
    )
    yaw = np.array([0, 0.001, -0.001, 0.0005, -0.0005], "f")
    with simulator(model, 5, friction_anchor_beta=0.2) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 2] = 0.07995
        q[:, 5:7] = np.stack([np.sin(yaw / 2), np.cos(yaw / 2)], axis=1)
        v = np.zeros((5, 6), "f")
        seed = v.copy()
        seed[:, 5] = 1
        sim.set_state(q, v)
        tape = sim.backward_proxy()
        tape.step(3)
        spin = sim.joint_qd.numpy()[:, 5]
        actual = (spin[1::2] - spin[2::2]) / (2 * yaw[1::2])
        np.testing.assert_allclose(actual, 0, atol=0.002)
        np.testing.assert_allclose(
            tape.backward(v, seed)["q_tangent"][0, 5], actual, atol=0.002
        )


def test_batched_contact_solves_keep_forward_states_and_anchor_gradients():
    # A rail-mounted box forms an anchor while the other world approaches from air.
    model = rail_foot([sm.Collider(sm.Box((0.12, 0.08, 0.1)), friction=1)])
    q = np.array([[0, 0.09995], [0, 0.105]], dtype="f")
    v = np.array([[0.03, 0], [0.1, -0.7]], dtype="f")
    seed = np.array([[1.0, -0.3], [0.6, 0.2]], dtype="f")
    with simulator(model, len(q), friction_anchor_beta=0.2) as sim:
        tapes = [sim.backward_proxy() for _ in range(4)]

        def state():
            return np.concatenate([sim.joint_q.numpy(), sim.joint_qd.numpy()], axis=1).copy()

        def pullback():
            return tapes[0].backward_sequence(tapes, -seed, seed)

        sim.set_state(q, v)
        reference = []
        for tape in tapes:
            tape.step_sequence([tape])
            reference.append(state())
        expected = pullback()
        sim.set_state(q, v)
        with sim.backward_batch() as batch:
            for i, tape in enumerate(tapes):
                tape.step_sequence([tape], batch=batch)
                np.testing.assert_array_equal(state(), reference[i])
        for step, original in zip(pullback(), expected, strict=True):
            for field in original:
                np.testing.assert_allclose(step[field], original[field], rtol=1e-4, atol=1e-4)
        # A closed batch leaves its tapes available for an ordinary synchronous step.
        tapes[0].step_sequence(tapes[:1])
        assert np.isfinite(tapes[0].backward(seed, seed)["qd"]).all()


def test_prefetched_contacts_are_discarded_after_a_partial_state_edit():
    from steel_metal.proxy_mlx import MLXRecording

    model = rail_foot([sm.Collider(sm.Box((0.12, 0.08, 0.1)), friction=1)])
    q = np.array([[0, 0.09995], [0, 0.09995]], dtype="f")
    v = np.zeros_like(q)
    with simulator(model, len(q), friction_anchor_beta=0.2) as sim:
        early, late = sim.backward_proxy(), sim.backward_proxy()
        sim.set_state(q, v)
        with sim.backward_batch() as batch:
            early.step_sequence([early], batch=batch)
            # The incoming query for this step was encoded before the edit.
            sim.set_state(np.array([[0, 0.5]], dtype="f"), v[:1], worlds=[1])
            late.step_sequence([late], batch=batch)
        before = np.asarray(MLXRecording(early).buffers[7])[:, 0, 0]
        after = np.asarray(MLXRecording(late).buffers[7])[:, 0, 0]
        assert np.all(before > 0)
        assert after[0] > 0
        assert after[1] == 0


def test_batch_rejects_tape_reuse_and_finishes_on_early_exit():
    from steel_metal.errors import InvalidArgumentError

    model = rail_foot([sm.Collider(sm.Sphere(0.1))])
    with simulator(model, 1) as sim, simulator(model, 1) as other:
        tape = sim.backward_proxy()
        foreign = other.backward_proxy()
        with pytest.raises(InvalidArgumentError, match="finished contact tape"):
            _ = tape.contact_solve_diagnostics
        with pytest.raises(RuntimeError, match="end rollout"):
            with sim.backward_batch() as batch:
                with pytest.raises(InvalidArgumentError):
                    tape.step_sequence([foreign], batch=batch)
                tape.step_sequence([tape], batch=batch)
                with pytest.raises(InvalidArgumentError, match="finished contact tape"):
                    _ = tape.contact_solve_diagnostics
                with pytest.raises(InvalidArgumentError):
                    tape.step_sequence([tape], batch=batch)
                with pytest.raises(InvalidArgumentError):
                    tape.step()
                with pytest.raises(InvalidArgumentError):
                    tape.step_sequence([tape])
                raise RuntimeError("end rollout")
        seed = np.ones((1, 2), "f")
        assert np.isfinite(tape.backward(seed, seed)["qd"]).all()


@pytest.mark.parametrize("columns, friction", [(4, 0.0), (4, 0.6), (6, 0.6)])
def test_backward_batch_preserves_mixed_small_and_large_manifolds(columns, friction):
    from steel_metal.proxy_mlx import MLXRecording

    positions = np.linspace(-0.18, 0.18, columns)
    spheres = [
        sm.Collider(
            sm.Sphere(0.04),
            sm.Pose(position=(x, y, 0 if x < -0.1 else 0.02)),
            friction=friction,
        )
        for x in positions
        for y in (-0.12, 0, 0.12)
    ]
    q = np.array([[0, 0.0405], [0, 0.071]], "f")
    v = np.array([[0.01, -0.3], [0.05, -0.2]], "f")
    with simulator(rail_foot(spheres), len(q)) as sim:
        tape = sim.backward_proxy()
        sim.set_state(q, v)
        tape.step()
        expected = tape.backward(q, v)
        hard_qd = sim.joint_qd.numpy().copy()
        sim.set_state(q, v)
        with sim.backward_batch() as batch:
            tape.step_sequence([tape], batch=batch)
        diagnostics = tape.contact_solve_diagnostics
        assert np.isfinite(diagnostics["residual"]).all()
        assert diagnostics["residual"].shape == (1, len(q))
        rows = np.asarray(MLXRecording(tape).buffers[7])[:, 0, 0]
        np.testing.assert_array_equal(rows, [9 * columns, 9 * np.count_nonzero(positions < -0.1)])
        np.testing.assert_array_equal(sim.joint_qd.numpy(), hard_qd)
        for key, value in tape.backward(q, v).items():
            np.testing.assert_allclose(value, expected[key], rtol=1e-4, atol=1e-5)


def test_redundant_sliding_supports_match_conditional_disk_derivative():
    # Four identical translational witnesses reduce to a single disk with the
    # summed load and barrier energy. This scalar reference uses no solver rows.
    count, radius, mass_x, mass_z = 4, 0.1, 3.0, 2.0
    colliders = [
        sm.Collider(sm.Sphere(radius), sm.Pose(position=(x, y, 0)), friction=1)
        for x in (-0.15, 0.15)
        for y in (-0.08, 0.08)
    ]
    energy = count * 1e-5
    incoming_z = -1.0 - 9.81 * DT
    normal = 0.5 * mass_z * (np.sqrt(incoming_z**2 + 4 * energy / mass_z) - incoming_z)
    speed = np.array([0.05, normal / mass_x, 1.0, -1.0])
    reference = []
    for vx in speed:
        lo, hi = -normal, normal
        for _ in range(64):
            t = (lo + hi) / 2
            residual = vx + t / mass_x + 2 * energy * t / ((normal - t) * (normal + t))
            if residual < 0:
                lo = t
            else:
                hi = t
        compliance = 2 * energy * (normal**2 + t**2) / ((normal - t) * (normal + t)) ** 2
        reference.append(compliance / (1 / mass_x + compliance))

    with simulator(rail_foot(colliders), len(speed), contact_regularization=0, friction_anchor_beta=0) as sim:
        q = np.tile([0, radius], (len(speed), 1)).astype("f")
        v = np.column_stack((speed, np.full_like(speed, -1))).astype("f")
        sim.set_state(q, v)
        tape = sim.backward_proxy()
        with sim.backward_batch() as batch:
            tape.step_sequence([tape], batch=batch)
        seed = np.zeros_like(v)
        seed[:, 0] = 1
        slope = tape.backward(np.zeros_like(v), seed)["qd"][:, 0]
        np.testing.assert_allclose(slope, reference, atol=0.01)
        diagnostics = tape.contact_solve_diagnostics
        assert not diagnostics["damped"].any()
        assert diagnostics["residual"].max() < 1e-4


def test_grazing_redundant_foot_keeps_neighbouring_world_and_pullback():
    # A spinning foot approaching at a grazing angle can exhaust the bounded
    # solve. A second, airborne foot shares the batch and has a free derivative.
    witnesses = [
        (-0.12, -0.05, 0, 0.65), (-0.11, -0.05, 0.0003, 0.65),
        (-0.10, 0.05, 0, 1.1), (0.135, -0.05, 0.0001, 1.1),
        (0.15, 0.055, 0.0001, 0.8), (0.145, 0.05, 0.0005, 0.8),
        (0.12, 0.06, 0, 0.95),
    ]
    colliders = [
        sm.Collider(sm.Sphere(0.1), sm.Pose(position=(x, y, z)), friction=mu)
        for x, y, z, mu in witnesses
    ]
    model = sm.Model(ground=sm.Ground(friction=1)).add_articulation([
        sm.Link(name="foot", joint="free", mass=2, inertia=(0.012, 0.023, 0.032), colliders=colliders)
    ])
    with sm.Sim(
        model, 2, dt=0.02, substeps=1, iterations=8, preset="newton",
        solve_mode="serial", contacts="pipeline", observables="contact_f", contact_regularization=0
    ) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 2] = [0.10041761, 1.0]
        v = np.zeros((2, 6), dtype=np.float32)
        v[0] = [1.850749, 1.435774, -1.9254522, -9.832115, -9.393927, 6.8060875]
        sim.set_state(q, v)
        sim.step()
        hard = [view.numpy().copy() for view in (sim.joint_q, sim.joint_qd)]
        sim.set_state(q, v)
        tape = sim.backward_proxy()
        with sim.backward_batch() as batch:
            tape.step_sequence([tape], batch=batch)
        for view, expected in zip((sim.joint_q, sim.joint_qd), hard):
            np.testing.assert_array_equal(view.numpy(), expected)
        with warnings.catch_warnings(record=True) as reported:
            warnings.simplefilter("always", RuntimeWarning)
            diagnostics = tape.contact_solve_diagnostics
        residual, damped = diagnostics["residual"][0], diagnostics["damped"][0]
        assert any("damped contact adjoint" in str(w.message) for w in reported) == np.any(damped)
        assert np.isfinite(residual).all() and (residual[0] <= 1e-4 or damped[0])
        assert residual[1] == 0 and not damped[1]
        seed = np.zeros_like(v)
        seed[:, 0] = 1
        grad = tape.backward(np.zeros_like(v), seed)["qd"]
        assert np.isfinite(grad).all()
        np.testing.assert_allclose(grad[1], seed[1], atol=1e-6)
