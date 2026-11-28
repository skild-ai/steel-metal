"""Signed hard-contact differences, including first contact from an empty nominal row set."""

import numpy as np
import pytest
import steel_metal as sm
from closed_form_contacts import sphere_step

mx = pytest.importorskip("mlx.core")
from steel_metal.contact_fd import ContactProbeBatch  # noqa: E402
from steel_metal.proxy_mlx import MLXRecording, recorded_vjp  # noqa: E402


def simulator(model, worlds, **options):
    return sm.Sim(
        model,
        worlds,
        dt=0.005,
        substeps=1,
        iterations=12,
        solve_mode="serial",
        preset="newton",
        contacts="pipeline",
        observables="contact_f",
        **options,
    )


def sphere_model():
    return sm.Model(ground=sm.Ground(friction=1)).add_articulation(
        [
            sm.Link(
                name="sole",
                joint="free",
                mass=2,
                inertia=(0.1,) * 3,
                linear_damping=0,
                angular_damping=0,
                friction=1,
                restitution=0,
                shape=sm.Sphere(0.1),
            )
        ]
    )


@pytest.mark.parametrize(
    ("gap_width", "speed_width"), [(0.0001, 0.02), (0.000025, 0.005)]
)
def test_probe_columns_match_hard_sphere_on_both_sides_of_detection_and_slip(
    gap_width, speed_width
):
    model = sphere_model()
    # A miss 0.01 mm outside the detector crosses at either width. A miss
    # 0.05 mm outside crosses only at the broader width. Include separating
    # motion at both the surface and the detector.
    base, lanes = 9, 9
    q = np.zeros((lanes, base, 7), dtype="f")
    q[:, :, 2] = [0.14, 0.10401, 0.099, 0.099, 0.10405, 0.099, 0.10, 0.10, 0.10401]
    q[:, :, 6] = 1
    v = np.zeros((lanes, base, 6), dtype="f")
    v[:, :, 2] = [0, -1, 0, 0, -1, 0, -1, 1, 1]
    v[:, :, 0] = [0, 0, 0.005, 0.5, 0, -0.5, 0, 0, 0]
    widths = [gap_width, speed_width, speed_width, speed_width]
    scratch = simulator(model, base * lanes, contact_probe_kernels=True)
    with scratch, simulator(model, base * lanes) as direct:
        probes = ContactProbeBatch(
            scratch, base, ["sole"], gap=gap_width, speed=speed_width
        )
        scratch.set_state(q.reshape(-1, 7), v.reshape(-1, 6))
        scratch.step(1)
        columns = np.asarray(probes.columns())
        for i, width in enumerate(widths):
            for sign, lane in ((-1, 1 + 2 * i), (1, 2 + 2 * i)):
                if i == 0:
                    q[lane, :, 2] += sign * width
                else:
                    v[lane, :, i - 1] += sign * width
        direct.set_state(q.reshape(-1, 7), v.reshape(-1, 6))
        direct.step(1)
        for name in ("joint_q", "joint_qd"):
            nominal = getattr(direct, name).numpy()[:base].view("u4")
            np.testing.assert_array_equal(
                getattr(scratch, name).numpy()[:base].view("u4"), nominal
            )
        solved = direct.joint_qd.numpy().reshape(lanes, base, 6)
        np.testing.assert_allclose(
            solved,
            sphere_step(q[:, :, 2] - np.float32(0.1), v),
            rtol=0.0001,
            atol=0.00002,
        )
        expected = (
            (solved[2::2] - solved[1::2]) / (2 * np.array(widths)[:, None, None])
        ).transpose(1, 0, 2)
        for i in range(3):
            expected[:, i + 1, i] -= 1  # Remove the free-velocity identity.
        np.testing.assert_allclose(columns, expected, rtol=0.002, atol=0.01)
        # For a loaded, uncapped normal, v_out = -beta * gap / dt. The
        # contact correction removes the free-velocity identity exactly once.
        np.testing.assert_allclose(
            columns[2, [0, 3], 2], [-0.2 / direct.dt, -1], atol=0.02
        )
        np.testing.assert_allclose(columns[[0, 7]], 0, atol=0.0001)
        # At a separating detector crossing the two hard branches can round
        # one float32 step apart even with zero impulse. Check the actual
        # velocity change at its own precision before dividing by the width.
        unloaded_change = columns[8] * (2 * np.asarray(widths)[:, None])
        velocity_ulp = np.spacing(abs(solved[0, 8, 2]))
        np.testing.assert_allclose(unloaded_change, 0, rtol=0, atol=velocity_ulp)
        forces = scratch.contact_forces
        np.testing.assert_array_equal(forces["force"][forces["world"] % base == 8], 0)
        assert columns[2, 1, 0] < -0.5 and abs(columns[3, 1, 0]) < 0.001
        force_worlds = set(scratch.contact_forces["world"])
        assert (
            1 not in force_worlds
            and base + 1 in force_worlds
            and 2 * base + 1 not in force_worlds
        )
        assert ((base + 4) in force_worlds) == (gap_width > 0.00005)


@pytest.mark.parametrize(
    ("gap_width", "speed_width"), [(0.0001, 0.02), (0.000025, 0.005)]
)
def test_normal_columns_across_the_detector_and_touchdown(gap_width, speed_width):
    # Nineteen centers per boundary and velocity, including a separating
    # sphere for each approaching sphere. Rebuild the ordinary hard rows for
    # each signed input so a probe alone can be the first to emit a contact.
    cases = [
        (center + k * 0.000021, vz)
        for center in (0, 0.004)
        for vz in (-1, 1)
        for k in range(-9, 10)
    ]
    worlds = len(cases)
    q = np.zeros((worlds, 7), dtype="f")
    v = np.zeros((worlds, 6), dtype="f")
    q[:, 2], q[:, 6] = [0.1 + g for g, _ in cases], 1
    v[:, 2] = [vz for _, vz in cases]
    scratch = simulator(sphere_model(), 9 * worlds, contact_probe_kernels=True)
    with scratch, simulator(sphere_model(), 5 * worlds) as signed:
        probes = ContactProbeBatch(
            scratch, worlds, ["sole"], gap=gap_width, speed=speed_width
        )
        scratch.set_state(np.tile(q, (9, 1)), np.tile(v, (9, 1)))
        scratch.step(1)
        q_signed = np.tile(q, (5, 1, 1))
        v_signed = np.tile(v, (5, 1, 1))
        q_signed[1, :, 2] -= gap_width
        q_signed[2, :, 2] += gap_width
        v_signed[3, :, 2] -= speed_width
        v_signed[4, :, 2] += speed_width
        signed.set_state(q_signed.reshape(-1, 7), v_signed.reshape(-1, 6))
        signed.step(1)
        solved = signed.joint_qd.numpy().reshape(5, worlds, 6)
        for name in ("joint_q", "joint_qd"):
            nominal = getattr(signed, name).numpy()[:worlds].view("u4")
            np.testing.assert_array_equal(
                getattr(scratch, name).numpy()[:worlds].view("u4"), nominal
            )
        # The hard comparison also covers the detector center, where float32
        # geometry arithmetic determines which side of the inclusive gate wins.
        columns = np.asarray(probes.columns())
        np.testing.assert_allclose(
            columns[:, 0],
            (solved[2] - solved[1]) / (2 * gap_width),
            rtol=0.002,
            atol=0.1,
        )
        speed_column = (solved[4] - solved[3]) / (2 * speed_width)
        speed_column[:, 2] -= 1
        np.testing.assert_allclose(columns[:, 3], speed_column, rtol=0.002, atol=0.002)


def test_friction_columns_cross_the_coulomb_limit_and_respond_to_normal_load():
    gap, dt, h, speed = -0.001, 0.005, 0.0001, 0.02
    normal_impulse = 2 * (-0.2 * gap / dt + 9.81 * dt)
    tangent_mobility = 0.5 + (0.1 + gap / 2) ** 2 / 0.1
    threshold = normal_impulse * tangent_mobility
    offsets = np.array([-2 * speed, 0, 2 * speed])
    q = np.zeros((9, 3, 7), dtype="f")
    q[:, :, 2], q[:, :, 6] = 0.1 + gap, 1
    v = np.zeros((9, 3, 6), dtype="f")
    v[:, :, 0] = threshold + offsets
    widths = np.array([h, speed, speed, speed])
    scratch = simulator(sphere_model(), 27, contact_probe_kernels=True)
    with scratch, simulator(sphere_model(), 27) as direct:
        probes = ContactProbeBatch(scratch, 3, ["sole"], gap=h, speed=speed)
        scratch.set_state(q.reshape(-1, 7), v.reshape(-1, 6))
        scratch.step(1)
        measured = np.asarray(probes.columns())
        for mode, width in enumerate(widths):
            states = q if mode == 0 else v
            coordinate = 2 if mode == 0 else mode - 1
            states[1 + 2 * mode, :, coordinate] -= width
            states[2 + 2 * mode, :, coordinate] += width
        direct.set_state(q.reshape(-1, 7), v.reshape(-1, 6))
        direct.step(1)
        actual = direct.joint_qd.numpy().reshape(9, 3, 6)
        exact = sphere_step(q[:, :, 2] - np.float32(0.1), v)
        np.testing.assert_allclose(actual, exact, rtol=0.0002, atol=0.00002)
        for solved in (actual, exact):
            columns = (
                (solved[2::2] - solved[1::2]) / (2 * widths[:, None, None])
            ).transpose(1, 0, 2)
            for axis in range(3):
                columns[:, 1 + axis, axis] -= 1
            np.testing.assert_allclose(measured, columns, rtol=0.004, atol=0.025)
        # d(contact delta vx)/d(vx) is half the sticking slope at the kink.
        stick_slope = -0.5 / tangent_mobility
        np.testing.assert_allclose(
            measured[:, 1, 0], [stick_slope, stick_slope / 2, 0], atol=0.002
        )
        # Faster descent raises the friction limit and slows a sliding sphere.
        np.testing.assert_allclose(measured[[0, 2], 3, 0], [0, 1], atol=0.002)


def test_two_support_pullback_replaces_the_shared_contact_derivative_once():
    root = sm.Link(
        joint="free", mass=1, inertia=(0.05,) * 3, linear_damping=0, angular_damping=0
    )
    supports = [
        sm.Link(
            parent=0,
            name=name,
            joint="fixed",
            parent_anchor=sm.Pose(position=(x, 0, 0)),
            mass=0.5,
            inertia=(0.01,) * 3,
            friction=0,
            shape=sm.Sphere(0.05),
        )
        for name, x in (("left", -0.08), ("right", 0.08))
    ]
    model = sm.Model(ground=sm.Ground(friction=0)).add_articulation([root, *supports])
    q = np.array([[0, 0, 0.049, 0, 0, 0, 1]], dtype="f")
    v = np.zeros((1, 6), dtype="f")
    scratch = simulator(model, 17, contact_probe_kernels=True)
    with scratch, simulator(model, 1) as direct:
        probes = ContactProbeBatch(scratch, 1, ["left", "right"])
        scratch.set_state(np.tile(q, (17, 1)), np.tile(v, (17, 1)))
        scratch.step(1)
        # Solving v_z +/- 0.08 * omega_y = -(beta/dt) * gap gives
        # -20 m/s per meter of unilateral displacement and opposite pitch.
        measured = np.asarray(probes.columns())[0]
        np.testing.assert_allclose(
            measured[[0, 4]][:, [2, 4]],
            [[-20, -250], [-20, 250]],
            rtol=0.005,
            atol=0.05,
        )
        direct.set_state(q, v)
        sites = [(name, (0, 0, 0), 0.05) for name in ("left", "right")]
        tape = direct.backward_proxy(
            sites, support_modes=True, contact_response_time=direct.dt
        )
        tape.step(1)
        rec = MLXRecording(tape)
        residual = mx.array(measured[None]) - MLXRecording.support_modes(tape)
        seeds = mx.zeros((1, 6)).at[0, 2].add(1)
        grad = recorded_vjp(
            [*rec.buffers, residual],
            rec.params,
            mx.zeros_like(seeds),
            seeds,
            mx.zeros((1, 2)),
            mx.zeros((1, 2, 3)),
        )
        actual = np.asarray(grad)[:2, 0, 2]
        expected = []
        for component, width in ((0, 0.0001), (1, 0.02)):
            solved = []
            for sign in (-1, 1):
                state = [q.copy(), v.copy()]
                state[component][0, 2] += sign * width
                direct.set_state(*state)
                direct.step(1)
                solved.append(float(direct.joint_qd.numpy()[0, 2]))
            expected.append((solved[1] - solved[0]) / (2 * width))
        np.testing.assert_allclose(actual, expected, rtol=0.003, atol=0.01)
        tape.close()


def test_warm_probe_lanes_recover_from_independent_states_and_cleared_history():
    model = sphere_model()
    q = np.tile(np.array([0, 0, 0.099, 0, 0, 0, 1], dtype="f"), (9, 1))
    v = np.tile(np.array([0.06, 0.02, 0, 0, 0, 0], dtype="f"), (9, 1))
    reference, changed = (
        simulator(model, 9, contact_probe_kernels=True),
        simulator(model, 9, contact_probe_kernels=True),
    )
    with reference, changed:
        probes = [ContactProbeBatch(sim, 1, ["sole"]) for sim in (reference, changed)]
        for sim in (reference, changed):
            sim.set_state(q, v)
        for step in range(12):
            if step:
                displaced = q[1:].copy()
                displaced[:, 2] = 0.2 + 0.01 * step
                changed.set_state(
                    displaced, np.zeros_like(v[1:]), worlds=list(range(1, 9))
                )
            for sim in (reference, changed):
                sim.step(1)
            expected, actual = [
                np.asarray(batch.velocity).view("u4") for batch in probes
            ]
            np.testing.assert_array_equal(actual, expected)
            for name in ("joint_q", "joint_qd"):
                np.testing.assert_array_equal(
                    getattr(reference, name).numpy().view("u4"),
                    getattr(changed, name).numpy().view("u4"),
                )


def test_warm_speed_probes_match_independent_signed_forces_without_resetting_history():
    model = sphere_model()
    options = {"contact_warmstart": True, "friction_anchor_beta": 0.2}
    q = np.array([0, 0, 0.099, 0, 0, 0, 1], dtype="f")
    v = np.array([0.12, -0.03, 0, 0, 0, 0], dtype="f")
    speed = 0.02
    scratch = simulator(model, 9, contact_probe_kernels=True, **options)
    with scratch, simulator(model, 7, **options) as direct:
        probes = ContactProbeBatch(scratch, 1, ["sole"], speed=speed)
        for sim in (scratch, direct):
            sim.set_state(np.tile(q, (sim.worlds, 1)), np.tile(v, (sim.worlds, 1)))
        for _ in range(12):
            direct.step(1)
            scratch.step(1)
            np.testing.assert_array_equal(
                scratch.joint_qd.numpy()[0].view("u4"),
                direct.joint_qd.numpy()[0].view("u4"),
            )
        assert np.any(direct.contact_forces["force"][:, 2] != 0)
        # A signed force at the COM creates the desired increment before PGS.
        # The seven ordinary worlds keep the same friction anchors and impulses.
        force = np.zeros(direct.body_wrench.shape, dtype="f")
        for axis in range(3):
            force[1 + 2 * axis, 0, axis] = -2 * speed / direct.dt
            force[2 + 2 * axis, 0, axis] = 2 * speed / direct.dt
        direct.step(1, body_wrench=force)
        scratch.step(1)
        solved = direct.joint_qd.numpy()
        expected = (solved[2::2] - solved[1::2]) / (2 * speed)
        expected[:, :3] -= np.eye(3, dtype="f")
        np.testing.assert_allclose(
            np.asarray(probes.columns())[0, 1:], expected, rtol=0.003, atol=0.002
        )


def test_unperturbed_oblique_foot_replays_the_ordinary_contact_trajectory_bitwise(
    monkeypatch,
):
    # Choose one solver layout for both world counts to isolate the probe.
    monkeypatch.setenv("STEEL_LAYOUT", "simd")
    colliders = [
        sm.Collider(sm.Sphere(0.05), sm.Pose(position=(x, y, -0.094)), friction=1.0)
        for x in (-0.075, 0.085)
        for y in (-0.034, 0.024)
    ]
    model = sm.Model(ground=sm.Ground(friction=1)).add_articulation(
        [
            sm.Link(
                name="sole",
                joint="free",
                mass=2,
                inertia=(0.08, 0.10, 0.12),
                colliders=colliders,
            )
        ]
    )
    rng = np.random.default_rng(761)
    base = 8
    q = np.zeros((base, 7), dtype="f")
    q[:, :3] = rng.uniform([-1, -1, 0.138], [1, 1, 0.145], size=(base, 3))
    q[:, 3:6] = rng.uniform(-0.07, 0.07, size=(base, 3))
    q[:, 6] = np.sqrt(1 - (q[:, 3:6] ** 2).sum(axis=1))
    v = rng.uniform(-0.8, 0.8, size=(base, 6)).astype("f")
    v[:, 2] = -0.6
    scratch = simulator(model, 9 * base, contact_probe_kernels=True)
    with scratch, simulator(model, base) as ordinary:
        probes = ContactProbeBatch(scratch, base, ["sole"])
        scratch.set_state(np.tile(q, (probes.lanes, 1)), np.tile(v, (probes.lanes, 1)))
        ordinary.set_state(q, v)
        for step in range(8):
            scratch.step(1)
            ordinary.step(1)
            for name in ("joint_q", "joint_qd"):
                np.testing.assert_array_equal(
                    getattr(scratch, name).numpy()[:base].view("u4"),
                    getattr(ordinary, name).numpy().view("u4"),
                    err_msg=f"nominal {name} at substep {step + 1}",
                )


def test_imported_fixed_terrain_and_moving_tree_share_the_nominal_factorization(
    tmp_path,
):
    scene = tmp_path / "support.xml"
    scene.write_text("""<mujoco><worldbody>
      <body name="terrain"><geom type="plane" size="1 1 .01"/></body>
      <body name="sole"><freejoint/><geom type="sphere" size=".1" mass="2"/></body>
    </worldbody></mujoco>""")
    model = sm.load(scene)
    scratch = simulator(model, 9, contact_probe_kernels=True)
    with scratch, simulator(model, 3) as direct:
        batch = ContactProbeBatch(scratch, 1, ["sole"])
        q = np.array([0, 0, 0.099, 0, 0, 0, 1], dtype="f")
        scratch.set_state(np.tile(q, (9, 1)), np.zeros((9, 6), dtype="f"))
        q_ref = np.tile(q, (3, 1))
        q_ref[:, 2] += np.array([0, -0.0001, 0.0001], dtype="f")
        direct.set_state(q_ref, np.zeros((3, 6), dtype="f"))
        scratch.step(1)
        direct.step(1)
        for name in ("joint_q", "joint_qd"):
            np.testing.assert_array_equal(
                getattr(scratch, name).numpy()[0].view("u4"),
                getattr(direct, name).numpy()[0].view("u4"),
            )
        velocity = direct.joint_qd.numpy()
        expected = (velocity[2] - velocity[1]) / 0.0002
        assert expected[2] < -1
        np.testing.assert_allclose(
            np.asarray(batch.columns())[0, 0], expected, rtol=0.002, atol=0.01
        )


def test_contact_columns_predict_unseen_combined_gap_and_velocity_changes():
    model = sphere_model()
    starts = 3
    q = np.tile(np.array([0, 0, 0.099, 0, 0, 0, 1], dtype="f"), (starts, 1))
    q[0, 2] = 0.14
    v = np.zeros((starts, 6), dtype="f")
    v[:, :2] = [[0, 0], [0.005, 0], [0.4, -0.3]]
    axes = np.random.default_rng(271128).normal(size=(24, 4))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    delta = np.concatenate([np.zeros((1, 4)), axes, -axes]) * [
        0.000075,
        0.015,
        0.015,
        0.015,
    ]
    scratch = simulator(model, 9 * starts, contact_probe_kernels=True)
    with scratch, simulator(model, len(delta) * starts) as direct:
        probes = ContactProbeBatch(scratch, starts, ["sole"])
        scratch.set_state(np.tile(q, (9, 1)), np.tile(v, (9, 1)))
        scratch.step(1)
        ref_q = np.tile(q, (len(delta), 1, 1))
        ref_v = np.tile(v, (len(delta), 1, 1))
        ref_q[:, :, 2] += delta[:, 0, None]
        ref_v[:, :, :3] += delta[:, None, 1:]
        direct.set_state(ref_q.reshape(-1, 7), ref_v.reshape(-1, 6))
        direct.step(1)
        measured = direct.joint_qd.numpy().reshape(len(delta), starts, 6)
        np.testing.assert_allclose(
            measured,
            sphere_step(ref_q[:, :, 2] - np.float32(0.1), ref_v),
            rtol=0.0002,
            atol=0.00005,
        )
        predicted = np.einsum("df,bfn->dbn", delta, np.asarray(probes.columns()))
        predicted[:, :, :3] += delta[:, None, 1:]
        errors = predicted[1:] - (measured[1:] - measured[:1])
        linear_rmse = np.sqrt(np.mean(errors[:, :, :3] ** 2, axis=(0, 2)))
        assert (linear_rmse < 0.002).all(), linear_rmse


def test_planted_motor_target_gradient_reaches_the_action_once():
    dt, stiffness, eps = 0.005, 1000.0, 0.00005
    above = sm.Collider(sm.Sphere(0.05), sm.Pose(position=(0, 0, 0.6)), friction=0)
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation(
        [
            sm.Link(
                name="trunk",
                joint="prismatic",
                axis=(0, 0, 1),
                mass=9,
                inertia=(0.02,) * 3,
                colliders=[above],
            ),
            sm.Link(
                name="foot",
                parent=0,
                joint="prismatic",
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
    options = {"contact_regularization": 0.0, "friction_anchor_beta": 0.0}
    q, v, u = [np.array(x, dtype="f") for x in ([0, 0.099], [-0.3, -0.7], [0, 0.095])]
    scratch = simulator(model, 17, contact_probe_kernels=True, **options)
    with (
        scratch,
        simulator(model, 1, **options) as nominal,
        simulator(model, 2, **options) as signed,
    ):
        probes = ContactProbeBatch(scratch, 1, ["foot", "trunk"])
        scratch.set_state(np.tile(q, (17, 1)), np.tile(v, (17, 1)))
        scratch.step(1, target_pos=np.tile(u, (17, 1)))
        nominal.set_state(q, v)
        tape = nominal.backward_proxy(
            [("foot", (0, 0, 0), 0.1), ("trunk", (0, 0, 0.6), 0.05)],
            support_modes=True,
            contact_response_time=dt,
        )
        tape.step(1, target_pos=u)
        rec = MLXRecording(tape)
        residual = probes.correction(tape)
        predicted = []
        for output in np.eye(2, dtype="f"):
            g = rec.backward(
                mx.zeros((1, 2)),
                mx.array(output[None]),
                mx.zeros((1, 2)),
                mx.zeros((1, 2, 3)),
                support_difference=residual,
            )
            predicted.append(float(g[2, 0, 1].item()))
        tape.close()
        targets = np.tile(u, (2, 1))
        targets[:, 1] += [-eps, eps]
        signed.set_state(np.tile(q, (2, 1)), np.tile(v, (2, 1)))
        signed.step(1, target_pos=targets)
        velocity = signed.joint_qd.numpy()
        measured = (velocity[1] - velocity[0]) / (targets[1, 1] - targets[0, 1])

    # Each PGS sweep applies one motor impulse, then enforces the planted foot.
    inv_mass = np.linalg.inv([[10.0, 1.0], [1.0, 1.0]])
    motor, normal = np.array([0.0, 1.0]), np.ones(2)
    motor_diag = motor @ inv_mass @ motor + 1 / (dt**2 * stiffness)
    normal_diag, coupling = normal @ inv_mass @ normal, normal @ inv_mass @ motor
    ratio = coupling**2 / (normal_diag * motor_diag)
    first = inv_mass @ (motor - normal * coupling / normal_diag) / (dt * motor_diag)
    exact = first * (1 - ratio**12) / (1 - ratio)
    np.testing.assert_allclose(measured, exact, rtol=0.003, atol=0.002)
    np.testing.assert_allclose(predicted, exact, rtol=0.003, atol=0.002)


def test_support_correction_uses_the_pose_integrators_rotating_cotangent():
    """A pose loss and its equivalent solved-velocity seed must give the same FD correction."""
    model = sm.Model(ground=sm.Ground(friction=0)).add_articulation(
        [
            sm.Link(
                joint="free",
                mass=1,
                inertia=(0.05,) * 3,
                linear_damping=0,
                angular_damping=0,
            ),
            *[
                sm.Link(
                    parent=0,
                    name=name,
                    joint="fixed",
                    parent_anchor=sm.Pose(position=(x, 0, 0)),
                    mass=0.5,
                    inertia=(0.01,) * 3,
                    friction=0,
                    shape=sm.Sphere(0.05),
                )
                for name, x in (("left", -0.08), ("right", 0.08))
            ],
        ]
    )
    sites = [(name, (0, 0, 0), 0.05) for name in ("left", "right")]
    q = np.array([[0, 0, 0.049, 0, 0, 0, 1]], dtype="f")
    v = np.array([[0, 0, 0, 0, 0, 18]], dtype="f")
    with (
        simulator(model, 1) as nominal,
        simulator(model, 17, contact_probe_kernels=True) as scratch,
    ):
        probes = ContactProbeBatch(scratch, 1, ["left", "right"])
        nominal.set_state(q, v)
        scratch.set_state(np.tile(q, (17, 1)), np.tile(v, (17, 1)))
        tape = nominal.backward_proxy(
            sites, support_modes=True, contact_response_time=nominal.dt
        )
        tape.step(1)
        scratch.step(1)
        recording = MLXRecording(tape)
        correction = probes.correction(tape)
        omega = nominal.joint_qd.numpy()[0, 3:].astype(float)

        # World-frame tangent of the normalized quaternion increment at the recorded angular velocity.
        def increment(rate):
            quaternion = np.r_[rate * nominal.dt / 2, 1.0]
            return quaternion / np.linalg.norm(quaternion)

        seed = np.array([1.0, 0.2, -0.3])
        eps = 1e-4
        omega_seed = []
        for axis in np.eye(3):
            plus = increment(omega + eps * axis)
            minus = increment(omega - eps * axis)
            relative_xyz = (
                minus[3] * plus[:3]
                - plus[3] * minus[:3]
                - np.cross(plus[:3], minus[:3])
            )
            omega_seed.append(seed @ relative_xyz / eps)
        zero = mx.zeros((1, 6))

        def change(pose_seed, velocity_seed):
            inputs = (pose_seed, velocity_seed, mx.zeros((1, 2)), mx.zeros((1, 2, 3)))
            return np.asarray(
                recording.backward(*inputs, support_difference=correction)
                - recording.backward(*inputs)
            )

        from_pose = change(mx.array(np.r_[np.zeros(3), seed][None].astype("f")), zero)
        from_velocity = change(
            zero, mx.array(np.r_[np.zeros(3), omega_seed][None].astype("f"))
        )
        assert np.max(np.abs(from_pose)) > 1e-3
        np.testing.assert_allclose(from_pose, from_velocity, atol=2e-6, rtol=1e-4)
        tape.close()


def test_probe_configuration_rejects_incompatible_layouts_and_widths():
    from steel_metal.errors import SteelError

    model = sphere_model()
    with simulator(model, 9, contact_probe_kernels=True) as scratch:
        with pytest.raises(ValueError, match="world count"):
            ContactProbeBatch(scratch, 2, ["sole"])
        with pytest.raises(ValueError, match="distinct"):
            ContactProbeBatch(scratch, 1, ["sole", "sole"])
        with pytest.raises(SteelError, match="widths"):
            ContactProbeBatch(scratch, 1, ["sole"], gap=0.0)
    with simulator(model, 9) as ordinary, pytest.raises(SteelError, match="probe library"):
        ContactProbeBatch(ordinary, 1, ["sole"])


def test_grouped_differences_match_separate_steps_and_own_their_output():
    model = sphere_model()
    worlds, steps = 3, 4
    q = np.tile([0, 0, 0.1, 0, 0, 0, 1], (worlds, 1)).astype("f")
    q[:, 2] += [-0.0005, 0.00005, 0.002]
    v = np.zeros((worlds, 6), dtype="f")
    v[:, :3] = [[0.03, -0.1, 0], [0.08, 0.2, -0.13], [0, 0, -0.3]]
    with (
        simulator(model, worlds * 9, contact_probe_kernels=True) as grouped,
        simulator(model, worlds * 9, contact_probe_kernels=True) as separate,
    ):
        group = ContactProbeBatch(grouped, worlds, ["sole"])
        grouped.set_contact_refresh_substeps(4)
        single = ContactProbeBatch(separate, worlds, ["sole"])
        for sim in [grouped, separate]:
            sim.set_state(np.tile(q, (9, 1)), np.tile(v, (9, 1)))
        saved = []
        for force in (1, -2):
            torque = np.zeros((9 * worlds, 6), dtype="f")
            torque[:, 0] = force
            columns = group.record(steps, joint_torque=torque)
            expected = []
            for substep in range(steps):
                separate.step(1, joint_torque=torque if substep == 0 else None)
                expected.append(np.array(single.columns()))
            saved.append((columns, np.stack(expected)))
            for name in ("joint_q", "joint_qd"):
                np.testing.assert_array_equal(
                    getattr(grouped, name).numpy().view("u4"),
                    getattr(separate, name).numpy().view("u4"),
                )
        for columns, expected in saved:
            np.testing.assert_array_equal(np.asarray(columns).view("u4"), expected.view("u4"))
        with pytest.raises(ValueError, match="positive"):
            group.record(0)


def test_sharing_bounded_drive_rows_preserves_all_perturbation_lanes(monkeypatch):
    model = sm.Model(ground=sm.Ground(friction=0.8)).add_articulation(
        [
            sm.Link(joint="free", mass=5, inertia=(0.2,) * 3, name="trunk"),
            sm.Link(
                parent=0,
                joint="prismatic",
                axis=(0, 0, 1),
                mass=1,
                inertia=(0.05,) * 3,
                name="sole",
                shape=sm.Sphere(0.1),
                stiffness=2000,
                damping=2,
                effort_limit=15,
            ),
        ]
    )
    worlds = 3
    q = np.zeros((worlds, 8), dtype="f")
    q[:, 6] = 1
    q[:, 2] = [0.099, 0.102, 0.25]
    v = np.zeros((worlds, 7), dtype="f")
    v[:, 0] = [0.05, 0.1, 0.2]
    v[:, 2] = [0, -0.5, -1]
    monkeypatch.setenv("STEEL_FD_SHARED_DRIVES", "0")
    regular = simulator(model, 9 * worlds, contact_probe_kernels=True)
    monkeypatch.setenv("STEEL_FD_SHARED_DRIVES", "1")
    with regular, simulator(model, 9 * worlds, contact_probe_kernels=True) as shared:
        probes = [ContactProbeBatch(sim, worlds, ["sole"]) for sim in (regular, shared)]
        for sim in (regular, shared):
            sim.set_state(np.tile(q, (9, 1)), np.tile(v, (9, 1)))
        for target in (0.0, 0.2, -0.1):
            control = np.tile(np.zeros((worlds, 7), dtype="f"), (9, 1))
            control[:, 6] = target
            outputs = [p.record(4, target_pos=control) for p in probes]
            np.testing.assert_array_equal(
                np.asarray(outputs[0]).view("u4"), np.asarray(outputs[1]).view("u4")
            )
            for field in ("joint_q", "joint_qd"):
                np.testing.assert_array_equal(
                    getattr(regular, field).numpy().view("u4"),
                    getattr(shared, field).numpy().view("u4"),
                )
