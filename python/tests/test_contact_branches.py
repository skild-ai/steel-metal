"""Hard-Steel checks for local contact derivatives and persistent friction history."""

import ctypes

import numpy as np
import pytest
import steel_metal as sm

DT = 0.005


def simulator(model, worlds, **options):
    return sm.Sim(
        model,
        worlds,
        dt=DT,
        substeps=1,
        iterations=64,
        preset="newton",
        solve_mode="serial",
        contacts="pipeline",
        observables="contact_f",
        **options,
    )


def rail_foot(colliders):
    return sm.Model(ground=sm.Ground(friction=1)).add_articulation(
        [
            sm.Link(joint="prismatic", axis=(1, 0, 0), mass=1),
            sm.Link(
                parent=0,
                joint="prismatic",
                axis=(0, 0, 1),
                mass=2,
                name="foot",
                colliders=colliders,
                friction=1,
                restitution=0,
            ),
        ]
    )


def test_impulse_seed_bypasses_state_projection_and_matches_signed_impulses():
    mx = pytest.importorskip("mlx.core")
    from steel_metal.proxy_mlx import MLXRecording

    mass, radius = 2.0, 0.1
    model = sm.Model(ground=sm.Ground(friction=0)).add_articulation(
        [
            sm.Link(
                name="foot",
                joint="prismatic",
                axis=(0, 0, 1),
                mass=mass,
                shape=sm.Sphere(radius),
                friction=0,
                restitution=0,
            ),
        ]
    )
    eps = 0.005
    with simulator(model, 3) as sim:
        sim.set_state(
            np.full((3, 1), 0.099, "f"), np.array([[-1], [-1 + eps], [-1 - eps]], "f")
        )
        tape = sim.backward_proxy([("foot", (0, 0, 0), radius)], contact_rows=True)
        tape.step(1)
        seed = np.zeros((3, 1), "f")
        impulses = tape.normal_impulses[:, 0]
        signed = (impulses[1] - impulses[2]) / (2 * eps)
        inputs = tape.backward(seed, seed, grad_normal_impulse=seed + 1)
        native = inputs["qd"][0, 0]
        # This impulse readout uses its own positional recovery coefficient.
        # An outgoing-state projection here would add the opposite bias.
        np.testing.assert_allclose(
            inputs["q_tangent"][0, 0], -0.25 * mass / DT, rtol=0.001
        )
        np.testing.assert_allclose([native, signed], -mass, atol=0.002)
        recording = MLXRecording(tape)
        v = mx.zeros((3, 1))
        impulse = mx.broadcast_to(mx.array([0.0, 0.0, 1.0]), (3, 1, 3))
        vector = recording.backward(v, v, v, impulse)
        np.testing.assert_allclose(np.asarray(vector[1, 0, 0]), signed, atol=0.002)
        correction = np.zeros((3, 1, 3, 4), "f")
        correction[:, 0, 2, 2] = 0.375
        corrected = recording.backward(
            v, v, v, impulse, contact_delta=mx.array(correction)
        )
        np.testing.assert_allclose(
            np.asarray(corrected[1] - vector[1]), 0.375, atol=1e-6
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_soft_redundant_normals_preserve_sticking_friction(reverse):
    mx = pytest.importorskip("mlx.core")
    from steel_metal.proxy_mlx import MLXRecording

    sites = [
        sm.Collider(sm.Sphere(0.1), sm.Pose(position=(x, 0, 0)), friction=1)
        for x in (-0.16, 0.03, 0.19)
    ]
    # Forward regularization shares a positive load among all three parallel
    # rows. The tape must also represent the independent sticking direction.
    with simulator(
        rail_foot(sites[::-1] if reverse else sites),
        2,
        contact_regularization=1,
        friction_anchor_beta=0,
    ) as sim:
        q = np.tile([0, 0.099], (2, 1)).astype("f")
        v = np.array([[0.002, -0.6], [-0.002, -0.6]], "f")
        sim.set_state(q, v)
        tape = sim.backward_proxy(contact_geometry=True, contact_response_time=DT)
        tape.step(1)
        rec = MLXRecording(tape)
        counts = np.asarray(rec.buffers[7])[:, 0, 0]
        np.testing.assert_array_equal(counts, 4)
        zeros = np.zeros_like(v)
        for axis, expected in [(0, 0), (1, 4 / 13)]:
            seed = np.zeros_like(v)
            seed[:, axis] = 1
            native = tape.backward(zeros, seed)["qd"]
            mlx = rec.backward(
                mx.array(zeros), mx.array(seed), mx.zeros((2, 0)), mx.zeros((2, 0, 3))
            )
            # Each normal has alpha / mobility = 1 + 1/3. Three in parallel give 4/13.
            np.testing.assert_allclose(native[:, axis], expected, atol=2e-5)
            np.testing.assert_allclose(np.asarray(mlx[1]), native, atol=2e-6)


@pytest.mark.parametrize("beta", [0.0, 0.2])
@pytest.mark.parametrize("tau", [0.0, DT])
def test_loaded_anchor_with_identical_history(beta, tau):
    model = rail_foot([sm.Collider(sm.Box((0.12, 0.08, 0.1)), friction=1)])
    offsets = np.array([0, 0.00005, -0.00005, 0.000025, -0.000025], "f")
    with simulator(model, len(offsets), friction_anchor_beta=beta) as sim:
        sim.set_state(
            np.tile([0, 0.09995], (len(offsets), 1)), np.zeros((len(offsets), 2))
        )
        tape = sim.backward_proxy(contact_geometry=True, contact_response_time=tau)
        seed = np.zeros((len(offsets), 2), "f")
        seed[:, 0] = 1
        tape.step(1)
        fresh = tape.backward(0 * seed, seed)
        np.testing.assert_allclose(fresh["q_tangent"][:, 0], 0, atol=1e-5)
        # All replicas just established the same history at the same native pose.
        # set_state clears anchors. At this synchronized test boundary perturb only
        # the current rail coordinate, preserving the old anchor and its two poses.
        q = np.ctypeslib.as_array(
            (ctypes.c_float * seed.size).from_address(sim.joint_q.address)
        )
        q.reshape(seed.shape)[:, 0] += offsets
        tape.step(1)
        grad = tape.backward(0 * seed, seed)
        vx = sim.joint_qd.numpy()[:, 0]
        measured = (vx[1::2] - vx[2::2]) / (2 * offsets[1::2])
        np.testing.assert_allclose(measured, -beta / DT, rtol=0.012, atol=0.04)
        np.testing.assert_allclose(
            grad["q_tangent"][0, 0], measured, rtol=0.012, atol=0.04
        )
        np.testing.assert_allclose(grad["qd"][0, 0], 0, atol=1e-5)


@pytest.mark.parametrize(
    ("shape", "same_tree"),
    [
        (sm.Box((0.07, 0.09, 0.06)), False),
        (sm.Capsule(0.07, 0.09), False),
        (sm.Cylinder(0.07, 0.09), False),
        (sm.Cone(0.07, 0.09), False),
        (sm.Ellipsoid((0.07, 0.09, 0.06)), False),
        (
            sm.ConvexHull(
                [
                    (x, y, z)
                    for x in (-0.07, 0.04)
                    for y in (-0.04, 0.05)
                    for z in (-0.06, 0.07)
                ]
            ),
            False,
        ),
        (sm.Box((0.07, 0.09, 0.06)), True),
    ],
    ids=[
        "box-face",
        "capsule-side",
        "cylinder-side",
        "cone-rim",
        "ellipsoid-side",
        "convex-hull-face",
        "sibling-boxes",
    ],
)
def test_two_moving_shapes_on_oblique_rails(shape, same_tree):
    # Both endpoints move and the contact normal is horizontal, away from any ground.
    # Rotating the whole scene also exercises collider and joint coordinate frames.
    angle = 0.47
    rot = (0, 0, np.sin(angle / 2), np.cos(angle / 2))
    direction = np.array([np.cos(angle), np.sin(angle), 0])
    model = sm.Model(gravity=(0, 0, 0))
    moving_links = []
    for m, s, distance in [
        (2.0, sm.Box((0.12, 0.16, 0.17)), 0.0),
        (3.0, shape, 0.12 + 0.07 - 0.0008),
    ]:
        moving_links.append(
            sm.Link(
                joint="prismatic",
                parent=0 if same_tree else -1,
                axis=(1, 0, 0),
                mass=m,
                parent_anchor=sm.Pose(
                    position=tuple(distance * direction), rotation=rot
                ),
                shape=s,
                friction=0,
                restitution=0,
            )
        )
    if same_tree:
        model.add_articulation([sm.Link(joint="fixed"), *moving_links])
    else:
        for link in moving_links:
            model.add_articulation([link])
    widths = np.array([0, 0.00012, -0.00012, 0.00006, -0.00006], "f")
    with simulator(model, len(widths), friction_anchor_beta=0) as sim:
        for perturb_pose in (False, True):
            q = np.zeros((len(widths), 2), "f")
            v = np.tile([0.7, -0.1], (len(widths), 1)).astype("f")
            (q if perturb_pose else v)[:, 0] += widths * (1 if perturb_pose else 32)
            sim.set_state(q, v)
            sim.step(1)
            hard = sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy()
            sim.set_state(q, v)
            tape = sim.backward_proxy(contact_geometry=True)
            tape.step(1)
            for actual, expected in zip((sim.joint_q, sim.joint_qd), hard, strict=True):
                np.testing.assert_array_equal(
                    actual.numpy().view("u4"), expected.view("u4")
                )
            seed = np.zeros_like(q)
            seed[:, 1] = 1
            g = tape.backward(0 * seed, seed)
            out = sim.joint_qd.numpy()[:, 1]
            assert out[0] > 0.1
            measured = (out[1::2] - out[2::2]) / (
                2 * widths[1::2] * (1 if perturb_pose else 32)
            )
            expected = (0.2 / DT if perturb_pose else 1) * 2 / 5
            np.testing.assert_allclose(measured, expected, rtol=0.018, atol=0.002)
            predicted = g["q_tangent" if perturb_pose else "qd"][0, 0]
            np.testing.assert_allclose(predicted, measured, rtol=0.018, atol=0.002)
            tape.close()


def test_centered_sphere_on_inclined_box_has_no_orientation_stiffness():
    # Changing the orientation of a homogeneous sphere leaves both its center
    # and its supporting point on the broad planar face unchanged.
    angle = 0.58
    normal = np.array([np.sin(angle), 0, np.cos(angle)])
    rotation = (0, np.sin(angle / 2), 0, np.cos(angle / 2))
    model = sm.Model(gravity=(0, 0, 0))
    model.add_articulation(
        [
            sm.Link(
                joint="fixed",
                parent_anchor=sm.Pose(position=tuple(-0.1 * normal), rotation=rotation),
                shape=sm.Box((1, 1, 0.1)),
                friction=0,
                restitution=0,
            )
        ]
    )
    model.add_articulation(
        [
            sm.Link(
                joint="free",
                shape=sm.Sphere(0.1),
                mass=2,
                inertia=(0.008,) * 3,
                friction=0,
                restitution=0,
                angular_damping=0,
            )
        ]
    )
    angles = np.array([0, -0.004, 0.004, -0.002, 0.002], dtype="f")
    with simulator(model, len(angles)) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, :3] = 0.1 * normal
        q[:, 4], q[:, 6] = np.sin(angles / 2), np.cos(angles / 2)
        v = np.zeros((len(q), 6), dtype="f")
        v[:, :3] = -normal
        sim.set_state(q, v)
        tape = sim.backward_proxy(contact_geometry=True)
        tape.step(1)
        velocity = sim.joint_qd.numpy()
        assert np.max(np.abs(velocity[:, :3] @ normal)) < 0.001
        measured = (velocity[2::2, 4] - velocity[1::2, 4]) / (
            angles[2::2] - angles[1::2]
        )
        seed = np.zeros_like(v)
        seed[:, 4] = 1
        gradient = tape.backward(0 * v, seed)["q_tangent"][0, 4]
        np.testing.assert_allclose(measured, 0, atol=0.002)
        np.testing.assert_allclose(gradient, measured, atol=0.002)


@pytest.mark.parametrize(
    ("gap", "expected_v", "expected_q"),
    [(-0.001, 1 / 3, -(0.2 / DT) * 2 / 3), (0.001, 0, -1 / DT)],
)
def test_normal_regularization_applies_only_to_non_hard_targets(
    gap, expected_v, expected_q
):
    foot = sm.Link(
        joint="prismatic",
        axis=(0, 0, 1),
        mass=2,
        shape=sm.Sphere(0.1),
        friction=0,
        restitution=0,
    )
    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground(friction=0)).add_articulation(
        [foot]
    )
    q = np.full((5, 1), 0.1 + gap, dtype="f")
    v = np.full_like(q, -1)
    q[1, 0] += 0.0001
    q[2, 0] -= 0.0001
    v[3, 0] += 0.01
    v[4, 0] -= 0.01
    with simulator(model, 5, contact_regularization=0.5) as sim:
        sim.set_state(q, v)
        tape = sim.backward_proxy(contact_geometry=True)
        tape.step(1)
        hard = sim.joint_qd.numpy()[:, 0]
        signed_q = (hard[1] - hard[2]) / (q[1, 0] - q[2, 0])
        signed_v = (hard[3] - hard[4]) / (v[3, 0] - v[4, 0])
        g = tape.backward(np.zeros_like(q), np.ones_like(v))
        for predicted, signed, expected in [
            (g["qd"][0, 0], signed_v, expected_v),
            (g["q_tangent"][0, 0], signed_q, expected_q),
        ]:
            np.testing.assert_allclose(
                [predicted, signed], expected, rtol=0.0005, atol=0.001
            )


@pytest.mark.parametrize(("tangent_speed", "sliding"), [(0.03, False), (2.0, True)])
def test_box_patch_transfers_tangential_momentum_between_moving_trees(
    tangent_speed, sliding
):
    # The two normal effective masses are 2 and 3. The tangent effective
    # masses are 1 and 1.5 because only the terminal sliders move in y.
    model = sm.Model(gravity=(0, 0, 0))
    for x, mass in [(0.0, 1.0), (0.1992, 1.5)]:
        model.add_articulation(
            [
                sm.Link(
                    joint="prismatic",
                    axis=(1, 0, 0),
                    mass=mass,
                    parent_anchor=sm.Pose(position=(x, 0, 0)),
                ),
                sm.Link(
                    parent=0,
                    joint="prismatic",
                    axis=(0, 1, 0),
                    mass=mass,
                    shape=sm.Box((0.1, 0.08, 0.12)),
                    friction=0.5,
                    restitution=0,
                ),
            ]
        )
    widths = np.array([0, -0.006, 0.006, -0.003, 0.003], dtype="f")
    q = np.zeros((len(widths), 4), dtype="f")
    v0 = np.array([0.8, tangent_speed, -0.2, 0], dtype="f")
    with simulator(model, len(q), friction_anchor_beta=0.2) as sim:
        tape = sim.backward_proxy(contact_geometry=True)
        for axis, expected in enumerate((0.4, 0.0) if sliding else (0.0, 0.4)):
            v = np.tile(v0, (len(q), 1))
            v[:, axis] += widths
            sim.set_state(q, v)
            tape.step(1)
            got = sim.joint_qd.numpy()
            # With no external forces each rail direction conserves momentum.
            np.testing.assert_allclose(
                2 * got[:, 0] + 3 * got[:, 2], 2 * v[:, 0] + 3 * v[:, 2], atol=3e-5
            )
            np.testing.assert_allclose(
                got[:, 1] + 1.5 * got[:, 3], v[:, 1] + 1.5 * v[:, 3], atol=3e-5
            )
            assert got[0, 3] > 0.01
            signed = (got[2::2, 3] - got[1::2, 3]) / (widths[2::2] - widths[1::2])
            seed = np.zeros_like(v)
            seed[:, 3] = 1
            predicted = tape.backward(0 * seed, seed)["qd"][0, axis]
            np.testing.assert_allclose(signed, expected, atol=0.001)
            np.testing.assert_allclose(predicted, signed, atol=0.001)


def test_single_row_budget_single_world_mlx_tape():
    mx = pytest.importorskip("mlx.core")
    from steel_metal.proxy_mlx import MLXRecording

    model = sm.Model(gravity=(0, 0, 0), ground=sm.Ground()).add_articulation(
        [sm.Link(joint="prismatic", mass=2, shape=sm.Sphere(0.1))]
    )
    with simulator(model, 1, max_rows_per_world=1) as sim:
        sim.set_state([[1]], [[0]])
        tape = sim.backward_proxy(contact_geometry=True)
        tape.step(1)
        rec = MLXRecording(tape)
        assert rec.buffers[7].shape == (1, 3, 2)
        seed = mx.ones((1, 1))
        vjp = rec.backward(0 * seed, seed, mx.zeros((1, 0)), mx.zeros((1, 0, 3)))
        np.testing.assert_allclose(
            np.asarray(vjp)[[1, 4], 0, 0], [1, DT / 2], atol=1e-6
        )
