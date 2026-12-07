# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Hard parity, contact laws, friction lineage and batched recording."""

from functools import partial
import warnings

import numpy as np
import pytest
import steel_metal as sm

from backward_fixtures import (
    DT, assert_state, basis, mlx_vjp, rail_foot, record, scene, serial, signed, sphere, state,
    writable_coordinates,
)


serial = partial(serial, contacts="pipeline")


@pytest.mark.parametrize("extra,worlds,energy", [(0, 2, 1e-5), (29, 24, 1e-5), (0, 2, 1e-3)])
def test_normal_barrier_matches_scalar_root(extra, worlds, energy):
    model = sphere()
    for i in range(extra):
        model.add_articulation([sm.Link(name=f"rotor_{i}", joint="revolute")])
    with serial(model, worlds) as sim:
        q, v = state(sim)
        q[:, 2] = np.resize([.099, .101], worlds)
        v[:, 2] = np.resize([-1, -.2], worlds)
        sim.set_state(q, v)
        start = sim.snapshot()
        sim.step(1)
        expected = state(sim)
        sim.restore(start)
        tape = sim.backward_tape(contact_barrier_energy=energy)
        tape.step(1)
        assert_state(sim, expected)
        seed = basis(v, 2)
        grad = tape.backward(0 * seed, seed)
        # Differentiate lambda * (bias + mobility * lambda) = energy.
        gap = q[:, 2].astype(float) - np.float32(.1)
        width = DT * np.sqrt(.5 * energy)
        soft = width * (np.logaddexp(0, gap / width) - np.log(2))
        bias = v[:, 2] + (.2 * gap + .8 * soft) / DT
        rate = .5 * (1 + bias / np.sqrt(bias**2 + 2 * energy))
        slope = (.2 + .8 / (1 + np.exp(-gap / width))) / DT
        np.testing.assert_allclose(grad["qd"][:, 2], rate, atol=3e-6)
        np.testing.assert_allclose(grad["q_tangent"][:, 2], (rate - 1) * slope, atol=.002)
        with pytest.raises(sm.UnsupportedModelError, match="positive contact barrier energy"):
            sim.backward_tape(contact_barrier_energy=0)


@pytest.mark.parametrize("gap,rate,position", [
    (-.001, 1 / 3, -(.2 / DT) * 2 / 3), (.001, 0, -1 / DT),
])
def test_regularization_respects_hard_normal_targets(gap, rate, position):
    foot = sm.Link(joint="prismatic", axis=(0, 0, 1), mass=2, shape=sm.Sphere(.1), friction=0)
    q = np.full((5, 1), .1 + gap, "f")
    v = np.full_like(q, -1)
    q[1:3, 0] += [1e-4, -1e-4]
    v[3:5, 0] += [.01, -.01]
    with serial(scene(foot, ground=sm.Ground(friction=0)), 5, contact_regularization=.5) as sim:
        sim.set_state(q, v)
        tape = record(sim)
        output = state(sim)[1][:, 0]
        grad = tape.backward(np.zeros_like(v), np.ones_like(v))
        for field, pair, width, expected in [("q_tangent", (1, 2), 1e-4, position),
                                               ("qd", (3, 4), .01, rate)]:
            plus, minus = pair
            slope = (output[plus] - output[minus]) / (2 * width)
            np.testing.assert_allclose([grad[field][0, 0], slope], expected, rtol=5e-4, atol=.001)


def test_box_edge_near_misses_use_scene_geometry():
    from steel_metal.backward_mlx import MLXRecording

    model = rail_foot([sm.Collider(sm.Sphere(.02), friction=.8)], ground=None)
    model.add_articulation([sm.Link(joint="fixed", shape=sm.Box((.5, .3, .1)),
                                    parent_anchor=sm.Pose((0, 0, -.1)), friction=.8)])
    q = np.array([[.518, .014], [-.518, .014], [.58, .014]], "f")
    v = np.array([[-.8, -.7], [.8, -.7], [-.8, -.7]], "f")
    with serial(model, 3) as sim:
        sim.set_state(q, v)
        tape = record(sim)
        np.testing.assert_array_equal(np.asarray(MLXRecording(tape).buffers[7])[:, 0, 0], [3, 3, 0])
        seed = basis(v, 1)
        slopes = tape.backward(0 * seed, seed)["q_tangent"][:, 0]
        assert slopes[0] < -1 and slopes[1] > 1
        np.testing.assert_allclose(slopes, [slopes[0], -slopes[0], 0], rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("shape,sibling", [
    (sm.Box((.07, .09, .06)), False), (sm.Capsule(.07, .09), False),
    (sm.Cylinder(.07, .09), False), (sm.Cone(.07, .09), False),
    (sm.Ellipsoid((.07, .09, .06)), False),
    (sm.ConvexHull([(x, y, z) for x in (-.07, .04) for y in (-.04, .05) for z in (-.06, .07)]), False),
    (sm.Box((.07, .09, .06)), True),
], ids=["box", "capsule", "cylinder", "cone", "ellipsoid", "hull", "siblings"])
def test_two_moving_endpoints_on_oblique_rails(shape, sibling):
    angle = .47
    axis = np.array([np.cos(angle), np.sin(angle), 0])
    rot = (0, 0, np.sin(angle / 2), np.cos(angle / 2))
    links = [
        sm.Link(joint="prismatic", parent=0 if sibling else -1, axis=(1, 0, 0), mass=mass,
                parent_anchor=sm.Pose(tuple(offset * axis), rotation=rot), shape=collider, friction=0)
        for mass, offset, collider in [(2, 0, sm.Box((.12, .16, .17))), (3, .1892, shape)]
    ]
    model = sm.Model(gravity=(0, 0, 0))
    for tree in [[sm.Link(joint="fixed"), *links]] if sibling else [[link] for link in links]:
        model.add_articulation(tree)
    with serial(model, 3, friction_anchor_beta=0) as sim:
        for field, width, expected in [("q_tangent", .00012, .4 * .2 / DT), ("qd", .00384, .4)]:
            q = np.zeros((3, 2), "f")
            v = np.tile([.7, -.1], (3, 1)).astype("f")
            (q if field == "q_tangent" else v)[:, 0] += [0, width, -width]
            sim.set_state(q, v)
            tape = record(sim)
            seed = basis(v, 1)
            rate = state(sim)[1][:, 1]
            assert rate[0] > .1
            np.testing.assert_allclose([signed(rate, width)[0], tape.backward(0 * seed, seed)[field][0, 0]],
                                       expected, rtol=.018, atol=.002)


@pytest.mark.parametrize("mode", ["roll", "spin", "articulated_spin"])
@pytest.mark.parametrize("rate", [.006, 2., -2.])
def test_angular_friction_against_hard_signed_slopes(mode, rate):
    angular = {"roll": dict(rolling_friction=.03), "spin": dict(torsional_friction=.03),
               "articulated_spin": dict(min_torsional_patch_radius=.06)}[mode]
    root = dict(joint="free", mass=1, inertia=(.5,) * 3, angular_damping=0)
    surface = dict(shape=sm.Sphere(.1), friction=.5, restitution=0, **angular)
    links = ([sm.Link(**root), sm.Link(joint="fixed", parent=0, **surface)]
             if mode == "articulated_spin" else [sm.Link(**root, **surface)])
    axis = 4 if mode == "roll" else 5
    width = .001
    v = np.zeros((7, 6), "f")
    v[:, 2], v[:, axis] = -.8, rate
    if mode == "roll":
        v[:, 0], v[:, 3] = .1 * rate, -.7 if abs(rate) > 1 else 0
    if mode == "articulated_spin" and abs(rate) > 1:
        v[:, 0] = .08
    directions = np.eye(6, dtype="f")[[2, axis, 0 if mode != "roll" else 3]]
    v[1::2] += width * directions
    v[2::2] -= width * directions
    with serial(scene(*links, ground=sm.Ground(friction=.5)), 7, dt=.01, iterations=32) as sim:
        sim.set_state(np.tile([0, 0, .1, 0, 0, 0, 1], (7, 1)).astype("f"), v)
        tape = record(sim)
        seed = basis(v, axis)
        rate_out = state(sim)[1][:, axis]
        slopes = signed(rate_out, width)
        np.testing.assert_allclose(directions @ tape.backward(0 * seed, seed)["qd"][0],
                                   slopes, rtol=.008, atol=.002)
        if abs(rate) < 1:
            np.testing.assert_allclose(rate_out[0], 0, atol=2e-4)
        else:
            assert abs(rate - rate_out[0]) > .01 and abs(slopes[0]) > .01
            if mode == "articulated_spin":
                assert abs(slopes[-1]) > .01


@pytest.mark.parametrize("steps", [2, 4])
def test_anchor_translation_before_and_after_birth(steps):
    from steel_metal.backward_mlx import MLXRecording

    q = np.tile([0, .09995], (5, 1)).astype("f")
    v = np.zeros_like(q)
    seed = basis(v, 0)
    widths = np.array([5e-5, 2.5e-5], "f")
    offsets = [0, widths[0], -widths[0], widths[1], -widths[1]]
    model = rail_foot([sm.Collider(sm.Box((.12, .08, .1)), friction=1)])
    with serial(model, 5, friction_anchor_beta=.2) as sim:
        q[:, 0] = offsets
        sim.set_state(q, v)
        tape = record(sim, steps)
        np.testing.assert_allclose(signed(state(sim)[1][:, 0], widths), 0, atol=.001)
        np.testing.assert_allclose(tape.backward(v, seed)["q_tangent"][:, 0], 0, atol=3e-4)
        mx = pytest.importorskip("mlx.core")
        records = [MLXRecording(t) for t in tape.substeps]
        grad = MLXRecording.backward_sequence(records, mx.array(v), mx.array(seed))
        np.testing.assert_allclose(np.asarray(grad[0][0])[:, 0], 0, atol=3e-4)

        q[:, 0] = 0
        sim.set_state(q, v)
        tape = sim.backward_tape()
        tape.step()
        writable_coordinates(sim)[:, 0] += offsets
        tape.step(steps - 1)
        measured = signed(state(sim)[1][:, 0], widths)
        np.testing.assert_allclose(measured, -40 * .8 ** (steps - 2), rtol=.015)
        np.testing.assert_allclose(tape.backward(v, seed)["q_tangent"][0, 0], measured, rtol=.075)
        sim.reset_history([True, False, False, False, False])
        tape.step(1)
        slopes = tape.backward(v, seed)["q_tangent"][:, 0]
        np.testing.assert_allclose(slopes[[0, 1]], [0, -40], atol=.45)


@pytest.mark.parametrize("edit", [None, "state", "material"])
def test_deferred_recording_prefetch_parity_and_invalidation(edit):
    from steel_metal.backward_mlx import MLXRecording

    shape = sm.Box((.12, .08, .1))
    q = np.array([[0, .09995], [0, .09995]], "f")
    v = np.array([[.03, 0], [.1, -.1]], "f")
    seed = np.array([[1., -.3], [.6, .2]], "f")
    model = rail_foot([sm.Collider(shape, friction=1)], ground=sm.Ground(friction=0))
    with serial(model, 2, friction_anchor_beta=.2) as sim:
        tapes = [sim.backward_tape() for _ in range(3)]
        foot = sim.link_index("foot")

        def rollout(batch):
            sim.update_shape_material(foot, friction=1)
            sim.set_state(q, v)
            states = []
            for i, tape in enumerate(tapes):
                if i == 1 and edit == "state":
                    sim.set_state([[0, .5]], [[0, 0]], worlds=[1])
                if i == 1 and edit == "material":
                    sim.update_shape_material(foot, friction=0, world=1)
                tape.step_sequence([tape], batch=batch)
                states.append(state(sim))
            return states

        def pullback():
            if edit is None:
                return tapes[0].backward_sequence(tapes, -seed, seed)
            # State and material edits break the differentiable interval.
            with pytest.raises(sm.InvalidArgumentError, match="consecutive"):
                tapes[0].backward_sequence(tapes, -seed, seed)
            return [tapes[0].backward(-seed, seed), *tapes[1].backward_sequence(tapes[1:], -seed, seed)]

        expected = rollout(None)
        reference = pullback()
        with sim.backward_batch() as batch:
            actual = rollout(batch)
            with pytest.raises(sm.InvalidArgumentError, match="distinct"):
                tapes[0].step_sequence([tapes[0]], batch=batch)
        np.testing.assert_array_equal(np.asarray(actual).view("u4"), np.asarray(expected).view("u4"))
        for observed, original in zip(pullback(), reference, strict=True):
            for key in original:
                np.testing.assert_allclose(observed[key], original[key], rtol=1e-4, atol=1e-4)
        rows = np.asarray(MLXRecording(tapes[1]).buffers[7])[:, 0, 0]
        if edit == "state":
            assert rows[0] > 0 and rows[1] == 0
        if edit == "material":
            lateral = basis(v, 0)
            np.testing.assert_allclose(tapes[1].backward(0 * lateral, lateral)["qd"][1], [1, 0], atol=1e-5)


def test_impulse_seeds_and_mlx_agree_on_held_foot():
    from steel_metal.backward_mlx import MLXRecording

    link = sm.Link(name="foot", joint="prismatic", axis=(0, 0, 1), mass=2,
                   shape=sm.Sphere(.1), friction=0)
    h = .005
    with serial(scene(link, ground=sm.Ground(friction=0)), 3) as sim:
        q, v = np.full((3, 1), .099, "f"), np.array([[-1], [-1 + h], [-1 - h]], "f")
        sim.set_state(q, v)
        site = ("foot", (0, 0, 0), .1)
        tape = record(sim, probes=[site])
        z, n = np.zeros_like(v), np.ones_like(v)
        grad = tape.backward(z, z, grad_normal_impulse=n)
        slope = signed(tape.normal_impulses, h)[0, 0]
        np.testing.assert_allclose([grad["qd"][0, 0], slope], -2, atol=.002)
        vector = np.broadcast_to([0, 0, 1], (3, 1, 3)).astype("f")
        np.testing.assert_allclose(mlx_vjp(tape, z, z, vector=vector)[1, 0, 0], slope, atol=.002)

        # The higher start tests the ordinary held-control contact refresh schedule.
        for height in (.099, .108):
            sim.set_state(np.full_like(q, height), v)
            tape = record(sim, 4, probes=[site, site])
            np.testing.assert_allclose(tape.normal_impulses[:, 0], tape.normal_impulses[:, 1])
            np.testing.assert_allclose(np.asarray(MLXRecording(tape).contact[0]), tape.normal_impulses)
            expected = np.stack(list(tape.backward(z, n).values()))
            np.testing.assert_allclose(mlx_vjp(tape, z, n), expected, atol=1e-5, rtol=2e-5)


def test_failed_backward_batch_discards_recording_and_keeps_body_error(monkeypatch):
    from steel_metal import _native

    def unexpected_finish(*_):
        pytest.fail("an aborted batch must not submit the backward solve")

    with serial(sphere(), 1) as sim:
        tape = sim.backward_tape()
        with monkeypatch.context() as patch:
            patch.setattr(_native.lib, "steel_backward_finish_batch", unexpected_finish)
            with pytest.raises(RuntimeError, match="policy failed"):
                with sim.backward_batch() as batch:
                    tape.step_sequence([tape], batch=batch)
                    raise RuntimeError("policy failed")
        q, v = state(sim)
        with pytest.raises(sm.InvalidArgumentError, match="record"):
            tape.backward(np.zeros_like(v), np.ones_like(v))
        with sim.backward_batch() as batch:
            tape.step_sequence([tape], batch=batch)
        assert np.isfinite(tape.backward(np.zeros_like(v), np.ones_like(v))["qd"]).all()


def test_grouped_band_change_preserves_hard_state_and_anchor_history():
    box = sm.Collider(sm.Box((.12, .08, .1)), friction=1)
    model = rail_foot([box], ground=sm.Ground(friction=1))
    q, v = np.array([[0, .0995]], "f"), np.array([[.025, -.06]], "f")
    bands = (.015, .025, .015)
    with serial(model, 1, friction_anchor_beta=.2, contact_warmstart=True) as sim:
        sim.set_state(q, v)
        start = sim.snapshot()
        tapes = [sim.backward_tape(band=band) for band in bands]
        for tape in tapes:
            tape.step_sequence([tape])
        expected = state(sim)
        reference = tapes[0].backward_sequence(tapes, q, v)
        sim.restore(start)
        with sim.backward_batch() as batch:
            tapes[0].step_sequence(tapes, batch=batch)
        assert_state(sim, expected)
        actual = tapes[0].backward_sequence(tapes, q, v)
        for left, right in zip(reference, actual, strict=True):
            for key in left:
                np.testing.assert_allclose(left[key], right[key], atol=1e-6, rtol=1e-4)


def test_damped_grazing_adjoint_is_reported_and_world_local():
    witnesses = [(-.12, -.05, 0, .65), (-.11, -.05, .0003, .65), (-.10, .05, 0, 1.1),
                 (.135, -.05, .0001, 1.1), (.15, .055, .0001, .8), (.145, .05, .0005, .8),
                 (.12, .06, 0, .95)]
    colliders = [sm.Collider(sm.Sphere(.1), sm.Pose((x, y, z)), friction=mu) for x, y, z, mu in witnesses]
    model = scene(sm.Link(joint="free", mass=2, inertia=(.012, .023, .032), colliders=colliders),
                  gravity=(0, 0, -9.81), ground=sm.Ground(friction=1))
    with serial(model, 2, dt=.02, iterations=8, contact_regularization=0) as sim:
        q, v = state(sim)
        q[:, 2] = [.10041761, 1.]
        v[0] = [1.850749, 1.435774, -1.9254522, -9.832115, -9.393927, 6.8060875]
        sim.set_state(q, v)
        start = sim.snapshot()
        sim.step()
        hard = state(sim)
        sim.restore(start)
        tape = sim.backward_tape()
        with sim.backward_batch() as batch:
            tape.step_sequence([tape], batch=batch)
        assert_state(sim, hard)
        with warnings.catch_warnings(record=True) as reported:
            warnings.simplefilter("always", RuntimeWarning)
            diagnostics = tape.contact_solve_diagnostics
        residual, damped = diagnostics["residual"][0], diagnostics["damped"][0]
        assert any("damped contact adjoint" in str(w.message) for w in reported) == np.any(damped)
        assert np.isfinite(residual).all() and (residual[0] <= 1e-4 or damped[0])
        assert residual[1] == 0 and not damped[1]
        seed = basis(v, 0)
        gradient = tape.backward(0 * seed, seed)["qd"]
        assert np.isfinite(gradient).all()
        np.testing.assert_allclose(gradient[1], seed[1], atol=1e-6)


def test_coupled_tangents_in_sticking_and_sliding():
    with serial(sphere(friction=1, inertia=.008), 2, iterations=12) as sim:
        q, v = state(sim)
        q[:, 2] = .1
        v[:, 0], v[:, 2] = [.02, 8], -.8
        sim.set_state(q, v)
        tape = record(sim)
        seed = basis(v, 4)
        gradient = tape.backward(0 * seed, seed)["qd"]
        # Slip torque scales with normal load. Stick cancels the witness velocity.
        np.testing.assert_allclose(gradient[:, [0, 2]], [[1 / .14, 0], [0, -25]], atol=.002)
        np.testing.assert_allclose(mlx_vjp(tape, 0 * seed, seed)[1], gradient, atol=1e-5)


@pytest.mark.parametrize("friction", [0, .6], ids=["frictionless", "coupled"])
def test_batch_mixes_small_and_large_contact_systems(friction):
    from steel_metal.backward_mlx import MLXRecording

    positions = np.linspace(-.18, .18, 6)
    contacts = [sm.Collider(sm.Sphere(.04), sm.Pose((x, y, 0 if x < -.1 else .02)),
                            friction=friction) for x in positions for y in (-.12, 0, .12)]
    q = np.array([[0, .0405], [0, .071]], "f")
    v = np.array([[.01, -.3], [.05, -.2]], "f")
    with serial(rail_foot(contacts), 2) as sim:
        sim.set_state(q, v)
        start = sim.snapshot()
        tape = record(sim)
        hard, gradient = state(sim), tape.backward(q, v)
        sim.restore(start)
        with sim.backward_batch() as batch:
            tape.step_sequence([tape], batch=batch)
        assert_state(sim, hard)
        counts = [54, 9 * np.count_nonzero(positions < -.1)]
        np.testing.assert_array_equal(np.asarray(MLXRecording(tape).buffers[7])[:, 0, 0], counts)
        for field, values in tape.backward(q, v).items():
            np.testing.assert_allclose(values, gradient[field], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("height", [.3, .0795], ids=["air", "contact"])
def test_anisotropic_box_against_signed_motion_and_torque(height):
    link = sm.Link(joint="free", mass=2, inertia=(.04, .06, .095), angular_damping=0,
                   shape=sm.Box((.09, .12, .08)), friction=0, restitution=0)
    model = scene(link, ground=sm.Ground(friction=0))
    q = np.tile([0, 0, height, 0, 0, 0, 1], (5, 1)).astype("f")
    v = np.tile([.1, 0, -.5, .8, -.6, .75], (5, 1)).astype("f")
    tau = np.zeros_like(v)
    direction = np.array([.08, -.1, .3, .4, -.2, .7], "f")
    offset = .002 * direction
    v[1:3] += [offset, -offset]
    tau[3:5] += [offset, -offset]
    with serial(model, len(q)) as sim:
        sim.set_state(q, v)
        tape = record(sim, joint_torque=tau)
        seed = np.tile([.2, -.1, .4, .1, .3, .2], (len(q), 1)).astype("f")
        grad = tape.backward(0 * seed, seed)
        measured = signed(state(sim)[1] @ seed[0], .002)
        np.testing.assert_allclose([grad[name][0] @ direction for name in ("qd", "joint_torque")],
                                   measured, atol=8e-5, rtol=.015)


@pytest.mark.parametrize("preset", ["default", "newton"])
@pytest.mark.parametrize("speed", [0., -.5, .5])
def test_passive_damping_and_dry_friction_vjp(speed, preset):
    # Moving the parent accelerates the child, including while the relative
    # coordinate sticks. Test the coupled response on both friction branches.
    model = scene(sm.Link(joint="prismatic", mass=1., axis=(1., 0., 0.)),
                  sm.Link(parent=0, joint="prismatic", mass=.5, axis=(1., 0., 0.),
                          passive_damping=8., joint_friction=.8))
    width = .0002
    with serial(model, 9, dt=.02, contacts="auto", preset=preset) as sim:
        q, v = state(sim)
        v[:, 1] = speed
        force = np.zeros_like(v)
        for d in range(2):
            v[1 + 2 * d, d] += width
            v[2 + 2 * d, d] -= width
            force[5 + 2 * d, d] += width
            force[6 + 2 * d, d] -= width
        sim.set_state(q, v)
        tape = record(sim, joint_torque=force)
        velocity = state(sim)[1]
        for d in range(2):
            seed = basis(v, d)
            grad = tape.backward(0 * seed, seed)
            fd = signed(velocity[:, d], width)
            np.testing.assert_allclose(grad["qd"][0], fd[:2], atol=.0005, rtol=.01)
            np.testing.assert_allclose(grad["joint_torque"][0], fd[2:], atol=.0004, rtol=.02)


@pytest.mark.parametrize("initial_rate", [0., .7])
def test_damped_hinge_target_vjp(initial_rate):
    hinge = sm.Link(joint="revolute", axis=(0., 0., 1.), mass=1., inertia=(.2,) * 3,
                    stiffness=10., damping=1., effort_limit=3.,
                    passive_damping=.8, joint_friction=.2)
    with serial(scene(hinge), 3, dt=.01, contacts="auto") as sim:
        q, v = state(sim)
        v[:] = initial_rate
        sim.set_state(q, v)
        width = .0005
        target = np.array([[0.], [width], [-width]], dtype=np.float32)
        tape = record(sim, target_pos=target)
        velocity = state(sim)[1]
        seed = basis(v, 0)
        grad = tape.backward(0 * seed, seed)
        np.testing.assert_allclose(grad["target_pos"][0], signed(velocity[:, 0], width),
                                   atol=.0002, rtol=.01)


@pytest.mark.parametrize("preset", ["default", "newton"])
def test_scalar_spring_state_vjp(preset):
    joint = sm.Link(joint="prismatic", mass=.4, passive_stiffness=75., passive_damping=2.,
                    spring_reference=.3)
    with serial(scene(joint), 5, dt=.025, contacts="auto", preset=preset) as sim:
        q, v = state(sim)
        q[:] = .1
        v[:] = .2
        width = .001
        q[1] += width
        q[2] -= width
        v[3] += width
        v[4] -= width
        sim.set_state(q, v)
        tape = record(sim)
        seed = basis(v, 0)
        grad = tape.backward(0 * seed, seed)
        fd = signed(state(sim)[1][:, 0], width)
        np.testing.assert_allclose([grad["q_tangent"][0, 0], grad["qd"][0, 0]],
                                   fd, rtol=.002, atol=.0002)


def test_ball_friction_sticking_and_sliding_axes():
    ball = sm.Link(joint="ball", inertia=(.3,) * 3, joint_friction=.3)
    with serial(scene(ball), 7, dt=.02, contacts="auto") as sim:
        q, v = state(sim)
        v[:] = (0., 1., -.7)
        width = .0005
        for axis in range(3):
            v[1 + 2 * axis, axis] += width
            v[2 + 2 * axis, axis] -= width
        sim.set_state(q, v)
        tape = record(sim)
        q1, v1 = state(sim)
        # World-left rotation tangent between each perturbed pair.
        xyz, w = q1[:, :3], q1[:, 3:]
        dv = (xyz[1::2] * w[2::2] - w[1::2] * xyz[2::2]
              - np.cross(xyz[1::2], xyz[2::2])) / width
        for axis in range(3):
            seed = basis(v, axis)
            for pose, rate, expected in [(seed, 0 * seed, dv[:, axis]),
                                         (0 * seed, seed, signed(v1[:, axis], width))]:
                grad = tape.backward(pose, rate)
                np.testing.assert_allclose(grad["qd"][0], expected, rtol=.01, atol=.0003)


@pytest.mark.parametrize("scalar", [1., .64, -.64])
def test_ball_spring_in_left_rotation_tangents(scalar):
    joint = sm.Link(joint="ball", inertia=(.4,) * 3, passive_stiffness=18., passive_damping=.2)
    with serial(scene(joint), 7, dt=.025, preset="newton", contacts="auto") as sim:
        q, v = state(sim)
        axis = np.array([.3, -.4, np.sqrt(.75)])
        xyz = np.sqrt(1 - scalar**2) * axis
        q[:] = [*xyz, scalar]
        v[:] = [1.3, -.8, 2.1]
        width = .001
        for d, unit in enumerate(np.eye(3)):
            for j, sign in enumerate((1, -1)):
                a = sign * np.sin(width / 2) * unit
                b = np.cos(width / 2)
                q[1 + 2*d + j] = [*(b * xyz + scalar * a + np.cross(a, xyz)), b * scalar - a @ xyz]
        sim.set_state(q, v)
        seed = np.tile([-.2, .7, .3], (len(q), 1)).astype("f")
        start = sim.snapshot()
        sim.step(1)
        measured = signed(state(sim)[1] @ seed[0], width)
        sim.restore(start)
        tape = record(sim)
        grad = tape.backward(0 * seed, seed)
        np.testing.assert_allclose(grad["q_tangent"][0], measured, rtol=.004, atol=.00035)


def test_euler_rotation_rate_pullback():
    ball = sm.Link(joint="ball", inertia=(.4,) * 3)
    with serial(scene(ball), 7, dt=.025, preset="newton", contacts="auto") as sim:
        q, v = state(sim)
        v[:] = [8., -6., 4.]
        width = .005
        for axis in range(3):
            v[1 + 2 * axis, axis] += width
            v[2 + 2 * axis, axis] -= width
        sim.set_state(q, v)
        start = sim.snapshot()
        sim.step(1)
        q1, _ = state(sim)
        xyz, w = q1[:, :3], q1[:, 3:]
        tangent = (xyz[1::2] * w[2::2] - w[1::2] * xyz[2::2] - np.cross(xyz[1::2], xyz[2::2])) / width
        sim.restore(start)
        tape = record(sim)
        for axis in range(3):
            seed = basis(v, axis)
            grad = tape.backward(seed, 0 * seed)
            np.testing.assert_allclose(grad["qd"][0], tangent[:, axis], rtol=.005, atol=.00003)


def test_d6_passive_spring_uses_each_axis():
    joint = sm.Link(joint="d6", mass=2., inertia=(.4,) * 3,
                    linear_axes=[sm.JointAxis((1, 0, 0), passive_stiffness=13.)],
                    angular_axes=[sm.JointAxis((0, 1, 0), passive_stiffness=7.)])
    with serial(scene(joint), 5, dt=.02, contacts="auto") as sim:
        q, v = state(sim)
        q[:] = [.2, -.3]
        width = .001
        for d in range(2):
            q[1 + 2 * d, d] += width
            q[2 + 2 * d, d] -= width
        sim.set_state(q, v)
        start = sim.snapshot()
        sim.step(1)
        expected = signed(state(sim)[1], width)
        sim.restore(start)
        tape = record(sim)
        for d in range(2):
            seed = basis(v, d)
            grad = tape.backward(0 * seed, seed)
            np.testing.assert_allclose(grad["q_tangent"][0], expected[:, d], atol=.00003)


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
    with serial(model, 5, dt=.01, iterations=128, body_pair_reduction=True) as sim:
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


@pytest.mark.parametrize("preset,angle,fixed_first", [
    ("newton", 0., False), ("default", 0., True),
    ("newton", .4, True), ("default", -.6, False),
])
def test_turning_sphere_contact_normal(preset, angle, fixed_first):
    radius, separation = .1, .198
    normal = np.array([np.cos(angle), np.sin(angle)])
    transverse = np.array([-normal[1], normal[0]])
    moving = [
        sm.Link(joint="prismatic", axis=(1, 0, 0), mass=.5, inertia=(.01,) * 3,
                parent_anchor=sm.Pose((*(separation * normal), 0))),
        sm.Link(parent=0, joint="prismatic", axis=(0, 1, 0), mass=1., inertia=(.01,) * 3,
                shape=sm.Sphere(radius), friction=0, restitution=0),
    ]
    fixed = [sm.Link(joint="fixed", mass=0, inertia=(0,) * 3,
                     shape=sm.Sphere(radius), friction=0, restitution=0)]
    first, second = (fixed, moving) if fixed_first else (moving, fixed)
    model = scene(*first).add_articulation(second)
    widths = np.array([.001, .0003])
    with serial(model, 5, preset=preset, dt=1/120, iterations=8, nesterov=False,
                contact_warmstart=False, friction_anchor_beta=0) as sim:
        q, v = state(sim)
        q[1::2] += widths[:, None] * transverse
        q[2::2] -= widths[:, None] * transverse
        v[:] = -.5 * normal
        sim.set_state(q, v)
        tape = record(sim)
        pose, rate = state(sim)
        # A purely transverse displacement preserves gap to first order.
        # For a frictionless pair the whole outgoing impulse turns with n.
        # Test the projected impulse in coordinates with unequal effective masses.
        output_seed = np.broadcast_to(transverse * [1.5, 1.], v.shape).astype("f").copy()
        fd = ((rate[1::2] - rate[2::2]) @ output_seed[0]) / (2 * widths)
        expected = ((rate[0] - v[0]) * [1.5, 1.]) @ normal / separation
        assert expected > 1
        np.testing.assert_allclose(fd, expected, rtol=.001, atol=.0004)
        for derivative in (tape.backward(0*v, output_seed)["q_tangent"][0],
                           mlx_vjp(tape, 0*v, output_seed)[0, 0]):
            np.testing.assert_allclose(derivative @ transverse, expected, rtol=.0005, atol=.0003)
        for axis in range(2):
            seed = basis(v, axis)
            for endpoint, qseed, vseed in [(rate, 0*v, seed), (pose, seed, 0*v)]:
                realized = (endpoint[1::2, axis] - endpoint[2::2, axis]) / (2 * widths)
                for derivative in (tape.backward(qseed, vseed)["q_tangent"][0],
                                   mlx_vjp(tape, qseed, vseed)[0, 0]):
                    np.testing.assert_allclose(derivative @ transverse, realized, rtol=.005, atol=.0002)


def test_sphere_pair_uses_relative_center_motion():
    sphere_link = dict(shape=sm.Sphere(.1), friction=0, restitution=0, inertia=(.02,) * 3)
    model = scene(sm.Link(joint="prismatic", axis=(1, 0, 0), mass=.5,
                          parent_anchor=sm.Pose((.198, 0, 0))),
                  sm.Link(parent=0, joint="prismatic", axis=(0, 1, 0), mass=1., **sphere_link))
    model.add_articulation([sm.Link(joint="prismatic", axis=(0, 1, 0), mass=2., **sphere_link)])
    with serial(model, 7, dt=1/120, iterations=8, nesterov=False,
                contact_warmstart=False, friction_anchor_beta=0) as sim:
        q, v = state(sim)
        directions = np.array([[0,1,0], [0,0,1], [0,1,1]], dtype="f")
        h = .0005
        q[1::2] += h * directions
        q[2::2] -= h * directions
        v[:, 0] = -.5
        sim.set_state(q, v)
        tape = record(sim)
        rate = state(sim)[1]
        relative_speed = rate[:, 1] - rate[:, 2]
        fd = (relative_speed[1::2] - relative_speed[2::2]) / (2*h)
        expected = 1.5 * (rate[0, 0] - v[0, 0]) / .198 * (1/1. + 1/2.)
        np.testing.assert_allclose(fd, [expected, -expected, 0], atol=.001)
        seed = basis(v, 1) - basis(v, 2)
        for qbar in (tape.backward(0*v, seed)["q_tangent"][0], mlx_vjp(tape, 0*v, seed)[0,0]):
            np.testing.assert_allclose(directions @ qbar, fd, atol=.001)
