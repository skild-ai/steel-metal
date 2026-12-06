# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""The collision pipeline from Python: shapes beyond one centred primitive per
link run on SteelCollision's Metal producer inside the resident loop."""

import math

import numpy as np
import pytest

import steel_metal as sm
from test_controllers import pushing_arm

DT, SUBSTEPS = 1 / 240, 4


def free_body(shape_or_colliders, *, height: float, mass: float = 1.0, friction: float = 0.8,
              rotation=(0.0, 0.0, 0.0, 1.0), name: str = "body") -> sm.Link:
    colliders = shape_or_colliders if isinstance(shape_or_colliders, list) else [sm.Collider(shape_or_colliders)]
    return sm.Link(joint="free", name=name, joint_name=name, parent_anchor=sm.Pose((0.0, 0.0, height), rotation),
                   mass=mass, inertia=(0.01, 0.01, 0.01), colliders=colliders, friction=friction)


def settle(sim: sm.Sim, steps: int = 180) -> np.ndarray:
    for _ in range(steps):
        sim.step()
    return sim.joint_q.numpy().copy()


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_large_raw_convex_hull_supports_its_body(mode):
    # A point ring on each end of a prism, beyond the cooked asset format's vertex budget.
    n = 139
    rim = [(0.15 * math.cos(2 * math.pi * i / n), 0.15 * math.sin(2 * math.pi * i / n)) for i in range(n)]
    prism = sm.ConvexHull([(x, y, z) for z in (-0.05, 0.05) for x, y in rim])
    model = sm.Model(ground=sm.Ground())
    model.add_articulation([free_body(prism, height=0.10)])
    with sm.Sim(model, worlds=1, dt=DT, substeps=SUBSTEPS, solve_mode=mode,
                contacts="pipeline" if mode == "serial" else "auto") as sim:
        state = settle(sim, 100)
        assert state[0, 2] == pytest.approx(0.05, abs=0.008)


def test_auto_selects_the_pipeline_and_built_in_names_the_obstacle():
    arm = pushing_arm()
    with sm.Sim(arm, worlds=1) as sim:
        assert sim.contact_pipeline == "pipeline"
        assert sim.shapes_per_world == 4
    with pytest.raises(sm.UnsupportedModelError, match="not centred"):
        sm.Sim(arm, worlds=1, contacts="built-in")
    with sm.Sim(sm.free_box(), worlds=1) as sim:
        assert sim.contact_pipeline == "built-in"


def test_pipeline_matches_the_built_in_resting_height():
    model = sm.free_box(half_extents=(0.1, 0.1, 0.05), height=0.3)
    heights = {}
    for contacts in ("built-in", "pipeline"):
        with sm.Sim(model, worlds=2, dt=DT, substeps=SUBSTEPS, contacts=contacts) as sim:
            heights[contacts] = settle(sim)[:, 2]
    np.testing.assert_allclose(heights["pipeline"], 0.05, atol=5e-3)
    np.testing.assert_allclose(heights["pipeline"], heights["built-in"], atol=5e-3)


def test_hull_rests_on_the_ground():
    cube = [(x, y, z) for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.06, 0.06)] + [(0.0, 0.0, 0.0)]
    model = sm.Model(ground=sm.Ground())
    model.add_articulation([sm.Link(joint="free", name="crate", joint_name="crate",
                                    parent_anchor=sm.Pose((1.0, 0.0, 0.3)), mass=1.0, inertia=(0.01,) * 3,
                                    shape=sm.ConvexHull(cube))])
    with sm.Sim(model, worlds=2, dt=DT, substeps=SUBSTEPS) as sim:
        q = settle(sim, 240)
        assert np.isfinite(q).all()
        np.testing.assert_allclose(sim.joint("crate").q[:, 2], 0.06, atol=6e-3)  # half height of the hull


def stacked_spheres(filtered: bool = False, groups=(0, 0)) -> sm.Model:
    model = sm.Model(ground=sm.Ground())
    model.add_articulation([free_body([sm.Collider(sm.Sphere(0.1), group=groups[0])], height=0.1, name="low")])
    model.add_articulation([free_body([sm.Collider(sm.Sphere(0.1), group=groups[1])], height=0.35, name="high")])
    if filtered:
        model.filter(("low", 0), ("high", 0))
    return model


@pytest.mark.parametrize("variant", ["plain", "filtered", "groups"])
@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_filters_and_groups(variant, mode):
    model = {"plain": stacked_spheres(), "filtered": stacked_spheres(filtered=True),
             "groups": stacked_spheres(groups=(1, 2))}[variant]
    with sm.Sim(model, worlds=1, dt=DT, substeps=SUBSTEPS,
                contacts="auto" if mode == "colored" else "pipeline", solve_mode=mode) as sim:
        settle(sim, 120)
        high = sim.joint("high").q[0, 2]
        if variant == "plain":
            assert high == pytest.approx(0.3, abs=0.01)  # rests on the low sphere
        else:
            assert high == pytest.approx(0.1, abs=0.01)  # passes through it to the ground


def test_several_posed_colliders_on_one_link():
    # A dumbbell: two spheres 0.4 apart on one link, lying on the ground.
    bell = [sm.Collider(sm.Sphere(0.08), sm.Pose((-0.2, 0.0, 0.0))), sm.Collider(sm.Sphere(0.08), sm.Pose((0.2, 0.0, 0.0))),
            sm.Collider(sm.Capsule(0.02, 0.2), sm.Pose(rotation=(0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4))))]
    model = sm.Model(ground=sm.Ground()).add_articulation([free_body(bell, height=0.3, name="bell")])
    with sm.Sim(model, worlds=1, dt=DT, substeps=SUBSTEPS) as sim:
        settle(sim, 180)
        assert sim.joint("bell").q[0, 2] == pytest.approx(0.08, abs=5e-3)
        positions = sim.body_position.numpy()[0, 0, :3]
        assert abs(positions[0]) < 0.05  # did not roll away


def test_contact_pair_capacity_fails_only_that_world():
    model = sm.Model(ground=sm.Ground())
    for k in range(3):
        model.add_articulation([free_body(sm.Sphere(0.05), height=0.05 + 0.2 * k, name=f"ball{k}")])
    with sm.Sim(model, worlds=3, dt=DT, substeps=SUBSTEPS, on_failure="isolate", contacts="pipeline",
                max_contact_pairs_per_world=1) as sim:
        q = sim.joint_q.numpy().copy()
        q[[0, 2], 2::7] += 3.0  # worlds 0 and 2: every ball far above the ground
        sim.set_state(q)
        sim.step()
        assert sim.last_step_contact_failures.tolist() == [False, False, False]  # world 1: one pair (ball0)
        for _ in range(30):
            sim.step()
        assert sim.failed[1]  # world 1: balls landed on each other: more than one pair
        assert not sim.failed[0] and not sim.failed[2]
    with sm.Sim(model, worlds=1, dt=DT, substeps=SUBSTEPS, contacts="pipeline", max_contact_pairs_per_world=1) as sim:
        with pytest.raises(sm.CapacityError, match="contact"):
            for _ in range(40):
                sim.step()


def test_collision_pair_budget_bounds_the_batch():
    model = sm.Model(ground=sm.Ground())
    model.add_articulation([free_body(sm.Sphere(0.05), height=0.049, name="ball")])
    options = dict(worlds=2, dt=DT, contacts="pipeline")
    with sm.Sim(model, **options) as automatic, sm.Sim(model, collision_pair_budget=2, **options) as bounded:
        for _ in range(3):
            automatic.step()
            bounded.step()
        np.testing.assert_array_equal(bounded.joint_q.numpy(), automatic.joint_q.numpy())
    with sm.Sim(model, collision_pair_budget=1, **options) as bounded:
        with pytest.raises(sm.CapacityError, match="2 pairs with contacts exceed the collision producer capacity 1"):
            bounded.step()


def test_branch_and_snapshot_replay_bitwise_with_the_pipeline():
    sim = sm.Sim(pushing_arm(), worlds=3, dt=DT, substeps=SUBSTEPS)
    sim.set_targets({"shoulder": -0.3, "elbow": 0.4})
    for _ in range(30):
        sim.step()
    snap = sim.snapshot()
    for _ in range(40):
        sim.step()
    expected = sim.joint_q.numpy().copy()
    sim.restore(snap)
    for _ in range(40):
        sim.step()
    np.testing.assert_array_equal(sim.joint_q.numpy(), expected)
    sim.set_state(sim.joint_q.numpy()[0] * 0 + sim.joint_q.numpy()[1], worlds=[2])  # world 2: fresh history
    sim.branch(0, [1, 2])
    for _ in range(40):
        sim.step()
    q = sim.joint_q.numpy()
    np.testing.assert_array_equal(q[1], q[0])
    np.testing.assert_array_equal(q[2], q[0])


def test_per_world_friction_reaches_the_pipeline():
    # A box sliding on the ground: friction 0 slides further than friction 1.
    box = sm.Link(joint="free", name="box", joint_name="box", parent_anchor=sm.Pose((0.0, 0.0, 0.05)), mass=1.0,
                  inertia=(0.01,) * 3, colliders=[sm.Collider(sm.Box((0.05, 0.05, 0.05)))])
    model = sm.Model(ground=sm.Ground(friction=0.0)).add_articulation([box])
    params = sm.WorldParameters(link_friction=np.array([[0.0], [2.0]], np.float32))
    with sm.Sim(model, worlds=2, dt=DT, substeps=SUBSTEPS, world_parameters=params, contacts="pipeline") as sim:
        assert sim.contact_pipeline == "pipeline"
        qd = np.zeros((2, 6), np.float32)
        qd[:, 0] = 1.0
        sim.set_state(sim.joint_q.numpy().copy(), qd)
        settle(sim, 60)
        x = sim.joint("box").q[:, 0]
        assert x[0] > x[1] + 0.1, x


@pytest.mark.parametrize("mode", ["serial", "colored"])
def test_curved_primitive_contacts_resolve_subfacet_penetration(mode):
    # The old inscribed 24-gon loses almost 0.009 radius at this azimuth.
    azimuth = np.pi / 24
    radial = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    cone_n = (radial + [0, 0, 1]) / np.sqrt(2)
    axes = np.array([1.1, .65, .4])
    ell_n = radial + [0, 0, .3]
    ell_n /= np.linalg.norm(ell_n)
    barrel_mid = 1 + .25 / (1.4 + np.sqrt(1.4**2 - .25))
    shapes = [(sm.Cylinder(1, .5), radial, radial),
              (sm.Cylinder(1, .5, 1.4), barrel_mid * radial, radial),
              (sm.Cone(1, .5), .5 * radial, cone_n),
              (sm.Ellipsoid(tuple(axes)), axes**2 * ell_n / np.linalg.norm(axes * ell_n), ell_n)]
    model = sm.Model(gravity=(0, 0, 0))
    expected = {}
    for i, (shape, witness, normal) in enumerate(shapes):
        for j, gap in enumerate((-.003, .008)):
            tile = 2 * i + j
            origin = np.array([0., tile * 4., 0.])
            model.add_articulation([sm.Link(joint="fixed", parent_anchor=sm.Pose(tuple(origin)), shape=shape, gap=0)])
            model.add_articulation([sm.Link(joint="free", parent_anchor=sm.Pose(tuple(origin + witness + (.1 + gap) * normal)),
                                            shape=sm.Sphere(.1), gap=0)])
            if gap < 0:
                expected[tile] = normal
    with sm.Sim(model, 1, solve_mode=mode, preset="newton", observables=["contact_f"], dt=.001) as sim:
        sim.step()
        rows = sim.contact_forces
        hit = set()
        for row in rows:
            tile = max(int(row["body_a"]), int(row["body_b"])) // 2
            assert tile in expected, (mode, tile)
            assert abs(np.dot(row["normal"], expected[tile])) > .985
            hit.add(tile)
        assert hit == set(expected)
