# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Keyframe and feedback controllers through the public simulation API."""
import math
from dataclasses import replace

import numpy as np
import pytest

import steel_metal as sm
from steel_metal import Box, Capsule, Collider, Ground, Link, Model, Pose


def quadruped(*, stiffness: float = 80.0, damping: float = 2.0, height: float = 0.47,
              ground: Ground = Ground(friction=1.0)) -> Model:
    """A four-legged articulation on a ground plane: a box torso on a free
    joint and four legs of a hip and a knee (revolute about y, PD-driven
    toward the drive targets; 0 is straight down), with capsule links.

    Joint coordinates: torso pose (7) then hip, knee per leg in the order
    front-left, front-right, rear-left, rear-right (8); DOFs: 6 + 8."""
    torso = Link(joint="free", parent_anchor=Pose((0.0, 0.0, height)), mass=6.0,
                 inertia=(0.03, 0.13, 0.15), shape=Box((0.25, 0.12, 0.05)))
    links = [torso]
    segment = 0.2
    rod = (segment * segment / 12.0)
    for x, y in ((0.2, 0.12), (0.2, -0.12), (-0.2, 0.12), (-0.2, -0.12)):
        hip = len(links)
        for index, mass in ((0, 0.5), (1, 0.3)):
            links.append(Link(
                joint="revolute", parent=0 if index == 0 else hip,
                parent_anchor=Pose((x, y, -0.05)) if index == 0 else Pose((0.0, 0.0, -0.5 * segment)),
                child_anchor=Pose((0.0, 0.0, 0.5 * segment)), axis=(0.0, 1.0, 0.0), mass=mass,
                inertia=(mass * rod, mass * rod, 1e-4), stiffness=stiffness, damping=damping,
                limits=(-2.5, 2.5), shape=Capsule(0.025, 0.5 * segment - 0.025), friction=1.0))
    return Model(ground=ground).add_articulation(links)


def pushing_arm(*, stiffness: float = 300.0, damping: float = 30.0, box_position: tuple[float, float] = (0.55, 0.25),
                ground: Ground = Ground(friction=0.6)) -> Model:
    """A two-joint arm sweeping in the horizontal plane above a ground, and a
    box on the ground within its reach.

    Joints (named): ``shoulder`` and ``elbow``, revolute about z and PD-driven,
    then ``box``, the box's free joint. Links (named): ``upper_arm`` (0.4 m),
    ``forearm`` (0.35 m, with a paddle at its tip) and ``box`` (0.16 m cube).
    The arm's capsules are posed colliders, so the sim runs on the collision
    pipeline. At q = 0 the arm points along +x."""
    lie_along_x = Pose(rotation=(0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)))
    upper = Link(joint="revolute", name="upper_arm", joint_name="shoulder", parent_anchor=Pose((0.0, 0.0, 0.08)),
                 axis=(0.0, 0.0, 1.0), mass=1.0, inertia=(1e-3, 0.0135, 0.0135), com=(0.2, 0.0, 0.0),
                 stiffness=stiffness, damping=damping, friction=0.5,
                 colliders=[Collider(Capsule(0.03, 0.17), Pose((0.2, 0.0, 0.0), lie_along_x.rotation))])
    fore = Link(joint="revolute", name="forearm", joint_name="elbow", parent=0, parent_anchor=Pose((0.4, 0.0, 0.0)),
                axis=(0.0, 0.0, 1.0), mass=0.8, inertia=(1e-3, 0.009, 0.009), com=(0.18, 0.0, 0.0),
                stiffness=stiffness, damping=damping, friction=0.5,
                colliders=[Collider(Capsule(0.03, 0.12), Pose((0.15, 0.0, 0.0), lie_along_x.rotation)),
                           Collider(Box((0.02, 0.08, 0.05)), Pose((0.33, 0.0, 0.0)))])
    half = 0.08
    box = Link(joint="free", name="box", joint_name="box",
               parent_anchor=Pose((box_position[0], box_position[1], half)), mass=0.5,
               inertia=(0.5 * (2 * half) ** 2 / 6,) * 3, shape=Box((half, half, half)), friction=0.6)
    return Model(ground=ground).add_articulation([upper, fore]).add_articulation([box])


def test_arm_pushes_the_box_by_keyframes():
    sim = sm.Sim(pushing_arm(), worlds=2, dt=1 / 240, substeps=4)
    q = sim.joint_q.numpy().copy()
    q[:, sim.coord_slice("shoulder")] = 1.3
    sim.set_state(q)
    times = [0, 0.5, 2.5, 3]
    start = sim.joint("box").q[:, :3].copy()
    while sim.time < times[-1]:
        sim.set_targets({"shoulder": np.interp(sim.time, times, [1.3, 1.3, -0.4, -0.4]),
                         "elbow": np.interp(sim.time, times, [0, 0, 0.2, 0.2])})
        sim.step()
    end = sim.joint("box").q[:, :3]
    assert (start[:, 1] - end[:, 1] > 0.3).all(), end  # pushed toward -y
    np.testing.assert_allclose(end[:, 2], 0.08, atol=0.01)  # still on the ground
    np.testing.assert_array_equal(end[0], end[1])
    assert not sim.failed.any()


@pytest.mark.parametrize("kind", ["scripted", "numpy", "mlx"])
def test_controllers_drive_the_quadruped(kind):
    legs = ["front_left", "front_right", "rear_left", "rear_right"]
    joints = [f"{leg}_{part}" for leg in legs for part in ("hip", "knee")]
    model = quadruped()
    model.articulations[0] = [replace(link, joint_name=name)
                              for link, name in zip(model.articulations[0], ["root", *joints], strict=True)]
    sim = sm.Sim(model, worlds=8, dt=1 / 240, substeps=4, on_failure="isolate")

    if kind == "scripted":
        def control():
            phase = 2 * np.pi * sim.time / 0.6
            targets = {}
            for leg, offset in zip(legs, [0, np.pi, np.pi, 0]):
                targets[f"{leg}_hip"] = 0.35 * np.sin(phase + offset)
                targets[f"{leg}_knee"] = -0.175 * (1 + np.cos(phase + offset))
            sim.set_targets(targets)
    else:
        xp = np if kind == "numpy" else pytest.importorskip("mlx.core")
        obs = sim.coords_per_world + sim.dofs_per_world
        rng = np.random.default_rng(0)
        w1 = xp.array(rng.normal(0, 1 / np.sqrt(obs), (obs, 32)).astype(np.float32))
        w2 = xp.array(rng.normal(0, 1 / np.sqrt(32), (32, len(joints))).astype(np.float32))
        rows = np.eye(sim.dofs_per_world, dtype=np.float32)
        scatter = xp.array(rows[[sim.dof_slice(name).start for name in joints]])
        q, qd = ((field.numpy() if kind == "numpy" else field.mlx()) for field in (sim.joint_q, sim.joint_qd))

        def control():
            state = xp.concatenate([q, qd], axis=1)
            sim.set_inputs(target_pos=(0.3 * xp.tanh(xp.tanh(state @ w1) @ w2)) @ scatter)
    before = sim.target_pos.numpy().copy()
    swing = 0.0
    for _ in range(12):
        for _ in range(10):
            control()
            sim.step()
        swing = max(swing, float(np.abs(sim.joint("front_left_hip").q).max()))
    assert not np.array_equal(sim.target_pos.numpy(), before), "the controller wrote targets"
    q = sim.joint_q.numpy()
    assert np.isfinite(q).all() and not sim.failed.any()
    assert (sim.joint("root").q[:, 2] > 0.2).all()  # the torso stays up
    assert swing > 0.05, "the legs moved"
