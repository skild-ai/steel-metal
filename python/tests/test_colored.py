# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""The synchronous controller contract and colored solver regressions."""

import numpy as np
import pytest

import steel_metal as sm


def floating_model():
    model = sm.Model(gravity=(0.0, 0.0, 0.0))
    model.add_articulation([
        sm.Link(joint="free", name="body", mass=2., inertia=(.5, .5, .5),
                shape=sm.Sphere(.05)),
    ])
    return model


@pytest.mark.parametrize("solve_mode", ["serial", "colored"])
def test_control_and_state_contract(solve_mode):
    with sm.Sim(floating_model(), 1, solve_mode=solve_mode, dt=.005, substeps=2, iterations=8) as sim:
        q = sim.joint_q.numpy()
        qd = sim.joint_qd.numpy()
        xyz = sim.body_position.numpy()
        torque = np.zeros((1, 6), dtype=np.float32)
        assert q.shape == (1, 7)
        assert xyz.shape == (1, 1, 4)
        assert not q.flags.writeable

        torque[0, 0] = 4
        torque[0, 5] = 2
        sim.step(1, joint_torque=torque)
        np.testing.assert_allclose(qd[0, [0, 5]], [.01, .02], atol=1e-5)
        torque[0] *= -1
        sim.step(1, joint_torque=torque)
        np.testing.assert_allclose(qd, 0, atol=2e-5)
        assert sim.substep_count == 2

        restored = np.array([[.4, -.3, .2, 0, 0, 0, 1]], dtype=np.float32)
        sim.set_state(restored)
        np.testing.assert_allclose(q, restored)
        np.testing.assert_allclose(xyz[0, 0, :3], restored[0, :3])
        assert sim.substep_count == 0
        sim.step(joint_torque=torque)
        assert sim.substep_count == 2
        assert abs(qd[0, 0] + .02) < 1e-5
        sim.reset_history()
        assert sim.substep_count == 2
        sim.reset()
        np.testing.assert_allclose(q, restored)
        assert sim.substep_count == 2

        with pytest.raises(sm.InvalidArgumentError):
            sim.set_state(np.zeros((1, 7), dtype=np.float32))
        np.testing.assert_allclose(q, restored)


def test_colored_reports_unsupported_operations():
    with sm.Sim(floating_model(), 1, solve_mode="colored") as sim:
        assert sim.contact_pipeline == "colored"
        with pytest.raises(sm.UnsupportedModelError):
            sim.step(wait=False)
        with pytest.raises(sm.UnsupportedModelError):
            sim.snapshot()
        assert sim.substep_count == 0


def test_colored_updates_articulated_joint_forces():
    model = sm.Model(gravity=(0., 0., 0.)).add_articulation([
        sm.Link(joint="fixed", name="base", shape=sm.Sphere(.01)),
        sm.Link(joint="revolute", parent=0, name="finger", mass=1., inertia=(.1, .1, .1),
                axis=(0, 0, 1), shape=sm.Sphere(.03)),
    ])
    with sm.Sim(model, 1, solve_mode="colored", dt=.01) as sim:
        sim.step(joint_torque=[[.5]])
        assert sim.joint_qd.numpy().item() > 0
        sim.step(joint_torque=[[-.5]])
        assert abs(sim.joint_qd.numpy().item()) < 1e-5


@pytest.mark.parametrize("support", ["plane", "box", "hull"])
def test_colored_thin_convex_hull_has_stable_support_after_a_tilted_drop(support):
    # Several widths along the shaft give the two ends different support vertices.
    angles = np.arange(8) * np.pi / 4
    vertices = np.array([
        (x, -r * np.sin(a), r * np.cos(a))
        for x, r, sides in [
            (-.1006, .0003, 8), (-.0846, .0041, 8), (.0544, .0045, 16),
            (.0634, .0045, 16), (.0704, .0041, 16), (.0714, .0035, 16),
        ]
        for a in np.arange(sides) * (2 * np.pi / sides)
    ])
    model = sm.Model(ground=sm.Ground() if support == "plane" else None)
    model.add_articulation([
        sm.Link(joint="free", name="shaft", mass=.008, inertia=(6.2e-8, 1.9e-5, 1.9e-5),
                friction=.6, restitution=.025, shape=sm.ConvexHull(vertices)),
    ])
    if support != "plane":
        platform = sm.Box((.45, .45, .04)) if support == "box" else sm.ConvexHull([
            (.45 * np.cos(a), .45 * np.sin(a), z)
            for a in angles
            for z in (-.04, .04)
        ])
        model.add_articulation([
            sm.Link(joint="fixed", name="support", parent_anchor=sm.Pose((0, 0, -.04)),
                    shape=platform),
        ])

    with sm.Sim(model, 1, solve_mode="colored", dt=1 / 120, substeps=1, iterations=8) as sim:
        pitch, yaw = np.deg2rad([-2, 18])
        s, c = np.sin(pitch), np.cos(pitch)
        u, v = np.sin(yaw), np.cos(yaw)
        sim.set_state([[0, 0, .075, -u * s, v * s, u * c, v * c]])
        samples = []
        for tick in range(180):
            sim.step()
            sim.step()
            if tick >= 120:
                position = sim.body_position.numpy()[0, 0, :3]
                xyz = sim.body_rotation.numpy()[0, 0, :3]
                w = sim.body_rotation.numpy()[0, 0, 3]
                turned = np.cross(xyz, vertices)
                samples.append(position + vertices + 2 * (w * turned + np.cross(xyz, turned)))
        samples = np.array(samples)
        motion = np.linalg.norm(np.diff(samples, axis=0), axis=2).max(axis=1)
        assert np.max(np.abs(samples[:, :, 2].min(axis=1))) < .001
        assert np.percentile(motion, 95) < .0015
