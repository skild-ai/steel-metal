"""Keyframe and feedback controllers through the public simulation API."""
from dataclasses import replace

import numpy as np
import pytest

import steel_metal as sm


def test_arm_pushes_the_box_by_keyframes():
    sim = sm.Sim(sm.pushing_arm(), worlds=2, dt=1 / 240, substeps=4)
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
    model = sm.quadruped()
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
