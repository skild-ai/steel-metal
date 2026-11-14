"""The external-controller pattern: the worked arm example, and scripted,
numpy and MLX controllers driving the same Sim API on a contact-rich scene."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import controllers  # noqa: E402
import push_box  # noqa: E402

import steel_metal as sm  # noqa: E402


def test_arm_pushes_the_box_by_keyframes():
    sim = push_box.make_sim(worlds=2)
    start = sim.joint("box").q[:, :3].copy()
    while push_box.keyframe_step(sim):
        pass
    end = sim.joint("box").q[:, :3]
    assert (start[:, 1] - end[:, 1] > 0.3).all(), end  # pushed toward -y
    np.testing.assert_allclose(end[:, 2], 0.08, atol=0.01)  # still on the ground
    np.testing.assert_array_equal(end[0], end[1])
    assert not sim.failed.any()


@pytest.mark.parametrize("kind", ["scripted", "numpy", "mlx"])
def test_controllers_drive_the_quadruped(kind):
    if kind == "mlx":
        pytest.importorskip("mlx.core")
    sim = sm.Sim(controllers.named_quadruped(), worlds=8, dt=1 / 240, substeps=4, on_failure="isolate")
    controller = {"scripted": lambda: controllers.ScriptedPD(), "numpy": lambda: controllers.NumpyPolicy(sim),
                  "mlx": lambda: controllers.MLXPolicy(sim)}[kind]()
    before = sim.target_pos.numpy().copy()
    swing = 0.0
    for _ in range(12):
        controllers.run(sim, controller, 10)
        swing = max(swing, float(np.abs(sim.joint("front_left_hip").q).max()))
    assert not np.array_equal(sim.target_pos.numpy(), before), "the controller wrote targets"
    q = sim.joint_q.numpy()
    assert np.isfinite(q).all() and not sim.failed.any()
    assert (sim.joint("root").q[:, 2] > 0.2).all()  # the torso stays up
    assert swing > 0.05, "the legs moved"
