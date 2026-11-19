"""The same synchronous controller contract for both solve modes."""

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
    with pytest.raises(sm.UnsupportedModelError):
        sm.Sim(floating_model(), 2, solve_mode="colored")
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
