import numpy as np
import pytest
import steel_metal as sm


def foot_model(box=False):
    """Two driven directions with a real sphere collider on the distal link."""
    model = sm.Model(
        gravity=(0, 0, -10), ground=None if box else sm.Ground(friction=0.8)
    )
    model.add_articulation(
        [
            sm.Link(name="carriage", joint="prismatic", axis=(1, 0, 0), mass=1),
            sm.Link(
                name="foot",
                joint="prismatic",
                parent=0,
                axis=(0, 0, 1),
                mass=1,
                shape=sm.Sphere(0.02),
                friction=0.8,
            ),
        ]
    )
    if box:
        model.add_articulation(
            [
                sm.Link(
                    name="stone",
                    joint="fixed",
                    shape=sm.Box((0.5, 0.3, 0.1)),
                    parent_anchor=sm.Pose((0, 0, -0.1)),
                    friction=0.8,
                )
            ]
        )
    return model


@pytest.mark.parametrize("substeps", [1, 4])
def test_free_swing_vjp_against_actual_two_link_differences(substeps):
    model = sm.pendulum_chain(2, stiffness=0.8, damping=0.03)
    with sm.Sim(model, 3, dt=0.002, substeps=substeps, preset="newton") as sim:
        q = np.tile([0.3, -0.4], (3, 1)).astype("f")
        v = np.tile([0.45, -0.6], (3, 1)).astype("f")
        sim.set_state(q, v)
        proxy = sim.backward_proxy()
        start = sim.snapshot()
        proxy.step()
        recorded_state = (sim.joint_q.numpy().copy(), sim.joint_qd.numpy().copy())
        sim.restore(start)
        sim.step()
        np.testing.assert_array_equal(sim.joint_q.numpy(), recorded_state[0])
        np.testing.assert_array_equal(sim.joint_qd.numpy(), recorded_state[1])
        pos = np.array([[0, 1], [1, 0], [0, 0]], dtype="f")
        vel = np.array([[0.2, 1], [1, 0.2], [0, 0]], dtype="f")
        grad = proxy.backward(pos, vel)
        direction = np.tile([0.7, -0.2], (3, 1)).astype("f")
        for channel in ("joint_torque", "target_pos", "target_vel"):
            scores = []
            for sign in (-1, 1):
                sim.set_state(q, v)
                sim.step(**{channel: sign * 0.1 * direction})
                scores.append(
                    (sim.joint_q.numpy() * pos + sim.joint_qd.numpy() * vel).sum(axis=1)
                )
            expected = (scores[1] - scores[0]) / 0.2
            np.testing.assert_allclose(
                (grad[channel] * direction).sum(axis=1), expected, rtol=0.04, atol=3e-6
            )
            sim.set_inputs(**{channel: 0})
        # Ordinary steps may overwrite every live factor and row. The tape is independent.
        np.testing.assert_array_equal(
            proxy.backward(pos, vel)["joint_torque"], grad["joint_torque"]
        )


def test_planted_foot_attenuates_normal_and_slip_response():
    with sm.Sim(foot_model(), 2, dt=0.005, substeps=4, observables="contact_f") as sim:
        q = np.array([[0, 0.02], [0, 0.30]], dtype="f")
        sim.set_state(q)
        proxy = sim.backward_proxy([("foot", (0, 0, 0), 0.02)])
        proxy.step()
        impulses = proxy.normal_impulses[:, 0]
        assert impulses[0] > 0.1 and impulses[1] == 0, impulses
        contacts = sim.contact_forces
        assert set(contacts["world"]) == {0}
        assert np.abs(contacts["force"][:, 2]).sum() > 5
        zeros = np.zeros_like(q)
        for axis in (0, 1):
            seed = zeros.copy()
            seed[:, axis] = 1
            predicted = proxy.backward(zeros, seed)["joint_torque"][:, axis]
            assert -1e-5 <= predicted[0] < 0.65 * predicted[1]
            # The real planted foot also rejects small tangential and normal disturbances.
            velocities = []
            for sign in (-1, 1):
                sim.set_state(q)
                sim.step(joint_torque=sign * seed)
                velocities.append(sim.joint_qd.numpy()[:, axis].copy())
            real = (velocities[1] - velocities[0]) / 2
            assert abs(real[0]) < 0.2 * real[1]
            np.testing.assert_allclose(predicted[1], real[1], rtol=0.01)


def test_loaded_foot_with_light_tangent_dof_keeps_a_bounded_slip_response():
    # The normal supports 50 kg, but only the 1 kg foot moves tangentially.
    model = sm.Model(gravity=(0, 0, -10), ground=sm.Ground(friction=1.0))
    model.add_articulation(
        [
            sm.Link(name="carriage", joint="prismatic", axis=(0, 0, 1), mass=49),
            sm.Link(
                name="foot",
                joint="prismatic",
                parent=0,
                axis=(1, 0, 0),
                mass=1,
                shape=sm.Sphere(0.02),
                friction=1.0,
            ),
        ]
    )
    with sm.Sim(
        model, 2, dt=0.005, substeps=1, observables="contact_f", preset="newton"
    ) as sim:
        q = np.array([[0.019, 0], [0.2, 0]], dtype="f")
        sim.set_state(q)
        tape = sim.backward_proxy([("foot", (0, 0, 0), 0.02)], friction=1.0)
        tape.step()
        assert tape.normal_impulses[0, 0] > 0
        seed = np.array([[0, 1], [0, 1]], dtype="f")
        predicted = tape.backward(np.zeros_like(seed), seed)["qd"][:, 1]
        eps = 1e-3
        values = []
        for sign in (-1, 1):
            sim.set_state(q, sign * eps * seed)
            sim.step()
            values.append(sim.joint_qd.numpy()[:, 1].copy())
        measured = (values[1] - values[0]) / (2 * eps)
        np.testing.assert_allclose(measured, [0, 1], atol=0.05)
        np.testing.assert_allclose(predicted, measured, atol=0.05)


def test_edge_near_miss_gradient_recovers_support_in_the_hard_solver():
    with sm.Sim(
        foot_model(box=True),
        3,
        dt=0.005,
        substeps=8,
        contacts="pipeline",
        observables="contact_f",
    ) as sim:
        q = np.array([[0.54, 0.026], [-0.54, 0.026], [0.7, 0.026]], dtype="f")
        v = np.tile([0, -0.18], (3, 1)).astype("f")
        sim.set_state(q, v)
        proxy = sim.backward_proxy(
            [("foot", (0, 0, 0), 0.02)], box=((0, 0, -0.1), (0.5, 0.3, 0.1)), band=0.05
        )
        proxy.step()
        assert not len(sim.contact_forces)
        np.testing.assert_array_equal(proxy.normal_impulses, 0)
        zeros = np.zeros_like(q)
        grad = proxy.backward(
            zeros, zeros, grad_normal_impulse=np.ones((3, 1), dtype="f")
        )
        direction = grad["joint_torque"][:, 0]
        assert direction[0] < 0 < direction[1]
        assert direction[2] == 0
        np.testing.assert_allclose(direction[0], -direction[1], rtol=1e-4)
        # A finite action update should turn the near misses into supported landings.
        force = zeros.copy()
        force[:, 0] = 180 * np.sign(direction)
        sim.set_state(q, v)
        upward = np.zeros(3)
        for _ in range(8):
            sim.step(1, joint_torque=force)
            for row in sim.contact_forces:
                sign = (
                    1
                    if row["body_a"] % sim.links_per_world == sim.link_index("foot")
                    else -1
                )
                upward[row["world"]] += max(0, sign * row["force"][2]) * 0.005
        assert np.all(upward[:2] > 0.1), upward
        assert upward[2] == 0


def test_saturated_position_drive_and_repeated_probe_load():
    model = sm.Model(ground=sm.Ground()).add_articulation(
        [
            sm.Link(
                joint="prismatic",
                axis=(0, 0, 1),
                shape=sm.Sphere(0.02),
                stiffness=10.0,
                damping=0.1,
                effort_limit=0.5,
            )
        ]
    )
    with sm.Sim(model, 1, dt=0.005, observables="contact_f") as sim:
        sim.set_state(np.array([[0.02]], dtype="f"))
        site = (0, (0, 0, 0), 0.02)
        tape = sim.backward_proxy([site, site])
        seed = np.ones((1, 1), dtype="f")
        with pytest.raises(sm.SteelError):
            tape.backward(seed, seed)
        tape.step(3, target_pos=-10.0)
        loads = tape.normal_impulses
        np.testing.assert_allclose(loads[0, 0], loads[0, 1])
        assert loads.sum() > 0.1
        grad = tape.backward(0 * seed, seed)
        np.testing.assert_array_equal(grad["target_pos"], 0)
        np.testing.assert_array_equal(grad["target_vel"], 0)


def test_airborne_normal_impulse_pullback_against_smooth_proxy():
    # Real contact is absent. Check derivatives against the declared smooth law.
    model = sm.Model(gravity=(0, 0, 0)).add_articulation(
        [sm.Link(joint="prismatic", axis=(0, 0, 1), mass=2)]
    )
    dt, band = 0.01, 0.04
    with sm.Sim(model, 1, dt=dt, observables="contact_f") as sim:
        q, v = 0.03, -0.4
        sim.set_state(np.array([[q]], dtype="f"), np.array([[v]], dtype="f"))
        tape = sim.backward_proxy([(0, (0, 0, 0), 0.02)], band=band)
        tape.step()
        seed = np.zeros((1, 1), dtype="f")
        g = tape.backward(seed, seed, grad_normal_impulse=seed + 1)

        def impulse(q, v):
            gap = q - 0.02
            t = gap / band
            gate = 1 - t * t * (3 - 2 * t)
            a = -v - 0.25 * gap / dt
            return 2 * gate * 0.5 * (a + np.hypot(a, 0.03))

        eps = 1e-6
        dq = (impulse(q + eps, v) - impulse(q - eps, v)) / (2 * eps)
        dv = (impulse(q, v + eps) - impulse(q, v - eps)) / (2 * eps)
        np.testing.assert_allclose(g["q_tangent"][0, 0], dq, rtol=1e-3)
        np.testing.assert_allclose(g["qd"][0, 0], dv, rtol=1e-3)
        np.testing.assert_allclose(g["joint_torque"][0, 0], dv * dt / 2, rtol=1e-3)


def test_opposite_ends_of_a_rotating_link_have_opposite_support_gradients():
    model = sm.Model(gravity=(0, 0, 0)).add_articulation(
        [sm.Link(joint="revolute", axis=(0, 1, 0), parent_anchor=sm.Pose((0, 0, 0.01)))]
    )
    with sm.Sim(model, 2, dt=0.01, observables="contact_f") as sim:
        tape = sim.backward_proxy([(0, (0.25, 0, 0), 0), (0, (-0.25, 0, 0), 0)])
        tape.step()
        zeros = np.zeros((2, 1), dtype="f")
        grad = tape.backward(zeros, zeros, grad_normal_impulse=np.eye(2, dtype="f"))
        for key in ("q_tangent", "joint_torque"):
            left, right = grad[key][:, 0]
            assert left > 0
            np.testing.assert_allclose(left, -right, rtol=1e-5)


def test_reverse_two_separate_recorded_intervals():
    model = sm.Model(gravity=(0, 0, 0)).add_articulation(
        [sm.Link(joint="prismatic", axis=(1, 0, 0), mass=2)]
    )
    with sm.Sim(model, 1, dt=0.01, substeps=2) as sim:
        early, late = sim.backward_proxy(), sim.backward_proxy()
        early.step(joint_torque=0.5)
        late.step(joint_torque=-0.5)
        pos, vel = np.ones((1, 1), dtype="f"), np.zeros((1, 1), dtype="f")
        last = late.backward(pos, vel)
        first = early.backward(last["q_tangent"], last["qd"])
        # Semi-implicit position after four steps, force held two steps at a time.
        np.testing.assert_allclose(
            first["joint_torque"], 0.01**2 * (4 + 3) / 2, rtol=2e-4
        )
        np.testing.assert_allclose(
            last["joint_torque"], 0.01**2 * (2 + 1) / 2, rtol=2e-4
        )
