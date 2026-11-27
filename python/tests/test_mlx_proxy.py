import numpy as np
import pytest
import steel_metal as sm

mx = pytest.importorskip("mlx.core")

from steel_metal.proxy_mlx import MLXRecording


def test_mlx_recording_matches_native_vjp_and_substep_contact_wrenches():
    model = sm.Model(ground=sm.Ground()).add_articulation(
        [
            sm.Link(joint="prismatic", axis=(1, 0, 0)),
            sm.Link(
                name="foot",
                parent=0,
                joint="prismatic",
                axis=(0, 0, 1),
                shape=sm.Sphere(0.02),
            ),
        ]
    )
    with sm.Sim(model, 3, dt=0.005, substeps=4, observables="contact_f") as sim:
        sim.set_state(
            np.array([[0, 0.02], [0, 0.02], [0, 0.2]], "f"),
            np.array([[0.15, 0], [-0.15, 0], [0, 0]], "f"),
        )
        start = sim.snapshot()
        tape = sim.backward_proxy([("foot", (0, 0, 0), 0.02)])
        tape.step()
        rec = MLXRecording(tape)
        normal, impulse, last = rec.contact
        np.testing.assert_allclose(np.asarray(normal), tape.normal_impulses)
        seeds = np.arange(6, dtype="f").reshape(3, 2) / 4
        load = np.ones((3, 1), "f")
        actual = rec.backward(
            mx.array(seeds), mx.array(-seeds), mx.array(load), mx.zeros((3, 1, 3))
        )
        expected = tape.backward(seeds, -seeds, grad_normal_impulse=load)
        np.testing.assert_allclose(
            np.asarray(actual), np.stack(list(expected.values())), rtol=2e-5, atol=1e-6
        )
        sim.restore(start)
        total = np.zeros((3, 3))
        for _ in range(4):
            sim.step(1)
            force = np.zeros_like(total)
            for row in sim.contact_forces:
                foot = sim.link_index("foot") + sim.links_per_world * row["world"]
                sign = int(row["body_a"] == foot) - int(row["body_b"] == foot)
                force[row["world"]] += sign * row["force"]
            total += force * 0.005
        np.testing.assert_allclose(
            np.asarray(impulse)[:, 0], total, rtol=1e-4, atol=2e-5
        )
        np.testing.assert_allclose(
            np.asarray(last)[:, 0],
            np.linalg.norm(force * 0.005, axis=-1),
            rtol=1e-4,
            atol=2e-5,
        )
        # Normal and vertical vector-impulse rewards have the same response at zero friction.
        tape = sim.backward_proxy([("foot", (0, 0, 0), 0.02)], friction=0.0)
        sim.restore(start)
        tape.step()
        rec = MLXRecording(tape)
        z = mx.zeros((3, 2))
        forces = mx.broadcast_to(mx.array([0.0, 0.0, 1.0]), (3, 1, 3))
        g = rec.backward(z, z, mx.zeros((3, 1)), forces)
        n = rec.backward(z, z, mx.ones((3, 1)), mx.zeros_like(forces))
        np.testing.assert_allclose(np.asarray(g), np.asarray(n), rtol=2e-5, atol=1e-6)
