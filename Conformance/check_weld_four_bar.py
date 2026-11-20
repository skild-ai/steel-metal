"""Replay Newton's welded four-bar on Metal and check the reactions on every link.

Run `export` in a pinned Newton environment, then `compare` in the Steel Metal
environment. Both commands take the same output directory. The export uses the
upstream weld model and independent analytic crank trajectory from test_link_break.
"""
import argparse
import json
from pathlib import Path

import numpy as np


DT = 0.001
STEPS = 250
ITERATIONS = 16


def export(folder):
    import newton
    from newton.tests.steel.test_link_break import _four_bar, _four_bar_reference, _four_bar_series
    from scene_export import export_scene

    builder, bodies, centers, hinges, _ = _four_bar("link")
    model = builder.finalize(device="cpu")
    model.request_state_attributes("body_parent_f")
    state, output, control = model.state(), model.state(), model.control()
    for initial in (state, output):
        newton.eval_fk(model, model.joint_q, model.joint_qd, initial)
    solver = newton.solvers.SolverSteel(model, iterations=ITERATIONS)
    export_scene(model, folder, name="welded_four_bar", solver_options={"solve_mode": "serial"},
                 fps=round(1 / DT), substeps=1, iterations=ITERATIONS, body_twist=state.body_qd.numpy(),
                 angular_damping=solver._rigid_body_angular_damping.numpy()[:model.body_count],
                 linear_damping=solver._rigid_body_linear_damping.numpy()[:model.body_count])
    poses, wrenches, rates = [], [], []
    for _ in range(STEPS):
        state.clear_forces()
        solver.step(state, output, control, None, DT)
        state, output = output, state
        # On CPU a NumPy view aliases one of the two live Newton state buffers.
        poses.append(state.body_q.numpy().copy())
        wrenches.append(state.body_parent_f.numpy().copy())
        rates.append(state.joint_qd.numpy().copy())

    angle, gap = _four_bar_series(poses, bodies, centers, hinges)
    times, reference_angle = _four_bar_reference(STEPS * DT, dt=DT / 2)
    exact = np.interp(DT * np.arange(1, STEPS + 1), times, reference_angle)
    error_deg = np.rad2deg(np.abs(np.unwrap(angle) - exact)).max()
    # These are Newton's own 1 ms analytic tolerances.
    assert error_deg < 0.6 and gap.max() < 1.5e-4, (error_deg, gap.max())
    print(f"Newton max crank error {error_deg:.4f} degrees, hinge gap {gap.max():.6g} m")
    np.savez_compressed(folder / "weld_reference.npz", labels=model.body_label, positions=np.asarray(poses)[:, :, :3],
                        wrenches=wrenches, rates=rates)


def compare(folder):
    import steel_metal as sm

    with np.load(folder / "weld_reference.npz", allow_pickle=False) as reference:
        for mode in ("serial", "colored"):
            with sm.Sim(sm.load(str(folder)), 1, solve_mode=mode, preset="newton", dt=DT,
                        iterations=ITERATIONS, observables=["body_parent_f"]) as sim:
                indices = [sim.link_index(str(label)) for label in reference["labels"]]
                position, wrench, rates = [], [], []
                for _ in range(STEPS):
                    sim.step()
                    position.append(sim.body_position.numpy()[0, indices, :3].copy())
                    wrench.append(sim.body_parent_f[0, indices].copy())
                    rates.append(sim.joint_qd.numpy()[0].copy())

            error = np.asarray(wrench) - reference["wrenches"]
            metrics = {
                "max_position_m": np.linalg.norm(position - reference["positions"], axis=-1).max(),
                "max_joint_speed_rad_s": np.abs(rates - reference["rates"]).max(),
                "max_parent_force_N": np.linalg.norm(error[:, :, :3], axis=-1).max(),
                "max_parent_torque_Nm": np.linalg.norm(error[:, :, 3:], axis=-1).max(),
            }
            print(mode, json.dumps({key: float(value) for key, value in metrics.items()}), flush=True)
            # Force and torque budgets are about 1% of their 10.37 N / 0.435 Nm reference peaks.
            limits = {"max_position_m": 5e-5, "max_joint_speed_rad_s": 0.01,
                      "max_parent_force_N": 0.1, "max_parent_torque_Nm": 0.005}
            for key, limit in limits.items():
                assert metrics[key] < limit, (mode, key, metrics[key], limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "compare"))
    parser.add_argument("folder", type=Path)
    options = parser.parse_args()
    (export if options.action == "export" else compare)(options.folder)
