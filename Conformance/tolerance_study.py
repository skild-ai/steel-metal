# SPDX-License-Identifier: Apache-2.0
"""Measure how far float32-sized disturbances move each golden, and derive tolerances.json from it.

    .venv/bin/python tolerance_study.py            # all scenes, writes tolerance_study.json + tolerances.json
    .venv/bin/python tolerance_study.py box_drop   # selected scenes (tolerances.json is merged)

Two disturbances, three seeds each, against the unperturbed run:

- ``start``: the initial joint_q / joint_qd moved by U(-1e-7, 1e-7) (absolute, about one float32 ulp
  at 1 m), then the run is left alone.
- ``every_step``: after every step joint_q / joint_qd become x (1 + U(-1e-7, 1e-7)) + U(-1e-8, 1e-8),
  about the round-off a second float32 implementation (other summation order, FMA contraction,
  other transcendental functions) adds per step. This is the model behind the tolerances.

For each window [0, h], h in WINDOWS, the maximum over the window of each metric is kept (maximum
over seeds). tolerances.json then takes, per scene, the longest window whose every_step position
deviation stays at most CHAOS_POS (beyond it the scene is chaotic at float32 round-off and only
qualitative checks make sense) and sets each tolerance to SAFETY x the observed value, rounded
up to 1, 2 or 5 x 10^n and at least FLOOR.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import golden_scenes as gs  # noqa: E402
from check_golden import diff_series  # noqa: E402
from export_golden import simulate  # noqa: E402

SEEDS = (1, 2, 3)
START_EPS = 1e-7
STEP_REL, STEP_FLOOR = 1e-7, 1e-8
WINDOWS = (1, 10, 60, 120, 240)
SAFETY = 10.0
CHAOS_POS = 1e-4  # m: every_step deviation above this marks the end of the comparable horizon
FLOOR = {
    "body_pos": 1e-6,
    "body_rot": 1e-6,
    "body_lin_vel": 1e-5,
    "body_ang_vel": 1e-5,
    "joint_q": 1e-6,
    "joint_qd": 1e-5,
}


def nice_ceil(x):
    if x <= 0:
        return 0.0
    e = math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if m * 10.0**e >= x * (1 - 1e-12):
            return float(f"{m * 10.0**e:.0e}")
    return float(f"{10.0 ** (e + 1):.0e}")


def windows_of(series, steps):
    out = {}
    for h in sorted(set(WINDOWS) | {steps}):
        if h <= steps:
            out[h] = {k: float(v[: h + 1].max()) for k, v in series.items()}
    return out


def study(name):
    spec = gs.SCENES[name]
    _, _, ref = simulate(spec)
    res = {}
    for mode in ("start", "every_step"):
        acc = None
        for seed in SEEDS:
            if mode == "start":
                _, _, rec = simulate(spec, perturb=(seed, START_EPS))
            else:
                _, _, rec = simulate(spec, noise=(seed, STEP_REL, STEP_FLOOR))
            w = windows_of(diff_series(rec, ref), spec.steps)
            if acc is None:
                acc = w
            else:
                for h in w:
                    for k in w[h]:
                        acc[h][k] = max(acc[h][k], w[h][k])
        res[mode] = acc
    return res


def derive(name, res):
    steps = gs.SCENES[name].steps
    every = res["every_step"]
    horizon = max([h for h in every if every[h]["body_pos"] <= CHAOS_POS] or [min(every)])
    obs = every[horizon]
    tol = {k: max(nice_ceil(SAFETY * obs[k]), FLOOR[k]) for k in FLOOR}
    one = {k: max(nice_ceil(SAFETY * every[1][k]), FLOOR[k]) for k in FLOOR}
    return {
        "horizon": horizon,
        "chaotic_after_horizon": horizon < steps,
        "accumulated": tol,
        "reproduce": tol,
        "one_step": one,
    }


def main(argv):
    names = argv or list(gs.SCENES)
    study_path = HERE / "tolerance_study.json"
    tol_path = HERE / "tolerances.json"
    # The file holds {"meta": ..., "scenes": {...}}; merge into its scenes.
    all_study = json.loads(study_path.read_text()).get("scenes", {}) if study_path.exists() else {}
    tolerances = json.loads(tol_path.read_text()) if tol_path.exists() else {}
    tolerances.setdefault("scenes", {})
    for name in names:
        res = study(name)
        all_study[name] = res
        # Fixed engineering bounds cover the complete task, independent of perturbation sensitivity.
        if tolerances["scenes"].get(name, {}).get("basis") != "functional":
            tolerances["scenes"][name] = derive(name, res)
        print(name, json.dumps(tolerances["scenes"][name]), flush=True)
    all_study = dict(sorted(all_study.items()))
    meta = {
        "about": "Max deviation from the unperturbed run, per window [0, h] of steps, max over seeds. See tolerance_study.py.",
        "seeds": list(SEEDS),
        "start_eps": START_EPS,
        "every_step_rel": STEP_REL,
        "every_step_floor": STEP_FLOOR,
        "metrics": {
            "body_pos": "max |p_a - p_b| over bodies [m] (body origin, body_q[:3])",
            "body_rot": "max rotation angle of q_a^-1 q_b over bodies [rad]",
            "body_lin_vel": "max |v_a - v_b| over bodies [m/s] (body_qd[:3], COM velocity, world)",
            "body_ang_vel": "max |w_a - w_b| over bodies [rad/s] (body_qd[3:], world)",
            "joint_q": "max abs difference over joint_q entries [m, rad or quaternion units]",
            "joint_qd": "max abs difference over joint_qd entries [m/s or rad/s]",
        },
    }
    study_path.write_text(json.dumps({"meta": meta, "scenes": all_study}, indent=1) + "\n")
    tolerances["scenes"] = dict(sorted(tolerances["scenes"].items()))
    tolerances["about"] = (
        "Per-scene tolerances for comparing a float32 Steel implementation with the goldens, derived by "
        "tolerance_study.py: accumulated = free-running comparison of every recorded step up to 'horizon'; "
        "reproduce = Newton rerun on another machine or Warp/LLVM build (same numbers); one_step = a single "
        "step started from golden row k compared with row k + 1 (every_step study at h = 1). See README.md. "
        "The driven_four_bar uses engineering acceptance bounds for a 40 cm mechanism over three seconds "
        "and separate reproduction bounds."
    )
    tolerances["derivation"] = {"safety": SAFETY, "chaos_pos": CHAOS_POS, "floor": FLOOR, "windows": list(WINDOWS)}
    tolerances.pop("one_step", None)
    tol_path.write_text(json.dumps(tolerances, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
