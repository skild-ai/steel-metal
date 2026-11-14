#!/usr/bin/env python3
"""Scene and articulated manipulation gate; known failures remain failures.

Builds release tests, checks native and validated Metal execution, and runs
all selected cases even if an earlier case fails. This is a physics gate, not
a benchmark. Run GPU timings separately through run_fpgs_perf.py.
Grasp cases check a ten-second hold plus approach, lift, placement and release
in both GPU modes. Pendulum checks twenty seconds in both modes; other scenes
check ten simulated seconds in colored mode. The contact matrix covers 25
fixtures at 120/240Hz in both GPU modes, including loaded and tiled sliding.
"""
import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "contacts": ("contacts", {}),
    "pendulum": ("pendulum", {}),
    "chainmail": ("rotor", {"FPGS_ROTOR_AUDIT_SCENE": "chainmail",
                            "FPGS_ROTOR_AUDIT_SCALE": "4"}),
    "bridge": ("rotor", {"FPGS_ROTOR_AUDIT_SCENE": "bridge"}),
    "gaudi": ("rotor", {"FPGS_ROTOR_AUDIT_SCENE": "gaudifunicular",
                        "FPGS_ROTOR_AUDIT_RATE": "480",
                        "FPGS_ROTOR_AUDIT_STEPS": "4800"}),
    "conveyor-forward": ("conveyor", {"FPGS_TREADMILL_SPEED": "1.2"}),
    "conveyor-reverse": ("conveyor", {"FPGS_TREADMILL_SPEED": "-1.2"}),
}
for rate in (120, 240):
    for iterations in (12, 16):
        CASES[f"grasp-{rate}-{iterations}"] = ("grasp", {
            "FPGS_NATIVE_RATE": str(rate), "FPGS_NATIVE_ITERS": str(iterations),
            "FPGS_NATIVE_VELOCITY_ITERS": "1", "FPGS_NATIVE_HOLD_SECONDS": "10"})


def completed(kind, data, steps):
    """Reject missing horizons/checkpoints even if the test process exits zero."""
    if kind == "contacts":
        if len(data) != 100:
            return False
        fixtures = {r.get("fixture") for r in data}
        actual = {(r.get("fixture"), r.get("backend"), r.get("rate"), r.get("variant")) for r in data}
        expected = set(product(fixtures, ("serial", "colored"), (120, 240), ("hard",)))
        return (len(fixtures) == 25 and actual == expected
                and all(r.get("passed") is True and not r.get("failure")
                        and r.get("iterations") == 12 and r.get("steps", 0) > 0
                        and r.get("gates") and all(math.isfinite(g.get("value", float("nan")))
                            and g["value"] <= g.get("limit", -float("inf")) for g in r["gates"])
                        for r in data))
    if kind == "pendulum":
        if len(data) != 2 or {r.get("mode") for r in data} != {"serial", "colored"}:
            return False
        for record in data:
            scale = record.get("energyScale", float("nan"))
            if not math.isfinite(scale) or scale <= 0:
                return False
            if not (record.get("steps") == steps == 4800
                    and record.get("rate") == 240
                    and record.get("iterations") == 2
                    and record.get("velocityIterations") == 1
                    and [s.get("step") for s in record.get("checkpoints", [])]
                        == list(range(240, steps + 1, 240))
                    and 0 <= record.get("peakEnergyIncrease", float("inf")) <= 0.02 * scale
                    and 0 <= record.get("peakFreshPenetration", float("inf")) <= 0.01
                    and 0 <= record.get("peakCompletedPenetration", float("inf")) <= 0.01):
                return False
        # Transporting witnesses with an old normal is a diagnostic, not an
        # overlap oracle after finite rotation. Gate independent completed SAT.
        return True
    if kind == "rotor":
        samples = data.get("samples", [])
        return (data.get("failure") == "none" and len(samples) == steps + 1
                and [s.get("step") for s in samples] == list(range(steps + 1))
                and data.get("peakSpeed", float("inf")) < 100)
    if kind == "grasp":
        if len(data) != 2 or {r.get("mode") for r in data} != {"serial", "colored"}:
            return False
        return all(len(r.get("trace", [])) == steps
                   and r.get("maximumLift", 0) > 0.23
                   and r.get("maximumHoldSlip", float("inf")) < 0.002
                   and r.get("maximumCompletedPenetration", float("inf")) < 0.001
                   and r.get("maximumPalmTrackingError", float("inf")) < 0.015
                   and r.get("maximumNormalCenterError", float("inf")) < 0.001
                   and r.get("maximumEffortRatio", float("inf")) <= 1.00001
                   for r in data)
    return (len(data) == 1 and data[0].get("steps") == steps
            and "failure" not in data[0]
            and abs(data[0].get("time", 0) - 10) < 1e-5
            and data[0].get("fullPeakClosureGap", float("inf")) < 0.02
            and data[0].get("peakClosureGap", float("inf")) < 0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path,
                        help="new directory for logs and traces (outside Git)")
    parser.add_argument("--scratch-path", type=Path, default=Path("/tmp/fpgs-scene-gate"))
    parser.add_argument("--case", action="append", choices=CASES, dest="cases")
    parser.add_argument("--max-load", type=int, default=20,
                        help="per-case GPU utilization threshold (0–100)")
    args = parser.parse_args()
    if not 0 <= args.max_load <= 100:
        parser.error("--max-load must be between 0 and 100")
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("store scene traces outside the repository")
    output.mkdir(parents=True, exist_ok=False)
    # Preserve /tmp versus /private/tmp spelling: changing Swift's scratch
    # path spelling invalidates the otherwise reusable compilation commands.
    scratch = args.scratch_path.absolute()
    # Ambient trial flags must never turn a production gate into an experiment.
    env = {k: v for k, v in os.environ.items() if not k.startswith("FPGS_")}
    env.pop("MTL_DEBUG_LAYER", None)
    env.pop("MTL_SHADER_VALIDATION", None)
    # A Python launcher can supply an unversioned SDKROOT that differs from
    # Swift's selected native SDK and breaks Metal protocol imports. This gate
    # builds/runs on the host; let the selected Swift toolchain choose its SDK.
    env.pop("SDKROOT", None)
    with (output / "build.log").open("w") as log:
        build = subprocess.run(["swift", "test", "-c", "release",
                                "--scratch-path", str(scratch),
                                "list"], cwd=ROOT,
                               env=env, stdout=log, stderr=subprocess.STDOUT)
    if build.returncode:
        print("Build failed; see", output / "build.log", flush=True)
        return 1
    bundle = scratch / "release/gpu-simPackageTests.xctest"
    results = []
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    selected = list(dict.fromkeys(args.cases or CASES))
    for name, execution in product(selected, ("native", "validated")):
        kind, overrides = CASES[name]
        run_name = name + "-" + execution
        trace = output / (run_name + ".json")
        case_env = dict(env)
        # Instrumentation can change floating-point code generation. A pass
        # with validation enabled cannot qualify the shipping GPU kernels.
        if execution == "validated":
            case_env.update(MTL_DEBUG_LAYER="1", MTL_SHADER_VALIDATION="1")
        if kind == "contacts":
            selector = "FPGSCrossBackendQualificationTests/testPhysicalQualificationMatrix"
            case_env.update(FPGS_QUALIFICATION_OUTPUT=str(trace), FPGS_QUALIFICATION_BACKENDS="serial,colored",
                            FPGS_QUALIFICATION_RATES="120,240", FPGS_QUALIFICATION_VARIANTS="hard",
                            FPGS_QUALIFICATION_ITERATIONS="12", FPGS_QUALIFICATION_STRICT="1")
        elif kind == "pendulum":
            selector = "FPGSPassivePendulumTests/testTwentySecondEnergyAndContactBounds"
            case_env.update(FPGS_PASSIVE_PENDULUM_OUTPUT=str(trace))
        elif kind == "rotor":
            selector = "FPGSClosureArmatureTests/testLiveRotorSceneEnergyAudit"
            case_env.update(FPGS_ROTOR_AUDIT_OUTPUT=str(trace),
                            FPGS_ROTOR_AUDIT_STEPS="2400", FPGS_ROTOR_AUDIT_RATE="240",
                            FPGS_ROTOR_AUDIT_COMPACT="1")
            step_key = "FPGS_ROTOR_AUDIT_STEPS"
        elif kind == "conveyor":
            selector = "FPGSKinematicRotationTests/testTreadmillTransport"
            case_env.update(FPGS_TREADMILL_TRANSPORT_OUTPUT=str(trace),
                            FPGS_TREADMILL_STEPS="2400", FPGS_TREADMILL_BOXES="48",
                            FPGS_TREADMILL_MODE="colored")
            step_key = "FPGS_TREADMILL_STEPS"
        else:
            selector = "FPGSArticulatedGraspTests/testArmPinchLiftHoldAndPlace"
            case_env.update(FPGS_ARTICULATED_GRASP_OUTPUT=str(trace))
        case_env.update(overrides)
        steps = (100 if kind == "contacts" else 4800 if kind == "pendulum" else
                 14 * int(case_env["FPGS_NATIVE_RATE"]) if kind == "grasp"
                 else int(case_env[step_key]))
        print("Running", run_name, "(10-second grasp hold, both GPU modes)" if kind == "grasp"
              else "(100 physical contact cases, both GPU modes)" if kind == "contacts"
              else "(20 simulated seconds, both GPU modes)" if kind == "pendulum"
              else "(10 simulated seconds, colored production)", flush=True)
        log_path = output / (run_name + ".log")
        with log_path.open("w") as log:
            run = subprocess.run(["python3", str(ROOT / "Tools/run_fpgs_perf.py"),
                                  "--max-load", str(args.max_load), "--",
                                  "xcrun", "xctest", "-XCTest", "PhysicsFPGSTests." + selector,
                                  str(bundle)], cwd=ROOT, env=case_env,
                                 stdout=log, stderr=subprocess.STDOUT)
        text = log_path.read_text()
        passed = run.returncode == 0 and "Executed 1 test, with 0 failures" in text
        passed = passed and not re.search(r"Test skipped|with [1-9][0-9]* tests? skipped", text)
        try:
            data = json.loads(trace.read_text())
            passed = completed(kind, data, steps) and passed
        except (OSError, ValueError, TypeError, AttributeError):
            passed = False
        results.append({"case": name, "execution": execution,
                        "passed": passed, "exitCode": run.returncode})
        (output / "summary.json").write_text(json.dumps({"sourceRevision": revision,
            "sourceStatus": dirty, "selectedCases": selected,
            "complete": len(results) == 2 * len(selected),
            "results": results}, indent=2) + "\n")
        print(run_name + (": PASS" if passed else ": FAIL"), flush=True)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
