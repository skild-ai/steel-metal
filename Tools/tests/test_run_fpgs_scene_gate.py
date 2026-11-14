import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from Tools.run_fpgs_scene_gate import completed, main


class SceneGateEvidenceTests(unittest.TestCase):
    def test_contact_matrix_requires_complete_coverage_and_physical_gates(self):
        valid = [{"fixture": str(i), "backend": mode, "rate": rate, "variant": "hard",
                  "iterations": 12, "steps": rate, "passed": True,
                  "gates": [{"value": 0.001, "limit": 0.005}]}
                 for i in range(25) for mode in ("serial", "colored") for rate in (120, 240)]
        self.assertTrue(completed("contacts", valid, 100))
        self.assertFalse(completed("contacts", valid[:-1], 100))
        for change in ({"backend": "cpu"}, {"rate": 480}, {"variant": "baseline"},
                       {"iterations": 256}, {"steps": 0}, {"failure": "overflow"},
                       {"passed": False}, {"gates": []},
                       {"gates": [{"value": 0.02, "limit": 0.005}]},
                       {"gates": [{"value": float("nan"), "limit": 0.005}]}):
            trial = copy.deepcopy(valid)
            trial[0].update(change)
            self.assertFalse(completed("contacts", trial, 100), change)
        trial = copy.deepcopy(valid)
        trial[-1] = trial[0]
        self.assertFalse(completed("contacts", trial, 100))

    def test_pendulum_requires_both_modes_full_horizon_and_physical_bounds(self):
        valid = [{"mode": mode, "steps": 4800, "rate": 240, "iterations": 2,
                  "velocityIterations": 1, "energyScale": 57.5,
                  "peakEnergyIncrease": 0.17, "peakFreshPenetration": 0.0044,
                  "peakCompletedPenetration": 0.0044, "peakCarriedPenetration": 0.015,
                  "checkpoints": [{"step": s} for s in range(240, 4801, 240)]}
                 for mode in ("serial", "colored")]
        self.assertTrue(completed("pendulum", valid, 4800))
        self.assertFalse(completed("pendulum", valid[:1], 4800))
        for change in ({"mode": "serial"}, {"steps": 2400}, {"rate": 480},
                       {"iterations": 12}, {"velocityIterations": 2},
                       {"checkpoints": valid[0]["checkpoints"][:-1]},
                       {"energyScale": float("inf")}, {"energyScale": 0},
                       {"peakEnergyIncrease": 1.16}, {"peakEnergyIncrease": float("nan")},
                       {"peakFreshPenetration": 0.011}, {"peakCompletedPenetration": 0.011},
                       {"peakCompletedPenetration": float("nan")}):
            trial = copy.deepcopy(valid)
            trial[1].update(change)
            self.assertFalse(completed("pendulum", trial, 4800), change)

    def test_validated_pass_cannot_hide_native_failure(self):
        executions = []

        def run(command, **kwargs):
            if command[0] == "swift":
                return SimpleNamespace(returncode=0)
            env = kwargs["env"]
            validated = env.get("MTL_SHADER_VALIDATION") == "1"
            executions.append(validated)
            self.assertNotIn("FPGS_TRIAL", env)
            self.assertEqual(env.get("MTL_DEBUG_LAYER"), "1" if validated else None)
            records = [{"mode": mode, "trace": [{}] * (14 * 120), "maximumLift": 0.249,
                        "maximumHoldSlip": 0.0001, "maximumCompletedPenetration": 0.0002,
                        "maximumPalmTrackingError": 0.007, "maximumNormalCenterError": 0.0001,
                        "maximumEffortRatio": 1} for mode in ("serial", "colored")]
            Path(env["FPGS_ARTICULATED_GRASP_OUTPUT"]).write_text(json.dumps(records))
            kwargs["stdout"].write("Executed 1 test, with 0 failures\n" if validated else "FAILED\n")
            return SimpleNamespace(returncode=0 if validated else 1)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "gate"
            with patch("sys.argv", ["gate", "--output", str(output), "--case", "grasp-120-12"]), \
                    patch.dict("os.environ", {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1",
                                              "FPGS_TRIAL": "1"}), \
                    patch("Tools.run_fpgs_scene_gate.subprocess.run", side_effect=run), \
                    patch("Tools.run_fpgs_scene_gate.subprocess.check_output", return_value="test\n"):
                self.assertEqual(main(), 1)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(executions, [False, True])
            self.assertTrue(summary["complete"])
            self.assertEqual([r["passed"] for r in summary["results"]], [False, True])
            self.assertEqual([r["execution"] for r in summary["results"]], ["native", "validated"])

    def test_rotor_rejects_checkpoints_truncation_and_skipped_steps(self):
        valid = {"failure": "none", "peakSpeed": 20,
                 "samples": [{"step": i} for i in range(5)]}
        self.assertTrue(completed("rotor", valid, 4))
        for change in ({"failure": "incomplete checkpoint"},
                       {"samples": valid["samples"][:-1]},
                       {"samples": [{"step": i} for i in [0, 1, 1, 3, 4]]},
                       {"peakSpeed": 100}, {"peakSpeed": float("nan")}):
            self.assertFalse(completed("rotor", dict(valid, **change), 4))

    def test_conveyor_requires_full_duration_and_original_gap_gate(self):
        valid = [{"steps": 2400, "time": 10, "fullPeakClosureGap": 0.01,
                  "peakClosureGap": 0.001}]
        self.assertTrue(completed("conveyor", valid, 2400))
        for change in ({"time": 3}, {"steps": 720},
                       {"failure": "solver failed"},
                       {"fullPeakClosureGap": 0.02},
                       {"fullPeakClosureGap": float("nan")}):
            trial = copy.deepcopy(valid)
            trial[0].update(change)
            self.assertFalse(completed("conveyor", trial, 2400))
        self.assertFalse(completed("conveyor", [], 2400))

    def test_grasp_requires_both_modes_complete_hold_and_physical_gates(self):
        valid = [{"mode": mode, "trace": [{}] * 4, "maximumLift": 0.249,
                  "maximumHoldSlip": 0.0001, "maximumCompletedPenetration": 0.0002,
                  "maximumPalmTrackingError": 0.007, "maximumNormalCenterError": 0.0001,
                  "maximumEffortRatio": 1} for mode in ("serial", "colored")]
        self.assertTrue(completed("grasp", valid, 4))
        self.assertFalse(completed("grasp", valid[:1], 4))
        for change in ({"trace": [{}] * 3}, {"mode": "serial"}, {"maximumLift": 0.229},
                       {"maximumHoldSlip": 0.002}, {"maximumCompletedPenetration": 0.001},
                       {"maximumPalmTrackingError": float("nan")}, {"maximumEffortRatio": 1.01}):
            trial = copy.deepcopy(valid)
            trial[1].update(change)
            self.assertFalse(completed("grasp", trial, 4))


if __name__ == "__main__":
    unittest.main()
