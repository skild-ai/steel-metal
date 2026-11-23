"""Run matched task-level controls through both public Metal solvers."""
import importlib.util
import json
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[2] / "Conformance" / "functional_workloads.py"
spec = importlib.util.spec_from_file_location("functional_workloads", path)
workloads = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workloads)


@pytest.mark.parametrize("case", workloads.CASES)
@pytest.mark.parametrize("mode", ["serial", "colored"])
@pytest.mark.parametrize("active", [False, True], ids=["off", "on"])
def test_functional_workload(case, mode, active, record_property):
    if case == "four-bar" and not active:
        pytest.skip("loop closures cannot be released at run time")
    result = workloads.CASES[case](mode, 2, active)
    record_property("workload_result", json.dumps(result, allow_nan=False))
    assert result["passed"], result
