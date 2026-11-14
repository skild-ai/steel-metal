import contextlib
import io
import subprocess
import unittest
from unittest import mock

from Tools import run_fpgs_perf


class GPUPreflightTests(unittest.TestCase):
    def test_reads_all_devices_and_rejects_missing_metrics(self):
        self.assertEqual(run_fpgs_perf.gpu_utilizations(
            '"Device Utilization %"=12\n"Device Utilization %" = 91'), [12, 91])
        self.assertEqual(run_fpgs_perf.gpu_utilizations('"Renderer Utilization %"=0'), [])

    def run_guard(self, gpu, process_status=0):
        calls = []

        def run(command, **kwargs):
            calls.append(command)
            if command[0] == "/usr/sbin/ioreg":
                return subprocess.CompletedProcess(command, 0, gpu, "")
            if command[0] == "ps":
                return subprocess.CompletedProcess(command, process_status,
                    "PID %CPU COMM\n 123 0.2 WindowServer\n", "")
            return subprocess.CompletedProcess(command, 7)

        with mock.patch.object(run_fpgs_perf.subprocess, "run", side_effect=run), \
             mock.patch("sys.argv", ["guard", "--samples", "1", "--", "benchmark"]), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = run_fpgs_perf.main()
        return result, calls

    def test_busy_or_unknown_load_never_starts_benchmark(self):
        for gpu in ['"Device Utilization %"=21', 'unavailable']:
            result, calls = self.run_guard(gpu)
            self.assertEqual(result, 75)
            self.assertNotIn(["benchmark"], calls)
        result, calls = self.run_guard('"Device Utilization %"=0', process_status=1)
        self.assertEqual(result, 75)
        self.assertNotIn(["benchmark"], calls)

    def test_idle_load_preserves_benchmark_exit_status(self):
        result, calls = self.run_guard('"Device Utilization %"=3')
        self.assertEqual(result, 7)
        self.assertEqual(calls[-1], ["benchmark"])

    def test_explicit_background_load_threshold(self):
        with mock.patch.dict(run_fpgs_perf.os.environ, {"FPGS_PERF_MAX_GPU_LOAD": "85"}):
            result, calls = self.run_guard('"Device Utilization %"=70')
            self.assertEqual(result, 7)
            self.assertEqual(calls[-1], ["benchmark"])
            result, calls = self.run_guard('"Device Utilization %"=86')
            self.assertEqual(result, 75)
            self.assertNotIn(["benchmark"], calls)


if __name__ == "__main__":
    unittest.main()
