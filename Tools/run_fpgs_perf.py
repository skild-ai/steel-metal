#!/usr/bin/env python3
"""Run one benchmark only when Apple GPU utilization is low.

Example:
  python3 Tools/run_fpgs_perf.py -- swift test -c release --skip-build \
      --filter FPGSPerformanceTests.testMetalOneIterationRigidContactThroughput

Set FPGS_HEAVY=1 separately. Exit 75 means defer and do non-performance work;
unknown/unavailable utilization also defers. No competing process is stopped.
Use one benchmark per invocation so every measurement gets its own load check.
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time


def gpu_utilizations(text):
    return [int(value) for value in re.findall(
        r'"Device Utilization %"\s*=\s*(\d+)', text)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-load", type=int,
                        default=os.environ.get("FPGS_PERF_MAX_GPU_LOAD", "20"))
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not 0 <= args.max_load <= 100 or args.samples < 1:
        parser.error("supply a command, valid load threshold, and positive sample count")
    samples = []
    for index in range(args.samples):
        result = subprocess.run(["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-l"],
                                capture_output=True, text=True, check=False)
        values = gpu_utilizations(result.stdout) if result.returncode == 0 else []
        samples.append(max(values) if values else None)
        if index + 1 < args.samples:
            time.sleep(1)
    processes = subprocess.run(["ps", "-axo", "pid,pcpu,comm"],
                               capture_output=True, text=True, check=False)
    rows = processes.stdout.splitlines()[1:]
    rows.sort(key=lambda row: float(row.split(None, 2)[1]), reverse=True)
    ready = all(value is not None and value <= args.max_load for value in samples)
    ready = ready and processes.returncode == 0
    print(json.dumps({
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu_percent": samples, "max_load": args.max_load,
        "processes_readable": processes.returncode == 0,
        "top_cpu_processes": rows[:12], "command": command,
        "decision": "run" if ready else "defer",
    }), flush=True)
    if not ready:
        print("Performance run deferred: GPU busy or load/process data unavailable.",
              file=sys.stderr)
        return 75
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
