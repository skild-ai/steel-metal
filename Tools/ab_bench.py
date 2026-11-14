#!/usr/bin/env python3
"""Interleaved A/B timing of steel-bench variants (Documentation/Performance.md).

    ab_bench.py --rounds 4 --cooldown 5 --variant before='/path/a/steel-bench' \
        --variant after='/path/b/steel-bench' -- <steel-bench arguments>

The metal-perf acceptance protocol: ABBA order (round r runs the variants forward when r is even,
reversed when odd), an idle cooldown before every run, round 1 discarded as warm-up, per-run
medians of wall and GPU ms per frame (steel-bench --json), and paired ratios against the first
variant (geometric mean over the kept rounds, plus the per-round ratios and the best-run ratio).
A variant is a command prefix; the shared steel-bench arguments follow `--`. Prints one JSON
line per run and a summary table.
"""
import argparse
import json
import math
import shlex
import statistics
import subprocess
import sys
import time


def run(command):
    out = subprocess.run(command, shell=True, capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if l.startswith('{')]
    if out.returncode != 0 or not lines:
        sys.exit(f'failed: {command}\n{out.stdout}\n{out.stderr}')
    return json.loads(lines[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', action='append', required=True, help='name=command prefix')
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--cooldown', type=float, default=5.0)
    parser.add_argument('--discard', type=int, default=1)
    parser.add_argument('rest', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    shared = ' '.join(shlex.quote(a) for a in args.rest if a != '--')
    variants = [v.split('=', 1) for v in args.variant]
    results = {name: [] for name, _ in variants}
    for r in range(args.rounds):
        order = variants if r % 2 == 0 else list(reversed(variants))
        for name, prefix in order:
            time.sleep(args.cooldown)
            record = run(f'{prefix} {shared} --json')
            record.update(variant=name, round=r)
            print(json.dumps(record), flush=True)
            results[name].append(record)
    base = variants[0][0]
    kept = range(args.discard, args.rounds)
    print(f'\n{len(kept)} rounds kept (discarded {args.discard}), cooldown {args.cooldown} s, ABBA order')
    print(f'{"variant":12s} {"wall ms/frame":>14s} {"GPU ms/frame":>13s} {"wall ratio (geomean)":>21s}  per-round  best-run')
    for name, _ in variants:
        walls = [results[name][r]['wall_ms_per_frame'] for r in kept]
        gpus = [results[name][r]['gpu_ms_per_frame'] for r in kept]
        ratios = [results[name][r]['wall_ms_per_frame'] / results[base][r]['wall_ms_per_frame'] for r in kept]
        geomean = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        best = min(walls) / min(results[base][r]['wall_ms_per_frame'] for r in kept)
        print(f'{name:12s} {statistics.median(walls):14.3f} {statistics.median(gpus):13.3f} {geomean:21.3f}  '
              + ' '.join(f'{x:.2f}' for x in ratios) + f'  {best:.3f}')


if __name__ == '__main__':
    main()
