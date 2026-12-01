#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-frame breakdown of a Metal System Trace of one process (Documentation/Performance.md).

    trace_frames.py <file.trace> <process-name-substring> [--detail N]

Exports the needed tables with `xctrace export` (next to the trace, cached), keeps the rows of
the process, and treats every command buffer as one frame (steel-bench submits one command buffer
per frame). Per command buffer it reports:
  - GPU span (first GPU interval start to last end), GPU busy (union of intervals), GPU idle
    inside the span, number of GPU intervals (the driver merges consecutive compute encoders),
  - host encoding time (app "Encoding" intervals of the command buffer's encoders),
  - driver processing time, CPU-to-GPU latency of the first interval,
  - the gap from the previous command buffer's GPU end to this one's GPU start (GPU idle between
    frames, which is where the host waits, downloads and encodes),
  - the GPU performance state(s) active during the span.
Prints medians over all frames, then N detailed frames (every GPU interval with its offset).
"""
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xctrace_table import rows  # noqa: E402

TABLES = ['metal-gpu-intervals', 'metal-driver-intervals', 'metal-application-intervals',
          'gpu-performance-state-intervals']


def export(trace, table):
    out = os.path.join(os.path.dirname(os.path.abspath(trace)),
                       os.path.basename(trace).replace('.trace', '') + '-' + table + '.xml')
    if not os.path.exists(out):
        xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{table}"]'
        with open(out, 'w') as f:
            subprocess.run(['xcrun', 'xctrace', 'export', '--input', trace, '--xpath', xpath],
                           stdout=f, check=True)
    return rows(out)


def ns(value):
    return int(value[1]) if value and value[1] is not None else None


def union(intervals):
    total, end = 0, None
    for s, e in sorted(intervals):
        if end is None or s > end:
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total


def main():
    trace, process = sys.argv[1], sys.argv[2]
    detail = int(sys.argv[sys.argv.index('--detail') + 1]) if '--detail' in sys.argv else 1
    mine = lambda r: r.get('process', (None,))[0] and process in r['process'][0]
    gpu = [r for r in export(trace, 'metal-gpu-intervals') if mine(r)]
    driver = [r for r in export(trace, 'metal-driver-intervals') if mine(r)]
    app = [r for r in export(trace, 'metal-application-intervals') if mine(r)]
    states = export(trace, 'gpu-performance-state-intervals')

    frames = {}
    for r in gpu:
        cb = r['cmdbuffer-id'][0]
        start, duration = ns(r['start']), ns(r['duration'])
        f = frames.setdefault(cb, {'intervals': [], 'latency': None})
        f['intervals'].append((start, start + duration, r['event-label'][0].split('(')[0].strip(),
                               r['channel-name'][0]))
        lat = ns(r['start-latency'])
        if lat is not None and (f['latency'] is None or start < min(i[0] for i in f['intervals'])):
            f['latency'] = lat
    ordered = sorted(frames.items(), key=lambda kv: min(i[0] for i in kv[1]['intervals']))
    driver_cb = sorted((ns(r['start']), ns(r['duration'])) for r in driver
                       if r['event-type'][0] == 'Command Buffer')
    encoding = sorted((ns(r['start']), ns(r['duration'])) for r in app if r['event-type'][0] == 'Encoding')
    state_spans = [(ns(r['start']), ns(r['start']) + ns(r['duration']), r['gpu-performance-state'][0])
                   for r in states]

    table = []
    previous_end = None
    for cb, f in ordered:
        iv = f['intervals']
        start, end = min(i[0] for i in iv), max(i[1] for i in iv)
        busy = union([(s, e) for s, e, _, _ in iv])
        enc = sum(d for s, d in encoding if previous_end is not None and previous_end <= s < end)
        drv = sum(d for s, d in driver_cb if previous_end is not None and previous_end <= s < end)
        modes = {}
        for s, e, name in state_spans:
            overlap = min(e, end) - max(s, start)
            if overlap > 0:
                modes[name] = modes.get(name, 0) + overlap
        table.append({'cb': cb, 'start': start, 'span': end - start, 'busy': busy, 'idle': end - start - busy,
                      'intervals': len(iv), 'gap': None if previous_end is None else start - previous_end,
                      'latency': f['latency'], 'encode': enc, 'driver': drv, 'states': modes, 'iv': iv})
        previous_end = end

    steady = table[len(table) // 5:]  # drop warm-up
    def med(key):
        values = [t[key] for t in steady if t[key] is not None]
        return statistics.median(values) / 1e6 if values else float('nan')
    print(f'{trace}: {len(table)} command buffers of "{process}", medians over the last {len(steady)}')
    print(f'  GPU span per command buffer   {med("span"):.3f} ms')
    print(f'  GPU busy (interval union)     {med("busy"):.3f} ms')
    print(f'  GPU idle inside the span      {med("idle"):.3f} ms')
    print(f'  GPU intervals per buffer      {statistics.median(t["intervals"] for t in steady):.0f}')
    print(f'  GPU gap since previous buffer {med("gap"):.3f} ms  (host wait + readback + encode + submit)')
    print(f'  CPU-to-GPU latency (first)    {med("latency"):.3f} ms')
    print(f'  host encoding in that gap     {med("encode"):.3f} ms')
    print(f'  driver command-buffer work    {med("driver"):.3f} ms')
    totals = {}
    for t in steady:
        for k, v in t['states'].items():
            totals[k] = totals.get(k, 0) + v
    all_state = sum(totals.values()) or 1
    print('  GPU performance state during spans: '
          + ', '.join(f'{k} {100 * v / all_state:.0f}%' for k, v in sorted(totals.items(), key=lambda kv: -kv[1])))
    for t in steady[len(steady) // 2: len(steady) // 2 + detail]:
        print(f'  frame {t["cb"]}: span {t["span"] / 1e6:.3f} ms, gap before {(t["gap"] or 0) / 1e6:.3f} ms')
        for s, e, label, channel in sorted(t['iv']):
            print(f'    +{(s - t["start"]) / 1e3:8.1f} us  {(e - s) / 1e3:8.1f} us  {channel:8s} {label[:110]}')


if __name__ == '__main__':
    main()
