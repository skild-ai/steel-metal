#!/usr/bin/env python3
"""Run steel-bench over every scene folder of steel-webgpu's assets (Documentation/Performance.md).

    all_scenes.py <steel-bench binary> <scenes dir> <out.jsonl> [extra steel-bench args...]

One `--json` run per scene (index.json order), default scene settings; failures are recorded
with their message. A short cooldown precedes every run (the GPU clocks back down between
scenes, as it would between viewer sessions).
"""
import json
import os
import subprocess
import sys
import time


def main():
    binary, scenes_dir, out = sys.argv[1:4]
    extra = sys.argv[4:]
    index = json.load(open(os.path.join(scenes_dir, 'index.json')))
    names = [e['name'] if isinstance(e, dict) else e for e in (index['scenes'] if isinstance(index, dict) else index)]
    with open(out, 'w') as f:
        for name in names:
            time.sleep(2)
            folder = os.path.join(scenes_dir, name)
            command = [binary, folder, '--frames', '120', '--warmup', '30', '--repeats', '1', '--json'] + extra
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=600)
                lines = [l for l in result.stdout.splitlines() if l.startswith('{')]
                record = json.loads(lines[-1]) if lines else {'scene': name, 'error': (result.stderr or result.stdout).strip()[-300:]}
            except subprocess.TimeoutExpired:
                record = {'scene': name, 'error': 'timeout after 600 s'}
            record['scene'] = name
            f.write(json.dumps(record) + '\n')
            f.flush()
            print(json.dumps(record)[:200], flush=True)


if __name__ == '__main__':
    main()
