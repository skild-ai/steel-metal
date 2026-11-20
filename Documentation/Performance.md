# Measuring Metal performance

Measure single-world latency in wall milliseconds per frame, including every requested substep and the wait for completion. For batch throughput, report worlds and world-frames per second. The scene, hardware, contact cadence, iteration count and submission mode belong with each result.

## Benchmarking

- Run GPU tests, captures and measurements under `Tools/gpu_lock.sh <command>`. It waits up to `STEEL_GPU_LOCK_WAIT` seconds (default 900) for the shared lock at `~/Library/Caches/steel-metal/gpu.lock`. Set `STEEL_GPU_LOCK` to override the lock path.
- Compare release builds with `Tools/ab_bench.py`. Keep scene settings and warm-up identical. Report paired ratios from the interleaved runs after discarding the first round.
- Use GPU timestamps and dispatch profiles to locate expensive stages. Use uninstrumented wall time for end-to-end comparisons. A capacity error invalidates the run. Increase the reported capacity and rerun from frame zero.

| Tool | What it does |
| --- | --- |
| `swift build -c release --product steel-bench` | builds `.build/release/steel-bench` |
| `steel-bench <scene folder or demo> [--frames N --warmup W --repeats R]` | wall and GPU ms per frame through the same solver construction as the viewer; prints the contact source, the detection cadence, rows and a state hash |
| `steel-bench <demo> --mode colored ...` | the same for a demo on the colored step, packed from its compiled model (`--profile`, `--pipelined`, `--capture-gputrace`, `--contacts-every-substep` and `--cadence substep` time the serial solvers and are refused) |
| `steel-bench --mode colored <scene folder>...` | a scene folder on the colored step with its exact geometry: paced frames, keep-warm, `--profile N` per stage (Documentation/Colored.md) |
| `--cadence substep` | one advance per substep with a download after each (the viewer's baked-target cadence) |
| `--pipelined`, `--idle <ms>` | non-blocking submission throughput; a sleep before each frame (GPU clock-down effect) |
| `--contacts automatic\|producer\|builtin`, `--no-sleep`, `--contacts-every-substep`, `--iterations N` | explicit variants |
| `--profile N` | per-dispatch GPU time (median of N instrumented frames) through `SteelDispatchProfiler`: one encoder per dispatch with stage-boundary timestamps; pipelines are labelled with their kernel names |
| `METAL_CAPTURE_ENABLED=1 steel-bench ... --capture-gputrace x.gputrace --capture-step F` | exactly one frame step in an `MTLCaptureScope`, with labelled command buffer, encoders and debug groups (substep > stage > sweep) |
| `xcrun xctrace record --template 'Metal System Trace' --all-processes ...` + `Tools/trace_frames.py <trace> steel-bench` | per command buffer: GPU span, busy/idle, gap between frames, host encoding, driver time, GPU performance state (`--launch` does not record the process's GPU work; `--all-processes` does) |
| `Tools/all_scenes.py <steel-bench> <scenes dir> out.jsonl` | every steel-webgpu scene folder |
| `Tools/capture_readme.py` | the README next to a capture |

For a stock colored folder, each release binary must load its own Metal resources. This
example runs the complete cup placement task in both checkouts. A failed placement invalidates
the timed run. Use the same command with the drawer folder, `--frames 841` and no `--task` to
time the full fork motion. Each result reports mean wall time per frame for one run.

```sh
Tools/gpu_lock.sh python3 Tools/ab_bench.py --colored-folder --rounds 4 --discard 1 --cooldown 0 \
  --variant "main=env STEEL_METAL_RESOURCES='$MAIN_RELEASE' '$MAIN_RELEASE/steel-bench'" \
  --variant "pr=env STEEL_METAL_RESOURCES='$PR_RELEASE' '$PR_RELEASE/steel-bench'" -- \
  "$STEEL_WEBGPU_SCENES/cup_unpacking" --contacts-every-substep --warmup 0 --frames 901 --task
```

## Reference workloads

- [Colored solver and contact cadence](Colored.md)
- [64-world cup task on Metal](ColoredThroughput.md)
- [4,096-world articulated robot benchmark](Throughput.md)
