#!/bin/sh
# Run a command holding the exclusive GPU lock shared by every agent that measures on this
# machine (Documentation/Performance.md): mkdir is atomic; the lock is released on exit.
#   STEEL_GPU_LOCK=/path/to/gpu.lock Tools/gpu_lock.sh <command...>
LOCK=${STEEL_GPU_LOCK:?set STEEL_GPU_LOCK to the lock directory}
until mkdir "$LOCK" 2>/dev/null; do sleep 10; done
echo "${STEEL_GPU_LOCK_OWNER:-perf} $$ $(date)" > "$LOCK/owner"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK"' EXIT INT TERM
# Never measure while tests, a WebGPU browser or a dev server run.
while pgrep -x xctest >/dev/null || pgrep -f "enable-unsafe-webgpu|node_modules/.bin/vp dev" >/dev/null; do sleep 10; done
"$@"
