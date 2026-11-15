#!/bin/sh
# Run a command holding the exclusive GPU lock shared by every agent that measures or tests on
# this machine (Documentation/Performance.md). mkdir is atomic; the lock is released on exit.
#
#   Tools/gpu_lock.sh <command...>
#
# STEEL_GPU_LOCK names the lock directory (default ~/Library/Caches/steel-metal/gpu.lock, which
# survives reboots and session restarts). A waiter never spins on a lock it cannot take:
# - a lock whose owner process is gone is stale and is taken over;
# - waiting longer than STEEL_GPU_LOCK_WAIT seconds (default 900) fails, naming the owner;
# - a lock whose directory cannot be created at all fails at once.
LOCK=${STEEL_GPU_LOCK:-$HOME/Library/Caches/steel-metal/gpu.lock}
WAIT=${STEEL_GPU_LOCK_WAIT:-900}
mkdir -p "$(dirname "$LOCK")" || { echo "gpu_lock: cannot create $(dirname "$LOCK")" >&2; exit 2; }
waited=0
until mkdir "$LOCK" 2>/dev/null; do
    owner=$(cat "$LOCK/owner" 2>/dev/null)
    pid=$(echo "$owner" | awk '{print $2}')
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
        echo "gpu_lock: taking over a stale lock ($owner)" >&2
        rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
        continue
    fi
    if [ "$waited" -ge "$WAIT" ]; then
        echo "gpu_lock: gave up after ${waited}s; held by: ${owner:-unknown}" >&2
        exit 3
    fi
    sleep 5; waited=$((waited + 5))
done
echo "${STEEL_GPU_LOCK_OWNER:-agent} $$ $(date '+%F %T') $*" > "$LOCK/owner"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK"' EXIT INT TERM
"$@"
