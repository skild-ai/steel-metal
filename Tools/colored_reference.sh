#!/bin/sh
# Body poses of every scene folder after 300 frames of the colored step, kept outside the
# repository so that a change to the kernels can be checked against the commit before it:
#   Tools/colored_reference.sh record <scenes dir>     writes the reference
#   Tools/colored_reference.sh check <scenes dir>      compares, byte for byte
# STEEL_REFERENCE names the folder (default ~/Library/Caches/steel-metal/reference).
# The colored step is deterministic run to run; a scene that differs has changed behaviour.
MODE=${1:?record or check}
SCENES=${2:?the scenes directory}
REFERENCE=${STEEL_REFERENCE:-$HOME/Library/Caches/steel-metal/reference}
BENCH=$(dirname "$0")/../.build/release/steel-bench
mkdir -p "$REFERENCE" || exit 2
NOW=$(mktemp -d) || exit 2
trap 'rm -rf "$NOW"' EXIT
same=0; differ=0; failed=0
for folder in "$SCENES"/*/; do
    name=$(basename "$folder")
    [ -f "$folder/scene.json" ] || continue
    out=$([ "$MODE" = record ] && echo "$REFERENCE/$name.poses" || echo "$NOW/$name.poses")
    rm -f "$out"
    "$BENCH" --mode colored "$folder" --frames 300 --warmup 0 --no-keep-warm --poses "$out" >/dev/null 2>&1
    if [ ! -s "$out" ]; then failed=$((failed + 1)); echo "no poses: $name"; continue; fi
    [ "$MODE" = record ] && continue
    if cmp -s "$out" "$REFERENCE/$name.poses"; then same=$((same + 1)); else differ=$((differ + 1)); echo "differs: $name"; fi
done
if [ "$MODE" = record ]; then
    git -C "$(dirname "$0")/.." rev-parse HEAD > "$REFERENCE/commit"
    echo "recorded $(ls "$REFERENCE"/*.poses | wc -l | tr -d ' ') scenes at $(cut -c1-7 "$REFERENCE/commit"), $failed without poses"
else
    echo "$same identical to $(cut -c1-7 "$REFERENCE/commit"), $differ differ, $failed without poses"
    [ "$differ" -eq 0 ]
fi
