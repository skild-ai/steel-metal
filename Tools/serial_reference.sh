#!/bin/sh
# State hashes of the serial solvers on a fixed list of scene folders and demos, kept outside the
# repository, so that a change meant to keep results can be checked against the commit before it:
#   Tools/serial_reference.sh record <scenes dir>
#   Tools/serial_reference.sh check <scenes dir>
# STEEL_REFERENCE names the folder (default ~/Library/Caches/steel-metal/reference).
# Each case is 60 frames from the start; equal hashes are bitwise-equal joint states.
MODE=${1:?record or check}
SCENES=${2:?the scenes directory}
REFERENCE=${STEEL_REFERENCE:-$HOME/Library/Caches/steel-metal/reference}
BENCH=$(dirname "$0")/../.build/release/steel-bench
mkdir -p "$REFERENCE" || exit 2
NOW=$(mktemp) || exit 2
trap 'rm -f "$NOW"' EXIT
run() {
    name=$1; shift
    hash=$("$BENCH" "$@" --frames 60 --warmup 0 --repeats 1 --json 2>/dev/null | sed -n 's/.*"state_hash":"\([0-9a-f]*\)".*/\1/p')
    echo "$name ${hash:-FAILED}" >> "$NOW"
}
# hand_stairs is left out: the serial solvers give it a different state on every run.
for scene in cup_unpacking plate_rack dominoes toy_piano jenga; do
    for response in immediate propagation; do
        run "$scene-$response-1" "$SCENES/$scene" --no-sleep --response $response
        run "$scene-$response-4" "$SCENES/$scene" --no-sleep --response $response --worlds 4
    done
    run "$scene-sleeping" "$SCENES/$scene"
done
for demo in pyramid armsweep chainmail fracture boxpile; do
    run "demo-$demo" "$demo"
    run "demo-$demo-4" "$demo" --worlds 4
done
if [ "$MODE" = record ]; then
    cp "$NOW" "$REFERENCE/serial.hashes"
    git -C "$(dirname "$0")/.." rev-parse HEAD > "$REFERENCE/serial.commit"
    echo "recorded $(wc -l < "$NOW" | tr -d ' ') cases at $(cut -c1-7 "$REFERENCE/serial.commit"), $(grep -c FAILED "$NOW") failed"
else
    if cmp -s "$NOW" "$REFERENCE/serial.hashes"; then
        echo "all $(wc -l < "$NOW" | tr -d ' ') cases identical to $(cut -c1-7 "$REFERENCE/serial.commit")"
    else
        diff "$REFERENCE/serial.hashes" "$NOW" | grep '^[<>]'
        exit 1
    fi
fi
