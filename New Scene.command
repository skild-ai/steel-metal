#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
export STEEL_EDITOR_BUILD=1
cd "$(dirname "$0")"

# Let SwiftPM track dependency overrides, including checkouts outside this directory.
if [ -n "${METAL_SIM_RENDERER_PATH:-}${STEEL_METAL_PATH:-}" ]; then
    exec swift run -c debug -j 3 --package-path Viewer steel-viewer edit "$@"
fi

products=Viewer/.build/debug
viewer="$products/steel-viewer"
renderer=Viewer/.build/checkouts/metal-sim-renderer
stamp=Viewer/.build/editor-launch.state

# macOS stat includes fractional modification times. Directory entries capture removals
# and renames. Following symlinks also covers resources linked into the source tree.
snapshot() {
    find -L -s "$@" -exec stat -L -f '%N %i %z %Fm' {} +
}

local_inputs=$(snapshot 'New Scene.command' Package.swift Sources Viewer/Package.swift Viewer/Sources)
lock_state=unresolved
if [ -f Viewer/Package.resolved ]; then
    lock_state=$(snapshot Viewer/Package.resolved)
fi

build_state() {
    printf '%s\n' "$local_inputs" "$lock_state" "$PWD" "${SDKROOT:-}" "${DEVELOPER_DIR:-}" &&
        compiler=$(xcrun --find swiftc) && stat -L -f '%N %i %z %Fm' "$compiler" &&
        snapshot "$renderer/Package.swift" "$renderer/Sources" \
            "$viewer" "$products"/*.bundle
}

if [ -f "$stamp" ] && [ -x "$viewer" ] && state=$(build_state) && [ "$state" = "$(cat "$stamp")" ]; then
    exec "$viewer" edit "$@"
fi

swift build -c debug -j 3 --package-path Viewer --product steel-viewer
if state=$(build_state); then
    pending=$(mktemp "$stamp.XXXXXX")
    printf '%s\n' "$state" > "$pending"
    mv -f "$pending" "$stamp"
fi
exec "$viewer" edit "$@"
