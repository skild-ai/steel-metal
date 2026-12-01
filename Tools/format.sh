#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

# Formats every Swift, Metal and C source of the repository in place: Swift with swift-format
# (.swift-format), Metal shaders and the C ABI with clang-format (.clang-format; the shaders are
# read as C++, since clang-format does not know the .metal extension).
#
#   Tools/format.sh           format in place
#   Tools/format.sh --check   list the files that are not formatted, and fail if there are any
set -e
cd "$(dirname "$0")/.."
clang_format=$(xcrun --find clang-format)
check=0
[ "$1" = "--check" ] && check=1
status=0

formatted() {
    case "$1" in
        *.swift) swift format format --configuration .swift-format "$1" ;;
        *) "$clang_format" --style=file --assume-filename=shader.cpp < "$1" ;;
    esac
}

for file in $(git ls-files '*.swift' '*.metal' '*.h' '*.c'); do
    result=$(formatted "$file")
    [ "$result" = "$(cat "$file")" ] && continue
    if [ $check = 1 ]; then
        echo "not formatted: $file"
        status=1
    else
        printf '%s\n' "$result" > "$file"
    fi
done
exit $status
