// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Contact geometry before solver-specific reduction and row construction.
/// The native layout determines the count unit and interpretation of records.
struct SteelMetalManifolds<Records> {
    let records: Records
    let capacity: Int
    let count: Count

    enum Count {
        case host(Int)
        case device(MTLBuffer, byteOffset: Int)
    }
}
