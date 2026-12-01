// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SteelViewerRender

extension VisualScene {
    /// A stable color per body for shapes without an authored one.
    static func palette(_ index: Int) -> SIMD3<Float> {
        let colors: [SIMD3<Float>] = [
            SIMD3(0.80, 0.42, 0.25), SIMD3(0.27, 0.52, 0.78), SIMD3(0.40, 0.68, 0.40), SIMD3(0.85, 0.73, 0.30),
            SIMD3(0.60, 0.45, 0.75), SIMD3(0.30, 0.68, 0.70), SIMD3(0.78, 0.40, 0.52), SIMD3(0.62, 0.62, 0.66),
        ]
        return colors[index % colors.count]
    }
}
