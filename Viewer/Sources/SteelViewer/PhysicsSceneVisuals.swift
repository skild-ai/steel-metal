// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import AppKit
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

struct ConvexPieceColors {
    private var counts: [Int: Int] = [:]
    private(set) var hasCompound = false

    mutating func next(body: Int, base: SIMD3<Float>?) -> SIMD3<Float> {
        let ordinal = counts[body, default: 0]
        counts[body] = ordinal + 1
        if ordinal > 0 { hasCompound = true }
        let rgb = base ?? VisualScene.palette(max(0, body + 1))
        let tint = NSColor(srgbRed: CGFloat(rgb.x), green: CGFloat(rgb.y), blue: CGFloat(rgb.z), alpha: 1)
        let phase = (Double(ordinal) * 0.61803398875).truncatingRemainder(dividingBy: 1)
        let hue = (tint.hueComponent + 0.21 * (phase - 0.5) + 1).truncatingRemainder(dividingBy: 1)
        let variant = NSColor(
            calibratedHue: hue, saturation: max(0.48, tint.saturationComponent),
            brightness: 0.65 + 0.34 * Double(ordinal % 3) / 2, alpha: 1)
        let srgb = variant.usingColorSpace(.sRGB) ?? variant
        return SIMD3(Float(srgb.redComponent), Float(srgb.greenComponent), Float(srgb.blueComponent))
    }
}
