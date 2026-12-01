// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import MetalSimRenderer

/// What the renderer's Fast (raster) path spends GPU time on, as switches for the settings panel.
///
/// The defaults keep a frame under 3 ms of renderer time (CPU encode plus GPU) at the window's
/// default size on an M5 (measured with Metal System Trace: Main PBR pass 1.7 ms, edge
/// antialiasing 0.6 ms, shadow map 0.2 ms at 2560x1600). The heavier effects are opt-in: GTAO costs
/// about 5.6 ms more there, contact shadows 0.75 ms (plus a 0.13 ms surface prepass either needs).
public struct RenderQuality: Equatable, Sendable {
    /// Half-resolution ground-truth ambient occlusion.
    public var ambientOcclusion = false
    /// Short screen-space contact-shadow rays that supplement the shadow map.
    public var contactShadows = false
    /// Display-space edge antialiasing (one shaded sample per pixel). Off: 4x multisampling.
    public var edgeAntialiasing = true
    /// Pixels drawn per point of the window: 1 is native on a Retina display (4x the pixels of 0.5).
    public var resolutionScale: Double = 1
    /// The renderer's checker ground plane (when the scene has a ground).
    public var groundPlane = true

    /// The render path as running, for the HUD: "Fast raster, 100%, edge AA, shadow map; GTAO off,
    /// contact shadows off".
    public var summary: String {
        var on = [
            "Fast raster", "\(Int((resolutionScale * 100).rounded()))%",
            edgeAntialiasing ? "edge AA" : "4x MSAA", "shadow map",
        ]
        var off: [String] = []
        if ambientOcclusion { on.append("GTAO") } else { off.append("GTAO") }
        if contactShadows { on.append("contact shadows") } else { off.append("contact shadows") }
        if !groundPlane { off.append("ground") }
        return on.joined(separator: ", ") + (off.isEmpty ? "" : "; off: " + off.joined(separator: ", "))
    }

    public static let resolutionScales: ClosedRange<Double> = 0.25...1

    public init() {}

    /// The renderer's own defaults (GTAO and contact shadows on): what headless capture draws, so
    /// its images stay as they were before the window's Fast defaults.
    public static var reference: RenderQuality {
        var quality = RenderQuality()
        quality.ambientOcclusion = true
        quality.contactShadows = true
        return quality
    }

    /// The quality given by `STEEL_VIEWER_RENDER` (`ao=1,contact=1,aa=0,scale=1,ground=0`), on top of
    /// the defaults; for measurements.
    public static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment,
        base: RenderQuality = RenderQuality()
    ) -> RenderQuality {
        var quality = base
        guard let value = environment["STEEL_VIEWER_RENDER"] else { return quality }
        for item in value.split(separator: ",") {
            let pair = item.split(separator: "=", maxSplits: 1).map(String.init)
            guard pair.count == 2, let number = Double(pair[1]) else { continue }
            switch pair[0] {
            case "ao": quality.ambientOcclusion = number != 0
            case "contact": quality.contactShadows = number != 0
            case "aa": quality.edgeAntialiasing = number != 0
            case "ground": quality.groundPlane = number != 0
            case "scale":
                quality.resolutionScale = min(max(number, resolutionScales.lowerBound), resolutionScales.upperBound)
            default: continue
            }
        }
        return quality
    }

    /// Applies the switches to renderer options (the scene decides whether there is a ground).
    func apply(to options: inout GPUSimRenderOptions, sceneHasGround: Bool) {
        options.ambientOcclusion = ambientOcclusion
        options.contactShadows = contactShadows
        options.edgeAntialiasing = edgeAntialiasing
        options.fastSampleCount = edgeAntialiasing ? 1 : 4
        options.showsGroundPlane = sceneHasGround && groundPlane
    }
}
