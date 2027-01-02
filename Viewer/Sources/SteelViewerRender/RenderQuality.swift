// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import MetalSimRenderer

/// What the renderer spends GPU time on, as switches for the settings panel.
///
/// The Fast (raster) defaults keep a frame under 3 ms of renderer time (CPU encode plus GPU) at the
/// window's default size on an M5 (measured with Metal System Trace: Main PBR pass 1.7 ms, edge
/// antialiasing 0.6 ms, shadow map 0.2 ms at 2560x1600). The heavier Fast effects are opt-in: GTAO
/// costs about 5.6 ms more there, contact shadows 0.75 ms (plus a 0.13 ms surface prepass either
/// needs). Switching `mode` to `.hq` selects Metal ray tracing with configurable bounce counts,
/// ray budgets, and denoiser (Off / MetalFX / OIDN 3).
public struct RenderQuality: Equatable, Sendable {
    public enum Mode: String, CaseIterable, Sendable {
        case fast
        case hq
    }

    public enum HQDenoiser: String, CaseIterable, Sendable {
        case off
        case metalFX
        case oidn
    }

    /// Fast rasterization or HQ ray tracing (`metal-sim-renderer` `qualityBeta`).
    public var mode: Mode = .fast
    /// Half-resolution ground-truth ambient occlusion (Fast mode).
    public var ambientOcclusion = false
    /// Short screen-space contact-shadow rays that supplement the shadow map (Fast mode).
    public var contactShadows = false
    /// Display-space edge antialiasing (one shaded sample per pixel). Off: 4x multisampling (Fast mode).
    public var edgeAntialiasing = true
    /// Pixels drawn per point of the window: 1 is native on a Retina display (4x the pixels of 0.5).
    public var resolutionScale: Double = 1
    /// The renderer's checker ground plane (when the scene has a ground).
    public var groundPlane = true
    /// HQ denoiser selection: Off, MetalFX, or OIDN 3.
    public var hqDenoiser: HQDenoiser = .metalFX
    /// HQ diffuse path bounce count (1...8).
    public var hqDiffuseBounces: Int = 2
    /// HQ dielectric transmission bounce budget (0 = off, or 2...32).
    public var hqTransmissionBounces: Int = 12
    /// HQ diffuse samples per pixel (0 = adaptive auto, or 1...64).
    public var hqDiffuseSamples: Int = 0
    /// HQ directional shadow samples per pixel (1...64).
    public var hqShadowSamples: Int = 1
    /// HQ specular reflection samples per pixel (1...64).
    public var hqReflectionSamples: Int = 1
    /// HQ internal tracing scale relative to output resolution (0.5...1.0).
    public var hqReconstructionScale: Double = 0.67

    /// The render path as configured, for the HUD.
    public var summary: String { summary(activeDenoiser: nil) }

    /// The render path as running, for the HUD, using the renderer's `activeDenoiser` when HQ
    /// denoising is enabled so fallbacks (e.g. OIDN 3 -> MetalFX for unsupported dimensions) are
    /// reflected accurately.
    public func summary(activeDenoiser: GPUSimDenoiser?) -> String {
        let pct = "\(Int((resolutionScale * 100).rounded()))%"
        if mode == .hq {
            let effectiveDenoiser: HQDenoiser
            if hqDenoiser == .off {
                effectiveDenoiser = .off
            } else if let activeDenoiser {
                effectiveDenoiser = activeDenoiser == .oidn3 ? .oidn : .metalFX
            } else {
                effectiveDenoiser = hqDenoiser
            }
            let denoiserName: String
            switch effectiveDenoiser {
            case .off: denoiserName = "denoiser off"
            case .metalFX: denoiserName = "MetalFX"
            case .oidn: denoiserName = "OIDN 3"
            }
            var parts = [
                "HQ ray tracing", pct,
                "\(hqDiffuseBounces) diffuse bounce\(hqDiffuseBounces == 1 ? "" : "s")",
                denoiserName,
            ]
            if !groundPlane { parts.append("ground off") }
            return parts.joined(separator: ", ")
        }
        var on = [
            "Fast raster", pct,
            edgeAntialiasing ? "edge AA" : "4x MSAA", "shadow map",
        ]
        var off: [String] = []
        if ambientOcclusion { on.append("GTAO") } else { off.append("GTAO") }
        if contactShadows { on.append("contact shadows") } else { off.append("contact shadows") }
        if !groundPlane { off.append("ground") }
        return on.joined(separator: ", ") + (off.isEmpty ? "" : "; off: " + off.joined(separator: ", "))
    }

    public static let resolutionScales: ClosedRange<Double> = 0.25...1
    public static let hqDiffuseBounceRange: ClosedRange<Int> = 1...8
    public static let hqTransmissionBounceRange: ClosedRange<Int> = 0...32
    public static let hqDiffuseSampleRange: ClosedRange<Int> = 0...64
    public static let hqSampleRange: ClosedRange<Int> = 1...64
    public static let hqReconstructionScales: ClosedRange<Double> = 0.5...1

    public init() {}

    /// The renderer's own defaults (GTAO and contact shadows on): what headless capture draws, so
    /// its images stay as they were before the window's Fast defaults.
    public static var reference: RenderQuality {
        var quality = RenderQuality()
        quality.ambientOcclusion = true
        quality.contactShadows = true
        return quality
    }

    /// The quality given by `STEEL_VIEWER_RENDER`
    /// (`mode=hq,denoiser=oidn,bounces=3,transmission=12,diffuse_samples=0,shadow_samples=1,reflection_samples=1,hq_scale=0.67,ao=1,contact=1,aa=0,scale=1,ground=0`),
    /// on top of the defaults; for measurements.
    public static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment,
        base: RenderQuality = RenderQuality()
    ) throws -> RenderQuality {
        var quality = base
        guard let value = environment["STEEL_VIEWER_RENDER"] else { return quality }
        var explicitHQScaleRaw: String?
        for item in value.split(separator: ",") {
            let pair = item.split(separator: "=", maxSplits: 1).map(String.init)
            guard pair.count == 2 else { continue }
            let key = pair[0].lowercased()
            let raw = pair[1].lowercased()
            switch key {
            case "mode":
                if raw == "hq" { quality.mode = .hq }
                else if raw == "fast" { quality.mode = .fast }
            case "denoiser":
                if raw == "off" || raw == "none" { quality.hqDenoiser = .off }
                else if raw == "metalfx" { quality.hqDenoiser = .metalFX }
                else if raw == "oidn" || raw == "oidn3" { quality.hqDenoiser = .oidn }
            case "ao":
                quality.ambientOcclusion = try parseFiniteDouble(raw, key: key) != 0
            case "contact":
                quality.contactShadows = try parseFiniteDouble(raw, key: key) != 0
            case "aa":
                quality.edgeAntialiasing = try parseFiniteDouble(raw, key: key) != 0
            case "ground":
                quality.groundPlane = try parseFiniteDouble(raw, key: key) != 0
            case "scale":
                let number = try parseFiniteDouble(raw, key: key)
                quality.resolutionScale = min(max(number, resolutionScales.lowerBound), resolutionScales.upperBound)
            case "bounces", "diffuse_bounces":
                quality.hqDiffuseBounces = try parseClampedInt(raw, key: key, in: hqDiffuseBounceRange)
            case "transmission", "transmission_bounces":
                let n = try parseClampedInt(raw, key: key, in: hqTransmissionBounceRange)
                quality.hqTransmissionBounces = n <= 0 ? 0 : max(n, 2)
            case "diffuse_samples":
                quality.hqDiffuseSamples = try parseClampedInt(raw, key: key, in: hqDiffuseSampleRange)
            case "shadow_samples":
                quality.hqShadowSamples = try parseClampedInt(raw, key: key, in: hqSampleRange)
            case "reflection_samples":
                quality.hqReflectionSamples = try parseClampedInt(raw, key: key, in: hqSampleRange)
            case "hq_scale":
                let number = try parseFiniteDouble(raw, key: key)
                quality.hqReconstructionScale = min(max(number, hqReconstructionScales.lowerBound), hqReconstructionScales.upperBound)
                explicitHQScaleRaw = pair[1]
            default:
                continue
            }
        }
        if quality.mode == .hq, quality.hqDenoiser == .off, let rawScale = explicitHQScaleRaw,
           abs(quality.hqReconstructionScale - 1.0) > 1e-6
        {
            throw ViewerError.invalidArgument(
                "STEEL_VIEWER_RENDER: hq_scale=\(rawScale) is incompatible with denoiser=off (native resolution 1.0 is required)")
        }
        return quality
    }

    private static func parseFiniteDouble(_ raw: String, key: String) throws -> Double {
        guard let number = Double(raw), number.isFinite else {
            throw ViewerError.invalidArgument("STEEL_VIEWER_RENDER: \(key)=\(raw) must be a finite number")
        }
        return number
    }

    private static func parseClampedInt(_ raw: String, key: String, in range: ClosedRange<Int>) throws -> Int {
        let number = try parseFiniteDouble(raw, key: key)
        let bounded = min(max(number.rounded(), Double(range.lowerBound)), Double(range.upperBound))
        return Int(bounded)
    }

    /// Applies the switches to renderer options (the scene decides whether there is a ground).
    func apply(to options: inout GPUSimRenderOptions, sceneHasGround: Bool) {
        options.lightingMode = mode == .hq ? .qualityBeta : .lightweight
        options.ambientOcclusion = ambientOcclusion
        options.contactShadows = contactShadows
        options.edgeAntialiasing = edgeAntialiasing
        options.fastSampleCount = edgeAntialiasing ? 1 : 4
        options.showsGroundPlane = sceneHasGround && groundPlane
        let effectiveScale = hqDenoiser == .off
            ? 1.0
            : min(max(hqReconstructionScale, Self.hqReconstructionScales.lowerBound), Self.hqReconstructionScales.upperBound)
        options.reconstructionScale = Float(effectiveScale)
        switch hqDenoiser {
        case .off:
            options.rayTracingDenoising = false
        case .metalFX:
            options.rayTracingDenoising = true
            options.denoiser = .metalFX
        case .oidn:
            options.rayTracingDenoising = true
            options.denoiser = .oidn3
        }
        var rt = options.rayTracingQuality
        rt.diffuseBounces = min(max(hqDiffuseBounces, Self.hqDiffuseBounceRange.lowerBound), Self.hqDiffuseBounceRange.upperBound)
        rt.transmissionInterfaces = hqTransmissionBounces <= 0 ? 0 : min(max(hqTransmissionBounces, 2), Self.hqTransmissionBounceRange.upperBound)
        rt.diffuseSamples = min(max(hqDiffuseSamples, Self.hqDiffuseSampleRange.lowerBound), Self.hqDiffuseSampleRange.upperBound)
        rt.shadowSamples = min(max(hqShadowSamples, Self.hqSampleRange.lowerBound), Self.hqSampleRange.upperBound)
        rt.reflectionSamples = min(max(hqReflectionSamples, Self.hqSampleRange.lowerBound), Self.hqSampleRange.upperBound)
        options.rayTracingQuality = rt
    }
}
