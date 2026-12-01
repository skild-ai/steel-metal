// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import MetalSimRenderer
import simd

/// Orbit, pan and dolly on the renderer's orbit camera, as three.js's `OrbitControls` does them in
/// the WebGPU viewer (rotate, pan and zoom speeds 1, no damping, `screenSpacePanning`, the camera
/// kept above the floor). Pointer deltas are in points, which play the part of CSS pixels; wheel
/// deltas are `WheelEvent.deltaY` pixels (see `WheelDelta`). The window's view forwards mouse and
/// trackpad events here; nothing else changes the camera.
public struct OrbitCamera: Equatable {
    public var orbit: VisualCamera

    /// Lowest elevation: OrbitControls' `maxPolarAngle` of π/2 − 0.03 in the WebGPU viewer, which
    /// keeps the camera above the floor.
    public static let minimumElevation: Float = 0.03
    /// Highest elevation: looking straight down, short of the pole as OrbitControls keeps it.
    public static let maximumElevation: Float = .pi / 2 - 1e-6
    /// Keeps the renderer's clip planes, which follow the distance, in range.
    public static let distanceRange: ClosedRange<Float> = 0.05...5000

    public init(_ orbit: VisualCamera) { self.orbit = orbit }

    /// Reads the renderer's current orbit.
    @MainActor public init(renderer: GPUSimRenderer) {
        orbit = VisualCamera(
            target: renderer.target, distance: renderer.distance, azimuth: renderer.azimuth,
            elevation: renderer.elevation, fieldOfView: renderer.verticalFieldOfView)
    }

    /// Turns around the target by a pointer move of (`dx`, `dy`) points (right and down positive)
    /// in a view `viewHeight` points high: a drag across the view's height turns a full circle.
    /// The scene turns with the pointer; dragging down looks from higher up.
    public mutating func rotate(dx: Float, dy: Float, viewHeight: Float) {
        let perPoint = 2 * Float.pi / max(viewHeight, 1)
        orbit.azimuth -= dx * perPoint
        orbit.elevation = min(max(orbit.elevation + dy * perPoint, Self.minimumElevation), Self.maximumElevation)
    }

    /// Moves the target in the view plane so the point under the pointer at the target's depth
    /// follows the pointer.
    public mutating func pan(dx: Float, dy: Float, viewHeight: Float) {
        let forward = simd_normalize(orbit.target - orbit.eye)
        let right = simd_normalize(simd_cross(forward, SIMD3(0, 0, 1)))
        let up = simd_cross(right, forward)
        let metresPerPoint = 2 * orbit.distance * tan(orbit.fieldOfView * .pi / 360) / max(viewHeight, 1)
        orbit.target += (-dx * right + dy * up) * metresPerPoint
    }

    /// Moves towards the target for negative `wheelPixels` and away for positive ones, by 5% per
    /// 100 pixels as OrbitControls dollies (a vertical middle drag dollies by its points the same way).
    public mutating func dolly(wheelPixels: Float) {
        let distance = orbit.distance * pow(0.95, -wheelPixels / 100)
        guard distance.isFinite, distance > 0 else { return }
        orbit.distance = min(max(distance, Self.distanceRange.lowerBound), Self.distanceRange.upperBound)
    }

    /// Writes this orbit and lens to the renderer, with clip planes that suit its distance.
    @MainActor public func apply(to renderer: GPUSimRenderer) {
        renderer.useOrbitCamera(resetTemporalHistory: false)
        renderer.target = orbit.target
        renderer.distance = orbit.distance
        renderer.azimuth = orbit.azimuth
        renderer.elevation = orbit.elevation
        renderer.verticalFieldOfView = orbit.fieldOfView
        // The perspective depth buffer needs enough precision around the orbit
        // target to distinguish thin surface overlays from their backing meshes.
        renderer.nearClipDistance = max(orbit.distance * 0.02, 0.001)
        renderer.farClipDistance = max(orbit.distance * 50, 100)
    }
}

/// What the camera controls do with a mouse drag, by button and modifiers, as OrbitControls maps
/// them: left rotates, right pans, middle dollies; shift, control or command swaps rotate and pan.
/// A left press on a pullable body grabs it before any of this (the view checks that first).
public enum CameraGesture: Equatable {
    case rotate, pan, dolly

    public enum Button { case left, right, middle, other }

    /// Nil for buttons OrbitControls ignores.
    public init?(button: Button, swapsRotateAndPan: Bool) {
        switch button {
        case .left: self = swapsRotateAndPan ? .pan : .rotate
        case .right: self = swapsRotateAndPan ? .rotate : .pan
        case .middle: self = .dolly
        case .other: return nil
        }
    }
}

/// A wheel or pinch event as the browser hands it to the WebGPU viewer: `WheelEvent.deltaY` in
/// pixels, positive when scrolling down (away from the scene).
public struct WheelDelta: Equatable {
    public var pixels: Float
    /// A trackpad pinch, which browsers send as a wheel event with the control key down.
    public var isPinch: Bool

    /// A scroll: AppKit's `scrollingDeltaY` is positive when scrolling up, the opposite of `deltaY`.
    /// Precise (trackpad) deltas are in points; a wheel's are in lines, which OrbitControls counts
    /// as 16 pixels.
    public init(scrollingDeltaY: Float, isPrecise: Bool) {
        pixels = -scrollingDeltaY * (isPrecise ? 1 : 16)
        isPinch = false
    }

    /// A pinch of `magnification` (AppKit's, positive when spreading the fingers), turned into
    /// a wheel delta as Chrome does: −100 ln(1 + m) pixels.
    public init(magnification: Float) {
        pixels = -100 * log(max(1 + magnification, 0.01))
        isPinch = true
    }

    /// What OrbitControls dollies by: it multiplies a pinch's delta by 10.
    public var dollyPixels: Float { isPinch ? pixels * 10 : pixels }
}
