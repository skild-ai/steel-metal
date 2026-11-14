import MetalSimRenderer
import simd

/// Orbit, pan and zoom on the renderer's orbit camera, from pointer deltas in points. The
/// window's view forwards mouse and trackpad events here; nothing else changes the camera.
public struct OrbitCamera: Equatable {
    public var orbit: VisualCamera

    /// Radians per point of drag.
    public static let orbitRate: Float = 0.008
    /// Fraction of the distance moved per point of pan drag.
    public static let panRate: Float = 0.0015
    public static let elevationLimit: Float = 1.55
    public static let distanceRange: ClosedRange<Float> = 0.05...5000

    public init(_ orbit: VisualCamera) { self.orbit = orbit }

    /// Reads the renderer's current orbit.
    @MainActor public init(renderer: GPUSimRenderer) {
        orbit = VisualCamera(target: renderer.target, distance: renderer.distance, azimuth: renderer.azimuth,
                             elevation: renderer.elevation)
    }

    /// Turns around the target: right drags turn the view right, up drags look from higher up.
    public mutating func rotate(dx: Float, dy: Float) {
        orbit.azimuth -= dx * Self.orbitRate
        orbit.elevation = min(max(orbit.elevation + dy * Self.orbitRate, -Self.elevationLimit), Self.elevationLimit)
    }

    /// Moves the target in the view plane so the scene follows the pointer.
    public mutating func pan(dx: Float, dy: Float) {
        let forward = simd_normalize(orbit.target - orbit.eye)
        let right = simd_normalize(simd_cross(forward, SIMD3(0, 0, 1)))
        let up = simd_cross(right, forward)
        orbit.target += (-dx * right + dy * up) * orbit.distance * Self.panRate
    }

    /// Multiplies the distance by `factor` (< 1 moves closer).
    public mutating func zoom(by factor: Float) {
        guard factor.isFinite, factor > 0 else { return }
        orbit.distance = min(max(orbit.distance * factor, Self.distanceRange.lowerBound), Self.distanceRange.upperBound)
    }

    /// Writes this orbit to the renderer, with clip planes that suit its distance.
    @MainActor public func apply(to renderer: GPUSimRenderer) {
        renderer.useOrbitCamera(resetTemporalHistory: false)
        renderer.target = orbit.target
        renderer.distance = orbit.distance
        renderer.azimuth = orbit.azimuth
        renderer.elevation = orbit.elevation
        renderer.nearClipDistance = max(orbit.distance * 0.002, 0.001)
        renderer.farClipDistance = max(orbit.distance * 50, 100)
    }
}
