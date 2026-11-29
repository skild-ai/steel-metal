import Foundation
import Metal

/// Where a solver writes body poses for a consumer such as a renderer: two shared-storage buffers
/// of `float4` values, world-major, `posesPerWorld` entries per world of which the first
/// `bodiesPerWorld` are the solver's bodies in body order (a consumer may keep extra entries, such
/// as an anchor body, after them; they are left untouched). Positions are a body origin's
/// `(x, y, z, 0)`, rotations `(x, y, z, w)` with `w` the real part.
public struct SteelPoseTarget {
    public let positions: MTLBuffer
    public let rotations: MTLBuffer
    public let posesPerWorld: Int

    public init(positions: MTLBuffer, rotations: MTLBuffer, posesPerWorld: Int) {
        self.positions = positions
        self.rotations = rotations
        self.posesPerWorld = posesPerWorld
    }
}

/// A point of a body pulled toward a target, as the mouse does in a viewer.
public struct SteelPull: Sendable, Equatable {
    public var body: Int
    /// The grabbed point in the body's frame.
    public var localPoint: SIMD3<Float>
    public var target: SIMD3<Float>

    public init(body: Int, localPoint: SIMD3<Float>, target: SIMD3<Float>) {
        self.body = body
        self.localPoint = localPoint
        self.target = target
    }
}

/// What every solver shares with whoever drives it, whichever solve mode and backend it is.
///
/// The shared state has one layout, the model's: joint coordinates, joint rates and the controls
/// travel as a `SteelState`, and body poses go into a `SteelPoseTarget`. Everything else a solver
/// holds (rows, contacts, schedules, warm starts) is its own, allocated when it is created, and
/// no consumer sees it. A viewer, a headless runner or a benchmark therefore drives the CPU
/// reference, the serial Metal solvers and the colored step through the same calls.
public protocol SteelSolving: AnyObject {
    var worldCount: Int { get }
    /// Bodies per world in the shared layout.
    var bodiesPerWorld: Int { get }

    /// Advances `frames` frames of `substeps` solver steps of `dt` seconds each with the current
    /// controls, and returns when they are done. A solver that detects contacts once a frame does
    /// so at the start of each; to the others a frame is only so many steps.
    func advance(frames: Int, substeps: Int, dt: Float) throws
    /// Copies the joint coordinates, the joint rates and the time into `state`; its controls are
    /// left alone.
    func download(into state: inout SteelState)
    /// Replaces drive targets, applied joint forces, and body wrenches.
    func uploadControls(_ state: SteelState) throws
    /// Replaces the whole state and clears the solver's history (warm starts, friction anchors,
    /// broken closures), for a reset.
    func upload(_ state: SteelState) throws
    /// Writes every body's pose after the last `advance` into `target`.
    func publishPoses(into target: SteelPoseTarget) throws
    /// Resident reduced material positions, when the scene contains deformables.
    var reducedPointPositions: SteelReducedPointBuffer? { get }

    /// Takes a pull, or nil to let go, and says whether the solver applies it itself. When it
    /// does not, the driver applies the pull as joint forces through `uploadControls`.
    func setPull(_ pull: SteelPull?) -> Bool
    /// Changes the solver options in place, keeping the state and the history; false when this
    /// solver fixes them at creation, and a new one has to be made from the current state.
    func setOptions(_ options: SteelOptions) -> Bool
    /// Changes gravity in place; false when this solver fixes it at creation.
    func setGravity(_ gravity: SIMD3<Float>) -> Bool

    /// GPU seconds of the last `advance`, for solvers that run on one.
    var lastGPUTime: Double? { get }
    /// The most constraint rows a world asked for during the last `advance`, for solvers with a
    /// row capacity; zero for the others.
    var peakRowDemand: Int { get }
    var brokenClosureCount: Int { get }
    /// Where contacts come from, in words.
    var contactPath: String { get }
}

extension SteelSolving {
    public var reducedPointPositions: SteelReducedPointBuffer? { nil }
}
