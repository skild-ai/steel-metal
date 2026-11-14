import Metal

/// Where `DemoSolver.publishPoses(into:)` writes body poses for a renderer: two shared-storage
/// buffers of `float4` values, world-major, `posesPerWorld` entries per world of which the first
/// `bodiesPerWorld` are the model's bodies in body order (a renderer may keep extra entries, such
/// as an anchor body, after them; they are left untouched). Positions are `(x, y, z, 0)`, rotations
/// `(x, y, z, w)` with `w` the real part.
public struct DemoPoseTarget {
    public let positions: MTLBuffer
    public let rotations: MTLBuffer
    public let posesPerWorld: Int

    public init(positions: MTLBuffer, rotations: MTLBuffer, posesPerWorld: Int) {
        self.positions = positions
        self.rotations = rotations
        self.posesPerWorld = posesPerWorld
    }
}
