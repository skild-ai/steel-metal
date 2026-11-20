#if canImport(Metal)
import Metal

/// Destination layout for direct kinematic publication. Position.w belongs to
/// the producer and must be preserved. Linear velocity is at the body origin.
public struct RigidBodyMetalMotionTarget {
    public let positions, rotations, linearVelocities, angularVelocities: MTLBuffer
    public let bodyCount: Int
    public init(
        positions: MTLBuffer, rotations: MTLBuffer,
        linearVelocities: MTLBuffer, angularVelocities: MTLBuffer, bodyCount: Int
    ) {
        self.positions = positions
        self.rotations = rotations
        self.linearVelocities = linearVelocities
        self.angularVelocities = angularVelocities
        self.bodyCount = bodyCount
    }
}

/// Producers implementing live friction and restitution updates in exported shape identity space.
public protocol RigidContactMaterialEditing: AnyObject {
    func setRigidContactMaterial(shapes: Set<Int>, worlds: Set<Int>?, friction: Float?, restitution: Float?) throws
}

/// One leaf of a live geometry edit. Terrain leaves keep their pose relative
/// to the donor's terrain frame when the receiver changes its source or pose.
public struct RigidContactGeometryEdit {
    public let shape: Int, source: Int?, world: Int?
    public let gap: Float?, margin: Float?
    public let pose: Transform?, donorFrame: Transform?
    public let staticPose: Bool, donorStatic: Bool
    public init(shape: Int, source: Int?, world: Int?, pose: Transform?, staticPose: Bool,
                donorFrame: Transform? = nil, donorStatic: Bool = false, gap: Float? = nil, margin: Float? = nil) {
        self.gap = gap
        self.margin = margin
        self.shape = shape
        self.source = source
        self.world = world
        self.pose = pose
        self.staticPose = staticPose
        self.donorFrame = donorFrame
        self.donorStatic = donorStatic
    }
}
public protocol RigidContactGeometryEditing: AnyObject {
    /// Apply every edit together. A world subset can edit only world-local shapes.
    func setRigidContactGeometry(_ edits: [RigidContactGeometryEdit], worlds: Set<Int>?) throws
    /// Return the worlds whose collision geometry changed, or nil when the producer cannot distinguish a no-op.
    func setRigidContactGeometryReportingChanges(_ edits: [RigidContactGeometryEdit], worlds: Set<Int>?) throws -> Set<Int>?
}
public extension RigidContactGeometryEditing {
    func setRigidContactGeometryReportingChanges(_ edits: [RigidContactGeometryEdit], worlds: Set<Int>?) throws -> Set<Int>? {
        try setRigidContactGeometry(edits, worlds: worlds)
        return nil
    }

    func setRigidContactGeometry(shape: Int, source: Int?, pose: Transform?, staticPose: Bool = false, worlds: Set<Int>? = nil,
                                 gap: Float? = nil, margin: Float? = nil) throws {
        try setRigidContactGeometry([.init(shape: shape, source: source, world: nil, pose: pose, staticPose: staticPose, gap: gap, margin: margin)], worlds: worlds)
    }
}

public protocol RigidPredictiveContactProducer: AnyObject {
    /// Configure the bounded witness-velocity prediction before the first query.
    func setRigidPredictionGap(_ cap: Float) throws
}

/// A collision producer for an externally integrated rigid scene. A reservation
/// covers all motion publications and queries in the supplied command. Clients
/// consume each contact batch before issuing the next query. Host access must
/// wait until the command completes; cancelRigidEncoding explicitly abandons an unsubmitted
/// command and releases the reservation. Implementations must reject competing unfinished commands.
public protocol RigidContactMetalProducer: AnyObject {
    var device: MTLDevice { get }
    func prepareRigidMotionTarget() throws -> RigidBodyMetalMotionTarget
    func reserveRigidEncoding(into command: MTLCommandBuffer) throws
    func cancelRigidEncoding(_ command: MTLCommandBuffer) throws
    func encodeRigidContacts(into command: MTLCommandBuffer) throws -> RigidContactMetalBatch
    /// The speculative look-ahead of the following queries, in seconds. A
    /// consumer that queries before every solver step passes its substep.
    /// Producers without a look-ahead ignore it (the default).
    func setRigidContactTimeStep(_ dt: Float)
    /// Per-world failure isolation. A producer that supports it switches to
    /// it and returns a buffer of one UInt32 per world, rewritten by every
    /// encoded query: nonzero means that world's contacts in this query are
    /// incomplete (for example over a per-world pair budget), and such a
    /// failure no longer sets a batch header bit. The consumer must then
    /// drop that world's pairs and report the world as failed. Nil (the
    /// default) means failures are reported in the batch header only, which
    /// fails the whole batch. `worlds` is the consumer's world count.
    func rigidContactWorldFailures(worlds: Int) throws -> MTLBuffer?
    /// Why the last completed query's batch header carries a failure, as the producer's own
    /// error (which names the colliders or the capacity); nil when it carries none.
    func rigidContactFailure() -> Error?
}

extension RigidContactMetalProducer {
    public func setRigidContactTimeStep(_ dt: Float) {}
    public func rigidContactFailure() -> Error? { nil }
    public func rigidContactWorldFailures(worlds: Int) throws -> MTLBuffer? { nil }
}
#endif
