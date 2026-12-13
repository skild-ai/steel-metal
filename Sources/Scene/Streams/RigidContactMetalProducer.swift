// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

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
    /// Synchronize any pending Metal 4 sparse buffer page mappings onto `command` before encoding.
    func syncRigidSparseMappings(to command: MTLCommandBuffer)
    /// Explicitly register producer sparse buffers/heaps on `encoder` (for external queues).
    func useRigidSparseResources(on encoder: MTLComputeCommandEncoder)
    /// If the last completed query overflowed a sparse contact prefix below virtual capacity,
    /// returns the demanded pair count; otherwise returns 0.
    func rigidSparseGrowDemand() -> Int
    /// Grow mapped sparse contact pair capacity to at least `target`.
    func growRigidSparseCapacity(toAtLeast target: Int) throws
    /// True when the producer has unmapped sparse contact-pair capacity that can still grow.
    var hasRigidSparseHeadroom: Bool { get }
}

extension RigidContactMetalProducer {
    public func setRigidContactTimeStep(_ dt: Float) {}
    public func rigidContactFailure() -> Error? { nil }
    public func rigidContactWorldFailures(worlds: Int) throws -> MTLBuffer? { nil }
    public func syncRigidSparseMappings(to command: MTLCommandBuffer) {}
    public func useRigidSparseResources(on encoder: MTLComputeCommandEncoder) {}
    public func rigidSparseGrowDemand() -> Int { 0 }
    public func growRigidSparseCapacity(toAtLeast target: Int) throws {}
    public var hasRigidSparseHeadroom: Bool { false }
}
#endif
