#if canImport(Metal)
import Metal

/// Destination layout for direct kinematic publication. Position.w belongs to
/// the producer and must be preserved. Linear velocity is at the body origin.
public struct RigidBodyMetalMotionTarget {
    public let positions, rotations, linearVelocities, angularVelocities: MTLBuffer
    public let bodyCount: Int
    public init(positions: MTLBuffer, rotations: MTLBuffer,
                linearVelocities: MTLBuffer, angularVelocities: MTLBuffer, bodyCount: Int) {
        self.positions = positions
        self.rotations = rotations
        self.linearVelocities = linearVelocities
        self.angularVelocities = angularVelocities
        self.bodyCount = bodyCount
    }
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
}
#endif
