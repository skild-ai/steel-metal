import simd
import SteelCore

/// Prescribed rotation of a mass-zero scene body about its fixed world origin.
/// Collision hosts publish this pose at the same time as the dynamic bodies.
public struct FPGSKinematicRotation: Sendable {
    public let sceneBody: Int
    public let initialPose: Transform
    public let angularVelocity: F3

    public func pose(at time: Double) -> BodyPoseRecord {
        let speed = simd_length(angularVelocity)
        let angle = Float((Double(speed) * time).truncatingRemainder(dividingBy: 2 * .pi))
        let rotation = speed > 0
            ? (Quat(angle: angle, axis: angularVelocity / speed) * initialPose.rotation).normalized
            : initialPose.rotation
        return BodyPoseRecord(body: sceneBody, position: initialPose.position,
            rotation: rotation, linearVelocity: .zero, angularVelocity: angularVelocity)
    }
}

/// Exact 32-byte Metal mirror. A zero angular velocity denotes fixed geometry.
struct FPGSSurfaceRotation {
    var origin = SIMD4<Float>.zero
    var angular = SIMD4<Float>.zero

    func velocity(at point: F3) -> F3 {
        simd_cross(F3(angular.x, angular.y, angular.z),
                   point - F3(origin.x, origin.y, origin.z))
    }

    func advance(_ point: F3, dt: Float) -> F3 {
        let omega = F3(angular.x, angular.y, angular.z)
        let speed = simd_length(omega)
        guard speed > 0 else { return point }
        let center = F3(origin.x, origin.y, origin.z)
        return center + Quat(angle: speed * dt, axis: omega / speed).act(point - center)
    }
}

extension FPGSModel {
    func surfaceRotation(shape: Int) -> FPGSSurfaceRotation {
        guard kinematicRotationOfShape.indices.contains(shape),
              kinematicRotationOfShape[shape] >= 0 else { return FPGSSurfaceRotation() }
        let rotation = kinematicRotations[Int(kinematicRotationOfShape[shape])]
        return FPGSSurfaceRotation(origin: SIMD4(rotation.initialPose.position, 0),
                                  angular: SIMD4(rotation.angularVelocity, 0))
    }
}
