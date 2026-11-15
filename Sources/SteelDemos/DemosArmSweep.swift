import SteelControl
import SteelCore
import simd

// steel-metal addition (not from avbd-metal): a scripted arm, the showcase for the control seam.

extension Demos {
    /// A three-joint arm on a pedestal (turret yaw, shoulder and elbow pitch, all position-driven)
    /// facing a semicircle of two-block towers. On its own the arm holds its zero pose; its default
    /// controller (`armSweepKeyframes`) swings it down and sweeps it through the towers.
    public static func armSweep(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "armsweep")
        addGround(&scene, friction: 0.8)
        let steel = F3(0.32, 0.36, 0.42), orange = F3(0.93, 0.48, 0.16)

        // A box body with one collider of the given color.
        func part(
            _ size: F3, density: Float, at position: F3, rotation: Quat = Quat(real: 1, imag: .zero),
            color: F3
        ) -> Int {
            let body = scene.addBody(
                size: size, density: density, friction: 0.6, position: position,
                rotation: rotation)
            scene.colliders[scene.colliders.count - 1].renderColor = color
            return body
        }
        let pedestal = part(F3(0.36, 0.36, 0.4), density: 0, at: F3(0, 0, 0.2), color: steel)
        let turret = part(F3(0.3, 0.3, 0.14), density: 800, at: F3(0, 0, 0.48), color: steel)
        let upper = part(F3(0.12, 0.12, 0.7), density: 500, at: F3(0, 0, 0.9), color: steel)
        let fore = part(F3(0.1, 0.1, 0.6), density: 500, at: F3(0, 0, 1.55), color: orange)
        scene.addCollisionExclusion(bodyA: pedestal, bodyB: turret)
        scene.addCollisionExclusion(bodyA: pedestal, bodyB: upper)
        // Turret yaw about world z, shoulder and elbow pitch about y; stiff servos with torque limits.
        scene.addJoint(
            SceneJoint(
                bodyA: -1, bodyB: turret, rA: F3(0, 0, 0.41), rB: F3(0, 0, -0.07),
                stiffnessAng: .infinity, hingeAxis: F3(0, 0, 1),
                motorTorque: 400, motorStiffness: 600, motorDamping: 60))
        scene.addJoint(
            SceneJoint(
                bodyA: turret, bodyB: upper, rA: F3(0, 0, 0.07), rB: F3(0, 0, -0.35),
                stiffnessAng: .infinity, hingeAxis: F3(0, 1, 0),
                motorTorque: 400, motorStiffness: 900, motorDamping: 90))
        scene.addJoint(
            SceneJoint(
                bodyA: upper, bodyB: fore, rA: F3(0, 0, 0.35), rB: F3(0, 0, -0.3),
                stiffnessAng: .infinity, hingeAxis: F3(0, 1, 0),
                motorTorque: 250, motorStiffness: 500, motorDamping: 40))

        let towers = 5 * max(1, min(scale, 3))
        let block: Float = 0.26
        for index in 0..<towers {
            let angle = -1.1 + 2.2 * Float(index) / Float(max(towers - 1, 1))
            let base = F3(cos(angle), sin(angle), 0) * 1.0
            for level in 0..<2 {
                _ = part(
                    F3(repeating: block), density: 150,
                    at: base + F3(0, 0, block * (Float(level) + 0.5)),
                    rotation: Quat(angle: angle, axis: F3(0, 0, 1)),
                    color: level == 0 ? F3(0.20, 0.50, 0.80) : F3(0.85, 0.80, 0.30))
            }
        }
        scene.settings.cameraDistance = 5.5
        scene.settings.cameraTargetZ = 0.6
        return scene
    }

    /// The arm's scripted trajectory: (turret, shoulder, elbow) targets in radians. It reaches down
    /// on the right, sweeps left through the towers at block height, lifts and returns; it loops.
    public static let armSweepKeyframes: [JointKeyframe] = [
        JointKeyframe(time: 0.0, positions: [0, 0, 0]),
        JointKeyframe(time: 1.2, positions: [-1.4, 0.4, 0.6]),
        JointKeyframe(time: 2.4, positions: [-1.4, 1.0, 1.45]),
        JointKeyframe(time: 5.4, positions: [1.4, 1.0, 1.45]),
        JointKeyframe(time: 6.6, positions: [1.4, 0.2, 0.4]),
        JointKeyframe(time: 8.0, positions: [0, 0, 0]),
    ]
}
