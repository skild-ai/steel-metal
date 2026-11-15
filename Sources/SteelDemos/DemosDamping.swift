import SteelCore
import simd

extension Demos {
    /// Freely floating light links carrying heavy payloads. Angular drag
    /// should remove spin without launching the assembly's center of mass.
    public static func dragPayload(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "dragpayload")
        scene.settings.dt = 1.0 / 240
        scene.settings.gravity = 0
        scene.settings.rigidLinearDamping = 0
        scene.settings.rigidAngularDamping = 3
        let count = max(1, min(scale, 8))
        let rootMass: Float = 0.01, payloadMass: Float = 10, span: Float = 0.6
        let omega: Float = 0.4
        let center = payloadMass * span / (rootMass + payloadMass)
        for lane in 0..<count {
            let y = (Float(lane) - Float(count - 1) / 2) * 1.5
            let root = scene.addBody(
                size: F3(1, 0.04, 0.04), density: rootMass / 0.0016,
                friction: 0, position: F3(-center, y, 2), velocity: F3(0, -omega * center, 0),
                collisionEnabled: false)
            let payload = scene.addBody(
                size: F3(repeating: 0.2), density: payloadMass / 0.008,
                friction: 0, position: F3(span - center, y, 2), velocity: F3(0, omega * (span - center), 0),
                collisionEnabled: false)
            scene.bodies[root].angularVelocity = F3(0, 0, omega)
            scene.bodies[payload].angularVelocity = F3(0, 0, omega)
            scene.addJoint(
                SceneJoint(
                    bodyA: root, bodyB: payload,
                    rA: F3(0.5, 0, 0), rB: F3(-0.1, 0, 0),
                    stiffnessAng: .infinity, hingeAxis: F3(0, 0, 1)))
        }
        scene.settings.cameraDistance = max(4, Float(count) * 1.6)
        scene.settings.cameraTargetZ = 2
        return scene
    }
}
