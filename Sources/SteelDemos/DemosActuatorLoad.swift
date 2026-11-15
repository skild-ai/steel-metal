import SteelCore
import simd

extension Demos {
    /// Identical loaded servos with 5, 40 and 100 N·m effort limits. A weak
    /// drive must yield to gravity even with high commanded stiffness.
    /// This exposes implicit motor resistance that exceeds its force budget.
    public static func actuatorLoad(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "actuatorload")
        scene.settings.iterations = 12
        scene.settings.collisionMargin = 0.002
        addGround(&scene)
        let lanes = max(1, min(scale, 3))
        for lane in 0..<lanes {
            for (index, limit) in [Float(5), 40, 100].enumerated() {
                let y = Float(index - 1) * 1.3
                let x = Float(lane) * 2.2
                let body = scene.addBody(
                    size: F3(0.12, 0.12, 1), density: 1000, friction: 0.5,
                    position: F3(x, y, 1.5))
                scene.addJoint(
                    SceneJoint(
                        bodyA: -1, bodyB: body,
                        rA: F3(x, y, 2), rB: F3(0, 0, 0.5),
                        stiffnessAng: .infinity, hingeAxis: F3(0, 1, 0),
                        motorTarget: .pi / 3, motorTorque: limit,
                        motorStiffness: 200, motorDamping: 20))
            }
        }
        scene.settings.cameraDistance = 7 + Float(lanes)
        scene.settings.cameraTargetZ = 1.3
        return scene
    }
}
