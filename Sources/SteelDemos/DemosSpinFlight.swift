import SteelCore
import simd

extension Demos {
    /// A translated free-fall fixture. Reconstructing velocity from rounded
    /// world positions leaves these bodies hovering indefinitely: the first
    /// gravity displacement is smaller than one Float ULP at this altitude.
    public static func precisionFall(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "precisionfall")
        scene.settings.dt = 1.0 / 240
        scene.settings.gravity = -1
        scene.settings.iterations = 12
        scene.settings.collisionMargin = 0.001
        scene.settings.rigidLinearDamping = 0
        scene.settings.rigidAngularDamping = 0
        let count = max(2, min(scale * 2, 12))
        scene.addBody(
            size: F3(Float(count), 2, 0.1), density: 0, friction: 0.5,
            position: F3(0, 0, 999.95))
        for i in 0..<count {
            scene.addBody(
                size: F3(repeating: 0.2), density: 1000, friction: 0.5,
                position: F3((Float(i) - Float(count - 1) / 2) * 0.5, 0, 1000.6),
                shape: i.isMultiple(of: 2) ? .box : .sphere)
        }
        scene.settings.cameraDistance = max(4, Float(count))
        scene.settings.cameraTargetZ = 1000.2
        return scene
    }

    /// Torque-free anisotropic tumbling at three spin rates. Unlike the
    /// spherical spinflight fixture, these bars exercise gyroscopic dynamics.
    /// Their COMs should stay fixed and rotational energy should stay bounded.
    public static func gyroFlight(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "gyroflight")
        scene.settings.dt = 1.0 / 240
        scene.settings.gravity = 0
        scene.settings.rigidLinearDamping = 0
        scene.settings.rigidAngularDamping = 0
        let count = max(3, min(scale * 3, 12))
        let speeds: [Float] = [20, 100, 300]
        for lane in 0..<count {
            let body = scene.addBody(
                size: F3(0.49, 0.095, 0.055), density: 400,
                friction: 0, position: F3((Float(lane) - Float(count - 1) / 2) * 0.9, 0, 2))
            let speed = speeds[lane % 3]
            scene.bodies[body].angularVelocity = F3(speed, speed / 5, speed / 2)
        }
        scene.settings.cameraDistance = max(4, Float(count))
        scene.settings.cameraTargetZ = 2
        return scene
    }

    /// Equal ballistic launches with different spin rates. Every sphere must
    /// reach the floor at the same time and horizontal distance; spin cannot
    /// supply drag in a vacuum.
    public static func spinFlight(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "spinflight")
        scene.settings.dt = 1.0 / 60
        scene.settings.iterations = 12
        scene.settings.collisionMargin = 0.002
        addGround(&scene, friction: 0)
        let lanes = max(3, min(scale * 3, 12))
        for lane in 0..<lanes {
            let spin = Float(lane) * 50
            let body = scene.addBody(
                size: F3(repeating: 0.4), density: 1000, friction: 0,
                position: F3(-5, Float(lane) * 0.8, 5),
                velocity: F3(10, 0, 0), shape: .sphere)
            scene.bodies[body].angularVelocity = F3(0, spin, 0)
        }
        scene.settings.cameraDistance = 18
        scene.settings.cameraTargetZ = 2
        return scene
    }
}
