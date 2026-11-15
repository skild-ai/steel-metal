import SteelCore
import simd

extension Demos {
    /// Elastic drops with slightly different event phases. With zero damping,
    /// a ball must never exceed its initial total mechanical energy. The
    /// coarse timestep makes premature full-step rebound displacement visible.
    public static func restitution(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "restitution")
        scene.settings.dt = 1.0 / 60
        scene.settings.iterations = 12
        scene.settings.collisionMargin = 0.0001
        scene.settings.rigidAngularDamping = 0
        scene.settings.rigidLinearDamping = 0
        scene.addBody(
            size: F3(8, 8, 0.1), density: 0, friction: 0,
            restitution: 1, position: F3(0, 0, -0.05))
        let count = max(4, min(scale * 4, 16))
        for lane in 0..<count {
            scene.addBody(
                size: F3(repeating: 0.2), density: 1000, friction: 0,
                restitution: 1,
                position: F3(
                    Float(lane % 4) - 1.5, Float(lane / 4) - 0.5,
                    0.6 + 0.007 * Float(lane % 4)), shape: .sphere)
        }
        // Edge-first impacts with stationary centers expose lost angular
        // restitution when a solver compresses the face to one impact target.
        for lane in 0..<2 {
            let box = scene.addBody(
                size: F3(repeating: 0.2), density: 1000,
                friction: 0, restitution: 1,
                position: F3(Float(lane) * 2 - 1, -2, 0.1))
            scene.bodies[box].angularVelocity = F3(lane == 0 ? 10 : -10, 0, 0)
        }
        scene.settings.cameraDistance = 5
        scene.settings.cameraTargetZ = 0.4
        return scene
    }
}
