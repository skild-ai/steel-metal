import SteelCore
import simd

extension Demos {
    /// Equivalent solid and tiled supports should brake identical sliders
    /// equally; tile side faces must not become walls along a flat surface.
    public static func seamSlide(scale: Int = 1) -> PhysicsScene {
        slidingSupports(scale: scale, loaded: false)
    }

    /// A heavy payload on sliding supports reveals load-propagation error:
    /// the assembly should stop without compressing or shearing its layers.
    public static func loadedSlide(scale: Int = 1) -> PhysicsScene {
        slidingSupports(scale: scale, loaded: true)
    }

    private static func slidingSupports(scale: Int, loaded: Bool) -> PhysicsScene {
        var scene = PhysicsScene(name: loaded ? "loadedslide" : "seamslide")
        scene.settings.dt = 1.0 / 240
        scene.settings.iterations = 12
        scene.settings.collisionMargin = 0.0001
        scene.settings.rigidLinearDamping = 0
        scene.settings.rigidAngularDamping = 0
        let groups = max(1, min(scale, 4))
        for group in 0..<groups {
            for tiles in [1, 16] {
                let lane = Float(group * 2 + (tiles == 1 ? 0 : 1)) - Float(groups) + 0.5
                let y = lane * 1.5, width = 8 / Float(tiles)
                for i in 0..<tiles {
                    _ = scene.addBody(
                        size: F3(width, 1.2, 0.1), density: 0, friction: 0.3,
                        position: F3(-4 + width * (Float(i) + 0.5), y, -0.05))
                }
                let layers = loaded ? 5 : 1
                for layer in 0..<layers {
                    let mass: Float = loaded && layer == layers - 1 ? 50 : 1
                    _ = scene.addBody(
                        size: F3(1, 0.6, 0.1), density: mass / 0.06, friction: 0.3,
                        position: F3(-2, y, 0.05 + Float(layer) * 0.1), velocity: F3(2, 0, 0))
                }
            }
        }
        scene.settings.cameraDistance = max(9, Float(groups) * 4)
        scene.settings.cameraTargetZ = 0
        return scene
    }

    /// The incline lies between the static and kinetic friction angles.
    /// A pad at rest holds; pads already sliding accelerate downhill even
    /// when their incoming speed is small enough for a static impulse to stop.
    public static func stickSlip(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "stickslip")
        scene.settings.dt = 1.0 / 240
        scene.settings.iterations = 12
        scene.settings.collisionMargin = 0.001
        scene.settings.rigidLinearDamping = 0
        scene.settings.rigidAngularDamping = 0
        addGround(&scene)
        let groups = max(1, min(scale, 4)), tilt = atan(Float(0.5))
        let rotation = Quat(angle: tilt, axis: F3(0, 1, 0)), origin = F3(0, 0, 3)
        _ = scene.addBody(
            size: F3(12, Float(groups * 3) * 0.9 + 1, 0.2), density: 0,
            friction: 0.75, dynamicFriction: 0.25, position: origin, rotation: rotation)
        for i in 0..<(groups * 3) {
            let speed: Float = i % 3 == 0 ? 0 : i % 3 == 1 ? 0.002 : 0.15
            _ = scene.addBody(
                size: F3(0.3, 0.2, 0.05), density: 100,
                friction: 0.75, dynamicFriction: 0.25,
                // Five micrometres of overlap guarantees initial support
                // despite Float rounding at this world-space height.
                position: origin + rotation.act(F3(-3, (Float(i) - Float(groups * 3 - 1) / 2) * 0.9, 0.125 - 0.000005)),
                rotation: rotation, velocity: rotation.act(F3(speed, 0, 0)))
        }
        scene.settings.cameraDistance = max(10, Float(groups) * 4)
        scene.settings.cameraTargetZ = 3
        return scene
    }

    /// Three identical pads: translation, spin, and both together. The third
    /// must share its friction budget between braking and twisting. Its decay
    /// cannot be obtained by applying both independent full-strength brakes.
    public static func patchFriction(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "patchfriction")
        scene.settings.dt = 1.0 / 240
        scene.settings.iterations = 12
        scene.settings.collisionMargin = 0.001
        scene.settings.rigidLinearDamping = 0
        scene.settings.rigidAngularDamping = 0
        addGround(&scene, friction: 0.3)
        let groups = max(1, min(scale, 4))
        for group in 0..<groups {
            for motion in 0..<3 {
                let body = scene.addBody(
                    size: F3(0.6, 0.4, 0.08), density: 100,
                    friction: 0.3,
                    position: F3(-2, (Float(group * 3 + motion) - Float(groups * 3 - 1) / 2) * 1.2, 0.04),
                    velocity: motion == 1 ? .zero : F3(3, 0, 0))
                scene.bodies[body].angularVelocity = motion == 0 ? .zero : F3(0, 0, 18)
            }
        }
        scene.settings.cameraDistance = max(6, Float(groups) * 4)
        scene.settings.cameraTargetZ = 0
        return scene
    }
}
