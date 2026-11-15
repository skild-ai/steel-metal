import SteelCore
import simd

extension Demos {
    /// Hanging parallelograms with three moving bars and two world pins.
    /// The coupler stays horizontal; phase and pin drift expose integration
    /// and closure errors that freely falling piles cannot reveal.
    public static func fourBar(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "fourbar")
        scene.settings.dt = 1.0 / 120
        scene.settings.iterations = 12
        scene.settings.rigidLinearDamping = 0
        scene.settings.rigidAngularDamping = 0
        addGround(&scene)
        let count = max(1, min(scale, 8))
        let length: Float = 1, span: Float = 0.6, width: Float = 0.1
        let rotation = Quat(angle: 0.3, axis: F3(0, 1, 0))
        for lane in 0..<count {
            let y = (Float(lane) - Float(count - 1) / 2) * 1.2
            let leftPin = F3(-span / 2, y, 2), rightPin = F3(span / 2, y, 2)
            let down = rotation.act(F3(0, 0, -length))
            let left = scene.addBody(
                size: F3(width, width, length), density: 1 / (width * width * length), friction: 0.5,
                position: leftPin + down / 2, rotation: rotation)
            let coupler = scene.addBody(
                size: F3(span, width, width), density: 1 / (span * width * width), friction: 0.5,
                position: F3(0, y, 2) + down)
            let right = scene.addBody(
                size: F3(width, width, length), density: 1 / (width * width * length), friction: 0.5,
                position: rightPin + down / 2, rotation: rotation)
            scene.addJoint(
                SceneJoint(
                    bodyA: -1, bodyB: left, rA: leftPin, rB: F3(0, 0, length / 2),
                    stiffnessAng: .infinity, hingeAxis: F3(0, 1, 0)))
            scene.addJoint(
                SceneJoint(
                    bodyA: left, bodyB: coupler, rA: F3(0, 0, -length / 2), rB: F3(-span / 2, 0, 0),
                    stiffnessAng: .infinity, hingeAxis: F3(0, 1, 0)))
            scene.addJoint(
                SceneJoint(
                    bodyA: coupler, bodyB: right, rA: F3(span / 2, 0, 0), rB: F3(0, 0, -length / 2),
                    stiffnessAng: .infinity, hingeAxis: F3(0, 1, 0)))
            // The tree's hinge axes already keep motion planar. This pin is
            // the loop constraint, so no unrepresentable hinge closure is needed.
            scene.addJoint(SceneJoint(bodyA: -1, bodyB: right, rA: rightPin, rB: F3(0, 0, length / 2)))
            for pin in [leftPin, rightPin] {
                scene.addBody(
                    size: F3(repeating: 0.13), density: 0, friction: 0,
                    position: pin, shape: .sphere, collisionEnabled: false)
            }
        }
        scene.settings.cameraDistance = max(4, Float(count) * 1.3)
        scene.settings.cameraTargetZ = 1.5
        return scene
    }
}
