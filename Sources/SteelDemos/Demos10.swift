import SteelCore
import simd

// Production-oriented rigid scenarios shared by AVBD and Steel. These are
// deliberately more structured than synthetic piles: compound bodies,
// articulated mechanisms, free-body impacts, and dense resting manifolds all
// appear in scenes a user can recognize and play with.

extension Demos {
    /// Simple open plastic storage totes: one floor, four outward-sloped
    /// walls, and an external top rim. Identical totes nest under gravity;
    /// there is no internal support geometry, interlock, or joint.
    public static func cargo(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "cargo")
        scene.settings.iterations = 16
        scene.settings.collisionMargin = 0.004
        addGround(&scene, friction: 0.75)

        let height: Float = 0.90
        // A real nesting tote needs enough draft not to become a friction
        // wedge. Release from rest is controlled by STATIC friction: the
        // 14° draft exceeds atan(0.24) (13.5°), with dynamic friction 0.22.
        // The former static coefficient 0.58 made this a self-locking taper
        // despite exceeding the dynamic friction angle.
        let lower = F3(1.84, 1.14, 0)
        let upper = F3(2.24, 1.54, 0)
        let wall: Float = 0.08
        let floorThickness: Float = 0.10
        let rim: Float = 0.10
        let wallRise = height - floorThickness
        let xOutset = (upper.x - lower.x) / 2
        let yOutset = (upper.y - lower.y) / 2
        let xSlope = atan2(xOutset, wallRise)
        let ySlope = atan2(yOutset, wallRise)
        let xWallLength = hypot(wallRise, xOutset)
        let yWallLength = hypot(wallRise, yOutset)

        @discardableResult
        func tote(position: F3, color: F3) -> Int {
            let size = F3(upper.x + rim, upper.y + rim, height + rim / 2)
            let body = scene.addBody(
                size: size, density: 4.5, friction: 0.24,
                dynamicFriction: 0.22,
                position: position,
                collisionEnabled: false)

            _ = scene.addCollider(
                body: body,
                size: F3(lower.x, lower.y, floorThickness),
                localPosition: F3(0, 0, -height / 2 + floorThickness / 2),
                renderColor: color)

            let wallCenterZ = floorThickness / 2
            let xCenter = (lower.x + upper.x) / 4
            let yCenter = (lower.y + upper.y) / 4
            for side: Float in [-1, 1] {
                _ = scene.addCollider(
                    body: body,
                    size: F3(wall, lower.y, xWallLength),
                    localPosition: F3(side * xCenter, 0, wallCenterZ),
                    localRotation: Quat(
                        angle: side * xSlope, axis: F3(0, 1, 0)),
                    renderColor: color)
                _ = scene.addCollider(
                    body: body,
                    size: F3(lower.x - 2 * wall, wall, yWallLength),
                    localPosition: F3(0, side * yCenter, wallCenterZ),
                    localRotation: Quat(
                        angle: -side * ySlope, axis: F3(1, 0, 0)),
                    renderColor: color)
            }

            // The lip projects outward, like an ordinary molded tote. It is
            // the only nesting stop; the interior remains completely empty.
            let rimZ = height / 2
            for side: Float in [-1, 1] {
                _ = scene.addCollider(
                    body: body, size: F3(rim, upper.y + rim, rim),
                    localPosition: F3(side * upper.x / 2, 0, rimZ),
                    renderColor: color * 0.88)
                _ = scene.addCollider(
                    body: body, size: F3(upper.x + rim, rim, rim),
                    localPosition: F3(0, side * upper.y / 2, rimZ),
                    renderColor: color * 0.88)
            }
            return body
        }

        let lanes = max(1, min(scale, 3))
        let colors = [
            F3(0.45, 0.48, 0.52), F3(0.18, 0.43, 0.72),
            F3(0.80, 0.42, 0.12), F3(0.20, 0.55, 0.38),
        ]

        for lane in 0..<lanes {
            let y = (Float(lane) - Float(lanes - 1) / 2) * 2.25
            for level in 0..<4 {
                let z = height / 2 + Float(level) * 0.62
                _ = tote(
                    position: F3(-1.35, y, z),
                    color: colors[level])
                _ = tote(
                    position: F3(1.35, y, z),
                    color: colors[(level + 1) % colors.count])
            }
        }

        scene.settings.cameraDistance = 10 + Float(lanes - 1) * 1.8
        scene.settings.cameraTargetZ = 1.3
        return scene
    }

    /// A free-base humanoid dummy drops onto mixed clutter while a separate
    /// moving crate strikes the articulation. This combines deep joint-space
    /// response with static and free-body contacts in the same event.
    public static func robotDrop(scale: Int = 1) -> PhysicsScene {
        var scene = PhysicsScene(name: "robotdrop")
        scene.settings.iterations = 18
        scene.settings.collisionMargin = 0.008
        addGround(&scene, friction: 0.8)

        @discardableResult
        func part(
            size: F3, at position: F3, shape: BodyShape = .box,
            density: Float, color: F3
        ) -> Int {
            let body = scene.addBody(
                size: size, density: density, friction: 0.65,
                position: position, shape: shape,
                collisionEnabled: false)
            _ = scene.addCollider(
                body: body, size: size, shape: shape,
                renderColor: color)
            return body
        }

        func addDummy(x: Float, y: Float) {
            let o = F3(x, y, 0)
            let shell = F3(0.72, 0.76, 0.82)
            let limb = F3(0.22, 0.34, 0.68)
            // Contact producers already suppress each directly jointed pair.
            // Keep every other link collidable, and author a pose with real
            // clearance so enabling self-collision does not begin with a
            // thigh/arm depenetration impulse.
            let pelvis = part(
                size: F3(0.48, 0.34, 0.27),
                at: o + F3(0, 0, 4.25),
                density: 620, color: shell)
            let torso = part(
                size: F3(0.56, 0.38, 0.66),
                at: o + F3(0, 0, 4.70),
                density: 310, color: shell)
            let head = part(
                size: F3(repeating: 0.36),
                at: o + F3(0, 0, 5.21), shape: .sphere,
                density: 460, color: F3(0.82, 0.64, 0.42))
            scene.addJoint(
                SceneJoint(
                    bodyA: pelvis, bodyB: torso,
                    rA: F3(0, 0, 0.135), rB: F3(0, 0, -0.33),
                    stiffnessAng: .infinity,
                    hingeAxis: F3(0, 1, 0), armature: 0.02,
                    limitLo: -0.55, limitHi: 0.55))
            scene.addJoint(
                SceneJoint(
                    bodyA: torso, bodyB: head,
                    rA: F3(0, 0, 0.33), rB: F3(0, 0, -0.18),
                    stiffnessAng: .infinity))

            for sy in [Float(-1), 1] {
                let side = sy * 0.18
                let armSide = sy * 0.40
                let thigh = part(
                    size: F3(0.55, 0.105, 0),
                    at: o + F3(0, side, 3.77), shape: .capsule,
                    density: 760, color: limb)
                let shin = part(
                    size: F3(0.54, 0.09, 0),
                    at: o + F3(0, side, 3.03), shape: .capsule,
                    density: 700, color: limb)
                let foot = part(
                    size: F3(0.40, 0.22, 0.14),
                    at: o + F3(0.11, side, 2.62),
                    density: 520, color: F3(0.16, 0.20, 0.25))
                scene.addJoint(
                    SceneJoint(
                        bodyA: pelvis, bodyB: thigh,
                        rA: F3(0, side, -0.10), rB: F3(0, 0, 0.38)))
                scene.addJoint(
                    SceneJoint(
                        bodyA: thigh, bodyB: shin,
                        rA: F3(0, 0, -0.38), rB: F3(0, 0, 0.36),
                        stiffnessAng: .infinity,
                        hingeAxis: F3(0, 1, 0), armature: 0.015,
                        limitLo: -2.5, limitHi: 0.15))
                scene.addJoint(
                    SceneJoint(
                        bodyA: shin, bodyB: foot,
                        rA: F3(0, 0, -0.36), rB: F3(-0.11, 0, 0.07),
                        stiffnessAng: .infinity,
                        hingeAxis: F3(0, 1, 0), armature: 0.01,
                        limitLo: -0.65, limitHi: 0.65))

                let upperArm = part(
                    size: F3(0.44, 0.085, 0),
                    at: o + F3(0, armSide, 4.62),
                    shape: .capsule, density: 620, color: limb)
                let forearm = part(
                    size: F3(0.42, 0.075, 0),
                    at: o + F3(0, armSide, 4.05),
                    shape: .capsule, density: 610, color: limb)
                let hand = part(
                    size: F3(repeating: 0.18),
                    at: o + F3(0, armSide, 3.74),
                    shape: .sphere, density: 520,
                    color: F3(0.82, 0.64, 0.42))
                scene.addJoint(
                    SceneJoint(
                        bodyA: torso, bodyB: upperArm,
                        rA: F3(0, sy * 0.19, 0.245),
                        rB: F3(0, -sy * 0.21, 0.305)))
                scene.addJoint(
                    SceneJoint(
                        bodyA: upperArm, bodyB: forearm,
                        rA: F3(0, 0, -0.305), rB: F3(0, 0, 0.285),
                        stiffnessAng: .infinity,
                        hingeAxis: F3(0, 1, 0), armature: 0.006,
                        limitLo: -2.6, limitHi: 0.1))
                scene.addJoint(
                    SceneJoint(
                        bodyA: forearm, bodyB: hand,
                        rA: F3(0, 0, -0.285), rB: .zero,
                        // The light spherical hand otherwise gives this 3-DOF
                        // wrist almost zero reflected inertia at impact.
                        armature: 0.02))
            }
        }

        let robots = max(1, min(scale, 2))
        for index in 0..<robots {
            addDummy(
                x: Float(index) * 2.2 - Float(robots - 1) * 1.1,
                y: 0)
        }

        // Mixed clutter catches different links at different moments.
        _ = scene.addBody(
            size: F3(1.25, 1.4, 0.48), density: 0,
            friction: 0.75, position: F3(-0.55, 0, 0.24),
            rotation: Quat(angle: 0.18, axis: F3(0, 1, 0)))
        _ = scene.addBody(
            size: F3(0.55, 1.0, 0.8), density: 80,
            friction: 0.65, position: F3(0.65, 0.3, 1.05),
            rotation: Quat(angle: 0.25, axis: normalize(F3(1, 0, 1))))
        _ = scene.addCapsule(
            length: 0.75, radius: 0.16, density: 120,
            friction: 0.5, position: F3(-0.9, -0.65, 1.4),
            rotation: Quat(
                angle: .pi / 2,
                axis: F3(1, 0, 0)))
        _ = scene.addBody(
            size: F3(0.72, 0.72, 0.72), density: 95,
            friction: 0.6, position: F3(-3.2, 0, 3.6),
            rotation: Quat(
                angle: 0.2,
                axis: normalize(F3(1, 1, 0))),
            velocity: F3(5.2, 0, 0))

        scene.settings.cameraDistance = 10 + Float(robots - 1) * 2
        scene.settings.cameraTargetZ = 2.7
        return scene
    }

}
