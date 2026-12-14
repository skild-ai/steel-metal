// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Assets
import Scene
import Solver

/// Multiphysics cable + rigid-body coupling and 1-arm / 2-arm Franka Panda manipulation scenes
/// (with `pinchBlocks = true` and 60 Hz `drive_cycle` trajectories).
enum CableMultiphysicsGallery {

    typealias Card = CableSceneGalleryTests.GalleryCard
    typealias BuiltScene = (card: Card, desc: SceneDescription, control: JSONValue?)

    // MARK: - Shared Helpers

    private static func addCableVisuals(
        to desc: inout SceneDescription,
        cable: SceneDescription.AddedCable,
        radius: Double,
        points: [SIMD3<Double>],
        color: SIMD3<Double>
    ) {
        let bodySet = Set(cable.bodyIndices)
        for i in desc.shapes.indices where desc.shapes[i].body.map(bodySet.contains) == true {
            desc.shapes[i].color = color
            desc.shapes[i].visible = true
        }
    }

    private static func boxInertia(mass: Double, half: SIMD3<Double>) -> [Double] {
        let sx = 2 * half.x, sy = 2 * half.y, sz = 2 * half.z
        let ix = mass * (sy * sy + sz * sz) / 12.0
        let iy = mass * (sx * sx + sz * sz) / 12.0
        let iz = mass * (sx * sx + sy * sy) / 12.0
        return [ix, 0, 0, 0, iy, 0, 0, 0, iz]
    }

    private static func attachCableToRigidBody(
        desc: inout SceneDescription,
        cable: SceneDescription.AddedCable,
        points: [SIMD3<Double>],
        parentBody: Int,
        parentShapeIndex: Int?,
        parentBodyPose: ScenePose,
        parentAnchorLocal: SIMD3<Double>,
        material: SceneDescription.CableMaterial,
        name: String
    ) {
        let rootJIdx = cable.jointIndices[0]
        let frames = SceneDescription.parallelTransportFrames(points: points, closed: false)
        let segLen = simd_length(points[1] - points[0])
        let qRel = (parentBodyPose.rotation.inverse * frames[0]).normalized
        var j = SceneDescription.Joint(
            name: "\(name)_attach",
            kind: .cable(linear: 3, angular: 3),
            parent: parentBody,
            child: cable.bodyIndices[0],
            parentFrame: ScenePose(position: parentAnchorLocal),
            childFrame: ScenePose(position: SIMD3(0, 0, -0.5 * segLen))
        )
        j.position = [0, 0, 0, qRel.imag.x, qRel.imag.y, qRel.imag.z, qRel.real]
        j.restPosition = j.position
        let invL = 1.0 / max(segLen, 1e-6)
        let keLin = [material.shearRigidity * invL, material.shearRigidity * invL, material.stretchRigidity * invL]
        let kdLin = [material.shearDamping * invL, material.shearDamping * invL, material.stretchDamping * invL]
        let keAng = [material.bendRigidity * invL, material.bendRigidity * invL, material.twistRigidity * invL]
        let kdAng = [material.bendDamping * invL, material.bendDamping * invL, material.twistDamping * invL]
        for k in 0..<3 {
            j.dofs[k].passiveStiffness = keLin[k]; j.dofs[k].passiveDamping = kdLin[k]
            j.dofs[3 + k].passiveStiffness = keAng[k]; j.dofs[3 + k].passiveDamping = kdAng[k]
        }
        desc.joints[rootJIdx] = j
        if let parentShapeIndex {
            // Exclude the first 2 cable segments from colliding with the coupled rigid body
            for b in cable.bodyIndices.prefix(2) {
                if let sIdx = desc.shapes.firstIndex(where: { $0.body == b }) {
                    desc.excludedShapePairs.append(SceneDescription.ShapePair(parentShapeIndex, sIdx))
                }
            }
        }
    }

    private static func makeDriveCycleJSON(
        rate: Double,
        repeatFrom: Int,
        tracks: [(dof: Int, positions: [Double])]
    ) -> JSONValue {
        let dt = 1.0 / rate
        let encodedTracks: [JSONValue] = tracks.map { track in
            let n = track.positions.count
            var vels = [Double](repeating: 0, count: n)
            for i in 0..<n {
                let prev = i > 0 ? track.positions[i - 1] : track.positions[0]
                let next = i + 1 < n ? track.positions[i + 1] : track.positions[n - 1]
                let span = (i > 0 && i + 1 < n) ? (2.0 * dt) : dt
                vels[i] = (next - prev) / span
            }
            return .object([
                "dof": .number(Double(track.dof)),
                "position": .array(track.positions.map { .number($0) }),
                "velocity": .array(vels.map { .number($0) }),
            ])
        }
        return .object([
            "type": .string("drive_cycle"),
            "rate": .number(rate),
            "repeat_from": .number(Double(repeatFrom)),
            "tracks": .array(encodedTracks),
        ])
    }

    // MARK: - Franka Panda 7-DOF Arm + Parallel-Jaw Gripper + Exact DLS IK

    private struct FrankaArm {
        let basePosition: SIMD3<Double>
        let baseYaw: Double
        /// Scene DOF indices for the 7 arm revolute joints + 2 finger prismatic joints.
        let dofIndices: [Int]
        let fingerShapeIndices: [Int]

        // Link lengths (Franka Panda proportions)
        static let d1 = 0.333
        static let lUpper = 0.316
        static let lFore = 0.384
        static let lHand = 0.165 // wrist center to finger-pad grasp center

        /// Exact forward kinematics of the 7-DOF arm TCP position & orientation in world space.
        func fk(q: [Double]) -> (pos: SIMD3<Double>, rot: simd_quatd) {
            var p = basePosition + SIMD3(0, 0, Self.d1)
            var r = simd_quatd(angle: baseYaw, axis: SIMD3(0, 0, 1))
            // J1: Z yaw
            r = (r * simd_quatd(angle: q[0], axis: SIMD3(0, 0, 1))).normalized
            // J2: Y pitch
            r = (r * simd_quatd(angle: q[1], axis: SIMD3(0, 1, 0))).normalized
            // Upper arm along +Z
            p += r.act(SIMD3(0, 0, Self.lUpper))
            // J3: Z roll
            r = (r * simd_quatd(angle: q[2], axis: SIMD3(0, 0, 1))).normalized
            // J4: Y pitch
            r = (r * simd_quatd(angle: q[3], axis: SIMD3(0, 1, 0))).normalized
            // Forearm along +Z
            p += r.act(SIMD3(0, 0, Self.lFore))
            // J5: Z roll
            r = (r * simd_quatd(angle: q[4], axis: SIMD3(0, 0, 1))).normalized
            // J6: Y pitch
            r = (r * simd_quatd(angle: q[5], axis: SIMD3(0, 1, 0))).normalized
            // J7: Z wrist roll
            r = (r * simd_quatd(angle: q[6], axis: SIMD3(0, 0, 1))).normalized
            // Hand + finger tips along +Z
            p += r.act(SIMD3(0, 0, Self.lHand))
            return (p, r)
        }

        /// Damped least-squares IK for TCP position + top-down gripper orientation with wrist yaw `yawWorld`.
        /// Target hand local +Z points straight DOWN `(0, 0, -1)` and local +Y (finger closing axis)
        /// points along `(-sin(yawWorld), cos(yawWorld), 0)`.
        func solveIK(targetPos: SIMD3<Double>, yawWorld: Double, seed: [Double]) -> [Double] {
            var q = seed
            let qDown = simd_quatd(angle: .pi, axis: SIMD3(1, 0, 0))
            let qTarget = (simd_quatd(angle: yawWorld, axis: SIMD3(0, 0, 1)) * qDown).normalized
            let eps = 1e-4
            let lambda = 0.08
            for _ in 0..<45 {
                let cur = fk(q: q)
                let ePos = targetPos - cur.pos
                var qErr = (qTarget * cur.rot.inverse).normalized
                if qErr.real < 0 { qErr = simd_quatd(ix: -qErr.imag.x, iy: -qErr.imag.y, iz: -qErr.imag.z, r: -qErr.real) }
                let eAng = 2.0 * qErr.imag
                let err: [Double] = [ePos.x, ePos.y, ePos.z, 0.35 * eAng.x, 0.35 * eAng.y, 0.35 * eAng.z]
                if simd_length(ePos) < 5e-4 && simd_length(eAng) < 2e-3 { break }

                // 6x7 numerical Jacobian
                var J = [[Double]](repeating: [Double](repeating: 0, count: 7), count: 6)
                for col in 0..<7 {
                    var q2 = q
                    q2[col] += eps
                    let c2 = fk(q: q2)
                    let dp = (c2.pos - cur.pos) / eps
                    var dq = (c2.rot * cur.rot.inverse).normalized
                    if dq.real < 0 { dq = simd_quatd(ix: -dq.imag.x, iy: -dq.imag.y, iz: -dq.imag.z, r: -dq.real) }
                    let dw = (2.0 * dq.imag) / eps
                    J[0][col] = dp.x; J[1][col] = dp.y; J[2][col] = dp.z
                    J[3][col] = 0.35 * dw.x; J[4][col] = 0.35 * dw.y; J[5][col] = 0.35 * dw.z
                }
                // Solve (J J^T + lambda^2 I) y = err via 6x6 Gauss-Jordan, then dq = J^T y
                var A = [[Double]](repeating: [Double](repeating: 0, count: 7), count: 6)
                for r in 0..<6 {
                    for c in 0..<6 {
                        var s = (r == c) ? (lambda * lambda) : 0.0
                        for k in 0..<7 { s += J[r][k] * J[c][k] }
                        A[r][c] = s
                    }
                    A[r][6] = err[r]
                }
                for p in 0..<6 {
                    let piv = A[p][p]
                    if abs(piv) < 1e-12 { continue }
                    for c in p..<7 { A[p][c] /= piv }
                    for r in 0..<6 where r != p {
                        let f = A[r][p]
                        for c in p..<7 { A[r][c] -= f * A[p][c] }
                    }
                }
                for col in 0..<7 {
                    var dq = 0.0
                    for r in 0..<6 { dq += J[r][col] * A[r][6] }
                    q[col] += max(-0.25, min(0.25, dq))
                }
                // Respect joint limits
                q[1] = max(-1.7, min(1.7, q[1]))
                q[3] = max(-2.9, min(-0.15, q[3]))
                q[5] = max(-2.8, min(2.8, q[5]))
            }
            return q
        }
    }

    private static func addFrankaArm(
        to desc: inout SceneDescription,
        name: String,
        basePosition: SIMD3<Double>,
        baseYaw: Double,
        initialQ: [Double],
        initialFinger: Double = 0.038,
        accentColor: SIMD3<Double> = SIMD3(0.92, 0.93, 0.96)
    ) -> FrankaArm {
        let dark = SIMD3<Double>(0.22, 0.24, 0.28)
        let padCol = SIMD3<Double>(0.18, 0.19, 0.22)

        // Base pedestal (fixed to world)
        let baseBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "\(name)_base", mass: 5.0, inertia: boxInertia(mass: 5.0, half: SIMD3(0.08, 0.08, 0.07))))
        let basePose = ScenePose(position: basePosition + SIMD3(0, 0, 0.07), rotation: simd_quatd(angle: baseYaw, axis: SIMD3(0, 0, 1)))
        desc.joints.append(.fixed("\(name)_base_fix", parent: nil, child: baseBody, parentFrame: basePose))
        desc.visuals.append(SceneDescription.Visual(name: "\(name)_base_vis", body: baseBody, geometry: .shape(.capsule(radius: 0.075, halfLength: 0.07)), color: dark))

        var dofIndices: [Int] = []
        var parentBody = baseBody
        var armShapeIndices: [Int] = []

        func nextDofIndex() -> Int {
            desc.joints.reduce(0) { $0 + $1.dofs.count }
        }

        // Helper for revolute arm links
        func addLink(
            suffix: String,
            axis: SIMD3<Double>,
            parentOffset: SIMD3<Double>,
            childOffset: SIMD3<Double>,
            mass: Double,
            visRadius: Double,
            visHalfLen: Double,
            visOffset: SIMD3<Double>,
            color: SIMD3<Double>,
            q0: Double,
            ke: Double,
            kd: Double,
            maxTorque: Double,
            lower: Double,
            upper: Double
        ) -> Int {
            let b = desc.bodies.count
            desc.bodies.append(SceneDescription.Body(name: "\(name)_\(suffix)", mass: mass, inertia: boxInertia(mass: mass, half: SIMD3(visRadius, visRadius, max(visHalfLen, visRadius)))))
            let dIdx = nextDofIndex()
            dofIndices.append(dIdx)
            var j = SceneDescription.Joint(
                name: "\(name)_j_\(suffix)",
                kind: .revolute,
                parent: parentBody,
                child: b,
                parentFrame: ScenePose(position: parentOffset),
                childFrame: ScenePose(position: childOffset)
            )
            j.position = [q0]
            j.dofs[0].axis = axis
            j.dofs[0].armature = 0.08
            j.dofs[0].lower = lower
            j.dofs[0].upper = upper
            j.dofs[0].drive = SceneDescription.Drive(stiffness: ke, damping: kd, targetPosition: q0, maxForce: maxTorque)
            desc.joints.append(j)
            desc.visuals.append(
                SceneDescription.Visual(
                    name: "\(name)_vis_\(suffix)", body: b,
                    pose: ScenePose(position: visOffset),
                    geometry: .shape(.capsule(radius: visRadius, halfLength: visHalfLen)),
                    color: color
                )
            )
            parentBody = b
            return b
        }

        // J1 (Z yaw at top of pedestal -> shoulder at +0.263)
        _ = addLink(suffix: "l1", axis: SIMD3(0, 0, 1), parentOffset: SIMD3(0, 0, 0.263), childOffset: .zero,
                    mass: 3.5, visRadius: 0.055, visHalfLen: 0.09, visOffset: SIMD3(0, 0, -0.09), color: accentColor,
                    q0: initialQ[0], ke: 1200, kd: 90, maxTorque: 200, lower: -2.9, upper: 2.9)
        // J2 (Y pitch at shoulder -> upper arm length lUpper = 0.316)
        _ = addLink(suffix: "l2", axis: SIMD3(0, 1, 0), parentOffset: .zero, childOffset: SIMD3(0, 0, -0.5 * FrankaArm.lUpper),
                    mass: 3.0, visRadius: 0.048, visHalfLen: 0.5 * FrankaArm.lUpper, visOffset: .zero, color: accentColor,
                    q0: initialQ[1], ke: 1200, kd: 90, maxTorque: 200, lower: -1.8, upper: 1.8)
        // J3 (Z roll at elbow)
        _ = addLink(suffix: "l3", axis: SIMD3(0, 0, 1), parentOffset: SIMD3(0, 0, 0.5 * FrankaArm.lUpper), childOffset: .zero,
                    mass: 2.0, visRadius: 0.046, visHalfLen: 0.03, visOffset: .zero, color: dark,
                    q0: initialQ[2], ke: 1000, kd: 75, maxTorque: 180, lower: -2.9, upper: 2.9)
        // J4 (Y pitch at elbow -> forearm length lFore = 0.384)
        _ = addLink(suffix: "l4", axis: SIMD3(0, 1, 0), parentOffset: .zero, childOffset: SIMD3(0, 0, -0.5 * FrankaArm.lFore),
                    mass: 2.4, visRadius: 0.042, visHalfLen: 0.5 * FrankaArm.lFore, visOffset: .zero, color: accentColor,
                    q0: initialQ[3], ke: 1000, kd: 75, maxTorque: 180, lower: -3.0, upper: -0.05)
        // J5 (Z roll at wrist)
        _ = addLink(suffix: "l5", axis: SIMD3(0, 0, 1), parentOffset: SIMD3(0, 0, 0.5 * FrankaArm.lFore), childOffset: .zero,
                    mass: 1.2, visRadius: 0.038, visHalfLen: 0.025, visOffset: .zero, color: dark,
                    q0: initialQ[4], ke: 600, kd: 45, maxTorque: 100, lower: -2.9, upper: 2.9)
        // J6 (Y pitch at wrist)
        _ = addLink(suffix: "l6", axis: SIMD3(0, 1, 0), parentOffset: .zero, childOffset: .zero,
                    mass: 1.0, visRadius: 0.036, visHalfLen: 0.025, visOffset: .zero, color: accentColor,
                    q0: initialQ[5], ke: 600, kd: 45, maxTorque: 100, lower: -3.0, upper: 3.0)
        // J7 (Z wrist roll -> hand flange + palm bar)
        let handBody = addLink(suffix: "hand", axis: SIMD3(0, 0, 1), parentOffset: .zero, childOffset: SIMD3(0, 0, -0.055),
                               mass: 0.9, visRadius: 0.034, visHalfLen: 0.04, visOffset: SIMD3(0, 0, -0.01), color: dark,
                               q0: initialQ[6], ke: 450, kd: 35, maxTorque: 80, lower: -4.5, upper: 4.5)
        // Palm cross-bar visual
        desc.visuals.append(
            SceneDescription.Visual(
                name: "\(name)_palm_bar", body: handBody,
                pose: ScenePose(position: SIMD3(0, 0, 0.045)),
                geometry: .shape(.box(halfExtents: SIMD3(0.024, 0.075, 0.022))),
                color: accentColor
            )
        )

        // Two prismatic parallel-jaw fingers (left along +Y, right along -Y)
        // Finger inner face is at y = +-q_finger; pad thickness = 0.010 m -> pad center at y = +-(q_finger + 0.005).
        // Finger tip extends from z = 0.065 to z = 0.145 (centered at z = 0.110 -> 0.055 + 0.110 = 0.165 = lHand!).
        var fingerShapes: [Int] = []
        let padHalf = SIMD3<Double>(0.016, 0.006, 0.036)
        for (fIdx, sgn) in [(0, 1.0), (1, -1.0)] {
            let fb = desc.bodies.count
            desc.bodies.append(SceneDescription.Body(name: "\(name)_finger_\(fIdx)", mass: 0.15, inertia: boxInertia(mass: 0.15, half: padHalf)))
            let dIdx = nextDofIndex()
            dofIndices.append(dIdx)
            var fj = SceneDescription.Joint(
                name: "\(name)_j_finger_\(fIdx)",
                kind: .prismatic,
                parent: handBody,
                child: fb,
                parentFrame: ScenePose(position: SIMD3(0, sgn * padHalf.y, 0.110)),
                childFrame: .identity
            )
            fj.position = [initialFinger]
            fj.dofs[0].axis = SIMD3(0, sgn, 0)
            fj.dofs[0].armature = 0.02
            fj.dofs[0].lower = 0.0
            fj.dofs[0].upper = 0.045
            fj.dofs[0].drive = SceneDescription.Drive(stiffness: 1500, damping: 45, targetPosition: initialFinger, maxForce: 250)
            desc.joints.append(fj)

            var fs = SceneDescription.Shape(name: "\(name)_fshape_\(fIdx)", body: fb, geometry: .box(halfExtents: padHalf))
            fs.material.friction = 1.6
            fs.material.restitution = 0.0
            fs.color = padCol
            let sIdx = desc.shapes.count
            desc.shapes.append(fs)
            fingerShapes.append(sIdx)
            armShapeIndices.append(sIdx)
        }
        // Exclude finger-finger collision when fully closed
        desc.excludedShapePairs.append(SceneDescription.ShapePair(fingerShapes[0], fingerShapes[1]))

        return FrankaArm(basePosition: basePosition, baseYaw: baseYaw, dofIndices: dofIndices, fingerShapeIndices: fingerShapes)
    }

    // MARK: - 13. Desktop Mouse & Power Cord (Cable-Rigid Coupling)

    static func makeMouseAndPowerCord() -> BuiltScene {
        var desc = SceneDescription(name: "cable_desktop_mouse_and_power_cord")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.timing.frameDuration = 1.0 / 60.0
        desc.timing.substeps = 2
        desc.solver.options.contactRegularization = 0
        desc.solver.options.iterations = 24
        desc.solver.options.omega = 1.5
        desc.solver.options.beta = 0.35
        desc.solver.articulatedContactResponse = .propagation
        desc.camera = SceneDescription.Camera(eye: SIMD3(0.55, -1.15, 0.72), target: SIMD3(0.35, 0.0, 0.06))
        desc.shapes.append(.ground(friction: 0.6))

        // Assembly 1: Desktop Computer Mouse coupled to a 22-segment USB cable anchored at x = 0
        let mouseHalf = SIMD3<Double>(0.055, 0.032, 0.018)
        let mousePos = SIMD3<Double>(0.72, -0.22, mouseHalf.z + 0.005)
        let mouseBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "mouse_body", mass: 0.12, inertia: boxInertia(mass: 0.12, half: mouseHalf)))
        desc.joints.append(.free("mouse_free", child: mouseBody, pose: ScenePose(position: mousePos)))
        var mouseShape = SceneDescription.Shape(name: "mouse_col", body: mouseBody, geometry: .box(halfExtents: mouseHalf))
        mouseShape.material.friction = 0.25
        mouseShape.visible = false
        let mouseShapeIdx = desc.shapes.count
        desc.shapes.append(mouseShape)
        // Sculpted desktop mouse visuals (charcoal rounded shell + metallic scroll wheel + strain-relief boot)
        desc.visuals.append(SceneDescription.Visual(
            name: "mouse_shell_vis", body: mouseBody,
            pose: ScenePose(position: SIMD3(0, 0, -0.002), rotation: simd_quatd(angle: .pi * 0.5, axis: SIMD3(0, 1, 0))),
            geometry: .shape(.capsule(radius: 0.022, halfLength: 0.036)), color: SIMD3(0.20, 0.22, 0.26)
        ))
        desc.visuals.append(SceneDescription.Visual(
            name: "mouse_wheel_vis", body: mouseBody,
            pose: ScenePose(position: SIMD3(-0.022, 0, 0.017)),
            geometry: .shape(.box(halfExtents: SIMD3(0.010, 0.004, 0.005))), color: SIMD3(0.75, 0.78, 0.82)
        ))

        let usbSegs = 20
        let usbRadius = 0.006
        let usbMat = SceneDescription.CableMaterial.elastic(
            radius: usbRadius, youngsModulus: 4e6, poissonsRatio: 0.3,
            stretchDamping: 1.0, bendDamping: 0.01, twistDamping: 0.01
        )
        let usbPts = (0...usbSegs).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(usbSegs)
            let x = (mousePos.x - mouseHalf.x) * (1.0 - t)
            let y = -0.22 + 0.06 * sin(.pi * t)
            let z = mousePos.z + 0.03 * sin(.pi * t)
            return SIMD3(x, y, z)
        }
        let usbCable = desc.addCable(
            name: "usb_cord", points: usbPts, inextensible: false, pinStart: false,
            radius: usbRadius, density: 1100, material: usbMat, friction: 0.5
        )
        attachCableToRigidBody(
            desc: &desc, cable: usbCable, points: usbPts,
            parentBody: mouseBody, parentShapeIndex: mouseShapeIdx,
            parentBodyPose: ScenePose(position: mousePos),
            parentAnchorLocal: SIMD3(-mouseHalf.x, 0, 0),
            material: usbMat, name: "usb_cord"
        )
        addCableVisuals(to: &desc, cable: usbCable, radius: usbRadius, points: usbPts, color: SIMD3(0.22, 0.58, 0.92))

        // Assembly 2: Power Brick coupled to a thicker 22-segment orange power cord with an AC plug at the far end
        let brickHalf = SIMD3<Double>(0.065, 0.038, 0.022)
        let brickPos = SIMD3<Double>(0.12, 0.22, brickHalf.z + 0.005)
        let brickBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "power_brick", mass: 0.35, inertia: boxInertia(mass: 0.35, half: brickHalf)))
        desc.joints.append(.free("brick_free", child: brickBody, pose: ScenePose(position: brickPos)))
        var brickShape = SceneDescription.Shape(name: "brick_col", body: brickBody, geometry: .box(halfExtents: brickHalf))
        brickShape.material.friction = 0.65
        brickShape.visible = false
        let brickShapeIdx = desc.shapes.count
        desc.shapes.append(brickShape)
        // Power brick body + green LED indicator + strain relief boot
        desc.visuals.append(SceneDescription.Visual(name: "brick_vis", body: brickBody, geometry: .shape(.box(halfExtents: brickHalf)), color: SIMD3(0.16, 0.17, 0.20)))
        desc.visuals.append(SceneDescription.Visual(name: "brick_led_vis", body: brickBody, pose: ScenePose(position: SIMD3(0.035, 0.015, brickHalf.z + 0.001)), geometry: .shape(.box(halfExtents: SIMD3(0.006, 0.006, 0.0015))), color: SIMD3(0.18, 0.92, 0.35)))
        desc.visuals.append(SceneDescription.Visual(name: "brick_boot_vis", body: brickBody, pose: ScenePose(position: SIMD3(brickHalf.x + 0.008, 0, 0), rotation: simd_quatd(angle: .pi * 0.5, axis: SIMD3(0, 1, 0))), geometry: .shape(.capsule(radius: 0.012, halfLength: 0.010)), color: SIMD3(0.25, 0.26, 0.28)))

        let cordSegs = 22
        let cordRadius = 0.009
        let cordMat = SceneDescription.CableMaterial.elastic(
            radius: cordRadius, youngsModulus: 6e6, poissonsRatio: 0.3,
            stretchDamping: 1.5, bendDamping: 0.015, twistDamping: 0.015,
            dahlEpsMax: 0.05, dahlTau: 1.0
        )
        let cordPts = (0...cordSegs).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(cordSegs)
            let x = (brickPos.x + brickHalf.x) + t * 0.65
            let y = 0.22 - 0.08 * sin(1.5 * .pi * t)
            let z = brickPos.z + 0.05 * sin(.pi * t)
            return SIMD3(x, y, z)
        }
        let powerCable = desc.addCable(
            name: "power_cord", points: cordPts, inextensible: false, pinStart: false,
            radius: cordRadius, density: 1300, material: cordMat, friction: 0.6
        )
        attachCableToRigidBody(
            desc: &desc, cable: powerCable, points: cordPts,
            parentBody: brickBody, parentShapeIndex: brickShapeIdx,
            parentBodyPose: ScenePose(position: brickPos),
            parentAnchorLocal: SIMD3(brickHalf.x, 0, 0),
            material: cordMat, name: "power_cord"
        )
        addCableVisuals(to: &desc, cable: powerCable, radius: cordRadius, points: cordPts, color: SIMD3(0.95, 0.45, 0.12))

        // Rigid AC plug block welded to the far tip of the power cord
        let plugHalf = SIMD3<Double>(0.024, 0.018, 0.016)
        let plugBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "ac_plug", mass: 0.08, inertia: boxInertia(mass: 0.08, half: plugHalf)))
        let lastCordSeg = powerCable.bodyIndices.last!
        let lastSegLen = simd_length(cordPts[cordSegs] - cordPts[cordSegs - 1])
        desc.joints.append(.fixed("ac_plug_weld", parent: lastCordSeg, child: plugBody,
                                  parentFrame: ScenePose(position: SIMD3(0, 0, 0.5 * lastSegLen + plugHalf.z))))
        var plugShape = SceneDescription.Shape(name: "ac_plug_col", body: plugBody, geometry: .box(halfExtents: plugHalf))
        plugShape.material.friction = 0.5
        plugShape.visible = false
        let plugShapeIdx = desc.shapes.count
        desc.shapes.append(plugShape)
        if let lastSegShape = desc.shapes.firstIndex(where: { $0.body == lastCordSeg }) {
            desc.excludedShapePairs.append(SceneDescription.ShapePair(plugShapeIdx, lastSegShape))
        }
        // Sculpted AC plug body + 2 metallic prongs
        desc.visuals.append(SceneDescription.Visual(name: "ac_plug_vis", body: plugBody, geometry: .shape(.box(halfExtents: plugHalf)), color: SIMD3(0.22, 0.23, 0.26)))
        for sgn in [-1.0, 1.0] {
            desc.visuals.append(SceneDescription.Visual(name: "ac_prong_\(sgn)", body: plugBody, pose: ScenePose(position: SIMD3(0, sgn * 0.008, plugHalf.z + 0.010)), geometry: .shape(.box(halfExtents: SIMD3(0.002, 0.002, 0.010))), color: SIMD3(0.84, 0.85, 0.88)))
        }

        return (
            Card(
                name: "cable_desktop_mouse_and_power_cord",
                title: "Desktop Mouse & Power Cord",
                about: "Rigid desktop mouse + USB cable and power brick + Dahl power cord with AC plug. Drag either rigid body with the mouse spring!",
                category: "Cable-Rigid Coupling", mode: "serial", short: "Rigid mouse & power brick coupled to cables"
            ),
            desc, nil
        )
    }

    // MARK: - 14. RJ45 Ethernet Plug & Socket Insertion (example_contacts_rj45_plug.py)

    static func makeRJ45Insertion() -> BuiltScene {
        var desc = SceneDescription(name: "cable_rj45_ethernet_insertion")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.timing.frameDuration = 1.0 / 60.0
        desc.timing.substeps = 3
        desc.solver.options.contactRegularization = 0
        desc.solver.options.iterations = 20
        desc.solver.options.omega = 1.5
        desc.solver.options.beta = 0.35
        desc.solver.articulatedContactResponse = .propagation
        desc.camera = SceneDescription.Camera(eye: SIMD3(0.05, -0.42, 0.22), target: SIMD3(0.0, 0.0, 0.08))
        desc.shapes.append(.ground(friction: 0.6))

        let z0 = 0.09
        // Rigid RJ45 plug body (5.6cm x 3.0cm x 2.4cm) on a driven X-insertion rail
        let plugHalf = SIMD3<Double>(0.028, 0.015, 0.012)
        let plugStartX = -0.09
        let plugBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "rj45_plug", mass: 0.10, inertia: boxInertia(mass: 0.10, half: plugHalf)))
        let slideDof = 0
        var slideJ = SceneDescription.Joint(
            name: "rj45_insert_rail", kind: .prismatic, parent: nil, child: plugBody,
            parentFrame: ScenePose(position: SIMD3(plugStartX, 0, z0)), childFrame: .identity
        )
        slideJ.position = [0.0]
        slideJ.dofs[0].axis = SIMD3(1, 0, 0)
        slideJ.dofs[0].armature = 0.02
        slideJ.dofs[0].drive = SceneDescription.Drive(stiffness: 320, damping: 28, targetPosition: 0.0, maxForce: 120)
        desc.joints.append(slideJ)
        var plugShape = SceneDescription.Shape(name: "rj45_plug_col", body: plugBody, geometry: .box(halfExtents: plugHalf))
        plugShape.material.friction = 0.05
        plugShape.visible = false
        let plugShapeIdx = desc.shapes.count
        desc.shapes.append(plugShape)
        // Sculpted RJ45 plug housing + gold contact pins + blue strain-relief boot
        desc.visuals.append(SceneDescription.Visual(name: "rj45_plug_vis", body: plugBody, geometry: .shape(.box(halfExtents: plugHalf)), color: SIMD3(0.84, 0.88, 0.94)))
        desc.visuals.append(SceneDescription.Visual(name: "rj45_pins_vis", body: plugBody, pose: ScenePose(position: SIMD3(plugHalf.x - 0.006, 0, -plugHalf.z + 0.002)), geometry: .shape(.box(halfExtents: SIMD3(0.006, 0.012, 0.002))), color: SIMD3(0.95, 0.78, 0.20)))
        desc.visuals.append(SceneDescription.Visual(name: "rj45_boot_vis", body: plugBody, pose: ScenePose(position: SIMD3(-plugHalf.x - 0.006, 0, 0), rotation: simd_quatd(angle: .pi * 0.5, axis: SIMD3(0, 1, 0))), geometry: .shape(.capsule(radius: 0.010, halfLength: 0.008)), color: SIMD3(0.14, 0.45, 0.88)))

        // Hinged spring-loaded latch on top of the RJ45 plug (deflects downward under catch lip, snaps up behind it!)
        let latchHalf = SIMD3<Double>(0.018, 0.007, 0.0025)
        let latchBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "rj45_latch", mass: 0.012, inertia: boxInertia(mass: 0.012, half: latchHalf)))
        var latchJ = SceneDescription.Joint(
            name: "rj45_latch_hinge", kind: .revolute, parent: plugBody, child: latchBody,
            parentFrame: ScenePose(position: SIMD3(plugHalf.x - 0.004, 0, plugHalf.z + 0.002)),
            childFrame: ScenePose(position: SIMD3(latchHalf.x, 0, 0))
        )
        latchJ.position = [0.26] // rear tail rises +9.3mm above hinge at rest
        latchJ.dofs[0].axis = SIMD3(0, 1, 0)
        latchJ.dofs[0].armature = 1e-4
        latchJ.dofs[0].lower = -0.02
        latchJ.dofs[0].upper = 0.30
        latchJ.dofs[0].passiveStiffness = 0.12
        latchJ.dofs[0].passiveDamping = 0.015
        latchJ.dofs[0].springReference = 0.26
        desc.joints.append(latchJ)
        var latchShape = SceneDescription.Shape(name: "rj45_latch_col", body: latchBody, geometry: .box(halfExtents: latchHalf))
        latchShape.material.friction = 0.02
        latchShape.visible = false
        let latchShapeIdx = desc.shapes.count
        desc.shapes.append(latchShape)
        desc.excludedShapePairs.append(SceneDescription.ShapePair(plugShapeIdx, latchShapeIdx))
        desc.visuals.append(SceneDescription.Visual(name: "rj45_latch_vis", body: latchBody, geometry: .shape(.box(halfExtents: latchHalf)), color: SIMD3(0.95, 0.65, 0.15)))

        // 20-segment blue Cat6 Ethernet cable attached to the back of the RJ45 plug
        let cabSegs = 20
        let cabR = 0.007
        let cabMat = SceneDescription.CableMaterial.elastic(
            radius: cabR, youngsModulus: 5e6, poissonsRatio: 0.3,
            stretchDamping: 1.0, bendDamping: 0.01, twistDamping: 0.01
        )
        let cabPts = (0...cabSegs).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(cabSegs)
            return SIMD3(plugStartX - plugHalf.x - t * 0.42, 0.0, z0 - 0.02 * sin(.pi * t))
        }
        let ethCable = desc.addCable(
            name: "eth_cable", points: cabPts, inextensible: false, pinStart: false,
            radius: cabR, density: 1100, material: cabMat, friction: 0.6
        )
        attachCableToRigidBody(
            desc: &desc, cable: ethCable, points: cabPts,
            parentBody: plugBody, parentShapeIndex: plugShapeIdx,
            parentBodyPose: ScenePose(position: SIMD3(plugStartX, 0, z0)),
            parentAnchorLocal: SIMD3(-plugHalf.x, 0, 0),
            material: cabMat, name: "eth_cable"
        )
        addCableVisuals(to: &desc, cable: ethCable, radius: cabR, points: cabPts, color: SIMD3(0.14, 0.52, 0.96))

        // Static open-sided RJ45 socket housing (clear underside on catch lip at z0 + 0.0185 so latch slides under & snaps behind!)
        let sockCol = SIMD3<Double>(0.34, 0.38, 0.46)
        let lipCol = SIMD3<Double>(0.45, 0.52, 0.64)
        let sockCenterX = 0.055
        let wallParts: [(String, SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)] = [
            ("sock_floor", SIMD3(sockCenterX, 0, z0 - plugHalf.z - 0.006), SIMD3(0.042, 0.024, 0.005), sockCol),
            ("sock_back", SIMD3(sockCenterX + 0.038, 0, z0 + 0.006), SIMD3(0.005, 0.024, 0.024), sockCol),
            ("sock_lip", SIMD3(0.024, 0, z0 + 0.0225), SIMD3(0.012, 0.024, 0.004), lipCol),
            ("sock_side_r", SIMD3(sockCenterX, 0.021, z0 + 0.006), SIMD3(0.042, 0.004, 0.024), sockCol),
        ]
        for (wName, pos, half, col) in wallParts {
            var s = SceneDescription.Shape(name: wName, body: nil, pose: ScenePose(position: pos), geometry: .box(halfExtents: half))
            s.material.friction = 0.04
            s.color = col
            desc.shapes.append(s)
        }

        // Smooth insertion -> full seat & latch snap -> tug-test against latch at 60 Hz (240 frames = 4 s)
        let rate = 60.0
        let totalFrames = 240
        var posTrack = [Double](repeating: 0, count: totalFrames)
        let insertDist = 0.147
        for f in 0..<totalFrames {
            let t = Double(f) / rate
            if t < 0.3 {
                posTrack[f] = 0.0
            } else if t < 1.7 {
                let u = (t - 0.3) / 1.4
                let s = u * u * (3 - 2 * u)
                posTrack[f] = s * insertDist
            } else if t < 2.6 {
                posTrack[f] = insertDist
            } else if t < 3.4 {
                let u = (t - 2.6) / 0.8
                let s = u * u * (3 - 2 * u)
                posTrack[f] = insertDist * (1.0 - 0.15 * s) // tug back against the snapped latch!
            } else {
                posTrack[f] = insertDist * 0.85
            }
        }
        let control = makeDriveCycleJSON(rate: rate, repeatFrom: 156, tracks: [(dof: slideDof, positions: posTrack)])

        return (
            Card(
                name: "cable_rj45_ethernet_insertion",
                title: "RJ45 Ethernet Plug Insertion",
                about: "Rigid RJ45 plug with spring-loaded hinged latch coupled to a flexible Cat6 Ethernet cable, inserting into a socket until the latch snaps locked.",
                category: "Cable-Rigid Coupling", mode: "serial", short: "RJ45 plug + hinged latch + Cat6 cable"
            ),
            desc, control
        )
    }

    // MARK: - 15. 1-Arm Franka Cable Pick-and-Place (example_franka_cable_ik_pick_place.py)

    static func makeFrankaPickPlace() -> BuiltScene {
        var desc = SceneDescription(name: "franka_cable_pick_place")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.timing.frameDuration = 1.0 / 60.0
        desc.timing.substeps = 2
        desc.solver.options.contactRegularization = 0
        desc.solver.options.iterations = 18
        desc.solver.options.omega = 1.5
        desc.solver.options.beta = 0.35
        desc.solver.options.pinchBlocks = true
        desc.solver.articulatedContactResponse = .propagation
        desc.camera = SceneDescription.Camera(eye: SIMD3(0.95, -0.95, 0.72), target: SIMD3(0.32, 0.0, 0.24))
        desc.shapes.append(.ground(friction: 0.7))

        // Work table surface at z = 0.0 (ground) with cable lying along Y at x = 0.48
        let cableR = 0.011
        let cableSegs = 16
        let cableLen = 0.44
        let cableX = 0.48
        let cablePts = (0...cableSegs).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(cableSegs)
            return SIMD3(cableX, (t - 0.5) * cableLen, cableR + 0.002)
        }
        let cableMat = SceneDescription.CableMaterial.elastic(
            radius: cableR, youngsModulus: 3e6, poissonsRatio: 0.3,
            stretchDamping: 1.0, bendDamping: 0.015, twistDamping: 0.015
        )
        let cable = desc.addCable(
            name: "grasp_cable", points: cablePts, inextensible: false, pinStart: false,
            radius: cableR, density: 1100, material: cableMat, friction: 0.8
        )
        addCableVisuals(to: &desc, cable: cable, radius: cableR, points: cablePts, color: SIMD3(0.95, 0.40, 0.12))

        // Franka arm at origin facing +X
        let seedQ: [Double] = [0.0, 0.35, 0.0, -1.95, 0.0, 1.60, 0.0]
        let dummyArm = FrankaArm(basePosition: .zero, baseYaw: 0.0, dofIndices: [], fingerShapeIndices: [])
        let startPos = SIMD3<Double>(cableX, 0.0, 0.22)
        let qStart = dummyArm.solveIK(targetPos: startPos, yawWorld: .pi * 0.5, seed: seedQ)
        let arm = addFrankaArm(to: &desc, name: "franka", basePosition: .zero, baseYaw: 0.0, initialQ: qStart, initialFinger: 0.038)

        // Waypoints: hover -> descend -> pinch close -> lift -> carry sideways -> lower -> open -> lift -> return
        let waypoints: [(Double, SIMD3<Double>, Double, Double)] = [
            (0.0, SIMD3(cableX, 0.0, 0.22), .pi * 0.5, 0.038),
            (0.7, SIMD3(cableX, 0.0, cableR + 0.006), .pi * 0.5, 0.038),
            (1.2, SIMD3(cableX, 0.0, cableR + 0.006), .pi * 0.5, 0.004), // pinch cable firmly!
            (2.2, SIMD3(cableX, 0.0, 0.26), .pi * 0.5, 0.004),           // lift cable off floor!
            (3.2, SIMD3(cableX, 0.16, 0.26), .pi * 0.5, 0.004),          // carry sideways!
            (4.0, SIMD3(cableX, 0.16, cableR + 0.015), .pi * 0.5, 0.004),// lower!
            (4.4, SIMD3(cableX, 0.16, cableR + 0.015), .pi * 0.5, 0.038),// release!
            (5.0, SIMD3(cableX, 0.16, 0.24), .pi * 0.5, 0.038),
            (5.8, SIMD3(cableX, 0.0, 0.22), .pi * 0.5, 0.038),
        ]
        let rate = 60.0
        let totalFrames = Int(waypoints.last!.0 * rate)
        var jointTracks = [[Double]](repeating: [Double](repeating: 0, count: totalFrames), count: 9)
        var qCur = qStart
        for f in 0..<totalFrames {
            let t = Double(f) / rate
            var seg = 0
            while seg + 1 < waypoints.count - 1 && t > waypoints[seg + 1].0 { seg += 1 }
            let w0 = waypoints[seg], w1 = waypoints[seg + 1]
            let u = max(0, min(1, (t - w0.0) / max(w1.0 - w0.0, 1e-6)))
            let s = u * u * (3 - 2 * u)
            let p = w0.1 + s * (w1.1 - w0.1)
            let yaw = w0.2 + s * (w1.2 - w0.2)
            let grip = w0.3 + s * (w1.3 - w0.3)
            qCur = arm.solveIK(targetPos: p, yawWorld: yaw, seed: qCur)
            for k in 0..<7 { jointTracks[k][f] = qCur[k] }
            jointTracks[7][f] = grip
            jointTracks[8][f] = grip
        }
        let control = makeDriveCycleJSON(
            rate: rate, repeatFrom: 0,
            tracks: (0..<9).map { (dof: arm.dofIndices[$0], positions: jointTracks[$0]) }
        )

        return (
            Card(
                name: "franka_cable_pick_place",
                title: "Franka Cable Pick-and-Place",
                about: "7-DOF Franka arm + parallel-jaw gripper grasping a deformable cable with GPU pinch blocks, lifting, carrying, and releasing it.",
                category: "Franka Arm Manipulation", mode: "serial", short: "1-arm Franka pick-and-place with pinch blocks"
            ),
            desc, control
        )
    }

    // MARK: - 16. 2-Arm Bimanual Franka Cable Lift & Twist (example_franka_bimanual_cable.py)

    static func makeFrankaBimanualTwist() -> BuiltScene {
        var desc = SceneDescription(name: "franka_bimanual_cable_twist")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.timing.frameDuration = 1.0 / 60.0
        desc.timing.substeps = 2
        desc.solver.options.contactRegularization = 0
        desc.solver.options.iterations = 18
        desc.solver.options.omega = 1.5
        desc.solver.options.beta = 0.35
        desc.solver.options.pinchBlocks = true
        desc.solver.articulatedContactResponse = .propagation
        desc.camera = SceneDescription.Camera(eye: SIMD3(1.15, -0.85, 0.85), target: SIMD3(0.35, 0.0, 0.28))
        desc.shapes.append(.ground(friction: 0.7))

        // Cable spanning between left (y = +0.26) and right (y = -0.26) hands at x = 0.46
        let cableR = 0.011
        let cableSegs = 16
        let cableX = 0.46
        let cableSpan = 0.56
        let cablePts = (0...cableSegs).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(cableSegs)
            return SIMD3(cableX, (t - 0.5) * cableSpan, cableR + 0.002)
        }
        let cableMat = SceneDescription.CableMaterial.elastic(
            radius: cableR, youngsModulus: 3e6, poissonsRatio: 0.3,
            stretchDamping: 1.0, bendDamping: 0.015, twistDamping: 0.02
        )
        let cable = desc.addCable(
            name: "bimanual_cable", points: cablePts, inextensible: false, pinStart: false,
            radius: cableR, density: 1100, material: cableMat, friction: 0.8
        )
        addCableVisuals(to: &desc, cable: cable, radius: cableR, points: cablePts, color: SIMD3(0.18, 0.65, 0.96))

        let seedQ: [Double] = [0.0, 0.35, 0.0, -1.95, 0.0, 1.60, 0.0]
        let baseL = SIMD3<Double>(0.0, 0.30, 0.0)
        let baseR = SIMD3<Double>(0.0, -0.30, 0.0)
        let dummyL = FrankaArm(basePosition: baseL, baseYaw: 0.0, dofIndices: [], fingerShapeIndices: [])
        let dummyR = FrankaArm(basePosition: baseR, baseYaw: 0.0, dofIndices: [], fingerShapeIndices: [])
        let qStartL = dummyL.solveIK(targetPos: SIMD3(cableX, 0.22, 0.22), yawWorld: .pi * 0.5, seed: seedQ)
        let qStartR = dummyR.solveIK(targetPos: SIMD3(cableX, -0.22, 0.22), yawWorld: .pi * 0.5, seed: seedQ)

        let armL = addFrankaArm(to: &desc, name: "franka_L", basePosition: baseL, baseYaw: 0.0, initialQ: qStartL, initialFinger: 0.038, accentColor: SIMD3(0.92, 0.93, 0.96))
        let armR = addFrankaArm(to: &desc, name: "franka_R", basePosition: baseR, baseYaw: 0.0, initialQ: qStartR, initialFinger: 0.038, accentColor: SIMD3(0.86, 0.90, 0.96))

        // Synchronized bimanual grasp -> lift -> counter-twist & compress -> hold -> lower & release
        let waypoints: [(Double, SIMD3<Double>, SIMD3<Double>, Double, Double, Double)] = [
            // (t, posL, posR, yawL, yawR, grip)
            (0.0, SIMD3(cableX, 0.22, 0.22), SIMD3(cableX, -0.22, 0.22), .pi * 0.5, .pi * 0.5, 0.038),
            (0.7, SIMD3(cableX, 0.22, cableR + 0.006), SIMD3(cableX, -0.22, cableR + 0.006), .pi * 0.5, .pi * 0.5, 0.038),
            (1.2, SIMD3(cableX, 0.22, cableR + 0.006), SIMD3(cableX, -0.22, cableR + 0.006), .pi * 0.5, .pi * 0.5, 0.004),
            (2.2, SIMD3(cableX, 0.22, 0.28), SIMD3(cableX, -0.22, 0.28), .pi * 0.5, .pi * 0.5, 0.004),
            (3.6, SIMD3(cableX, 0.14, 0.30), SIMD3(cableX, -0.14, 0.30), .pi * 0.5 + 1.4, .pi * 0.5 - 1.4, 0.004),
            (4.8, SIMD3(cableX, 0.22, 0.28), SIMD3(cableX, -0.22, 0.28), .pi * 0.5, .pi * 0.5, 0.004),
            (5.6, SIMD3(cableX, 0.22, cableR + 0.016), SIMD3(cableX, -0.22, cableR + 0.016), .pi * 0.5, .pi * 0.5, 0.004),
            (6.0, SIMD3(cableX, 0.22, cableR + 0.016), SIMD3(cableX, -0.22, cableR + 0.016), .pi * 0.5, .pi * 0.5, 0.038),
            (6.6, SIMD3(cableX, 0.22, 0.22), SIMD3(cableX, -0.22, 0.22), .pi * 0.5, .pi * 0.5, 0.038),
        ]
        let rate = 60.0
        let totalFrames = Int(waypoints.last!.0 * rate)
        var tracksL = [[Double]](repeating: [Double](repeating: 0, count: totalFrames), count: 9)
        var tracksR = [[Double]](repeating: [Double](repeating: 0, count: totalFrames), count: 9)
        var qL = qStartL, qR = qStartR
        for f in 0..<totalFrames {
            let t = Double(f) / rate
            var seg = 0
            while seg + 1 < waypoints.count - 1 && t > waypoints[seg + 1].0 { seg += 1 }
            let w0 = waypoints[seg], w1 = waypoints[seg + 1]
            let u = max(0, min(1, (t - w0.0) / max(w1.0 - w0.0, 1e-6)))
            let s = u * u * (3 - 2 * u)
            let pL = w0.1 + s * (w1.1 - w0.1)
            let pR = w0.2 + s * (w1.2 - w0.2)
            let yawL = w0.3 + s * (w1.3 - w0.3)
            let yawR = w0.4 + s * (w1.4 - w0.4)
            let grip = w0.5 + s * (w1.5 - w0.5)
            qL = armL.solveIK(targetPos: pL, yawWorld: yawL, seed: qL)
            qR = armR.solveIK(targetPos: pR, yawWorld: yawR, seed: qR)
            for k in 0..<7 {
                tracksL[k][f] = qL[k]
                tracksR[k][f] = qR[k]
            }
            tracksL[7][f] = grip; tracksL[8][f] = grip
            tracksR[7][f] = grip; tracksR[8][f] = grip
        }
        var allTracks: [(dof: Int, positions: [Double])] = []
        for k in 0..<9 { allTracks.append((dof: armL.dofIndices[k], positions: tracksL[k])) }
        for k in 0..<9 { allTracks.append((dof: armR.dofIndices[k], positions: tracksR[k])) }
        let control = makeDriveCycleJSON(rate: rate, repeatFrom: 0, tracks: allTracks)

        return (
            Card(
                name: "franka_bimanual_cable_twist",
                title: "Bimanual Franka Cable Lift & Twist",
                about: "Two 7-DOF Franka arms simultaneously grasping both ends of a cable with dual GPU pinch blocks, lifting, and twisting it in unison.",
                category: "Franka Arm Manipulation", mode: "serial", short: "2-arm Franka bimanual cable manipulation"
            ),
            desc, control
        )
    }

    static var allScenes: [BuiltScene] {
        [
            makeMouseAndPowerCord(),
            makeRJ45Insertion(),
            makeFrankaPickPlace(),
            makeFrankaBimanualTwist(),
        ]
    }
}
