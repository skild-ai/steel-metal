// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Assets
import Scene
import Solver

/// Multiphysics cable + rigid-body coupling (with honest sculpted `ConvexHull` colliders)
/// and real Franka FR3 URDF cable manipulation scenes ported from Newton's multiphysics suite:
/// - `example_franka_cable_ik_pick_place.py` (1-arm Franka FR3 pick-carry-place-release)
/// - `example_franka_bimanual_cable.py --task twist` (2-arm Franka FR3 bimanual counter-twist)
/// - `example_franka_bimanual_cable.py --task wrap` (2-arm Franka FR3 helical pole wrap)
enum CableMultiphysicsGallery {

    typealias Card = CableSceneGalleryTests.GalleryCard
    typealias BuiltScene = (card: Card, desc: SceneDescription, control: JSONValue?)

    // MARK: - Shared Helpers

    private static func addCableVisuals(
        to desc: inout SceneDescription,
        cable: SceneDescription.AddedCable,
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

    // MARK: - Honest Sculpted ConvexHull Builders (Visual == Collision)

    /// Ergonomic curved computer mouse shell (flat base, dome-contoured top, tapered front & rounded back).
    private static func makeMouseHull(half: SIMD3<Double>) -> ConvexHull {
        var pts: [SIMD3<Double>] = []
        let xSteps = 9
        let yRings = 8
        for ix in 0...xSteps {
            let u = -1.0 + 2.0 * Double(ix) / Double(xSteps) // -1 (front cable) .. +1 (palm back)
            let x = u * half.x
            // Width narrows gently toward front and back
            let wScale = max(0.32, sqrt(max(0.0, 1.0 - 0.72 * u * u)) * (1.0 + 0.08 * u))
            // Arch peaks slightly behind center (palm rest), tapers low at front buttons
            let hTop = half.z * (0.25 + 0.75 * max(0.0, 1.0 - pow((u - 0.15) / 1.15, 2.0)))
            let yMax = half.y * wScale
            // Flat base ring
            pts.append(SIMD3(x, -yMax * 0.92, -half.z))
            pts.append(SIMD3(x, +yMax * 0.92, -half.z))
            // Contoured dome profile across Y
            for iy in 0...yRings {
                let theta = Double(iy) / Double(yRings) * .pi
                let y = -yMax * cos(theta)
                let z = -half.z + (hTop + half.z) * pow(sin(theta), 0.72)
                pts.append(SIMD3(x, y, z))
            }
        }
        return try! ConvexHullBuilder.hull(of: pts)
    }

    /// Chamfered/beveled prism hull (honest beveled brick, RJ45 plug housing, or keystone wall).
    private static func makeChamferedHull(half: SIMD3<Double>, bevel: Double) -> ConvexHull {
        let b = min(bevel, min(half.x, min(half.y, half.z)) * 0.45)
        var pts: [SIMD3<Double>] = []
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    pts.append(SIMD3(sx * (half.x - b), sy * half.y, sz * half.z))
                    pts.append(SIMD3(sx * half.x, sy * (half.y - b), sz * half.z))
                    pts.append(SIMD3(sx * half.x, sy * half.y, sz * (half.z - b)))
                }
            }
        }
        return try! ConvexHullBuilder.hull(of: pts)
    }

    /// Tapered frustum hull along local X (e.g., RJ45 strain-relief boot or molded NEMA plug grip).
    private static func makeTaperedOctagonHull(
        xMin: Double, xMax: Double,
        ry0: Double, rz0: Double,
        ry1: Double, rz1: Double
    ) -> ConvexHull {
        var pts: [SIMD3<Double>] = []
        for k in 0..<8 {
            let a = (Double(k) + 0.5) * (.pi / 4.0)
            let ca = cos(a), sa = sin(a)
            pts.append(SIMD3(xMin, ry0 * ca, rz0 * sa))
            pts.append(SIMD3(xMax, ry1 * ca, rz1 * sa))
        }
        return try! ConvexHullBuilder.hull(of: pts)
    }

    /// Angled cantilevered wedge hull for the RJ45 flexible retention latch clip.
    private static func makeLatchWedgeHull(length: Double, halfWidth: Double, baseZ: Double, tipZ: Double, thickness: Double) -> ConvexHull {
        let x0 = -0.5 * length, x1 = 0.5 * length
        let pts: [SIMD3<Double>] = [
            SIMD3(x0, -halfWidth, baseZ), SIMD3(x0, +halfWidth, baseZ),
            SIMD3(x0, -halfWidth, baseZ + thickness), SIMD3(x0, +halfWidth, baseZ + thickness),
            SIMD3(x1, -halfWidth * 0.85, tipZ), SIMD3(x1, +halfWidth * 0.85, tipZ),
            SIMD3(x1, -halfWidth * 0.85, tipZ + thickness), SIMD3(x1, +halfWidth * 0.85, tipZ + thickness),
        ]
        return try! ConvexHullBuilder.hull(of: pts)
    }

    private static func attachCableToRigidBody(
        desc: inout SceneDescription,
        cable: SceneDescription.AddedCable,
        points: [SIMD3<Double>],
        parentBody: Int,
        parentShapeIndices: [Int],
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
        j.restPosition = [0, 0, 0, qRel.imag.x, qRel.imag.y, qRel.imag.z, qRel.real]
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
        for parentShapeIndex in parentShapeIndices {
            for b in cable.bodyIndices.prefix(2) {
                for sIdx in desc.shapes.indices where desc.shapes[sIdx].body == b {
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

    // MARK: - Real Franka FR3 URDF Importer + Exact URDF-Chain 6-DOF DLS IK

    private static let frankaURDFPathCandidates: [String] = [
        ProcessInfo.processInfo.environment["STEEL_FRANKA_URDF"] ?? "",
        "/Users/laki/.gemini/antigravity/brain/8d3b2db0-1d8b-4579-9796-01024b682284/scratch/newton_assets_franka/franka_emika_panda/urdf/fr3_franka_hand.urdf",
    ]

    private static func locateFrankaURDF() -> URL? {
        for path in frankaURDFPathCandidates where !path.isEmpty {
            let url = URL(fileURLWithPath: path)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        return nil
    }

    /// One joint step in the real Franka FR3 URDF kinematic chain (from base to `fr3_hand`).
    private struct URDFChainStep {
        let parentFrame: ScenePose
        let childFrameInv: ScenePose
        let axis: SIMD3<Double>
        let isRevolute: Bool
        let lower: Double
        let upper: Double
    }

    private struct RealFrankaFR3 {
        let basePose: ScenePose
        let chain: [URDFChainStep] // steps from world -> fr3_hand
        let tcpLocal: SIMD3<Double> // (0, 0, 0.107) in fr3_hand frame
        /// Scene DOF indices for the 7 arm revolute joints + 2 finger prismatic joints.
        let dofIndices: [Int]

        static func compose(_ a: ScenePose, _ b: ScenePose) -> ScenePose {
            ScenePose(position: a.position + a.rotation.act(b.position), rotation: (a.rotation * b.rotation).normalized)
        }

        static func inverse(_ a: ScenePose) -> ScenePose {
            let rInv = a.rotation.inverse
            return ScenePose(position: -rInv.act(a.position), rotation: rInv)
        }

        /// Exact forward kinematics of the real URDF chain -> world TCP position & hand rotation.
        func fk(q: [Double]) -> (pos: SIMD3<Double>, rot: simd_quatd) {
            var pose = basePose
            var qi = 0
            for step in chain {
                pose = Self.compose(pose, step.parentFrame)
                if step.isRevolute {
                    let qRot = simd_quatd(angle: q[qi], axis: step.axis)
                    pose = ScenePose(position: pose.position, rotation: (pose.rotation * qRot).normalized)
                    qi += 1
                }
                pose = Self.compose(pose, step.childFrameInv)
            }
            let tcp = pose.position + pose.rotation.act(tcpLocal)
            return (tcp, pose.rotation)
        }

        /// 6-DOF Damped Least-Squares IK on the exact real Franka FR3 URDF chain (position + full 3D orientation).
        func solveIK(
            targetPos: SIMD3<Double>,
            targetRot: simd_quatd,
            seed: [Double],
            iters: Int = 55
        ) -> [Double] {
            var q = seed
            let revSteps = chain.filter(\.isRevolute)
            let eps = 1e-4
            let damping = 0.035

            for _ in 0..<iters {
                let (p, r) = fk(q: q)
                let ep = targetPos - p
                var dq = (targetRot * r.inverse).normalized
                if dq.real < 0 { dq = -dq }
                let er = 2.0 * dq.imag
                let err = [ep.x, ep.y, ep.z, er.x, er.y, er.z]
                let normErr = sqrt(err.reduce(0) { $0 + $1 * $1 })
                if normErr < 1e-5 { break }

                // 6x7 finite-difference Jacobian on exact URDF FK
                var J = [[Double]](repeating: [Double](repeating: 0, count: 7), count: 6)
                for j in 0..<7 {
                    var qp = q; qp[j] += eps
                    let (pp, rp) = fk(q: qp)
                    let dp = (pp - p) / eps
                    var drq = (rp * r.inverse).normalized
                    if drq.real < 0 { drq = -drq }
                    let dr = (2.0 * drq.imag) / eps
                    J[0][j] = dp.x; J[1][j] = dp.y; J[2][j] = dp.z
                    J[3][j] = dr.x; J[4][j] = dr.y; J[5][j] = dr.z
                }

                // Solve (J J^T + lambda^2 I) y = err (6x6 SPD)
                var A = [[Double]](repeating: [Double](repeating: 0, count: 6), count: 6)
                for row in 0..<6 {
                    for col in 0..<6 {
                        var s = (row == col) ? damping * damping : 0.0
                        for j in 0..<7 { s += J[row][j] * J[col][j] }
                        A[row][col] = s
                    }
                }
                var b = err
                for k in 0..<6 {
                    var piv = k
                    for r2 in (k + 1)..<6 where abs(A[r2][k]) > abs(A[piv][k]) { piv = r2 }
                    if piv != k { A.swapAt(k, piv); b.swapAt(k, piv) }
                    let d = A[k][k]
                    if abs(d) < 1e-12 { continue }
                    for r2 in (k + 1)..<6 {
                        let f = A[r2][k] / d
                        for c2 in k..<6 { A[r2][c2] -= f * A[k][c2] }
                        b[r2] -= f * b[k]
                    }
                }
                var y = [Double](repeating: 0, count: 6)
                for k in stride(from: 5, through: 0, by: -1) {
                    var s = b[k]
                    for c2 in (k + 1)..<6 { s -= A[k][c2] * y[c2] }
                    y[k] = abs(A[k][k]) > 1e-12 ? s / A[k][k] : 0
                }
                for j in 0..<7 {
                    var step = 0.0
                    for row in 0..<6 { step += J[row][j] * y[row] }
                    q[j] = max(revSteps[j].lower, min(revSteps[j].upper, q[j] + max(-0.25, min(0.25, step))))
                }
            }
            return q
        }
    }

    /// Imports the real Franka FR3 + Hand URDF (`fr3_franka_hand.urdf`) into `desc` with all real STL convex hulls,
    /// Newton IsaacLab PD gains, gravity compensation, and exact URDF kinematic chain for IK.
    private static func importRealFrankaFR3(
        into desc: inout SceneDescription,
        prefix: String,
        basePose: ScenePose,
        collisionGroup: Int,
        initialQ: [Double],
        initialFinger: Double,
        fingerFriction: Double = 1.4,
        accentColor: SIMD3<Double> = SIMD3(0.93, 0.94, 0.96)
    ) throws -> RealFrankaFR3 {
        guard let urdfURL = locateFrankaURDF() else {
            throw NSError(domain: "CableMultiphysicsGallery", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Missing fr3_franka_hand.urdf; set STEEL_FRANKA_URDF or clone franka_emika_panda from newton-assets"
            ])
        }
        let packageRoot = urdfURL.deletingLastPathComponent().deletingLastPathComponent()
        var opts = URDFImporter.Options()
        opts.base = .fixed
        opts.basePose = basePose
        opts.ground = false
        opts.selfCollisions = false
        opts.friction = 0.8
        opts.packages = ["franka_emika_panda": packageRoot]
        opts.missingInertia = .computeOrPlaceholder()
        opts.drive = (stiffness: 400, damping: 80)

        // Strip Collada (.dae) visual blocks so URDFImporter loads every real STL collision mesh as both visual & ConvexHull collider.
        let rawXML = try String(contentsOf: urdfURL, encoding: .utf8)
        let strippedXML = rawXML.replacingOccurrences(
            of: #"<visual\b[^>]*>[\s\S]*?</visual>"#,
            with: "",
            options: .regularExpression
        )
        let imported = try URDFImporter(options: opts).load(
            xml: Data(strippedXML.utf8),
            file: urdfURL.lastPathComponent,
            base: urdfURL.deletingLastPathComponent()
        ).scene

        // Build exact URDF kinematic chain from root -> fr3_hand before merging.
        let handBodyLocal = imported.bodies.firstIndex { $0.name.contains("fr3_hand") }
            ?? (imported.bodies.count - 3)
        var jointOfChild: [Int: SceneDescription.Joint] = [:]
        for j in imported.joints { jointOfChild[j.child] = j }
        var rawChain: [SceneDescription.Joint] = []
        var cur: Int? = handBodyLocal
        while let b = cur, let j = jointOfChild[b] {
            rawChain.append(j)
            cur = j.parent
        }
        rawChain.reverse()
        // Drop the root fixed joint because `basePose` already places the root body.
        var chainSteps: [URDFChainStep] = []
        for (idx, j) in rawChain.enumerated() {
            if idx == 0 && j.parent == nil { continue }
            let isRev = (j.kind == .revolute)
            chainSteps.append(URDFChainStep(
                parentFrame: j.parentFrame,
                childFrameInv: RealFrankaFR3.inverse(j.childFrame),
                axis: isRev ? simd_normalize(j.dofs[0].axis) : SIMD3(0, 0, 1),
                isRevolute: isRev,
                lower: isRev ? j.dofs[0].lower : 0,
                upper: isRev ? j.dofs[0].upper : 0
            ))
        }

        // Merge bodies, joints, and real ConvexHull shapes into `desc`.
        let bodyOffset = desc.bodies.count
        let shapeOffset = desc.shapes.count

        // Count existing scene DOFs to compute exact scene DOF indices for `drive_cycle`.
        var dofCursor = desc.joints.reduce(0) { $0 + $1.dofs.count }

        for var b in imported.bodies {
            b.name = "\(prefix)_\(b.name)"
            // IsaacLab gravcomp=1.0: disable gravity on arm links so PD drives track task space without sag.
            b.affectedByGravity = false
            desc.bodies.append(b)
        }

        var armDofs: [Int] = []
        var fingerDofs: [Int] = []
        var revIdx = 0
        for var j in imported.joints {
            j.name = "\(prefix)_\(j.name)"
            j.parent = j.parent.map { $0 + bodyOffset }
            j.child += bodyOffset
            let jDofStart = dofCursor
            dofCursor += j.dofs.count

            if j.kind == .revolute && revIdx < 7 {
                let q0 = initialQ[revIdx]
                j.position = [q0]
                j.dofs[0].armature = 1e-3
                j.dofs[0].friction = 0.0
                j.dofs[0].passiveDamping = 0.0
                let effort = revIdx < 4 ? 87.0 : 12.0
                j.dofs[0].drive = SceneDescription.Drive(stiffness: 400.0, damping: 80.0, targetPosition: q0, maxForce: effort)
                armDofs.append(jDofStart)
                revIdx += 1
            } else if j.kind == .prismatic {
                j.position = [initialFinger]
                j.dofs[0].armature = 0.0
                j.dofs[0].friction = 0.0
                j.dofs[0].passiveDamping = 0.0
                j.dofs[0].drive = SceneDescription.Drive(stiffness: 1000.0, damping: 100.0, targetPosition: initialFinger, maxForce: 1500.0)
                fingerDofs.append(jDofStart)
            } else {
                for k in j.dofs.indices {
                    j.dofs[k].friction = 0.0
                }
            }
            desc.joints.append(j)
        }

        let fingerBodies = Set(
            imported.bodies.enumerated()
                .filter { $0.element.name.contains("finger") || $0.element.name.contains("hand") }
                .map { $0.offset + bodyOffset }
        )
        for var s in imported.shapes {
            s.name = "\(prefix)_\(s.name)"
            s.body = s.body.map { $0 + bodyOffset }
            s.collisionGroup = collisionGroup
            s.visible = true
            s.material.restitution = 0.0
            if let b = s.body, fingerBodies.contains(b) {
                s.material.friction = fingerFriction
                s.color = desc.bodies[b].name.contains("finger")
                    ? SIMD3(0.22, 0.24, 0.28)
                    : SIMD3(0.86, 0.88, 0.92)
            } else {
                s.material.friction = 0.8
                s.color = accentColor
            }
            desc.shapes.append(s)
        }
        for pair in imported.excludedShapePairs {
            desc.excludedShapePairs.append(SceneDescription.ShapePair(pair.a + shapeOffset, pair.b + shapeOffset))
        }

        return RealFrankaFR3(
            basePose: basePose,
            chain: chainSteps,
            tcpLocal: SIMD3(0, 0, 0.107),
            dofIndices: armDofs + fingerDofs
        )
    }

    private static func addTableAndGround(to desc: inout SceneDescription, surfaceZ: Double, friction: Double = 1.0) {
        // Working surface plane at z = surfaceZ (exact Newton setup).
        var ground = SceneDescription.Shape(
            name: "work_surface", body: nil,
            pose: ScenePose(position: SIMD3(0, 0, surfaceZ)),
            geometry: .plane
        )
        ground.material.friction = friction
        ground.material.restitution = 0.0
        desc.shapes.append(ground)
    }

    // MARK: - 13. Desktop Mouse & Power Cord (Honest Sculpted ConvexHulls)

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
        desc.camera = SceneDescription.Camera(eye: SIMD3(0.55, -1.05, 0.65), target: SIMD3(0.35, 0.0, 0.05))
        desc.shapes.append(.ground(friction: 0.6))

        // Assembly 1: Sculpted Ergonomic Mouse (REAL ConvexHull — visual == collision!) coupled to 20-seg USB cable
        let mouseHalf = SIMD3<Double>(0.058, 0.034, 0.019)
        let mousePos = SIMD3<Double>(0.72, -0.22, mouseHalf.z + 0.004)
        let mouseBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "mouse_body", mass: 0.12, inertia: boxInertia(mass: 0.12, half: mouseHalf)))
        desc.joints.append(.free("mouse_free", child: mouseBody, pose: ScenePose(position: mousePos)))

        var mouseHullShape = SceneDescription.Shape(
            name: "mouse_hull", body: mouseBody,
            geometry: .convexHull(makeMouseHull(half: mouseHalf))
        )
        mouseHullShape.material.friction = 0.25
        mouseHullShape.color = SIMD3(0.20, 0.23, 0.28)
        let mouseShapeIdx = desc.shapes.count
        desc.shapes.append(mouseHullShape)

        var wheelShape = SceneDescription.Shape(
            name: "mouse_wheel", body: mouseBody,
            pose: ScenePose(position: SIMD3(-0.022, 0, 0.014), rotation: simd_quatd(angle: .pi * 0.5, axis: SIMD3(1, 0, 0))),
            geometry: .cylinder(radius: 0.007, halfLength: 0.0035)
        )
        wheelShape.material.friction = 0.4
        wheelShape.color = SIMD3(0.76, 0.80, 0.85)
        let wheelShapeIdx = desc.shapes.count
        desc.shapes.append(wheelShape)

        let usbSegs = 20
        let usbRadius = 0.006
        let usbMat = SceneDescription.CableMaterial.elastic(
            radius: usbRadius, youngsModulus: 4e6, poissonsRatio: 0.3,
            stretchDamping: 1.0, bendDamping: 0.01, twistDamping: 0.01
        )
        let usbPts = (0...usbSegs).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(usbSegs)
            return SIMD3(
                (mousePos.x - mouseHalf.x) * (1.0 - t),
                -0.22 + 0.06 * sin(.pi * t),
                mousePos.z + 0.03 * sin(.pi * t)
            )
        }
        let usbCable = desc.addCable(
            name: "usb_cord", points: usbPts, inextensible: false, pinStart: false,
            radius: usbRadius, density: 1100, material: usbMat, friction: 0.5
        )
        attachCableToRigidBody(
            desc: &desc, cable: usbCable, points: usbPts,
            parentBody: mouseBody, parentShapeIndices: [mouseShapeIdx, wheelShapeIdx],
            parentBodyPose: ScenePose(position: mousePos),
            parentAnchorLocal: SIMD3(-mouseHalf.x, 0, -0.004),
            material: usbMat, name: "usb_cord"
        )
        addCableVisuals(to: &desc, cable: usbCable, color: SIMD3(0.20, 0.58, 0.92))

        // Assembly 2: Chamfered Power Brick (ConvexHull) -> Orange Power Cord -> Sculpted Molded Wall Plug (ConvexHull + Prongs)
        let brickHalf = SIMD3<Double>(0.065, 0.038, 0.021)
        let brickPos = SIMD3<Double>(0.12, 0.22, brickHalf.z + 0.004)
        let brickBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "power_brick", mass: 0.35, inertia: boxInertia(mass: 0.35, half: brickHalf)))
        desc.joints.append(.free("brick_free", child: brickBody, pose: ScenePose(position: brickPos)))
        var brickShape = SceneDescription.Shape(
            name: "brick_hull", body: brickBody,
            geometry: .convexHull(makeChamferedHull(half: brickHalf, bevel: 0.007))
        )
        brickShape.material.friction = 0.65
        brickShape.color = SIMD3(0.16, 0.18, 0.22)
        let brickShapeIdx = desc.shapes.count
        desc.shapes.append(brickShape)

        let pwrSegs = 20
        let pwrRadius = 0.0085
        let pwrMat = SceneDescription.CableMaterial.elastic(
            radius: pwrRadius, youngsModulus: 6e6, poissonsRatio: 0.3,
            stretchDamping: 1.2, bendDamping: 0.015, twistDamping: 0.015
        )
        let plugHalf = SIMD3<Double>(0.026, 0.019, 0.016)
        let pwrPts = (0...pwrSegs).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(pwrSegs)
            return SIMD3(
                brickPos.x + brickHalf.x + t * 0.55,
                0.22 - 0.14 * sin(.pi * t),
                brickPos.z + 0.04 * sin(.pi * t)
            )
        }
        let pwrCable = desc.addCable(
            name: "power_cord", points: pwrPts, inextensible: false, pinStart: false,
            radius: pwrRadius, density: 1300, material: pwrMat, friction: 0.6
        )
        attachCableToRigidBody(
            desc: &desc, cable: pwrCable, points: pwrPts,
            parentBody: brickBody, parentShapeIndices: [brickShapeIdx],
            parentBodyPose: ScenePose(position: brickPos),
            parentAnchorLocal: SIMD3(brickHalf.x, 0, 0),
            material: pwrMat, name: "power_cord"
        )
        addCableVisuals(to: &desc, cable: pwrCable, color: SIMD3(0.94, 0.45, 0.14))

        // Sculpted molded wall plug attached to far end of power cord (ConvexHull + tapered boot + brass prongs)
        let endPt = pwrPts.last!
        let endBody = pwrCable.bodyIndices.last!
        let endFrames = SceneDescription.parallelTransportFrames(points: pwrPts, closed: false)
        let endFrame = endFrames.last!
        let endSegLen = simd_length(pwrPts[pwrSegs] - pwrPts[pwrSegs - 1])
        let plugPos = endPt + SIMD3(plugHalf.x, 0, 0)
        let plugBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "wall_plug", mass: 0.08, inertia: boxInertia(mass: 0.08, half: plugHalf)))
        var plugJoint = SceneDescription.Joint(
            name: "plug_attach", kind: .cable(linear: 3, angular: 3),
            parent: endBody, child: plugBody,
            parentFrame: ScenePose(position: SIMD3(0, 0, 0.5 * endSegLen)),
            childFrame: ScenePose(position: SIMD3(-plugHalf.x, 0, 0))
        )
        let qEnd = endFrame.inverse.normalized
        plugJoint.position = [0, 0, 0, qEnd.imag.x, qEnd.imag.y, qEnd.imag.z, qEnd.real]
        plugJoint.restPosition = plugJoint.position
        let invLE = 1.0 / max(endSegLen, 1e-6)
        for k in 0..<3 {
            plugJoint.dofs[k].passiveStiffness = pwrMat.stretchRigidity * invLE
            plugJoint.dofs[k].passiveDamping = pwrMat.stretchDamping * invLE
            plugJoint.dofs[3 + k].passiveStiffness = pwrMat.bendRigidity * invLE
            plugJoint.dofs[3 + k].passiveDamping = pwrMat.bendDamping * invLE
        }
        desc.joints.append(plugJoint)

        var plugHull = SceneDescription.Shape(
            name: "wall_plug_hull", body: plugBody,
            geometry: .convexHull(makeTaperedOctagonHull(
                xMin: -plugHalf.x, xMax: plugHalf.x,
                ry0: plugHalf.y * 0.72, rz0: plugHalf.z * 0.72,
                ry1: plugHalf.y, rz1: plugHalf.z
            ))
        )
        plugHull.material.friction = 0.6
        plugHull.color = SIMD3(0.24, 0.27, 0.32)
        let plugShapeIdx = desc.shapes.count
        desc.shapes.append(plugHull)

        for sy in [-0.007, 0.007] {
            var prong = SceneDescription.Shape(
                name: "wall_plug_prong_\(sy > 0 ? "L" : "R")", body: plugBody,
                pose: ScenePose(position: SIMD3(plugHalf.x + 0.010, sy, 0), rotation: simd_quatd(angle: .pi * 0.5, axis: SIMD3(0, 1, 0))),
                geometry: .cylinder(radius: 0.0022, halfLength: 0.010)
            )
            prong.material.friction = 0.4
            prong.color = SIMD3(0.86, 0.72, 0.28)
            desc.shapes.append(prong)
        }
        for b in pwrCable.bodyIndices.suffix(2) {
            if let sIdx = desc.shapes.firstIndex(where: { $0.body == b }) {
                desc.excludedShapePairs.append(SceneDescription.ShapePair(plugShapeIdx, sIdx))
            }
        }
        _ = plugPos

        return (
            Card(
                name: "cable_desktop_mouse_and_power_cord",
                title: "Desktop Mouse & Power Cord (ConvexHulls)",
                about: "Sculpted ConvexHull ergonomic mouse, chamfered power brick, and molded wall plug coupled dynamically to elastic USB and AC power cables.",
                category: "Cable-Rigid Coupling", mode: "serial", short: "Sculpted ConvexHull mouse + power cord"
            ),
            desc, nil
        )
    }

    // MARK: - 14. RJ45 Ethernet Plug Insertion (Honest Beveled ConvexHulls)

    static func makeRJ45Insertion() -> BuiltScene {
        var desc = SceneDescription(name: "cable_rj45_ethernet_insertion")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.timing.frameDuration = 1.0 / 60.0
        desc.timing.substeps = 3
        desc.solver.options.contactRegularization = 0
        desc.solver.options.iterations = 24
        desc.solver.options.omega = 1.5
        desc.solver.options.beta = 0.35
        desc.solver.articulatedContactResponse = .propagation
        desc.camera = SceneDescription.Camera(eye: SIMD3(0.28, -0.42, 0.24), target: SIMD3(0.18, 0.0, 0.05))
        desc.shapes.append(.ground(friction: 0.6))

        // Stationary Keystone Jack Housing at x = 0.28 (all chamfered ConvexHull cavity walls — zero boxes!)
        let jackX = 0.28
        let jackZ = 0.048
        let cavityHalfY = 0.0165
        let cavityHalfZ = 0.0145
        let wallT = 0.007
        let jackDepth = 0.046
        let housingCol = SIMD3<Double>(0.26, 0.30, 0.36)
        let wallSpecs: [(String, SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)] = [
            ("jack_bottom", SIMD3(jackX, 0, jackZ - cavityHalfZ - wallT), SIMD3(jackDepth * 0.5, cavityHalfY + wallT * 2, wallT), housingCol),
            ("jack_top_front", SIMD3(jackX - 0.014, 0, jackZ + cavityHalfZ + wallT), SIMD3(0.010, cavityHalfY + wallT * 2, wallT), SIMD3(0.32, 0.38, 0.46)),
            ("jack_left", SIMD3(jackX, cavityHalfY + wallT, jackZ), SIMD3(jackDepth * 0.5, wallT, cavityHalfZ + wallT), housingCol),
            ("jack_right", SIMD3(jackX, -(cavityHalfY + wallT), jackZ), SIMD3(jackDepth * 0.5, wallT, cavityHalfZ + wallT), housingCol),
            ("jack_back", SIMD3(jackX + jackDepth * 0.5 + wallT, 0, jackZ), SIMD3(wallT, cavityHalfY + wallT * 2, cavityHalfZ + wallT * 2), SIMD3(0.86, 0.68, 0.22)),
        ]
        for (wName, wPos, wHalf, wCol) in wallSpecs {
            var s = SceneDescription.Shape(
                name: wName, body: nil, pose: ScenePose(position: wPos),
                geometry: .convexHull(makeChamferedHull(half: wHalf, bevel: 0.0018))
            )
            s.material.friction = 0.20
            s.color = wCol
            desc.shapes.append(s)
        }

        // Driven RJ45 plug body (beveled ConvexHull housing + tapered ConvexHull strain-relief boot)
        let plugHalf = SIMD3<Double>(0.020, 0.0135, 0.0115)
        let plugStartX = jackX - 0.075
        let plugBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "rj45_plug", mass: 0.045, inertia: boxInertia(mass: 0.045, half: plugHalf)))
        var slider = SceneDescription.Joint(
            name: "rj45_insert_drive", kind: .prismatic, parent: nil, child: plugBody,
            parentFrame: ScenePose(position: SIMD3(plugStartX, 0, jackZ)),
            childFrame: .identity
        )
        slider.dofs[0].axis = SIMD3(1, 0, 0)
        slider.dofs[0].armature = 0.01
        slider.dofs[0].drive = SceneDescription.Drive(stiffness: 600, damping: 24, targetPosition: 0.0, maxForce: 40)
        let sliderDof = desc.joints.reduce(0) { $0 + $1.dofs.count }
        desc.joints.append(slider)

        var plugHull = SceneDescription.Shape(
            name: "rj45_plug_hull", body: plugBody,
            geometry: .convexHull(makeChamferedHull(half: plugHalf, bevel: 0.0025))
        )
        plugHull.material.friction = 0.18
        plugHull.color = SIMD3(0.22, 0.56, 0.90)
        let plugShapeIdx = desc.shapes.count
        desc.shapes.append(plugHull)

        var bootHull = SceneDescription.Shape(
            name: "rj45_boot_hull", body: plugBody,
            geometry: .convexHull(makeTaperedOctagonHull(
                xMin: -plugHalf.x - 0.022, xMax: -plugHalf.x + 0.002,
                ry0: 0.0075, rz0: 0.0075,
                ry1: plugHalf.y * 0.82, rz1: plugHalf.z * 0.82
            ))
        )
        bootHull.material.friction = 0.35
        bootHull.color = SIMD3(0.16, 0.40, 0.72)
        let bootShapeIdx = desc.shapes.count
        desc.shapes.append(bootHull)

        // Compliant spring-loaded RJ45 retention latch clip (wedge ConvexHull on revolute hinge)
        let latchBody = desc.bodies.count
        desc.bodies.append(SceneDescription.Body(name: "rj45_latch", mass: 0.004, inertia: boxInertia(mass: 0.004, half: SIMD3(0.012, 0.005, 0.0025))))
        var latchJoint = SceneDescription.Joint(
            name: "rj45_latch_hinge", kind: .revolute, parent: plugBody, child: latchBody,
            parentFrame: ScenePose(position: SIMD3(plugHalf.x - 0.004, 0, plugHalf.z + 0.001)),
            childFrame: ScenePose(position: SIMD3(0.012, 0, 0))
        )
        latchJoint.dofs[0].axis = SIMD3(0, 1, 0)
        latchJoint.dofs[0].passiveStiffness = 0.12
        latchJoint.dofs[0].passiveDamping = 0.005
        latchJoint.dofs[0].lower = -0.35
        latchJoint.dofs[0].upper = 0.08
        desc.joints.append(latchJoint)

        var latchShape = SceneDescription.Shape(
            name: "rj45_latch_hull", body: latchBody,
            geometry: .convexHull(makeLatchWedgeHull(length: 0.024, halfWidth: 0.005, baseZ: 0.0, tipZ: 0.006, thickness: 0.003))
        )
        latchShape.material.friction = 0.15
        latchShape.color = SIMD3(0.95, 0.76, 0.18)
        let latchShapeIdx = desc.shapes.count
        desc.shapes.append(latchShape)
        desc.excludedShapePairs.append(SceneDescription.ShapePair(plugShapeIdx, latchShapeIdx))
        desc.excludedShapePairs.append(SceneDescription.ShapePair(bootShapeIdx, latchShapeIdx))

        // Trailing Cat6 Ethernet cable (18 segments) coupled to the RJ45 boot
        let catSegs = 18
        let catR = 0.0055
        let catMat = SceneDescription.CableMaterial.elastic(
            radius: catR, youngsModulus: 5e6, poissonsRatio: 0.3,
            stretchDamping: 0.9, bendDamping: 0.01, twistDamping: 0.01
        )
        let catStartX = plugStartX - plugHalf.x - 0.022
        let catPts = (0...catSegs).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(catSegs)
            return SIMD3(catStartX - t * 0.42, 0.03 * sin(.pi * t), jackZ - 0.015 * t)
        }
        let catCable = desc.addCable(
            name: "cat6_cable", points: catPts, inextensible: false, pinStart: false,
            radius: catR, density: 1150, material: catMat, friction: 0.5
        )
        attachCableToRigidBody(
            desc: &desc, cable: catCable, points: catPts,
            parentBody: plugBody, parentShapeIndices: [plugShapeIdx, bootShapeIdx, latchShapeIdx],
            parentBodyPose: ScenePose(position: SIMD3(plugStartX, 0, jackZ)),
            parentAnchorLocal: SIMD3(-plugHalf.x - 0.022, 0, 0),
            material: catMat, name: "cat6_cable"
        )
        addCableVisuals(to: &desc, cable: catCable, color: SIMD3(0.18, 0.56, 0.92))

        // Smooth insertion -> seated click hold -> withdraw -> repeat
        let rate = 60.0
        let totalFrames = 240
        let insertDist = 0.072
        let positions = (0..<totalFrames).map { f -> Double in
            let t = Double(f) / rate
            if t < 1.2 {
                let u = t / 1.2; return insertDist * u * u * (3 - 2 * u)
            } else if t < 2.6 {
                return insertDist
            } else if t < 3.6 {
                let u = (t - 2.6) / 1.0; return insertDist * (1.0 - u * u * (3 - 2 * u))
            } else {
                return 0.0
            }
        }
        let control = makeDriveCycleJSON(rate: rate, repeatFrom: 0, tracks: [(dof: sliderDof, positions: positions)])

        return (
            Card(
                name: "cable_rj45_ethernet_insertion",
                title: "RJ45 Ethernet Latch Insertion (ConvexHulls)",
                about: "Beveled ConvexHull RJ45 plug with spring-loaded wedge latch clip and trailing Cat6 cable inserting into a chamfered ConvexHull keystone jack.",
                category: "Cable-Rigid Coupling", mode: "serial", short: "ConvexHull RJ45 plug + latch insertion"
            ),
            desc, control
        )
    }

    // MARK: - 15. Real Franka FR3 Cable Pick & Place (Newton example_franka_cable_ik_pick_place.py)

    static func makeFrankaPickPlace() -> BuiltScene {
        let surfaceZ = 0.251
        let cableR = 0.006
        let cableCenter = SIMD3<Double>(0.50, 0.0, surfaceZ + cableR + 0.001)
        let cableLen = 0.38
        let cableSegs = 19

        var desc = SceneDescription(name: "franka_cable_pick_place")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.timing.frameDuration = 1.0 / 60.0
        desc.timing.substeps = 2
        desc.solver.options.contactRegularization = 0
        desc.solver.options.iterations = 12
        desc.solver.options.omega = 1.5
        desc.solver.options.beta = 0.35
        desc.solver.options.pinchBlocks = true
        desc.solver.articulatedContactResponse = .propagation
        desc.camera = SceneDescription.Camera(eye: SIMD3(1.15, -1.05, 0.92), target: SIMD3(0.42, 0.05, 0.32))
        addTableAndGround(to: &desc, surfaceZ: surfaceZ, friction: 1.0)

        let frankaSeed: [Double] = [-0.0037, 0.0239, 0.0037, -2.3683, -0.0001, 2.3922, 0.7855]
        let gripOpen = 0.04
        let gripClose = 0.0
        let gripDown = simd_quatd(ix: 1.0, iy: 0.0, iz: 0.0, r: 0.0) // hand Z -> -Z

        let arm = try! importRealFrankaFR3(
            into: &desc, prefix: "fr3",
            basePose: ScenePose(position: SIMD3(0, 0, surfaceZ)),
            collisionGroup: -1,
            initialQ: frankaSeed,
            initialFinger: gripOpen,
            fingerFriction: 1.5
        )

        // Deformable cable (exact Newton example_franka_cable_ik_pick_place.py geometry & material)
        let cablePts = (0...cableSegs).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(cableSegs)
            return cableCenter + SIMD3((t - 0.5) * cableLen, 0, 0)
        }
        let cableMat = SceneDescription.CableMaterial(
            stretchRigidity: 100.0, shearRigidity: 100.0,
            bendRigidity: 4.0e-4, twistRigidity: 4.0e-4,
            stretchDamping: 0.1, shearDamping: 0.1,
            bendDamping: 8.0e-7, twistDamping: 8.0e-7
        )
        let cable = desc.addCable(
            name: "target_cable", points: cablePts, inextensible: false, pinStart: false,
            radius: cableR, density: 100.0, material: cableMat, friction: 1.0
        )
        addCableVisuals(to: &desc, cable: cable, color: SIMD3(0.95, 0.42, 0.14))

        // Exact Newton 9-keyframe pick -> carry -> place -> release -> retract trajectory
        let cx = cableCenter.x, cy = cableCenter.y, cz = cableCenter.z
        let approachZ = cz + 0.18
        let carryZ = cz + 8.0 * cableR
        let graspZ = cz
        let tx = 0.40, ty = 0.25
        let keyframes: [(Double, SIMD3<Double>, Double)] = [
            (0.0, SIMD3(cx, cy, approachZ), gripOpen),
            (1.0, SIMD3(cx, cy, approachZ), gripOpen),
            (1.5, SIMD3(cx, cy, graspZ), gripOpen),
            (2.5, SIMD3(cx, cy, graspZ), gripClose),
            (3.5, SIMD3(cx, cy, carryZ), gripClose),
            (4.5, SIMD3(tx, ty, carryZ), gripClose),
            (5.0, SIMD3(tx, ty, graspZ), gripClose),
            (5.5, SIMD3(tx, ty, graspZ), gripClose),
            (6.5, SIMD3(tx, ty, graspZ), gripOpen),
            (7.0, SIMD3(tx, ty, approachZ), gripOpen),
        ]

        let rate = 60.0
        let totalFrames = Int(keyframes.last!.0 * rate)
        var tracks = [[Double]](repeating: [Double](repeating: 0, count: totalFrames), count: 9)
        var q = arm.solveIK(targetPos: keyframes[0].1, targetRot: gripDown, seed: frankaSeed, iters: 80)
        // Update arm's initial joint positions to start right at keyframe 0!
        for k in 0..<7 {
            if let jIdx = desc.joints.firstIndex(where: { $0.name.hasPrefix("fr3_") && $0.kind == .revolute && arm.dofIndices[k] >= 0 }) {
                _ = jIdx
            }
        }
        var revSeen = 0
        for i in desc.joints.indices where desc.joints[i].name.hasPrefix("fr3_") && desc.joints[i].kind == .revolute && revSeen < 7 {
            desc.joints[i].position = [q[revSeen]]
            desc.joints[i].dofs[0].drive?.targetPosition = q[revSeen]
            revSeen += 1
        }

        for f in 0..<totalFrames {
            let t = Double(f) / rate
            var seg = 0
            while seg + 1 < keyframes.count - 1 && t > keyframes[seg + 1].0 { seg += 1 }
            let k0 = keyframes[seg], k1 = keyframes[seg + 1]
            let a = max(0, min(1, (t - k0.0) / max(k1.0 - k0.0, 1e-6)))
            let p = k0.1 + a * (k1.1 - k0.1)
            let grip = k0.2 + a * (k1.2 - k0.2)
            q = arm.solveIK(targetPos: p, targetRot: gripDown, seed: q, iters: 25)
            for k in 0..<7 { tracks[k][f] = q[k] }
            tracks[7][f] = grip
            tracks[8][f] = grip
        }
        let control = makeDriveCycleJSON(
            rate: rate, repeatFrom: 0,
            tracks: (0..<9).map { (dof: arm.dofIndices[$0], positions: tracks[$0]) }
        )

        return (
            Card(
                name: "franka_cable_pick_place",
                title: "Franka FR3 Cable Pick & Place (Newton)",
                about: "Real Franka FR3 URDF (STL convex hulls) picking up a 19-segment deformable cable with pinch blocks, carrying it to a target, and releasing.",
                category: "Franka FR3 Manipulation", mode: "serial", short: "Real Franka FR3 cable pick & place"
            ),
            desc, control
        )
    }

    // MARK: - 16. Bimanual Real Franka FR3 Cable Twist (Newton example_franka_bimanual_cable.py --task twist)

    static func makeFrankaBimanualTwist() -> BuiltScene {
        let surfaceZ = 0.25
        let cableR = 0.006
        let halfSpan = 0.20
        let zHold = surfaceZ + 0.25
        let pa = SIMD3<Double>(0.55, +halfSpan, zHold)
        let pb = SIMD3<Double>(0.55, -halfSpan, zHold)
        let segCount = 19
        let segLen = 2.0 * halfSpan / Double(segCount - 1)

        var desc = SceneDescription(name: "franka_bimanual_cable_twist")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.timing.frameDuration = 1.0 / 60.0
        desc.timing.substeps = 2
        desc.solver.options.contactRegularization = 0
        desc.solver.options.iterations = 10
        desc.solver.options.omega = 1.5
        desc.solver.options.beta = 0.35
        desc.solver.options.pinchBlocks = true
        desc.solver.articulatedContactResponse = .propagation
        desc.camera = SceneDescription.Camera(eye: SIMD3(1.45, -0.85, 0.92), target: SIMD3(0.45, 0.0, 0.45))
        addTableAndGround(to: &desc, surfaceZ: surfaceZ, friction: 1.0)

        let alongMinusY = simd_quatd(angle: +0.5 * .pi, axis: SIMD3(1, 0, 0))
        let alongPlusY = simd_quatd(angle: -0.5 * .pi, axis: SIMD3(1, 0, 0))
        let startRollA = 1.0, startRollB = 2.4
        let twistRoll = -3.0
        func handRotA(_ a: Double) -> simd_quatd {
            (alongMinusY * simd_quatd(angle: startRollA + twistRoll * a, axis: SIMD3(0, 0, 1))).normalized
        }
        func handRotB(_ a: Double) -> simd_quatd {
            (alongPlusY * simd_quatd(angle: startRollB + twistRoll * a, axis: SIMD3(0, 0, 1))).normalized
        }

        let frankaSeed: [Double] = [0.0, 0.0, 0.0, -2.2, 0.0, 2.2, 0.785]
        let armA = try! importRealFrankaFR3(
            into: &desc, prefix: "fr3_A",
            basePose: ScenePose(position: SIMD3(0, +0.32, surfaceZ)),
            collisionGroup: -1, initialQ: frankaSeed, initialFinger: cableR,
            fingerFriction: 1.5, accentColor: SIMD3(0.93, 0.94, 0.96)
        )
        let armB = try! importRealFrankaFR3(
            into: &desc, prefix: "fr3_B",
            basePose: ScenePose(position: SIMD3(0, -0.32, surfaceZ)),
            collisionGroup: -2, initialQ: frankaSeed, initialFinger: cableR,
            fingerFriction: 1.5, accentColor: SIMD3(0.88, 0.91, 0.96)
        )

        // Solve exact initial poses so both hands start right on the cable ends.
        var qA = armA.solveIK(targetPos: pa, targetRot: handRotA(0), seed: frankaSeed, iters: 80)
        var qB = armB.solveIK(targetPos: pb, targetRot: handRotB(0), seed: frankaSeed, iters: 80)
        func applyInit(_ prefix: String, _ q: [Double]) {
            var idx = 0
            for i in desc.joints.indices where desc.joints[i].name.hasPrefix(prefix) && desc.joints[i].kind == .revolute && idx < 7 {
                desc.joints[i].position = [q[idx]]
                desc.joints[i].dofs[0].drive?.targetPosition = q[idx]
                idx += 1
            }
        }
        applyInit("fr3_A_", qA)
        applyInit("fr3_B_", qB)

        // Cable spanning between both hands' TCPs
        let p0 = pa + SIMD3(0, +0.5 * segLen, 0)
        let p1 = pb - SIMD3(0, +0.5 * segLen, 0)
        let cablePts = (0...segCount).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(segCount)
            return p0 + t * (p1 - p0)
        }
        let cableMat = SceneDescription.CableMaterial(
            stretchRigidity: 100.0, shearRigidity: 100.0,
            bendRigidity: 2.0e-3, twistRigidity: 2.0e-3,
            stretchDamping: 0.1, shearDamping: 0.1,
            bendDamping: 4.0e-6, twistDamping: 4.0e-6
        )
        let cable = desc.addCable(
            name: "twist_cable", points: cablePts, inextensible: false, pinStart: false,
            radius: cableR, density: 100.0, material: cableMat, friction: 1.0
        )
        addCableVisuals(to: &desc, cable: cable, color: SIMD3(0.18, 0.65, 0.96))

        // Exact Newton twist schedule: 0.6s squeeze -> 3.5s counter-twist & close 9cm -> 1.0s hold
        let rate = 60.0
        let totalTime = 5.1
        let totalFrames = Int(totalTime * rate)
        var tracksA = [[Double]](repeating: [Double](repeating: 0, count: totalFrames), count: 9)
        var tracksB = [[Double]](repeating: [Double](repeating: 0, count: totalFrames), count: 9)
        for f in 0..<totalFrames {
            let t = Double(f) / rate
            let grip: Double
            let alpha: Double
            if t < 0.6 {
                grip = cableR * (1.0 - t / 0.6)
                alpha = 0.0
            } else if t < 4.1 {
                grip = 0.0
                alpha = (t - 0.6) / 3.5
            } else {
                grip = 0.0
                alpha = 1.0
            }
            let targetA = pa - SIMD3(0, 0.09 * alpha, 0)
            let targetB = pb + SIMD3(0, 0.09 * alpha, 0)
            qA = armA.solveIK(targetPos: targetA, targetRot: handRotA(alpha), seed: qA, iters: 25)
            qB = armB.solveIK(targetPos: targetB, targetRot: handRotB(alpha), seed: qB, iters: 25)
            for k in 0..<7 {
                tracksA[k][f] = qA[k]
                tracksB[k][f] = qB[k]
            }
            tracksA[7][f] = grip; tracksA[8][f] = grip
            tracksB[7][f] = grip; tracksB[8][f] = grip
        }
        var allTracks: [(dof: Int, positions: [Double])] = []
        for k in 0..<9 { allTracks.append((dof: armA.dofIndices[k], positions: tracksA[k])) }
        for k in 0..<9 { allTracks.append((dof: armB.dofIndices[k], positions: tracksB[k])) }
        let control = makeDriveCycleJSON(rate: rate, repeatFrom: totalFrames - 1, tracks: allTracks)

        return (
            Card(
                name: "franka_bimanual_cable_twist",
                title: "Bimanual Franka FR3 Cable Twist (Newton)",
                about: "Two real Franka FR3 URDF arms holding a deformable cable with pinch blocks and counter-rotating their wrists while closing in to buckle it.",
                category: "Franka FR3 Manipulation", mode: "serial", short: "2x real Franka FR3 bimanual twist"
            ),
            desc, control
        )
    }

    // MARK: - 17. Bimanual Real Franka FR3 Helical Pole Wrap (Newton example_franka_bimanual_cable.py --task wrap)

    static func makeFrankaBimanualWrap() -> BuiltScene {
        let surfaceZ = 0.25
        let cableR = 0.006
        let poleX = 0.45
        let poleZ = surfaceZ + 0.42
        let poleR = 0.008
        let poleY0 = -0.07, poleY1 = 0.30
        let wound = poleR + cableR
        let turns = 1.6
        let phi0 = 0.55 * .pi
        let r0 = 0.26
        let yA = 0.10, yB0 = poleY0 + 0.035, pitch = -0.03
        let pa = SIMD3<Double>(poleX, yA, poleZ + 0.12)

        func orbit(_ phi: Double) -> SIMD3<Double> {
            let rad = r0 - wound * (phi - phi0)
            let y = yB0 - pitch * (phi - phi0) / (2.0 * .pi)
            return SIMD3(poleX + rad * cos(phi), y, poleZ + rad * sin(phi))
        }
        let pb = orbit(phi0)

        var desc = SceneDescription(name: "franka_bimanual_cable_wrap")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.timing.frameDuration = 1.0 / 60.0
        desc.timing.substeps = 4
        desc.solver.options.contactRegularization = 0
        desc.solver.options.iterations = 12
        desc.solver.options.omega = 1.5
        desc.solver.options.beta = 0.35
        desc.solver.options.pinchBlocks = true
        desc.solver.articulatedContactResponse = .propagation
        desc.camera = SceneDescription.Camera(eye: SIMD3(1.45, -0.85, 0.98), target: SIMD3(0.45, 0.05, 0.62))
        addTableAndGround(to: &desc, surfaceZ: surfaceZ, friction: 1.0)

        // Horizontal static pole
        var pole = SceneDescription.Shape(
            name: "wrap_pole", body: nil,
            pose: ScenePose(
                position: SIMD3(poleX, 0.5 * (poleY0 + poleY1), poleZ),
                rotation: simd_quatd(angle: 0.5 * .pi, axis: SIMD3(1, 0, 0))
            ),
            geometry: .capsule(radius: poleR, halfLength: 0.5 * (poleY1 - poleY0))
        )
        pole.material.friction = 0.8
        pole.color = SIMD3(0.35, 0.38, 0.44)
        desc.shapes.append(pole)

        let alongMinusY = simd_quatd(angle: +0.5 * .pi, axis: SIMD3(1, 0, 0))
        let alongPlusY = simd_quatd(angle: -0.5 * .pi, axis: SIMD3(1, 0, 0))
        let handA = (alongMinusY * simd_quatd(angle: 0.5 * .pi, axis: SIMD3(0, 0, 1))).normalized
        let handB = (alongPlusY * simd_quatd(angle: 0.5 * .pi, axis: SIMD3(0, 0, 1))).normalized

        let seedA: [Double] = [0.0, 0.0, 0.0, -2.2, 0.0, 2.2, 0.785]
        let seedB: [Double] = [1.1, 0.0, -0.9, -2.3, 1.9, 1.5, 1.5]
        let armA = try! importRealFrankaFR3(
            into: &desc, prefix: "fr3_A",
            basePose: ScenePose(position: SIMD3(0, +0.32, surfaceZ)),
            collisionGroup: -1, initialQ: seedA, initialFinger: cableR,
            fingerFriction: 1.5, accentColor: SIMD3(0.93, 0.94, 0.96)
        )
        let armB = try! importRealFrankaFR3(
            into: &desc, prefix: "fr3_B",
            basePose: ScenePose(position: SIMD3(0, -0.32, surfaceZ)),
            collisionGroup: -2, initialQ: seedB, initialFinger: cableR,
            fingerFriction: 1.5, accentColor: SIMD3(0.88, 0.91, 0.96)
        )

        let qA = armA.solveIK(targetPos: pa, targetRot: handA, seed: seedA, iters: 80)
        var qB = armB.solveIK(targetPos: pb, targetRot: handB, seed: seedB, iters: 80)
        func applyInit(_ prefix: String, _ q: [Double]) {
            var idx = 0
            for i in desc.joints.indices where desc.joints[i].name.hasPrefix(prefix) && desc.joints[i].kind == .revolute && idx < 7 {
                desc.joints[i].position = [q[idx]]
                desc.joints[i].dofs[0].drive?.targetPosition = q[idx]
                idx += 1
            }
        }
        applyInit("fr3_A_", qA)
        applyInit("fr3_B_", qB)

        // Resample cable path from Arm A -> top of pole -> Arm B
        let segTarget = 0.022
        let top = SIMD3<Double>(poleX, yA, poleZ + wound + 0.002)
        let outDir = simd_normalize(pb - top)
        let rawPath = [pa + SIMD3(0, 0, 0.5 * segTarget), top, pb + 0.5 * segTarget * outDir]
        let d01 = simd_length(rawPath[1] - rawPath[0])
        let d12 = simd_length(rawPath[2] - rawPath[1])
        let totalLen = d01 + d12
        let segCount = max(6, Int((totalLen / segTarget).rounded()))
        let cablePts = (0...segCount).map { i -> SIMD3<Double> in
            let s = totalLen * Double(i) / Double(segCount)
            if s <= d01 {
                return rawPath[0] + (s / max(d01, 1e-9)) * (rawPath[1] - rawPath[0])
            } else {
                return rawPath[1] + ((s - d01) / max(d12, 1e-9)) * (rawPath[2] - rawPath[1])
            }
        }
        let cableMat = SceneDescription.CableMaterial(
            stretchRigidity: 100.0, shearRigidity: 100.0,
            bendRigidity: 1.5e-3, twistRigidity: 1.5e-3,
            stretchDamping: 0.1, shearDamping: 0.1,
            bendDamping: 3.0e-6, twistDamping: 3.0e-6
        )
        let cable = desc.addCable(
            name: "wrap_cable", points: cablePts, inextensible: false, pinStart: false,
            radius: cableR, density: 100.0, material: cableMat, friction: 0.9
        )
        addCableVisuals(to: &desc, cable: cable, color: SIMD3(0.22, 0.78, 0.48))

        let rate = 60.0
        let squeezeTime = 0.6
        let wrapTime = 5.0 * turns
        let holdTime = 0.75
        let totalFrames = Int((squeezeTime + wrapTime + holdTime) * rate)
        var tracksA = [[Double]](repeating: [Double](repeating: 0, count: totalFrames), count: 9)
        var tracksB = [[Double]](repeating: [Double](repeating: 0, count: totalFrames), count: 9)
        for f in 0..<totalFrames {
            let t = Double(f) / rate
            let grip = t < squeezeTime ? cableR * (1.0 - t / squeezeTime) : 0.0
            let u = max(0.0, min(1.0, (t - squeezeTime) / wrapTime))
            let phi = phi0 + 2.0 * .pi * turns * u
            qB = armB.solveIK(targetPos: orbit(phi), targetRot: handB, seed: qB, iters: 25)
            for k in 0..<7 {
                tracksA[k][f] = qA[k]
                tracksB[k][f] = qB[k]
            }
            tracksA[7][f] = grip; tracksA[8][f] = grip
            tracksB[7][f] = grip; tracksB[8][f] = grip
        }
        var allTracks: [(dof: Int, positions: [Double])] = []
        for k in 0..<9 { allTracks.append((dof: armA.dofIndices[k], positions: tracksA[k])) }
        for k in 0..<9 { allTracks.append((dof: armB.dofIndices[k], positions: tracksB[k])) }
        let control = makeDriveCycleJSON(rate: rate, repeatFrom: totalFrames - 1, tracks: allTracks)

        return (
            Card(
                name: "franka_bimanual_cable_wrap",
                title: "Bimanual Franka FR3 Pole Wrap (Newton)",
                about: "Two real Franka FR3 URDF arms: Arm A holds a cable above a horizontal pole while Arm B spirals 1.6 turns around the pole winding a helix.",
                category: "Franka FR3 Manipulation", mode: "serial", short: "2x real Franka FR3 helical pole wrap"
            ),
            desc, control
        )
    }

    static var allScenes: [BuiltScene] {
        var scenes: [BuiltScene] = [
            makeMouseAndPowerCord(),
            makeRJ45Insertion(),
        ]
        if locateFrankaURDF() != nil {
            scenes += [
                makeFrankaPickPlace(),
                makeFrankaBimanualTwist(),
                makeFrankaBimanualWrap(),
            ]
        }
        return scenes
    }
}
