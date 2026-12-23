// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Assets
import Scene
import Solver
import XCTest

/// The compiler's mapping (Documentation/Assets.md) on the golden scenes and on edited copies
/// of them. The edits are made to `scene.json` in memory; the goldens are never modified.
final class SceneCompilerTests: XCTestCase {
    typealias JSON = [String: Any]

    /// A golden scene with `edit` applied to its scene.json.
    func scene(_ name: String, _ edit: (inout JSON) -> Void = { _ in }) throws -> SteelScene {
        let folder = try ColoredFixtures.golden(name)
        var json =
            try JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent("scene.json")))
            as! JSON
        edit(&json)
        let data = try JSONSerialization.data(withJSONObject: json)
        let bin = try Data(contentsOf: folder.appendingPathComponent("scene.bin"))
        return try SteelScene.load(json: data, bin: bin, folder: folder)
    }

    /// Compiles for the built-in narrow phase: these tests pin its mapping and rejections
    /// (the producer path is covered by SceneProducerContactTests).
    func compile(_ name: String, lenient: Bool = false, _ edit: (inout JSON) -> Void = { _ in }) throws -> CompiledScene
    {
        try SceneCompiler.compile(
            try scene(name, edit), options: SceneCompileOptions(lenient: lenient, contacts: .builtIn))
    }

    func assertRejects(
        _ name: String, _ feature: SceneFeature, file: StaticString = #filePath, line: UInt = #line,
        _ edit: (inout JSON) -> Void
    ) throws {
        let input = try scene(name, edit)
        XCTAssertThrowsError(try SceneCompiler.compile(input, options: SceneCompileOptions(contacts: .builtIn)), file: file, line: line) { error in
            guard let error = error as? SceneCompileError else {
                return XCTFail("unexpected error \(error)", file: file, line: line)
            }
            XCTAssertEqual(error.feature, feature, "\(error)", file: file, line: line)
        }
    }

    static func edit(_ json: inout JSON, _ key: String, _ body: (inout JSON) -> Void) {
        var sub = json[key] as! JSON
        body(&sub)
        json[key] = sub
    }

    static func setArray(_ json: inout JSON, _ key: String, _ field: String, _ index: Int, _ value: Any) {
        edit(&json, key) { sub in
            var a = sub[field] as! [Any]
            a[index] = value
            sub[field] = a
        }
    }

    static func editShape(_ json: inout JSON, _ index: Int, _ body: (inout JSON) -> Void) {
        var shapes = json["shapes"] as! [JSON]
        body(&shapes[index])
        json["shapes"] = shapes
    }

    private func rotationAngle(_ a: Quat, _ b: Quat) -> Double {
        let qa = simd_quatd(ix: Double(a.imag.x), iy: Double(a.imag.y), iz: Double(a.imag.z), r: Double(a.real)).normalized
        let qb = simd_quatd(ix: Double(b.imag.x), iy: Double(b.imag.y), iz: Double(b.imag.z), r: Double(b.real)).normalized
        let rel = qa.conjugate * qb
        return 2 * atan2(simd_length(rel.imag), abs(rel.real))
    }

    /// Every default that differs between Newton Steel and Steel is written explicitly.
    func testSolverDefaultsAreNewtons() throws {
        let c = try compile("box_drop")
        let o = c.options
        XCTAssertEqual(o.iterations, 12)
        XCTAssertEqual(o.velocityIterations, 0)
        XCTAssertEqual(o.beta, 0.2)  // Steel 0.1
        XCTAssertNil(o.contactHertz)
        XCTAssertEqual(o.contactDampingRatio, 1.0)
        XCTAssertEqual(o.contactSpeculativeScale, 1)  // Steel 1.5
        XCTAssertEqual(o.velocityLimitActivationFraction, 0)  // Steel 0.9
        XCTAssertEqual(o.cfm, 1e-6)
        XCTAssertEqual(o.omega, 1)
        XCTAssertEqual(o.restitutionVelocityThreshold, 0.5)
        XCTAssertEqual(o.massMatrixInterval, 1)
        XCTAssertFalse(o.sleepEnabled)
        XCTAssertEqual(o.sleepLinearSpeed, 0.05)  // Steel 0.004
        XCTAssertEqual(o.sleepAngularSpeed, 0.15)  // Steel 0.04
        XCTAssertEqual(o.sleepSteps, 120)  // 0.5 s at 240 Hz
        XCTAssertEqual(o.angularDamping, 0.05)
        XCTAssertEqual(o.maxDepenetrationVelocity, SceneCompiler.unboundedDepenetrationVelocity)  // Steel 1
        XCTAssertEqual(o.contactMargin, 0.02, accuracy: 1e-9)  // two shape gaps of 0.01
        XCTAssertEqual(c.model.authoredAngularDamping, 0)
        XCTAssertEqual(c.dt, 1.0 / 240, accuracy: 1e-15)
        XCTAssertEqual(c.articulatedContactResponse, .immediate)
    }

    func testIgnoredWarningKeyPreservesDefaultCapacityAndExplicitFamilySettings() throws {
        for limited in [false, true] {
            let source = try scene("box_drop") { json in
                Self.edit(&json, "solver") { solver in
                    for key in ["articulation_constraint_max", "free_body_constraint_max", "propagation_constraint_max", "row_watermark"] {
                        solver.removeValue(forKey: key)
                    }
                    // warn_constraint_overflow and row_watermark are accepted and ignored.
                    solver["warn_constraint_overflow"] = false
                    solver["row_watermark"] = true
                    if limited { solver["free_body_constraint_max"] = 5 }
                }
            }
            let direct = try ColoredSceneInput(newtonScene: source)
            let description = try NewtonSceneConversion.description(of: source).description
            let bridge = try SceneCompiler.coloredInput(description)
            let compiled = try SceneCompiler.compile(source)
            let expected = limited ? SteelConstraintFamilyLimits(articulation: 32, freeBody: 5) : nil
            XCTAssertEqual(compiled.options.constraintFamilies, expected)
            let cpu = SteelCPUSolver(model: compiled.model, options: compiled.options, capacity: compiled.capacity)
            XCTAssertEqual(cpu.capacity.constraintFamilies, expected)
            for input in [direct, bridge] {
                XCTAssertEqual(input.options.constraintFamilies, expected)
            }
        }
    }

    func testDirectColoredValidatesAuthoredSolverSelectors() throws {
        for (key, value) in [("iterations", 876 as Any), ("velocity_drive_mode", "typo" as Any),
                             ("solve_mode", "typo" as Any), ("articulated_contact_response", "typo" as Any)] {
            let source = try scene("box_drop") { json in Self.edit(&json, "solver") { $0[key] = value } }
            XCTAssertThrowsError(try ColoredSceneInput(newtonScene: source)) { error in
                XCTAssertTrue(String(describing: error).contains(key))
            }
        }
    }

    func testMappedSolverOptions() throws {
        let c = try compile("box_drop") { json in
            Self.edit(&json, "solver") { s in
                s["baumgarte"] = 0.3
                s["contact_hertz"] = 30.0
                s["contact_damping_ratio"] = 0.8
                s["velocity_iterations"] = 2
                s["enable_sleeping"] = true
                s["sleep_motion_threshold"] = 0.001
                s["sleep_quiet_time"] = 0.25
                s["joint_limit_activation_gap"] = 0.125
                s["contact_gap_gate"] = 0.002
                s["fuse_joint_velocity_limits"] = false
                s["update_mass_matrix_interval"] = 4
            }
        }
        XCTAssertEqual(c.options.beta, 0.3)
        XCTAssertEqual(c.options.contactHertz, 30.0)
        XCTAssertEqual(c.options.contactDampingRatio, 0.8)
        XCTAssertEqual(c.options.velocityIterations, 2)
        XCTAssertTrue(c.options.sleepEnabled)
        XCTAssertEqual(c.options.sleepMotionThreshold, 0.001, accuracy: 1e-7)
        XCTAssertEqual(c.options.sleepSteps, 60)
        XCTAssertFalse(c.options.fuseJointVelocityLimits)
        XCTAssertEqual(c.options.jointLimitActivationGap, 0.125)
        XCTAssertEqual(c.options.jointLimitActivationSpeedScale, 0)
        XCTAssertEqual(c.options.contactGapGate, 0.002)
        XCTAssertEqual(c.options.massMatrixInterval, 4)
    }

    /// Limits use Newton's MAXVAL sentinel (|bound| >= 1e10 is no limit) and only exist with
    /// enable_joint_limits; drives keep the implicit path for the builder's 1e6 effort.
    func testLimitsDrivesAndSentinels() throws {
        let c = try compile("chain_limits_drive")
        XCTAssertEqual(c.model.limitLower, [-0.2, -0.35, -0.35, -0.35])
        XCTAssertEqual(c.model.limitUpper, [0.6, 0.35, 0.35, 0.35])
        XCTAssertEqual(c.model.targetKe, [20, 20, 20, 20])
        XCTAssertEqual(c.model.targetKd, [0.5, 0.5, 0.5, 0.5])
        XCTAssertEqual(c.model.initialTargetPos, [0.3, -0.3, 0.3, -0.3])
        XCTAssertEqual(c.model.effortLimit, [Float](repeating: 1e6, count: 4))
        XCTAssertTrue(c.model.clampsExplicitDriveEffort.allSatisfy { $0 })
        XCTAssertTrue(c.model.velocityLimit.allSatisfy { $0 == .infinity })

        let off = try compile("chain_limits_drive") { json in
            Self.edit(&json, "solver") { $0["enable_joint_limits"] = false }
        }
        XCTAssertTrue(off.model.limitLower.allSatisfy { $0 == -.infinity })
        XCTAssertTrue(off.model.limitUpper.allSatisfy { $0 == .infinity })

        // A 1e6 bound is a real limit for Newton (only 1e10 is the sentinel).
        let wide = try compile("chain_limits_drive") { json in Self.setArray(&json, "joints", "upper", 0, 1.0e6) }
        XCTAssertEqual(wide.model.limitUpper[0], 1e6)

        // Velocity limits: <= 0 or >= 1e6 is unlimited, and only with enable_joint_velocity_limits.
        let vl = try compile("chain_limits_drive") { json in
            Self.edit(&json, "solver") { $0["enable_joint_velocity_limits"] = true }
            Self.setArray(&json, "joints", "vel_limit", 1, 3.0)
        }
        XCTAssertEqual(vl.model.velocityLimit, [Float.infinity, 3, Float.infinity, Float.infinity])

        // drive_mode "rows" keeps the finite effort as a bounded drive row.
        let rows = try compile("chain_limits_drive") { json in
            Self.edit(&json, "solver") { $0["drive_mode"] = "rows" }
            Self.setArray(&json, "joints", "effort", 2, 5.0)
        }
        XCTAssertEqual(rows.model.effortLimit[2], 5)
    }

    func testFloatingBaseLayoutAndFilters() throws {
        let c = try compile("floating_base")
        let m = c.model
        XCTAssertEqual(
            m.jointType,
            [SteelJointType.free.rawValue, SteelJointType.revolute.rawValue, SteelJointType.revolute.rawValue])
        let unlimited = [Float](repeating: -.infinity, count: 6)
        XCTAssertEqual(m.limitLower, unlimited + [Float(-1.2), Float(-1.2)])
        XCTAssertEqual(m.bodyShape[0], .box(F3(0.15, 0.08, 0.05)))
        XCTAssertEqual(m.bodyShape[1], .capsule(radius: 0.025, halfLength: 0.08))
        XCTAssertTrue(m.groundEnabled)
        XCTAssertEqual(m.groundFriction, 0.6)
        // Newton's parent/child filters (torso vs each leg) become body-pair exclusions; legs collide.
        XCTAssertEqual(m.collisionExcluded, [0 << 32 | 1, 0 << 32 | 2])
        XCTAssertEqual(c.sceneQuaternionStarts, [3])
    }

    func testMultiWorldReplicatesWithPerWorldState() throws {
        let c = try compile("multi_world")
        XCTAssertEqual(c.worldCount, 4)
        XCTAssertEqual(c.model.worldCount, 4)
        XCTAssertEqual(c.model.bodyCount, 12)
        XCTAssertEqual(c.model.articulationCount, 8)
        XCTAssertEqual(c.sceneBodyOfSteelBody, Array(0..<12))
        XCTAssertTrue(c.model.groundEnabled)
        XCTAssertTrue(c.model.staticShapes.isEmpty)
        // Each world starts from its own scene state.
        let authored = try scene("multi_world")
        XCTAssertEqual(c.newtonJointQ(c.initialState), authored.joints.q.map(Float.init))
        XCTAssertEqual(Set(c.worldOfSceneDof), [0, 1, 2, 3])

        // reset_worlds: every world has its own slab at the same place; they become one shared static.
        let r = try compile("reset_worlds")
        XCTAssertEqual(r.model.staticShapes.count, 1)
        XCTAssertEqual(r.model.staticShapes[0], .box(F3(1, 0.4, 0.05)))
        XCTAssertFalse(r.model.groundEnabled)
    }

    /// The (CPU and Metal) solvers run the compiled multi-world model with the worlds independent:
    /// world 0 of the 4-world batch equals world 0 compiled alone (bitwise on Metal serial).
    func testMultiWorldBatchMatchesSingleWorld() throws {
        let batch = try compile("multi_world")
        let single = try compile("multi_world") { json in
            // Keep world 0 only: its 3 bodies, 3 joints and its own shapes plus the global ground.
            let worlds = json["worlds"] as! JSON
            let bodyWorld = worlds["body"] as! [Int]
            let keepBodies = bodyWorld.indices.filter { bodyWorld[$0] == 0 }
            Self.edit(&json, "bodies") { b in
                b["count"] = keepBodies.count
                for (k, v) in b where k != "count" {
                    if let a = v as? [Any], a.count == bodyWorld.count { b[k] = keepBodies.map { a[$0] } }
                }
            }
            Self.edit(&json, "joints") { j in
                let qs = j["q_start"] as! [Int], ds = j["qd_start"] as! [Int]
                let keep = keepBodies  // joint i has child i here
                for (k, v) in j {
                    guard let a = v as? [Any] else { continue }
                    if a.count == bodyWorld.count {
                        j[k] = keep.map { a[$0] }
                    } else if a.count == qs.last! {
                        j[k] = Array(a[0..<qs[keep.count]])
                    } else if a.count == ds.last! {
                        j[k] = Array(a[0..<ds[keep.count]])
                    }
                }
                j["count"] = keep.count
                j["q_start"] = Array(qs[0...keep.count])
                j["qd_start"] = Array(ds[0...keep.count])
                j["articulation_start"] = [0, 1, 3]
            }
            var shapes = json["shapes"] as! [JSON]
            shapes = shapes.filter { ($0["world"] as! Int) <= 0 }
            json["shapes"] = shapes
            json["filters"] = [[Int]]()
            json["worlds"] =
                [
                    "count": 1, "body": Array(repeating: 0, count: 3), "joint": Array(repeating: 0, count: 3),
                    "articulation": [0, 0], "shape": [0, 0, 0, -1],
                ] as JSON
        }
        XCTAssertEqual(single.worldCount, 1)
        let dt = Float(batch.dt)
        let mb = try SteelMetalSolver(model: batch.model, options: batch.options, capacity: batch.capacity)
        let ms = try SteelMetalSolver(model: single.model, options: single.options, capacity: single.capacity)
        mb.upload(batch.initialState, resetSolverHistory: true)
        ms.upload(single.initialState, resetSolverHistory: true)
        var sb = batch.initialState, ss = single.initialState
        for _ in 0..<240 {
            try mb.run(steps: 1, dt: dt)
            try ms.run(steps: 1, dt: dt)
        }
        mb.download(into: &sb)
        ms.download(into: &ss)
        let n = single.model.coordCount
        XCTAssertEqual(
            Array(sb.q[0..<n]).map(\.bitPattern), ss.q.map(\.bitPattern),
            "world 0 of the batch differs from the single world")
    }

    /// Inertia with off-diagonal terms: the body frame is rotated onto the principal axes, every frame
    /// naming the body is re-expressed, and the published Newton body pose is unchanged.
    func testInertiaRebasedOntoPrincipalAxes() throws {
        // A rotated diagonal tensor I = R diag(1, 2, 3) R^T on the box_drop body, with a sphere shape.
        let r = simd_double3x3(simd_quatd(angle: 0.7, axis: simd_normalize(SIMD3(1.0, 2.0, 3.0))))
        let tensor = r * simd_double3x3(diagonal: SIMD3(0.01, 0.02, 0.03)) * r.transpose
        let rowMajor = (0..<3).flatMap { i in (0..<3).map { j in tensor[j][i] } }
        let c = try compile("box_drop") { json in
            Self.edit(&json, "bodies") { b in
                b["inertia"] = [rowMajor]
                b["com"] = [[0.01, -0.02, 0.005]]
            }
            Self.editShape(&json, 1) { s in
                s["type"] = 3
                s["prim"] = ["kind": 1, "r": 0.1, "h": 0.0]
            }
        }
        let m = c.model
        let moments = [m.bodyInertia[0].x, m.bodyInertia[0].y, m.bodyInertia[0].z].sorted()
        XCTAssertEqual(moments[0], 0.01, accuracy: 1e-7)
        XCTAssertEqual(moments[1], 0.02, accuracy: 1e-7)
        XCTAssertEqual(moments[2], 0.03, accuracy: 1e-7)
        XCTAssertGreaterThan(abs(c.principalRotation[0].angle), 1e-3)
        // World inertia is the authored one.
        let kin = SteelCPUSolver(model: m, options: c.options, capacity: c.capacity)
        let states = kin.worldBodyStates(c.initialState)
        let rp = simd_float3x3(states[0].pose.rotation)
        let world = rp * simd_float3x3(diagonal: m.bodyInertia[0]) * rp.transpose
        let s = try scene("box_drop")
        let q = s.bodies.q[0].rotation
        let rb = simd_float3x3(Quat(ix: Float(q.x), iy: Float(q.y), iz: Float(q.z), r: Float(q.w)))
        let authored =
            rb * simd_float3x3((0..<3).map { j in SIMD3<Float>((0..<3).map { i in Float(tensor[j][i]) }) })
            * rb.transpose
        for i in 0..<3 { XCTAssertLessThan(simd_length(world[i] - authored[i]), 1e-6) }
        // The Newton body frame and COM velocity are recovered.
        let newton = c.newtonBodyStates(states)[0]
        XCTAssertLessThan(rotationAngle(newton.rotation, rb.quaternion), 1e-6)
        XCTAssertLessThan(simd_length(newton.position - F3(0, 0, 0.3)), 1e-6)
        // COM in the principal frame maps back to the authored COM.
        XCTAssertLessThan(simd_length(states[0].pose.rotation.act(m.bodyCom[0]) - rb * F3(0.01, -0.02, 0.005)), 1e-6)

        // A box shape on that body would have to be rotated in the principal frame: rejected.
        try assertRejects("box_drop", .shapeOffset) { json in
            Self.edit(&json, "bodies") { $0["inertia"] = [rowMajor] }
        }
    }

    func testPrincipalAxesKeepDiagonalTensorsExact() throws {
        let c = try compile("floating_base")
        XCTAssertTrue(c.principalRotation.allSatisfy { $0.real == 1 && $0.imag == .zero })
        XCTAssertEqual(c.model.bodyInertia[0], F3(0.011392000131309032, 0.03200000524520874, 0.03699200227856636))
    }

    // MARK: Joint types

    func testD6WithOneDofCompilesAsRevoluteOrPrismatic() throws {
        let c = try compile("chain") { json in
            Self.setArray(&json, "joints", "type", 1, 6)
            Self.setArray(&json, "joints", "dof_dim", 1, [0, 1])
            Self.setArray(&json, "joints", "type", 2, 6)
            Self.setArray(&json, "joints", "dof_dim", 2, [1, 0])
        }
        XCTAssertEqual(c.model.jointType[1], SteelJointType.revolute.rawValue)
        XCTAssertEqual(c.model.jointType[2], SteelJointType.prismatic.rawValue)
        let general = try compile("chain") { json in
            // Joint 1 becomes a D6 with one linear and one angular dof.
            Self.edit(&json, "joints") { j in
                let qs = j["q_start"] as! [Int], ds = j["qd_start"] as! [Int]
                let dofs = ds.last!
                for (key, value) in j {
                    guard var a = value as? [Any], !a.isEmpty else { continue }
                    if key == "q" || key == "target_q" {
                        a.insert(a[qs[1]], at: qs[1])
                        j[key] = a
                    } else if a.count == dofs && key != "type" && key != "parent" && key != "child" && key != "X_p"
                        && key != "X_c" && key != "articulation" && key != "label" && key != "dof_dim"
                    {
                        a.insert(a[ds[1]], at: ds[1])
                        j[key] = a
                    }
                }
                j["q_start"] = qs.enumerated().map { $0.offset >= 2 ? $0.element + 1 : $0.element }
                j["qd_start"] = ds.enumerated().map { $0.offset >= 2 ? $0.element + 1 : $0.element }
                var t = j["type"] as! [Any]
                t[1] = 6
                j["type"] = t
                var dd = j["dof_dim"] as! [Any]
                dd[1] = [1, 1]
                j["dof_dim"] = dd
            }
        }
        XCTAssertEqual(general.model.jointType[1], SteelJointType.d6.rawValue)
        XCTAssertEqual(general.model.jointD6LinearDofCount[1], 1)
        XCTAssertEqual(general.model.jointQdStart[2] - general.model.jointQdStart[1], 2)
    }

    func testDistanceJointsAreRejected() throws {
        try assertRejects("box_drop", .jointType) { Self.setArray(&$0, "joints", "type", 0, 5) }
        let source = try scene("box_drop") { Self.setArray(&$0, "joints", "type", 0, 5) }
        XCTAssertThrowsError(try ColoredScenePacker.pack(ColoredSceneInput(newtonScene: source)))
    }

    func testStandaloneKinematicBodyCompilesAsPrescribed() throws {
        let compiled = try compile("box_drop") { json in
            Self.edit(&json, "bodies") { $0["kinematic"] = [true] }
        }
        XCTAssertEqual(compiled.model.bodyMotionParameters.map(\.w), [1])
    }

    func testIndividualBodyLimitsAndDampingAreRetained() throws {
        let box = try compile("box_drop") { json in
            Self.edit(&json, "bodies") {
                $0["max_linear_velocity"] = [3.0]
                $0["linear_damping"] = [0.1]
            }
        }
        XCTAssertEqual(box.model.bodySpeedLimits[0].x, 3)
        XCTAssertEqual(box.model.bodyMotionParameters[0].y, 0.1, accuracy: 1e-6)
        let worlds = try compile("multi_world") { json in
            Self.setArray(&json, "bodies", "angular_damping", 3, 0.2)
        }
        XCTAssertTrue(worlds.model.bodyMotionParameters.contains { abs($0.x - 0.2) < 1e-6 })
    }

    func testAugmentedEffortLimitAndNonzeroSpringReference() throws {
        let drive = try compile("chain_limits_drive") { json in
            Self.setArray(&json, "joints", "effort", 0, 5.0)
        }
        XCTAssertEqual(drive.model.effortLimit[0], 5)
        XCTAssertTrue(drive.model.clampsExplicitDriveEffort[0])
        let spring = try compile("chain") { json in
            Self.edit(&json, "joints") {
                $0["spring_stiffness"] = [1.0, 0.0, 0.0, 0.0]
                $0["spring_ref"] = [0.2, 0.0, 0.0, 0.0]
            }
        }
        XCTAssertEqual(spring.model.springReference[0], 0.2, accuracy: 1e-6)
        XCTAssertEqual(spring.model.passiveStiffness[0], 1)
    }

    /// Newton allows several world-rooted trees in one articulation (linkages); the compiler derives
    /// the trees from the joints, so they compile as separate trees.
    func testSeveralWorldRootedTreesInOneArticulation() throws {
        let c = try compile("chain") { json in Self.setArray(&json, "joints", "parent", 2, -1) }
        XCTAssertEqual(c.model.articulationCount, 2)
    }

    func testFreeRootKeepsExportedAttachmentAndRotatesLegacyWorldTwistIntoJointAxes() throws {
        let s = sqrt(0.5)
        let c = try compile("floating_base") { json in
            Self.setArray(&json, "joints", "X_p", 0, [0.0, 0.0, 0.1, 0.0, 0.0, s, s])
            var joints = json["joints"] as! JSON
            joints.removeValue(forKey: "qd")
            json["joints"] = joints
            Self.setArray(&json, "bodies", "twist", 0, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        }
        XCTAssertEqual(c.model.jointXp[0].position.z, 0.1, accuracy: 1e-6)
        let forward = c.model.jointXp[0].rotation.act(SIMD3<Float>(1, 0, 0))
        XCTAssertEqual(forward.y, 1, accuracy: 1e-6)
        for (actual, expected) in zip(c.initialState.qd.prefix(6), [Float(0), -1, 0, 1, 0, 0]) {
            XCTAssertEqual(actual, expected, accuracy: 1e-5)
        }
    }

    func testColoredFreeRootUsesExportedGeneralizedRatesInParentAxes() throws {
        let s = sqrt(0.5)
        let input = try ColoredSceneInput(newtonScene: scene("floating_base") { json in
            Self.setArray(&json, "joints", "X_p", 0, [0.0, 0.0, 0.1, 0.0, 0.0, s, s])
            Self.setArray(&json, "joints", "qd", 0, 1.0)
            Self.setArray(&json, "bodies", "twist", 0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        })
        let twist = try XCTUnwrap(input.bodies[0].twist)
        XCTAssertEqual(twist.linear.x, 0, accuracy: 1e-6)
        XCTAssertEqual(twist.linear.y, 1, accuracy: 1e-6)
        XCTAssertEqual(twist.angular.z, 1.5, accuracy: 1e-6)
    }

    func testLinkagesCompilesMimicsAndRevoluteClosure() throws {
        let scene = try SteelScene.load(from: ColoredFixtures.scene("linkages"))
        let compiled = try SceneCompiler.compile(scene)
        XCTAssertEqual(compiled.model.mimicConstraints.map(\.scale), [-1, 0.5])
        XCTAssertEqual(compiled.model.closureBodyA, [-1])
        XCTAssertEqual(compiled.model.closureHingeAxisA.count, 1)
        XCTAssertGreaterThan(simd_length(compiled.model.closureHingeAxisA[0]), 0.9)
        XCTAssertEqual(compiled.model.dofCount, 6)
    }

    func testColoredImmediateFolderAndSolverFactory() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal required") }
        let url = ColoredFixtures.scene("linkages")
        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("scene.json"))) as! JSON
        var solver = json["solver"] as? JSON ?? [:]
        solver["solve_mode"] = "colored"
        json["solver"] = solver
        json["steel_metal_solver"] = ["closureDirectSolve": true]
        let scene = try SteelScene.load(
            json: JSONSerialization.data(withJSONObject: json),
            bin: Data(contentsOf: url.appendingPathComponent("scene.bin")), folder: url)
        XCTAssertEqual(scene.coloredResponse, .immediate)
        XCTAssertThrowsError(try ColoredSceneInput(newtonScene: scene))
        let description = try NewtonSceneConversion.description(of: scene).description
        XCTAssertThrowsError(try SceneCompiler.coloredInput(description))
        // Selecting a loop-free local world restores the packed default. An
        // inferred response on the whole folder must not become an override.
        var mixed = try description.replicated(worlds: 2)
        let bodies = mixed.bodies
        mixed.joints.removeAll { $0.isLoopClosure && bodies[$0.child].world == 1 }
        XCTAssertEqual(try SceneCompiler.compile(mixed.localWorld(0)).articulatedContactResponse, .immediate)
        XCTAssertEqual(try SceneCompiler.compile(mixed.localWorld(1)).articulatedContactResponse, .propagation)
        for source in [SceneContactSource.builtIn, .producer] {
            var mechanism = description
            if source == .builtIn {
                // The fixture uses offset colliders. Isolate the linkage for the
                // built-in contact path, and exercise the full scene on the producer.
                mechanism.shapes = []
                mechanism.excludedShapePairs = []
            }
            let compiled = try SceneCompiler.compile(mechanism, options: .init(contacts: source))
            XCTAssertEqual(compiled.contactSource, source)
            XCTAssertTrue(compiled.options.closureDirectSolve)
            XCTAssertEqual(compiled.solveMode, .colored)
            XCTAssertEqual(compiled.articulatedContactResponse, .immediate)
            let outcome = try compiled.run(frames: 2, on: .metal)
            XCTAssertTrue(outcome.finite)
            XCTAssertThrowsError(try compiled.run(frames: 1, on: .cpu))
            for response in [nil, .immediate] as [SteelArticulatedContactResponse?] {
                let stepper = try SteelBackend.metal.makeSolver(
                    model: compiled.model, state: compiled.initialState, options: compiled.options,
                    capacity: compiled.capacity, mode: .colored, contacts: compiled.contacts,
                    articulatedContactResponse: response)
                XCTAssertFalse(stepper is ColoredSolver)
                try stepper.advance(frames: 2, substeps: compiled.substeps, dt: Float(compiled.dt))
                var result = compiled.initialState
                stepper.download(into: &result)
                XCTAssertEqual(result.q, outcome.state.q)
                XCTAssertEqual(result.qd, outcome.state.qd)
            }
        }
    }

    func testNewtonInitiallyDisabledLoopIsRetainedForRuntimeEditing() throws {
        let url = ColoredFixtures.scene("linkages")
        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("scene.json"))) as! JSON
        Self.edit(&json, "joints") { $0["enabled"] = [true, true, true, true, true, true, false] }
        let scene = try SteelScene.load(
            json: JSONSerialization.data(withJSONObject: json),
            bin: Data(contentsOf: url.appendingPathComponent("scene.bin")), folder: url)
        XCTAssertEqual(try SceneCompiler.compile(scene).model.closureEnabled, [false])
        XCTAssertEqual(try ColoredSceneInput(newtonScene: scene).joints.filter { $0.articulation < 0 }.map(\.loopEnabled), [false])

        var replicas = try NewtonSceneConversion.description(of: scene).description.replicated(worlds: 2)
        let secondLoop = try XCTUnwrap(replicas.joints.lastIndex(where: { $0.isLoopClosure }))
        replicas.joints[secondLoop].loopEnabled = true
        replicas.joints[secondLoop].dofs[0].axis = SIMD3(1, 0, 0)
        let model = try SceneCompiler.compile(replicas).model
        XCTAssertEqual(model.closureEnabled, [false, true])
        XCTAssertEqual(simd_dot(model.closureHingeAxisA[0], model.closureHingeAxisA[1]), 0, accuracy: 1e-6)
    }

    func testColoredSceneFolderPreservesSaturatedDriveModes() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let dt: Float = 0.02
        for mode in [nil, "augmented", "rows"] as [String?] {
            let source = try scene("chain_limits_drive") { json in
                json["gravity"] = [0.0, 0.0, 0.0]
                json["fps"] = 50
                json["substeps"] = 1
                Self.edit(&json, "solver") {
                    $0["substeps"] = 1
                    $0["enable_joint_limits"] = false
                    $0["drive_mode"] = mode
                }
                Self.edit(&json, "bodies") { bodies in
                    for (key, value) in bodies {
                        if let array = value as? [Any], array.count == 4 { bodies[key] = [array[0]] }
                    }
                    bodies["count"] = 1
                    bodies["mass"] = [0.01]
                    bodies["q"] = [[0.0, 0, 0, 0, 0, 0, 1]]
                    bodies["twist"] = [[0.5, 0, 0, 0, 0, 0]]
                }
                Self.edit(&json, "joints") { joints in
                    for (key, value) in joints {
                        if let array = value as? [Any], array.count == 4 { joints[key] = [array[0]] }
                    }
                    joints["count"] = 1
                    joints["type"] = [0]
                    joints["dof_dim"] = [[1, 0]]
                    joints["X_p"] = [[0.0, 0, 0, 0, 0, 0, 1]]
                    joints["X_c"] = [[0.0, 0, 0, 0, 0, 0, 1]]
                    joints["axis"] = [[1.0, 0, 0]]
                    joints["q_start"] = [0, 1]
                    joints["qd_start"] = [0, 1]
                    joints["articulation_start"] = [0, 1]
                    joints["q"] = [0.0]
                    joints["qd"] = [0.5]
                    joints["ke"] = [1_000.0]
                    joints["kd"] = [4.0]
                    joints["damping"] = [4.0]
                    joints["effort"] = [2.0]
                    joints["target_q"] = [1.0]
                    joints["target_qd"] = [0.4]
                }
                Self.edit(&json, "worlds") {
                    $0["body"] = [-1]
                    $0["joint"] = [-1]
                }
            }
            let input = try ColoredSceneInput(newtonScene: source)
            XCTAssertEqual(input.joints[0].dofs[0].clampsExplicitDriveEffort, mode != "rows")
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            let command = try solver.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            try solver.checkCapacity()
            var q: [Float] = [0], qd: [Float] = [0]
            solver.readJointState(coordinates: &q, rates: &qd)
            let denominator: Float = mode == "rows" ? 0.01 : 0.01 + 1_000 * dt * dt + 4 * dt
            XCTAssertEqual(qd[0], 0.5 + 2 * dt / denominator, accuracy: 1e-5, mode ?? "default")
        }
    }

    func testContactMatchingAndReductionRejectIneffectiveSettingsOnBothImporters() throws {
        // Geometric contact matching is not provided: its defaults load, other values do not.
        let defaults: JSON = ["contact_matching": "disabled", "contact_matching_body_frame": false,
                              "contact_matching_pos_threshold": 0.0005, "contact_matching_normal_dot_threshold": 0.995]
        let accepted = try scene("box_drop") { $0["solver"] = defaults }
        XCTAssertNoThrow(try NewtonSceneConversion.description(of: accepted))
        XCTAssertNoThrow(try ColoredSceneInput(newtonScene: accepted))
        let cases: [(JSON, String)] = [
            (["contact_matching": "latest"], "contact_matching"),
            (["contact_matching": "sticky"], "contact_matching"),
            (["contact_matching_body_frame": true], "contact_matching_body_frame"),
            (["contact_matching_pos_threshold": 0.01], "contact_matching_pos_threshold"),
            (["contact_matching_normal_dot_threshold": 0.9], "contact_matching_normal_dot_threshold"),
            (["body_pair_reduction": false, "body_pair_cell_size": 0.5], "body_pair_cell_size"),
        ]
        for (settings, key) in cases {
            let input = try scene("box_drop") { $0["solver"] = settings }
            for lenient in [false] {
                XCTAssertThrowsError(try NewtonSceneConversion.description(of: input, lenient: lenient)) {
                    XCTAssertTrue(String(describing: $0).contains(key), "\($0)")
                }
            }
            XCTAssertThrowsError(try ColoredSceneInput(newtonScene: input)) {
                XCTAssertTrue(String(describing: $0).contains(key), "\($0)")
            }
        }
    }

    func testTorsionDeviceSelectionFailsClosedOnBothNewtonImporters() throws {
        for mode in ["colored", "serial"] {
            for enabled: Bool? in [false, nil, true] {
                let input = try scene("floating_base") { json in
                    Self.editShape(&json, 1) { $0["torsion_radius"] = 0.01 }
                    Self.edit(&json, "solver") {
                        $0["solve_mode"] = mode
                        $0["articulated_contact_response"] = "propagation"
                        $0["contact_torsion_device"] = enabled
                    }
                }
                if enabled == true {
                    XCTAssertNoThrow(try NewtonSceneConversion.description(of: input, acceptsColoredSolveMode: true))
                    XCTAssertNoThrow(try ColoredSceneInput(newtonScene: input))
                } else {
                    for lenient in [true, false] {
                        XCTAssertThrowsError(try NewtonSceneConversion.description(of: input, lenient: lenient, acceptsColoredSolveMode: true)) {
                            XCTAssertTrue(String(describing: $0).contains("contact_torsion_device"))
                        }
                    }
                    XCTAssertThrowsError(try ColoredSceneInput(newtonScene: input)) {
                        XCTAssertTrue(String(describing: $0).contains("contact_torsion_device"))
                    }
                }
            }
        }
    }

    func testNewtonLegacyMimicsReplaceJointOwnedRows() throws {
        let compiled = try compile("chain") { json in
            Self.edit(&json, "joints") {
                $0["mimic_joint"] = [-1, 0, 0, -1]
                $0["mimic_coeffs"] = [[0.0, 1.0], [0.5, 1.0], [0.5, 1.0], [0.0, 1.0]]
            }
            json["mimics"] = [
                ["follower": 1, "leader": 0, "c0": 0.25, "c1": -0.5, "enabled": true],
                ["follower": 1, "leader": 3, "c0": 0.1, "c1": 2.0, "enabled": true],
                ["follower": 2, "leader": 0, "c0": 0.25, "c1": -0.5, "enabled": false],
            ]
        }
        XCTAssertEqual(compiled.model.mimicConstraints.map(\.followerDof), [1, 1, 2])
        XCTAssertEqual(compiled.model.mimicConstraints.map(\.leaderDof), [0, 3, 0])
        XCTAssertEqual(compiled.model.mimicConstraints.map(\.scale), [-0.5, 2, -0.5])
        XCTAssertEqual(compiled.model.mimicConstraints.map(\.enabled), [true, true, false])
    }

    // MARK: Rejections

    func testRejectsUnsupportedFeatures() throws {
        let mixed = try compile("floating_base") { json in
            Self.edit(&json, "bodies") { bodies in
                let n = (bodies["mass"] as! [Double]).count
                bodies["kinematic"] = [true] + [Bool](repeating: false, count: n - 1)
            }
        }
        XCTAssertEqual(mixed.model.bodyMotionParameters.filter { $0.w != 0 }.count, 1)
        try assertRejects("box_drop", .shapeType) { json in Self.editShape(&json, 1) { $0["type"] = 6 } }
        let gaps = try compile("box_drop") { json in Self.editShape(&json, 1) { $0["gap"] = 0.005 } }
        XCTAssertTrue(gaps.model.bodyContactGaps.contains(0.005))
        try assertRejects("box_drop", .plane) { json in
            Self.editShape(&json, 0) { $0["xf"] = [0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 1.0] }
        }
        try assertRejects("box_drop", .contactMaterial) { json in Self.editShape(&json, 1) { $0["condim"] = 5 } }
        let patchRadius = try compile("box_drop") { json in
            Self.editShape(&json, 1) { $0["torsion_radius"] = 0.01 }
        }
        XCTAssertEqual(patchRadius.model.bodyTorsionRadius, [0.01])
        try assertRejects("box_drop", .collisionFilter) { json in json["filters"] = [[0, 1]] }
        try assertRejects("box_drop", .shapeOffset) { json in
            Self.editShape(&json, 1) { $0["xf"] = [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] }
        }
        try assertRejects("floating_base", .multipleShapes) { json in
            var shapes = json["shapes"] as! [JSON]
            var extra = shapes[2]
            extra["body"] = 0
            extra["sid"] = 9
            shapes.append(extra)
            json["shapes"] = shapes
        }
        try assertRejects("floating_base", .multiDofDrive) { json in Self.setArray(&json, "joints", "ke", 3, 10.0) }
        try assertRejects("floating_base", .multiDofLimit) { json in Self.setArray(&json, "joints", "upper", 3, 1.0) }
        try assertRejects("floating_base", .passiveDamping) { json in
            Self.setArray(&json, "joints", "passive_damping", 0, 1.0)
        }
        try assertRejects("chain", .mimic) { json in
            Self.edit(&json, "joints") {
                $0["mimic_joint"] = [-1, 1, -1, -1]
                $0["mimic_coeffs"] = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
            }
        }
        try assertRejects("chain", .articulationTopology) { json in
            // Body 3 becomes the child of two tree joints.
            Self.setArray(&json, "joints", "child", 2, 3)
        }
        try assertRejects("multi_world", .worlds) { json in
            Self.edit(&json, "worlds") { w in
                var b = w["body"] as! [Int]
                b[3] = -1
                w["body"] = b
            }
        }
        try assertRejects("multi_world", .worlds) { json in
            // World 2's chain splits into two world-rooted trees: worlds no longer replicate one template.
            Self.setArray(&json, "joints", "parent", 8, -1)
            Self.setArray(&json, "joints", "articulation", 8, 100)
        }
    }

    func testRejectsSolverOptions() throws {
        func rejects(_ key: String, _ value: Any, _ feature: SceneFeature = .solverOption, line: UInt = #line) throws {
            try assertRejects("box_drop", feature, line: line) { json in Self.edit(&json, "solver") { $0[key] = value }
            }
        }
        try rejects("friction_mode", "invalid_cone")
        // Options Steel does not provide accept only Newton's default.
        for (key, value) in [("row_schedule", "phased" as Any), ("row_schedule", "contact_then_internal"),
                             ("sleep_skip_constraints", false), ("velocity_drive_mode", "active"),
                             ("enable_bilateral_preelimination", true), ("bilateral_preelimination_include_mimics", false),
                             ("propagation_same_articulation_rows", true)] {
            try rejects(key, value)
            let source = try scene("box_drop") { json in Self.edit(&json, "solver") { $0[key] = value } }
            XCTAssertThrowsError(try ColoredSceneInput(newtonScene: source)) { error in
                XCTAssertTrue(String(describing: error).contains(key), "\(error)")
            }
        }
        _ = try compile("box_drop") { json in
            Self.edit(&json, "solver") {
                $0["row_schedule"] = "interleaved"
                $0["sleep_skip_constraints"] = true
                $0["velocity_drive_mode"] = "freeze"
                $0["enable_bilateral_preelimination"] = false
                $0["propagation_same_articulation_rows"] = false
            }
        }
        try rejects("contact_gap_gate", -0.1)
        try rejects("joint_limit_activation_gap", -0.1)
        try rejects("contact_warmstart_decay", -0.5)
        let warm = try compile("box_drop") { json in
            Self.edit(&json, "solver") {
                $0["contact_warmstart"] = true
                $0["contact_warmstart_decay"] = 0.25
            }
        }
        XCTAssertTrue(warm.options.contactWarmStart)
        XCTAssertEqual(warm.options.contactWarmStartDecay, 0.25)
        try assertRejects("box_drop", .solverOption) { json in
            Self.edit(&json, "solver") {
                $0["articulated_contact_response"] = "propagation"
                $0["nesterov_momentum"] = true
            }
        }
        let momentum = try compile("box_drop") { json in
            Self.edit(&json, "solver") { $0["nesterov_momentum"] = true }
        }
        XCTAssertTrue(momentum.options.nesterovMomentum)
        try rejects("friction_combine", "harmonic")
        try rejects("friction_anchor_beta", -1.0)
        try assertRejects("box_drop", .solverOption) { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "bisection"
                $0["friction_anchor_beta"] = 0.2
            }
        }
        try assertRejects("box_drop", .solverOption) { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "point"
                $0["friction_anchor_beta"] = 0.2
            }
        }
        try assertRejects("box_drop", .solverOption) { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "patch"
                $0["friction_anchor_beta"] = 0.0
            }
        }
        let explicitPoint = try compile("box_drop") { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "point"
                $0["friction_anchor_beta"] = 0.0
            }
        }
        XCTAssertEqual(explicitPoint.options.frictionModel, .point)
        let explicitPatch = try compile("box_drop") { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "patch"
                $0["friction_anchor_beta"] = 0.2
            }
        }
        XCTAssertEqual(explicitPatch.options.frictionModel, .patch)
        let legacyPoint = try compile("box_drop") { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "fixed_normal"
                $0["friction_anchor_beta"] = 0.0
            }
        }
        XCTAssertEqual(legacyPoint.options.frictionModel, .point)
        // Colored importer must enforce the same explicit-mode conflict rules.
        func coloredScene(_ mutate: (inout JSON) -> Void) throws -> ColoredSceneInput {
            try ColoredSceneInput(newtonScene: try scene("box_drop", mutate))
        }
        XCTAssertThrowsError(try coloredScene { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "point"
                $0["friction_anchor_beta"] = 0.2
            }
        })
        XCTAssertThrowsError(try coloredScene { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "patch"
                $0["friction_anchor_beta"] = 0.0
            }
        })
        XCTAssertEqual(try coloredScene { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "fixed_normal"
                $0["friction_anchor_beta"] = 0.0
            }
        }.options.frictionMode, .point)
        XCTAssertEqual(try coloredScene { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "point"
                $0["friction_anchor_beta"] = 0.0
            }
        }.options.frictionMode, .point)
        XCTAssertEqual(try coloredScene { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "patch"
                $0["friction_anchor_beta"] = 0.2
            }
        }.options.frictionMode, .patch)
        try rejects("some_future_option", 1.0)
        // Defaults and non-physical options are accepted.
        let ignored = try compile("box_drop") { json in
            Self.edit(&json, "solver") {
                $0["friction_mode"] = "fixed_normal"
                $0["deterministic"] = 1
                $0["row_watermark"] = true
            }
        }
        // row_watermark is accepted and ignored: it never switches to Newton's family budgets.
        // deterministic is accepted and ignored: every run repeats bit for bit.
        XCTAssertNil(ignored.options.constraintFamilies)
    }

    func testImportsCoupledModesAndAdhesiveShapeMaterials() throws {
        let modes: [(String, SteelFrictionModel)] = [
            ("bisection", .bisection), ("bisection_desaxce", .bisectionDeSaxce),
            ("coulomb_newton", .coulombNewton),
        ]
        for (name, mode) in modes {
            let compiled = try compile("box_drop") { json in
                Self.edit(&json, "solver") { $0["friction_mode"] = name }
                Self.editShape(&json, 0) { $0["adhesion"] = 12.5 }
                Self.editShape(&json, 1) { $0["adhesion"] = 3.0 }
            }
            XCTAssertEqual(compiled.options.frictionModel, mode)
            XCTAssertFalse(compiled.options.frictionModel.usesPersistentPatches)
            XCTAssertEqual(compiled.model.groundAdhesion, 12.5)
            XCTAssertEqual(compiled.model.bodyAdhesion, [3])
        }
    }

    /// Steel's friction options map onto SteelOptions (Documentation/Friction.md).
    func testMapsFrictionOptions() throws {
        let defaults = try compile("box_drop") { _ in }
        XCTAssertEqual(defaults.options.frictionModel, .patch)
        XCTAssertEqual(defaults.options.frictionCombine, .average)
        let c = try compile("box_drop") { json in
            Self.edit(&json, "solver") {
                $0["friction_anchor_beta"] = 0.0
                $0["friction_combine"] = "max"
                $0["restitution_combine"] = "multiply"
            }
        }
        XCTAssertEqual(c.options.frictionModel, .point)
        XCTAssertEqual(c.options.frictionCombine, .max)
        XCTAssertEqual(c.options.restitutionCombine, .multiply)
        // enable_joint_friction compiles each dof's dry friction and its load-dependent coefficient.
        let chain = try compile("chain") { json in
            Self.edit(&json, "solver") { $0["enable_joint_friction"] = true }
            Self.edit(&json, "joints") { $0["friction"] = [0.5, 0.25, 0.0, 1.0] }
        }
        XCTAssertEqual(chain.model.jointFriction, [0.5, 0.25, 0, 1])
        let ignored = try compile("chain") { json in
            Self.edit(&json, "joints") { $0["friction"] = [0.5, 0.25, 0.0, 1.0] }
        }
        XCTAssertEqual(ignored.model.jointFriction, [0, 0, 0, 0], "friction needs enable_joint_friction")
        let loaded = try compile("chain") { json in
            Self.edit(&json, "solver") { $0["enable_joint_friction"] = true }
            Self.edit(&json, "joints") {
                $0["friction"] = [0.5, 0.25, 0.0, 1.0]
                $0["friction_load_coefficient"] = [0.1, 0.0, 0.0, 0.0]
            }
        }
        XCTAssertEqual(loaded.model.jointFrictionLoadCoefficient, [0.1, 0, 0, 0])
        try assertRejects("chain", .jointFriction) { json in
            Self.edit(&json, "solver") { $0["enable_joint_friction"] = true }
            Self.edit(&json, "joints") { $0["friction"] = [-0.5, 0.25, 0.0, 1.0] }
        }
        // steel:condim gates the free-rigid coefficients: 4 torsional, 6 also rolling.
        let angular = try compile("box_drop") { json in
            Self.editShape(&json, 1) {
                $0["condim"] = 6
                $0["mu_torsional"] = 0.01
                $0["mu_rolling"] = 0.002
            }
            Self.editShape(&json, 0) {
                $0["condim"] = 4
                $0["mu_torsional"] = 0.02
                $0["mu_rolling"] = 0.5
            }
        }
        XCTAssertEqual(angular.model.bodyAngularFriction[0], SIMD2(0.01, 0.002))
        XCTAssertEqual(angular.model.groundAngularFriction, SIMD2(0.02, 0))
        let restituting = try compile("box_drop") { json in
            Self.editShape(&json, 1) { $0["restitution"] = 1.5 }
        }
        XCTAssertEqual(restituting.model.bodyRestitution[0], 1, "Steel clamps restitution to [0, 1]")
    }

    func testLenientModeListsEveryApproximation() throws {
        let c = try compile("box_drop", lenient: true) { json in
            Self.editShape(&json, 0) { $0["xf"] = [0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 1.0] }
            Self.edit(&json, "solver") { $0["friction_mode"] = "invalid_cone" }
        }
        XCTAssertEqual(Set(c.issues.map(\.feature)), [.plane, .solverOption])
        XCTAssertFalse(c.model.groundEnabled)
        XCTAssertEqual(c.model.staticShapes, [.box(F3(100, 100, 1))])
        XCTAssertEqual(c.model.staticPoses[0].position.z, -1.5, accuracy: 1e-6)
    }

    func testPrincipalAxesOfRandomTensors() throws {
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<50 {
            let axis = simd_normalize(
                SIMD3(
                    Double.random(in: -1...1, using: &rng), Double.random(in: -1...1, using: &rng),
                    Double.random(in: -1...1, using: &rng)))
            let r = simd_double3x3(simd_quatd(angle: Double.random(in: 0...3, using: &rng), axis: axis))
            let d = SIMD3(
                Double.random(in: 0.1...2, using: &rng), Double.random(in: 0.1...2, using: &rng),
                Double.random(in: 0.1...2, using: &rng))
            let t = r * simd_double3x3(diagonal: d) * r.transpose
            let rowMajor = (0..<3).flatMap { i in (0..<3).map { j in t[j][i] } }
            let c = try compile("box_drop") { json in
                Self.edit(&json, "bodies") { $0["inertia"] = [rowMajor] }
                Self.editShape(&json, 1) { s in
                    s["type"] = 3
                    s["prim"] = ["kind": 1, "r": 0.1, "h": 0.0]
                }
            }
            let q = c.principalRotation[0]
            let rp = simd_double3x3(
                simd_quatd(ix: Double(q.imag.x), iy: Double(q.imag.y), iz: Double(q.imag.z), r: Double(q.real)))
            let i = c.model.bodyInertia[0]
            let rebuilt = rp * simd_double3x3(diagonal: SIMD3(Double(i.x), Double(i.y), Double(i.z))) * rp.transpose
            for k in 0..<3 { XCTAssertLessThan(simd_length(rebuilt[k] - t[k]), 1e-6) }
        }
    }

    func testCableAttachmentsAndDefaultRestRotation() throws {
        // Minimal self-contained Newton cable scene exercising rod_anchors, rod_clamps,
        // zero-mass pinning, hidden clamp rotor visibility, and default rest rotation.
        let qRot: [Double] = [0, 0, sin(0.35), cos(0.35)]
        let qExplicitRest: [Double] = [0, 0, sin(-0.2), cos(-0.2)]
        func makeCableSceneJSON(explicitRestQ: Bool) -> JSON {
            let I: [Double] = [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4]
            let zeroI: [Double] = [0, 0, 0, 0, 0, 0, 0, 0, 0]
            var joints: JSON = [
                "count": 6,
                // 0: free root for support body 0
                // 1: free root for cable 0 (body 1)
                // 2: cable joint body 1 -> body 2 (non-identity initial q)
                // 3: free root for cable 1 (body 3, body-anchored to body 0)
                // 4: cable joint body 3 -> body 4 (body 4 has zero mass -> pinned)
                // 5: cable joint body 4 -> body 5 (clamped to world with twistSign = 0)
                "type": [4, 4, 7, 4, 7, 7],
                "parent": [-1, -1, 1, -1, 3, 4],
                "child": [0, 1, 2, 3, 4, 5],
                "X_p": Array(repeating: [0.0, 0, 0, 0, 0, 0, 1], count: 6),
                "X_c": Array(repeating: [0.0, 0, 0, 0, 0, 0, 1], count: 6),
                "axis": Array(repeating: [1.0, 0, 0], count: 27),
                "dof_dim": [[3, 3], [3, 3], [0, 3], [3, 3], [0, 3], [0, 3]],
                "q_start": [0, 7, 14, 18, 25, 29, 33],
                "qd_start": [0, 6, 12, 15, 21, 24, 27],
                "articulation": [0, 1, 1, 2, 2, 2],
                "q": [
                    0.0, 0, 1, 0, 0, 0, 1,
                    0.0, 0, 1, 0, 0, 0, 1,
                    qRot[0], qRot[1], qRot[2], qRot[3],
                    1.0, 0, 1, 0, 0, 0, 1,
                    0.0, 0, 0, 1,
                    0.0, 0, 0, 1,
                ],
                "armature": Array(repeating: 0.0, count: 27),
                "ke": Array(repeating: 0.0, count: 27),
                "kd": Array(repeating: 0.0, count: 27),
                "effort": Array(repeating: 1e6, count: 27),
                "lower": Array(repeating: -1e10, count: 27),
                "upper": Array(repeating: 1e10, count: 27),
                "vel_limit": Array(repeating: 1e6, count: 27),
                "friction": Array(repeating: 0.0, count: 27),
            ]
            if explicitRestQ {
                joints["rest_q"] = [
                    0.0, 0, 0, 0, 0, 0, 1,
                    0.0, 0, 0, 0, 0, 0, 1,
                    qExplicitRest[0], qExplicitRest[1], qExplicitRest[2], qExplicitRest[3],
                    0.0, 0, 0, 0, 0, 0, 1,
                    0.0, 0, 0, 1,
                    0.0, 0, 0, 1,
                ]
            }
            return [
                "gravity": [0.0, 0, -9.81],
                "fps": 60.0,
                "substeps": 4,
                "iterations": 8,
                "demo": "cable_attach_test",
                "bodies": [
                    "count": 6,
                    "mass": [1.0, 0.05, 0.05, 0.05, 0.0, 0.05],
                    "inertia": [I, I, I, I, zeroI, I],
                    "com": Array(repeating: [0.0, 0, 0], count: 6),
                    "q": [
                        [0.0, 0, 1, 0, 0, 0, 1],
                        [0.0, 0, 1, 0, 0, 0, 1],
                        [0.2, 0, 1, 0, 0, 0, 1],
                        [1.0, 0, 1, 0, 0, 0, 1],
                        [1.2, 0, 1, 0, 0, 0, 1],
                        [1.4, 0, 1, 0, 0, 0, 1],
                    ],
                ],
                "joints": joints,
                "shapes": [],
                "visuals": [],
                "filters": [],
                "targets": ["off": 0, "n": 0],
                "target_frames": 0,
                "driven": 0,
                "integral_count": 0,
                "cables": [["bodies": [1, 2]], ["bodies": [3, 4, 5]]],
                "rod_anchors": [
                    ["body": 1, "anchor_body": -1, "pos": [0.0, 0, 1], "quat": [0.0, 0, 0, 1], "twist_sign": 1.0],
                    ["body": 3, "anchor_body": 0, "offset": [1.0, 0, 0]],
                ],
                "rod_clamps": [
                    ["body": 2, "pos": [0.2, 0, 1], "quat": [0.0, 0, 0, 1], "twist_axis": [1.0, 0, 0], "twist_sign": -1.0, "compliance": 1e-7],
                    ["body": 5, "pos": [1.4, 0, 1], "quat": [0.0, 0, 0, 1]],
                ],
                "solver": [
                    "articulated_contact_response": "propagation",
                    "propagation_interval": 2,
                ],
            ]
        }

        // Case 1: rest_q omitted -> cable joint inherits initial rotation.
        let dataDefault = try JSONSerialization.data(withJSONObject: makeCableSceneJSON(explicitRestQ: false))
        let sceneDefault = try SteelScene.load(json: dataDefault, bin: Data(), folder: URL(fileURLWithPath: "/tmp"))
        let (desc, _) = try NewtonSceneConversion.description(of: sceneDefault, lenient: true)

        // Zero-mass cable body 4 normalized to positive mass/inertia and pinned to world.
        XCTAssertGreaterThan(desc.bodies[4].mass, 0)
        XCTAssertTrue(desc.joints.contains { $0.name == "rod_pin_4" && $0.parent == nil && $0.child == 4 && $0.kind == .fixed })
        // Body-attached anchor replaced body 3's free root with a tree fixed joint to body 0.
        XCTAssertTrue(desc.joints.contains { $0.parent == 0 && $0.child == 3 && $0.kind == .fixed && !$0.isLoopClosure })
        // World twisted anchor became a driven revolute joint with finite maxForce.
        let anchorTwist = try XCTUnwrap(desc.joints.first { $0.name == "rod_anchor_twist_1" })
        XCTAssertEqual(anchorTwist.kind, .revolute)
        XCTAssertTrue(anchorTwist.dofs.first?.drive?.maxForce?.isFinite == true)
        // World twisted clamp created a hidden rotor body + driven revolute + closure weld + recovery cap >= 40.
        let rotorIdx = try XCTUnwrap(desc.bodies.firstIndex { $0.name == "rod_clamp_rotor_2" })
        XCTAssertFalse(desc.bodies[rotorIdx].visible)
        XCTAssertTrue(desc.joints.contains { $0.name == "rod_clamp_twist_2" && $0.child == rotorIdx && $0.kind == .revolute })
        XCTAssertTrue(desc.joints.contains { $0.name == "rod_clamp_weld_2" && $0.parent == rotorIdx && $0.child == 2 && $0.isLoopClosure })
        // Untwisted world clamp became a world-anchored loop-closure fixed weld.
        XCTAssertTrue(desc.joints.contains { $0.name == "rod_clamp_5" && $0.parent == nil && $0.child == 5 && $0.isLoopClosure })
        XCTAssertGreaterThanOrEqual(desc.solver.options.closureMaxRecoveryVelocity, 40.0)
        // Cable joint 2 defaulted restPosition to initial rotation qRot.
        let cableRest = try XCTUnwrap(desc.joints[2].restPosition)
        XCTAssertEqual(cableRest.count, 4)
        for i in 0..<4 { XCTAssertEqual(cableRest[i], qRot[i], accuracy: 1e-6) }
        // Compiles cleanly with propagation_interval preserved.
        let compiled = try SceneCompiler.compile(desc, options: SceneCompileOptions(lenient: true))
        XCTAssertEqual(compiled.options.propagationInterval, 2)

        // A 1e5 kg cable body is light only when an anchor or clamp holds it: body 5 is clamped, body 3 loses its anchor.
        var heavyJSON = makeCableSceneJSON(explicitRestQ: false)
        Self.edit(&heavyJSON, "bodies") { $0["mass"] = [1.0, 0.05, 0.05, 2e5, 0.0, 2e5] }
        heavyJSON["rod_anchors"] = [["body": 1, "anchor_body": -1, "pos": [0.0, 0, 1], "quat": [0.0, 0, 0, 1]]]
        let heavy = try SteelScene.load(
            json: JSONSerialization.data(withJSONObject: heavyJSON), bin: Data(), folder: URL(fileURLWithPath: "/tmp"))
        let (heavyDesc, _) = try NewtonSceneConversion.description(of: heavy, lenient: true)
        XCTAssertEqual(heavyDesc.bodies[3].mass, 2e5)
        XCTAssertEqual(heavyDesc.bodies[3].inertia[0], 1e-4)
        XCTAssertEqual(heavyDesc.bodies[4].mass, 0.05, accuracy: 1e-9)
        XCTAssertEqual(heavyDesc.bodies[5].mass, 0.05, accuracy: 1e-9)

        // Case 2: explicit rest_q -> preserved instead of overwritten by initial rotation.
        let dataExplicit = try JSONSerialization.data(withJSONObject: makeCableSceneJSON(explicitRestQ: true))
        let sceneExplicit = try SteelScene.load(json: dataExplicit, bin: Data(), folder: URL(fileURLWithPath: "/tmp"))
        let (descExplicit, _) = try NewtonSceneConversion.description(of: sceneExplicit, lenient: true)
        let explicitRest = try XCTUnwrap(descExplicit.joints[2].restPosition)
        XCTAssertEqual(explicitRest.count, 4)
        for i in 0..<4 { XCTAssertEqual(explicitRest[i], qExplicitRest[i], accuracy: 1e-6) }
    }

    func testContactRegularizationAndSurfaceNormalVelocityRejectionConsistentAcrossModes() throws {
        // Legacy contact_regularization: 0.0 without contact_hertz loads cleanly on both Serial and Colored.
        let zeroReg = try scene("incline") { json in
            Self.edit(&json, "solver") {
                $0["contact_regularization"] = 0.0
                $0.removeValue(forKey: "contact_hertz")
            }
        }
        _ = try SceneCompiler.compile(zeroReg)
        _ = try ColoredSceneInput(newtonScene: zeroReg)

        // Nonzero contact_regularization is rejected on both Serial and Colored.
        let nonzeroReg = try scene("incline") { json in
            Self.edit(&json, "solver") { $0["contact_regularization"] = 0.01 }
        }
        XCTAssertThrowsError(try SceneCompiler.compile(nonzeroReg))
        XCTAssertThrowsError(try ColoredSceneInput(newtonScene: nonzeroReg))

        // Combining contact_regularization (even 0.0) with contact_hertz is rejected on both Serial and Colored.
        let combined = try scene("incline") { json in
            Self.edit(&json, "solver") {
                $0["contact_regularization"] = 0.0
                $0["contact_hertz"] = 30.0
            }
        }
        XCTAssertThrowsError(try SceneCompiler.compile(combined))
        XCTAssertThrowsError(try ColoredSceneInput(newtonScene: combined))

        // contact_surface_normal_velocity: true is rejected on both Serial and Colored.
        let surfVel = try scene("incline") { json in
            Self.edit(&json, "solver") { $0["contact_surface_normal_velocity"] = true }
        }
        XCTAssertThrowsError(try SceneCompiler.compile(surfVel))
        XCTAssertThrowsError(try ColoredSceneInput(newtonScene: surfVel))
    }
}

private extension simd_float3x3 {
    var quaternion: Quat { Quat(self) }
}
