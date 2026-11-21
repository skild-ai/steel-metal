import Foundation
import Metal
import SteelNewtonScene
import simd
import SteelNewtonScene
import SteelCore
import SteelMetal
import SteelScene
import SteelSceneIO
import XCTest

/// The compiler's mapping (Documentation/SceneToModel.md) on the golden scenes and on edited copies
/// of them. The edits are made to `scene.json` in memory; the goldens are never modified.
final class SceneCompilerTests: XCTestCase {
    typealias JSON = [String: Any]

    /// A golden scene with `edit` applied to its scene.json.
    func scene(_ name: String, _ edit: (inout JSON) -> Void = { _ in }) throws -> SteelScene {
        let folder = goldenRoot.appendingPathComponent(name)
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
        XCTAssertThrowsError(try compile(name, edit), file: file, line: line) { error in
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

    // MARK: Goldens

    let goldens = [
        "box_drop", "incline_stick", "incline_slip", "chain", "chain_limits_drive", "floating_base",
        "multi_world", "reset_worlds",
    ]

    /// Every golden compiles, and Steel forward kinematics of the compiled initial state reproduces the
    /// scene's body poses and COM twists (scene `bodies.q`/`twist`, Newton's own FK).
    func testGoldensCompileAndReproduceInitialBodies() throws {
        for name in goldens {
            let golden = try Golden(name)
            let s = try golden.scene()
            let c = try SceneCompiler.compile(s)
            XCTAssertTrue(c.issues.isEmpty)
            let kin = SteelCPUSolver(model: c.model, options: c.options, capacity: c.capacity)
            let bodies = c.newtonBodyStates(kin.worldBodyStates(c.initialState))
            let ref = golden.trajectory()
            for b in 0..<s.bodies.count {
                let q = s.bodies.q[b]
                XCTAssertLessThan(
                    simd_length(bodies[b].position - F3(Float(q.position.x), Float(q.position.y), Float(q.position.z))),
                    2e-6, "\(name) body \(b)")
                XCTAssertLessThan(
                    rotationAngle(
                        bodies[b].rotation,
                        Quat(
                            ix: Float(q.rotation.x), iy: Float(q.rotation.y), iz: Float(q.rotation.z),
                            r: Float(q.rotation.w))), 2e-6, "\(name) body \(b)")
                XCTAssertLessThan(
                    simd_length(bodies[b].linearVelocity - ref.bodies[0][b].linearVelocity), 2e-6, "\(name) body \(b)")
                XCTAssertLessThan(
                    simd_length(bodies[b].angularVelocity - ref.bodies[0][b].angularVelocity), 2e-6, "\(name) body \(b)"
                )
            }
            XCTAssertEqual(c.newtonJointQ(c.initialState), ref.jointQ[0], "\(name) joint_q row 0")
            XCTAssertEqual(c.newtonJointQd(c.initialState), ref.jointQd[0], "\(name) joint_qd row 0")
        }
    }

    /// Every default that differs between Newton Steel and Steel is written explicitly.
    func testSolverDefaultsAreNewtons() throws {
        let c = try compile("box_drop")
        let o = c.options
        XCTAssertEqual(o.iterations, 12)
        XCTAssertEqual(o.velocityIterations, 0)
        XCTAssertEqual(o.beta, 0.2)  // Steel 0.1
        XCTAssertEqual(o.contactRegularization, 0)  // Steel 0.01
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

    func testNewtonPrereleaseSolveModeAliasesUseTheirSupportedResponse() throws {
        for (key, spelling, mode, response) in [("solve_mode", "matrix_free", SteelSolveMode.serial, SteelArticulatedContactResponse.immediate),
                                               ("solve_mode", "split", .serial, .immediate),
                                               ("articulated_contact_response", "propagation_colored", .colored, .propagation)] {
            let source = try scene("box_drop") { json in Self.edit(&json, "solver") { $0[key] = spelling } }
            let d = try NewtonSceneConversion.description(of: source, acceptsColoredSolveMode: true).description
            XCTAssertEqual(d.solver.solveMode, mode)
            XCTAssertEqual(d.solver.articulatedContactResponse, response)
            XCTAssertNoThrow(try ColoredSceneInput(newtonScene: source))
        }
    }

    func testMappedSolverOptions() throws {
        let c = try compile("box_drop") { json in
            Self.edit(&json, "solver") { s in
                s["baumgarte"] = 0.3
                s["contact_regularization"] = 0.02
                s["velocity_iterations"] = 2
                s["enable_sleeping"] = true
                s["sleep_quiet_time"] = 0.25
                s["sleep_skip_constraints"] = false
                s["joint_limit_activation_gap"] = 0.125
                s["contact_gap_gate"] = 0.002
                s["row_schedule"] = "phased"
                s["propagation_color_order"] = "rotating"
                s["fuse_joint_velocity_limits"] = false
                s["update_mass_matrix_interval"] = 4
            }
        }
        XCTAssertEqual(c.options.beta, 0.3)
        XCTAssertEqual(c.options.contactRegularization, 0.02)
        XCTAssertEqual(c.options.velocityIterations, 2)
        XCTAssertTrue(c.options.sleepEnabled)
        XCTAssertEqual(c.options.sleepSteps, 60)
        XCTAssertFalse(c.options.sleepSkipConstraints)
        XCTAssertFalse(c.options.fuseJointVelocityLimits)
        XCTAssertEqual(c.options.jointLimitActivationGap, 0.125)
        XCTAssertEqual(c.options.jointLimitActivationSpeedScale, 0)
        XCTAssertEqual(c.options.contactGapGate, 0.002)
        XCTAssertEqual(c.options.rowSchedule, .phased)
        XCTAssertEqual(c.options.propagationColorOrder, .rotating)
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
        let golden = try Golden("multi_world")
        XCTAssertEqual(c.newtonJointQ(c.initialState), golden.trajectory().jointQ[0])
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

    func testDistanceJointKeepsRadialBounds() throws {
        func distance(_ json: inout JSON, lower: Double, upper: Double) {
            Self.setArray(&json, "joints", "type", 0, 5)
            Self.setArray(&json, "joints", "lower", 0, lower)
            Self.setArray(&json, "joints", "upper", 0, upper)
        }
        let result = try compile("box_drop") { distance(&$0, lower: -1, upper: 1.2) }
        XCTAssertEqual(result.model.jointType, [SteelJointType.distance.rawValue])
        XCTAssertEqual(result.model.limitLower[0], -.infinity)
        XCTAssertEqual(result.model.limitUpper[0], 1.2, accuracy: 1e-6)
        try assertRejects("box_drop", .malformed) { distance(&$0, lower: 2, upper: 1.2) }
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

    func testImplicitColorOrderFollowsTheAuthoredSolveMode() throws {
        let cases: [(JSON, SteelPropagationColorOrder)] = [
            ([:], .native), (["solve_mode": "serial"], .native), (["solve_mode": "colored"], .contact),
            (["contact_response": "propagation_colored"], .contact), (["propagation_color_order": "contact"], .contact),
            (["solve_mode": "colored", "propagation_color_order": "rotating"], .rotating),
        ]
        for (settings, expected) in cases {
            let source = try scene("box_drop") { $0["solver"] = settings }
            let direct = try ColoredSceneInput(newtonScene: source)
            XCTAssertEqual(direct.options.propagationColorOrder, expected)
            let description = try NewtonSceneConversion.description(of: source, acceptsColoredSolveMode: true).description
            XCTAssertEqual(try SceneCompiler.coloredInput(description).options.propagationColorOrder, expected)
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

    func testColoredSameArticulationPropagationRetainsExplicitSceneOption() throws {
        let url = ColoredFixtures.scene("load_friction")
        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("scene.json"))) as! JSON
        Self.edit(&json, "solver") {
            $0["solve_mode"] = "colored"
            $0["articulated_contact_response"] = "propagation"
            $0["propagation_same_articulation_rows"] = true
        }
        let scene = try SteelScene.load(
            json: JSONSerialization.data(withJSONObject: json),
            bin: Data(contentsOf: url.appendingPathComponent("scene.bin")), folder: url)
        let direct = try ColoredSceneInput(newtonScene: scene)
        XCTAssertTrue(direct.options.propagationSameArticulationRows)
        let description = try NewtonSceneConversion.description(of: scene, acceptsColoredSolveMode: true).description
        let converted = try SceneCompiler.coloredInput(description)
        XCTAssertTrue(converted.options.propagationSameArticulationRows)
        XCTAssertNoThrow(try ColoredScenePacker.pack(direct))

        Self.edit(&json, "solver") { $0.removeValue(forKey: "articulated_contact_response") }
        let inferred = try SteelScene.load(
            json: JSONSerialization.data(withJSONObject: json),
            bin: Data(contentsOf: url.appendingPathComponent("scene.bin")), folder: url)
        XCTAssertTrue(try ColoredSceneInput(newtonScene: inferred).options.propagationSameArticulationRows)
    }

    func testBilateralProjectionPreservesNewtonArticulationWithSeveralRoots() throws {
        let compiled = try compile("chain") { json in
            Self.setArray(&json, "joints", "parent", 2, -1)
            Self.edit(&json, "joints") {
                $0["mimic_joint"] = [-1, -1, 1, -1]
                $0["mimic_coeffs"] = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
            }
            Self.edit(&json, "solver") { $0["enable_bilateral_preelimination"] = true }
        }
        XCTAssertTrue(compiled.options.enableBilateralPreelimination)
        XCTAssertEqual(compiled.model.articulationCount, 1)
        XCTAssertEqual(compiled.model.jointParent.filter { $0 == -1 }.count, 2)
        XCTAssertEqual(compiled.model.mimicConstraints.count, 1)
    }

    func testNewtonLoopToWorldReportsPreEliminationFallback() throws {
        let url = ColoredFixtures.scene("linkages")
        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("scene.json"))) as! JSON
        Self.edit(&json, "solver") { $0["enable_bilateral_preelimination"] = true }
        let scene = try SteelScene.load(
            json: JSONSerialization.data(withJSONObject: json),
            bin: Data(contentsOf: url.appendingPathComponent("scene.bin")), folder: url)
        let compiled = try SceneCompiler.compile(scene)
        XCTAssertFalse(compiled.options.enableBilateralPreelimination)
        XCTAssertEqual(compiled.issues.map(\.location), ["solver.enable_bilateral_preelimination"])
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
        try rejects("row_schedule", "joints_only")
        try rejects("propagation_color_order", "random")
        try rejects("contact_gap_gate", -0.1)
        try rejects("joint_limit_activation_gap", -0.1)
        try rejects("contact_warmstart_decay", -0.5)
        try rejects("contact_friction_position_iterations", -2)
        try assertRejects("box_drop", .solverOption) { json in
            Self.edit(&json, "solver") {
                $0["contact_warmstart"] = true
                $0["contact_friction_position_iterations"] = 0
            }
        }
        let warm = try compile("box_drop") { json in
            Self.edit(&json, "solver") {
                $0["contact_warmstart"] = true
                $0["contact_warmstart_decay"] = 0.25
                $0["contact_friction_gap_max"] = -0.002
            }
        }
        XCTAssertTrue(warm.options.contactWarmStart)
        XCTAssertEqual(warm.options.contactWarmStartDecay, 0.25)
        XCTAssertEqual(warm.options.contactFrictionGapMax, -0.002)
        try rejects("propagation_same_articulation_rows", true)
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
        try rejects("contact_friction_scale", -0.5)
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
        XCTAssertNil(ignored.options.constraintFamilies)
    }

    func testImportsCoupledModesAndAdhesiveShapeMaterials() throws {
        let modes: [(String, SteelFrictionModel)] = [
            ("bisection", .newtonBisection), ("bisection_desaxce", .newtonBisectionDeSaxce),
            ("coulomb_newton", .newtonCoulombNewton),
        ]
        for (name, mode) in modes {
            let compiled = try compile("box_drop") { json in
                Self.edit(&json, "solver") { $0["friction_mode"] = name }
                Self.editShape(&json, 0) { $0["adhesion"] = 12.5 }
                Self.editShape(&json, 1) { $0["adhesion"] = 3.0 }
            }
            XCTAssertEqual(compiled.options.frictionModel, mode)
            XCTAssertEqual(compiled.options.frictionAnchorBeta, 0)
            XCTAssertEqual(compiled.model.groundAdhesion, 12.5)
            XCTAssertEqual(compiled.model.bodyAdhesion, [3])
        }
    }

    /// Steel's friction options map onto SteelOptions (Documentation/Friction.md).
    func testMapsFrictionOptions() throws {
        let defaults = try compile("box_drop") { _ in }
        XCTAssertEqual(defaults.options.frictionModel, .newtonFixedNormal)
        XCTAssertEqual(defaults.options.frictionAnchorBeta, 0.2)
        XCTAssertEqual(defaults.options.frictionCombine, .average)
        let c = try compile("box_drop") { json in
            Self.edit(&json, "solver") {
                $0["friction_anchor_beta"] = 0.0
                $0["friction_combine"] = "max"
                $0["restitution_combine"] = "multiply"
                $0["contact_friction_scale"] = 0.5
            }
        }
        XCTAssertEqual(c.options.frictionAnchorBeta, 0)
        XCTAssertEqual(c.options.frictionCombine, .max)
        XCTAssertEqual(c.options.restitutionCombine, .multiply)
        // box_drop's shapes have mu 0.5; the scale halves both.
        XCTAssertEqual(c.model.bodyFriction[0], 0.25, accuracy: 1e-7)
        XCTAssertEqual(c.model.groundFriction, 0.25, accuracy: 1e-7)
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
            Self.edit(&json, "solver") { $0["free_rigid_rolling_friction"] = 0.003 }
        }
        XCTAssertEqual(angular.model.bodyAngularFriction[0], SIMD2(0.01, 0.002))
        XCTAssertEqual(angular.model.groundAngularFriction, SIMD2(0.02, 0))
        XCTAssertEqual(angular.options.freeRigidRollingFriction, 0.003)
        XCTAssertNil(angular.options.freeRigidTorsionalFriction)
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
}

private extension simd_float3x3 {
    var quaternion: Quat { Quat(self) }
}
