// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver
import Collision

/// Loop-closure constraints: joints beyond the spanning forest become
/// bilateral rows, which is what suspension bridges, both-ends-pinned
/// ropes, and weld lattices need.
final class SteelClosureTests: XCTestCase {

    /// A rope of N ball-linked boxes pinned to the world at BOTH ends,
    /// with SLACK: the pins sit closer together than the rope is long, so
    /// a correct closure yields a deep catenary sag.
    static func pinnedRope(
        links: Int = 8, ropeLen: Float = 2.0,
        pinSpan: Float = 1.4
    ) -> PhysicsScene {
        var s = PhysicsScene(name: "pinned-rope")
        let linkLen = ropeLen / Float(links)
        let z: Float = 2.0
        var prev = -1
        for i in 0..<links {
            let x = -ropeLen / 2 + (Float(i) + 0.5) * linkLen
            let idx = s.addBody(
                size: F3(linkLen * 0.9, 0.06, 0.06),
                density: 300, friction: 0.5,
                position: F3(x, 0, z))
            s.addJoint(
                SceneJoint(
                    bodyA: prev, bodyB: idx,
                    rA: prev < 0 ? F3(-pinSpan / 2, 0, z) : F3(linkLen / 2, 0, 0),
                    rB: F3(-linkLen / 2, 0, 0)))
            prev = idx
        }
        // The closure: pin the far end of the last link to the world.
        s.addJoint(
            SceneJoint(
                bodyA: -1, bodyB: prev,
                rA: F3(pinSpan / 2, 0, z),
                rB: F3(linkLen / 2, 0, 0)))
        return s
    }

    func testCompilerSplitsForestAndClosures() throws {
        let scene = Self.pinnedRope()
        XCTAssertTrue(SteelSceneCompiler.supports(scene))
        let compiled = try SteelSceneCompiler.compilation(from: scene)
        XCTAssertEqual(compiled.closures.count, 1, "expected one closure pin")
        XCTAssertEqual(compiled.articulations.count, 1)
    }

    func testFullIterationFinishesWithClosureAfterContact() {
        let closure = SteelLoopClosure(
            bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
            lockRotation: false)
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 1))
            ],
            worlds: 1, gravity: .zero, closures: [closure])
        var options = SteelOptions()
        options.iterations = 1
        options.velocityIterations = 0
        options.closureCompliance = 0
        options.closureComplianceSoft = 0
        let solver = SteelCPUSolver(model: model, options: options)
        let state = SteelState(model: model)
        let dt: Float = 1.0 / 240.0
        solver.prepareStep(state, dt: dt)
        solver.buildRows(
            state,
            contacts: [
                SteelCPUSolver.ContactPoint(
                    world: 0, bodyA: 0, bodyB: -1,
                    pointA: F3(0, 0, 1), pointB: F3(0, 0, 1),
                    normal: F3(0, 0, 1), friction: 0, restitution: 0,
                    identity: 0)
            ], dt: dt)
        solver.computeResponses(dt: dt)

        let rows = solver.rows[0]
        XCTAssertEqual(rows.closureEnd - rows.limitEnd, 3)
        XCTAssertEqual(rows.contactEnd - rows.closureEnd, 3)
        for i in 0..<rows.count {
            rows.rhs[i] = 0
            rows.lambda[i] = 0
        }
        rows.rhs[rows.closureEnd] = -1
        solver.vOut = Array(repeating: 0, count: model.dofCount)
        solver.gsSolve(
            world: 0, iterations: 1,
            closureIterationsPerIteration: 0,
            unbiased: false, resetLambda: false, dt: dt)

        var closureSpeed: Float = 0
        for row in rows.limitEnd..<rows.closureEnd {
            var value: Float = 0
            for slot in 0..<2 {
                let width = Int(rows.blockWidth[row][slot])
                let start = Int(rows.blockStart[row][slot])
                guard width > 0 else { continue }
                let base = row * solver.rowStride + slot * solver.blockDofs
                for k in 0..<width {
                    value += rows.J[base + k] * solver.vOut[start + k]
                }
            }
            closureSpeed = max(closureSpeed, abs(value))
        }
        XCTAssertLessThan(
            closureSpeed, 1e-4,
            "the final contact row was allowed to reopen a hard closure")
    }

    func testBreakableJointStaysOutOfTreeAndFracturesOnCPUAndMetal() throws {
        var scene = PhysicsScene(name: "breakable-world-weld")
        let body = scene.addBody(
            size: F3(repeating: 0.2), density: 500, friction: 0,
            position: F3(0, 0, 1), collisionEnabled: false)
        scene.addJoint(
            SceneJoint(
                bodyA: -1, bodyB: body, rA: F3(0, 0, 1), rB: .zero,
                stiffnessLin: .infinity, stiffnessAng: .infinity,
                fracture: 0.01))
        _ = scene.addBody(
            size: F3(repeating: 0.1), density: 500, friction: 0,
            position: F3(3, 0, 1), collisionEnabled: false)

        let compiled = try SteelSceneCompiler.compile(
            from: scene, gravity: .zero)
        let model = compiled.model
        XCTAssertEqual(model.articulationCount, 2)
        XCTAssertEqual(
            model.jointType,
            [
                SteelJointType.free.rawValue,
                SteelJointType.free.rawValue,
            ])
        XCTAssertEqual(model.closureFracture, [0.01])

        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 0
        options.angularDamping = 0
        let dt: Float = 1.0 / 240.0

        let cpu = SteelCPUSolver(model: model, options: options)
        var cpuState = compiled.initialState
        cpuState.qd[3] = 4
        try cpu.stepChecked(&cpuState, dt: dt)
        XCTAssertEqual(cpu.brokenClosureCount, 1)
        cpu.resetHistory()
        XCTAssertEqual(cpu.brokenClosureCount, 0)

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(
            model: model, options: options)
        var metalState = compiled.initialState
        metalState.qd[3] = 4
        metal.upload(metalState)
        try metal.run(steps: 1, dt: dt)
        XCTAssertEqual(metal.brokenClosureCount, 1)
        metal.resetHistory()
        XCTAssertEqual(metal.brokenClosureCount, 0)
    }

    func testPinnedRopeHoldsWithBoundedEnergy() throws {
        // A frictionless ball-chain has no dissipation path, so it swings
        // forever — the physics contract is: the closure end stays pinned,
        // the rope hangs BELOW the pins (never above), state stays finite,
        // and the swing energy is bounded (no pumping).
        let scene = Self.pinnedRope()
        let model = try SteelSceneCompiler.model(from: scene, worlds: 1)
        let cpu = SteelCPUSolver(model: model)
        cpu.options.iterations = 16
        cpu.options.velocityIterations = 4
        var st = SteelState(model: model)
        var earlyPeak: Float = 0
        var latePeak: Float = 0
        var maxEndError: Float = 0
        for step in 0..<960 {
            try cpu.stepChecked(&st, dt: 1.0 / 240.0)
            var peak: Float = 0
            for d in 0..<model.dofCount { peak = max(peak, abs(st.qd[d])) }
            if step < 240 { earlyPeak = max(earlyPeak, peak) }
            if step >= 720 { latePeak = max(latePeak, peak) }
            if step >= 720 {
                cpu.qdWork = st.qd
                cpu.forwardKinematics(st)
                let end = cpu.bodyQ[model.bodyCount - 1]
                    .point(F3(2.0 / 8 / 2, 0, 0))
                maxEndError = max(
                    maxEndError,
                    simd_length(end - F3(0.7, 0, 2.0)))
            }
        }
        XCTAssertTrue(st.q.allSatisfy { $0.isFinite })
        XCTAssertLessThan(
            maxEndError, 0.1,
            "closure end detached by \(maxEndError) m")
        XCTAssertLessThan(
            latePeak, max(earlyPeak, 10),
            "swing energy grew: early \(earlyPeak) → late \(latePeak)")
        cpu.qdWork = st.qd
        cpu.forwardKinematics(st)
        let mid = cpu.bodyQ[model.bodyCount / 2].position
        XCTAssertLessThan(mid.z, 2.05, "rope rose above its pins")
    }

    func testClosuresMatchOnMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("no Metal device")
        }
        // A swinging rope is chaotic: fp summation-order differences
        // diverge exponentially, so trajectory parity only holds on short
        // horizons. Long-horizon GPU correctness is asserted via physical
        // invariants instead (closure pinned, finite, hangs below pins).
        let scene = Self.pinnedRope(links: 4, ropeLen: 1.2, pinSpan: 0.9)
        let model = try SteelSceneCompiler.model(from: scene, worlds: 1)
        var options = SteelOptions()
        options.iterations = 16
        options.velocityIterations = 4
        let cpu = SteelCPUSolver(model: model, options: options)
        var sc = SteelState(model: model)
        for _ in 0..<20 { try cpu.stepChecked(&sc, dt: 1.0 / 240.0) }
        let gpu = try SteelMetalSolver(model: model, options: options)
        var sg = SteelState(model: model)
        gpu.upload(sg)
        try gpu.run(steps: 20, dt: 1.0 / 240.0)
        gpu.download(into: &sg)
        // Measured structural agreement is ~1e-5 here; the loose tolerance
        // absorbs Lyapunov growth of fp reassociation on a chaotic rope.
        for i in 0..<sc.q.count {
            XCTAssertEqual(
                sc.q[i], sg.q[i], accuracy: 5e-3,
                "q[\(i)] cpu=\(sc.q[i]) gpu=\(sg.q[i])")
        }
        // Long horizon: invariants only.
        try gpu.run(steps: 780, dt: 1.0 / 240.0)
        gpu.download(into: &sg)
        XCTAssertTrue(sg.q.allSatisfy { $0.isFinite })
        let fk = SteelCPUSolver(model: model, options: options)
        let poses = fk.worldPoses(sg)
        let end = poses[model.bodyCount - 1].point(F3(1.2 / 4 / 2, 0, 0))
        XCTAssertLessThan(
            simd_length(end - F3(0.45, 0, 2.0)), 0.1,
            "GPU closure end detached: \(end)")
    }

    func testWorldWeldPreservesRotatedRestPoseAndOmegaParity() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("no Metal device")
        }
        var scene = PhysicsScene(name: "rotated-world-weld")
        let rest = Quat(angle: 0.7, axis: simd_normalize(F3(1, 2, 3)))
        let position = F3(0.3, -0.2, 1.4)
        let body = scene.addBody(
            size: F3(0.3, 0.2, 0.1), density: 500, friction: 0,
            position: position, rotation: rest, collisionEnabled: false)
        // The first joint becomes the tree root. The second is a weld
        // closure from the body to world and must retain the spawn rotation.
        scene.addJoint(
            SceneJoint(
                bodyA: -1, bodyB: body,
                rA: position, rB: .zero))
        scene.addJoint(
            SceneJoint(
                bodyA: -1, bodyB: body, rA: position, rB: .zero,
                stiffnessLin: .infinity, stiffnessAng: .infinity))

        let compiled = try SteelSceneCompiler.compile(
            from: scene, gravity: .zero)
        let model = compiled.model
        XCTAssertEqual(model.closureBodyA, [-1])
        XCTAssertEqual(model.closureLockRotation, [1])
        XCTAssertGreaterThan(
            abs(
                simd_dot(
                    model.closureRestRotation[0].vector, rest.vector)), 0.999_999)

        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 0
        options.closureExtraIterations = 0
        options.omega = 0.7
        options.angularDamping = 0
        let cpu = SteelCPUSolver(model: model, options: options)
        var cpuState = compiled.initialState
        cpuState.qd[2] = 2
        for _ in 0..<60 { try cpu.stepChecked(&cpuState, dt: 1.0 / 240.0) }

        let metal = try SteelMetalSolver(model: model, options: options)
        var metalState = compiled.initialState
        metalState.qd[2] = 2
        metal.upload(metalState)
        try metal.run(steps: 60, dt: 1.0 / 240.0)
        metal.download(into: &metalState)

        let cpuPose = cpu.worldPoses(cpuState)[0]
        let metalPose = cpu.worldPoses(metalState)[0]
        XCTAssertGreaterThan(
            abs(simd_dot(cpuPose.rotation.vector, rest.vector)),
            0.999)
        XCTAssertGreaterThan(
            abs(simd_dot(metalPose.rotation.vector, rest.vector)),
            0.999)
        for i in cpuState.q.indices {
            XCTAssertEqual(
                metalState.q[i], cpuState.q[i], accuracy: 2e-4,
                "q[\(i)]")
        }
        for i in cpuState.qd.indices {
            XCTAssertEqual(
                metalState.qd[i], cpuState.qd[i], accuracy: 2e-4,
                "qd[\(i)]")
        }
    }

    func testWeldedSquareLoopStaysRigid() throws {
        // Four bars welded corner-to-corner in a loop: the 4th weld is a
        // rotation-locking closure. Dropped on the ground, the square must
        // keep its shape (diagonal distance preserved).
        var s = PhysicsScene(name: "weld-loop")
        s.addBody(
            size: F3(20, 20, 2), density: 0, friction: 0.8,
            position: F3(0, 0, -1))
        let L: Float = 0.6, t: Float = 0.06
        let z: Float = 1.0
        // bars: bottom, right, top, left (centers), welded at corners.
        let b0 = s.addBody(
            size: F3(L, t, t), density: 400, friction: 0.6,
            position: F3(0, 0, z))
        let b1 = s.addBody(
            size: F3(t, L, t), density: 400, friction: 0.6,
            position: F3(L / 2, L / 2, z))
        let b2 = s.addBody(
            size: F3(L, t, t), density: 400, friction: 0.6,
            position: F3(0, L, z))
        let b3 = s.addBody(
            size: F3(t, L, t), density: 400, friction: 0.6,
            position: F3(-L / 2, L / 2, z))
        func weld(_ a: Int, _ b: Int, _ rA: F3, _ rB: F3) {
            s.joints.append(
                SceneJoint(
                    bodyA: a, bodyB: b, rA: rA, rB: rB,
                    stiffnessLin: .infinity,
                    stiffnessAng: .infinity))
        }
        weld(b0, b1, F3(L / 2, 0, 0), F3(0, -L / 2, 0))
        weld(b1, b2, F3(0, L / 2, 0), F3(L / 2, 0, 0))
        weld(b2, b3, F3(-L / 2, 0, 0), F3(0, L / 2, 0))
        weld(b3, b0, F3(0, -L / 2, 0), F3(-L / 2, 0, 0))  // closure

        XCTAssertTrue(SteelSceneCompiler.supports(s))
        let model = try SteelSceneCompiler.model(from: s, worlds: 1)
        let cpu = SteelCPUSolver(model: model)
        cpu.options.iterations = 16
        cpu.options.velocityIterations = 4
        var st = SteelState(model: model)
        for _ in 0..<720 { try cpu.stepChecked(&st, dt: 1.0 / 240.0) }
        XCTAssertTrue(st.q.allSatisfy { $0.isFinite })
        cpu.qdWork = st.qd
        cpu.forwardKinematics(st)
        // b0 and b2 centers stay a square-side apart.
        let d02 = simd_length(cpu.bodyQ[0].position - cpu.bodyQ[2].position)
        XCTAssertEqual(
            d02, L, accuracy: 0.06,
            "weld loop deformed: |b0-b2| = \(d02)")
    }

    private func breakablePair() -> PhysicsScene {
        var scene = PhysicsScene(name: "breakable weld under impact")
        let a = scene.addBody(size: F3(repeating: 0.5), density: 1, friction: 0, position: F3(-0.25, 0, 1))
        let b = scene.addBody(size: F3(repeating: 0.5), density: 1, friction: 0, position: F3(0.25, 0, 1))
        scene.addJoint(SceneJoint(bodyA: a, bodyB: b, rA: F3(0.25, 0, 0), rB: F3(-0.25, 0, 0),
                                  stiffnessLin: .infinity, stiffnessAng: .infinity, fracture: 1))
        _ = scene.addBody(size: F3(repeating: 0.4), density: 4, friction: 0, position: F3(0.25, -1, 1),
                          velocity: F3(0, 10, 0))
        return scene
    }

    func testCompilerMapsFiniteJointsAsClosures() throws {
        let scene = breakablePair()
        let finiteJoints = scene.joints.filter {
            SteelSceneCompiler.isConstraining($0) && $0.fracture.isFinite
        }.count
        XCTAssertGreaterThan(finiteJoints, 0)
        let compiled = try SteelSceneCompiler.compile(from: scene)
        XCTAssertTrue(compiled.support.supported)
        XCTAssertEqual(
            compiled.model.closureFracture.filter(\.isFinite).count,
            finiteJoints)
    }

    func testImpactBreaksClosuresOnCPUAndMetal() throws {
        let scene = breakablePair()
        let compiled = try SteelSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity),
            budget: .metal)
        let capacity = SteelCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        let producer = try RigidContactCPUProducer(scene: scene)
        var options = SteelOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let dt: Float = 1.0 / 240.0

        func contacts(
            _ state: SteelState, reader: SteelCPUSolver
        ) throws
            -> RigidContactStream
        {
            let poses = reader.bodyPoseStream(
                state,
                sceneBodyOfSteelBody:
                    compiled.bodyMap.sceneBodyOfSteelBody)
            return try producer.detect(
                poses: poses,
                capacity: capacity.maxContactPairsPerWorld * 8)
        }

        let cpu = SteelCPUSolver(
            model: compiled.model, options: options, capacity: capacity)
        var cpuState = compiled.initialState
        for _ in 0..<240 {
            try cpu.step(
                &cpuState,
                contacts: contacts(cpuState, reader: cpu), dt: dt)
        }
        XCTAssertTrue(cpuState.qd.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(
            cpu.brokenClosureCount, 0,
            "the projectile did not fracture the CPU weld")

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let reader = SteelCPUSolver(
            model: compiled.model, options: options, capacity: capacity)
        let metal = try SteelMetalSolver(
            model: compiled.model, options: options, capacity: capacity)
        var metalState = compiled.initialState
        metal.upload(metalState)
        for _ in 0..<240 {
            try metal.run(
                steps: 1, dt: dt,
                contacts: contacts(metalState, reader: reader))
            metal.download(into: &metalState)
        }
        XCTAssertTrue(metalState.qd.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(
            metal.brokenClosureCount, 0,
            "the projectile did not fracture the Metal weld")
    }

    func testRowCapacityDropsOnlyCompleteClosures() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal unavailable")
        let bodies = (0..<5).map { _ in
            SteelArticulation(
                bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)],
                joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        }
        var model = SteelModel(
            articulations: bodies, worlds: 2, gravity: .zero,
            closures: (0..<4).map {
                SteelLoopClosure(
                    bodyA: Int32($0), bodyB: Int32($0 + 1),
                    rA: .zero, rB: .zero, lockRotation: $0.isMultiple(of: 2))
            })
        model.groundEnabled = false
        for rows in [5, 11] {
            let gpu = try SteelMetalSolver(
                model: model,
                capacity: SteelCapacity(maxRowsPerWorld: rows))
            gpu.upload(SteelState(model: model))
            XCTAssertThrowsError(try gpu.run(steps: 1, dt: 1 / 240))
            for usage in gpu.rowCapacityUsage {
                XCTAssertEqual(usage.demanded, 18)
                XCTAssertEqual(usage.emitted, rows == 5 ? 3 : 9)
            }
        }
    }

    func testTiltedFourBarZeroCompliancePreservesEnergyAndRotationInvariance() throws {
        // Issue #100: freely moving parallelogram 4-bar with zero relative closure compliance
        // must preserve joint rates [7, -7, 7] rad/s across tilted hinge axes on CPU and Metal.
        let expected: [Float] = [7, -7, 7]
        let dt: Float = 1.0 / 1200.0
        for y in [Float(0), 12, 15, 19] {
            let axis = simd_normalize(F3(0, y, 15))
            func tr(_ x: Float) -> Transform {
                Transform(position: F3(x, 0, 0), rotation: Quat(real: 1, imag: .zero))
            }
            let body = SteelBody(
                mass: 0.01, inertia: F3(repeating: 0.01 * 0.05 * 0.05 / 12),
                com: .zero, shape: .none, friction: 0, restitution: 0)
            let joints: [SteelJoint] = (0..<3).map { (i: Int) -> SteelJoint in
                SteelJoint(
                    type: .revolute, parent: Int32(i - 1), child: Int32(i),
                    parentAnchor: tr(i == 0 ? 0 : 0.025),
                    childAnchor: tr(-0.025), axis: axis)
            }
            let closure = SteelLoopClosure(
                bodyA: -1, bodyB: 2, rA: F3(0.05, 0, 0), rB: F3(0.025, 0, 0),
                lockRotation: false, hingeAxes: (parent: axis, child: axis))
            let model = SteelModel(
                articulations: [SteelArticulation(bodies: [body, body, body], joints: joints)],
                worlds: 1, gravity: .zero, closures: [closure])
            var options = SteelOptions()
            options.iterations = 32
            options.closureCompliance = 0

            var initial = SteelState(model: model)
            initial.q = [-.pi / 2, .pi / 2, .pi / 2]
            initial.qd = expected

            var sCPU = initial
            let cpu = SteelCPUSolver(model: model, options: options)
            for _ in 0..<150 { try cpu.stepChecked(&sCPU, dt: dt) }
            XCTAssertTrue(sCPU.qd.allSatisfy(\.isFinite))
            for k in 0..<3 {
                XCTAssertEqual(sCPU.qd[k], expected[k], accuracy: 5e-2, "CPU y=\(y) dof=\(k)")
            }

            if MTLCreateSystemDefaultDevice() != nil {
                let gpu = try SteelMetalSolver(model: model, options: options)
                gpu.upload(initial)
                try gpu.run(steps: 150, dt: dt)
                var sGPU = initial
                gpu.download(into: &sGPU)
                XCTAssertTrue(sGPU.qd.allSatisfy(\.isFinite))
                for k in 0..<3 {
                    XCTAssertEqual(sGPU.qd[k], expected[k], accuracy: 5e-2, "Metal y=\(y) dof=\(k)")
                }
            }
        }
    }
}
