// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene
import XCTest
@testable import Solver

final class SteelColoredMassIntervalTests: XCTestCase {
    private let dt: Float = 0.02
    private let radialRate: Float = 5

    // A unit-mass slider on a hinge. Its angular inertia is exactly 2 + radius².
    private func fixture(interval: Int, obstacle: Bool = false) throws -> (ColoredSolver, SteelState) {
        let base = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let slider = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.025), friction: 0)
        let arm = SteelArticulation(bodies: [base, slider], joints: [
            SteelJoint(type: .revolute, parent: -1, child: 0),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0))
        ])
        var trees = [arm]
        if obstacle {
            let anchor = Transform(position: F3(1 + dt * radialRate + 0.03, 0.04, 0), rotation: Quat(real: 1, imag: .zero))
            trees.append(SteelArticulation(bodies: [slider], joints: [
                SteelJoint(type: .fixed, parent: -1, child: 0, parentAnchor: anchor)
            ]))
        }
        var model = SteelModel(articulations: trees, worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.q[1] = 1
        state.qd[1] = radialRate
        var options = SteelOptions()
        options.massMatrixInterval = interval
        options.frictionModel = .point
        options.velocityIterations = 0
        let input = try ColoredSceneInput(name: "Radial slider", model: model, state: state,
            options: options, frameDuration: Double(dt), substeps: 1)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let packed = try ColoredScenePacker.pack(input)
        return (try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false), state)
    }

    func testColoredConstraintMixingForLimitedSliderAndFreeBody() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        body.angularDamping = 0
        var stop = SteelJoint(type: .prismatic, parent: -1, child: 0)
        stop.limitUpper = 0
        var brake = SteelJoint(type: .prismatic, parent: -1, child: 0)
        brake.friction = 1000
        var free = body
        free.maxLinearSpeed = 1
        free.maxAngularSpeed = 1
        let pair = SteelArticulation(bodies: [body, body], joints: [
            SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0)),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(0, 1, 0))])
        let trees = [SteelArticulation(bodies: [body], joints: [stop]), SteelArticulation(bodies: [body], joints: [brake]),
                     SteelArticulation(bodies: [free], joints: [SteelJoint(type: .free, parent: -1, child: 0)]), pair]
        var model = SteelModel(articulations: trees, worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.mimicConstraints = [.init(followerDof: 9, leaderDof: 8, followerCoordinate: 10, leaderCoordinate: 9,
                                        offset: 0, scale: 1)]
        var initial = SteelState(model: model)
        initial.qd = [2, 2, 2, 0, 0, 2, 0, 0, 0, 2]
        for (cfm, sequenced): (Float, Bool) in [(0, false), (1, false), (1, true)] {
            var options = SteelOptions()
            options.cfm = cfm
            options.angularDamping = 0
            options.iterations = 1
            options.velocityIterations = 0
            let input = try ColoredSceneInput(name: "constraint mixing", model: model, state: initial, options: options,
                                             frameDuration: 0.01, substeps: 1)
            let packed = try ColoredScenePacker.pack(input, capacities: nil, sequenced: sequenced)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            try solver.advance(frames: 1, substeps: 1, dt: 0.01)
            var state = initial
            solver.download(into: &state)
            // Unit response. The position stop and brake target zero, and both free-body caps target one.
            let step = 1 / (1 + cfm)
            XCTAssertEqual(state.qd[0], 2 - 2 * step, accuracy: 1e-5)
            XCTAssertEqual(state.qd[1], 2 - 2 * step, accuracy: 1e-5)
            XCTAssertEqual(state.qd[2], 2 - step, accuracy: 1e-5)
            XCTAssertEqual(state.qd[5], 2 - step, accuracy: 1e-5)
            // The mimic links a two-kilogram parent axis to a one-kilogram child axis.
            let mimicImpulse = 2 / (1.5 + cfm)
            XCTAssertEqual(state.qd[8], 0.5 * mimicImpulse, accuracy: 1e-5)
            XCTAssertEqual(state.qd[9], 2 - mimicImpulse, accuracy: 1e-5)
        }
    }

    func testMaskedResetRefreshesTheMassFactorsOfItsPlane() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let arm = SteelArticulation(bodies: [body, body], joints: [
            SteelJoint(type: .revolute, parent: -1, child: 0),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0))
        ])
        var model = SteelModel(articulations: [arm, arm], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.q = [0, 1, 0, 1]
        state.qd = [0, radialRate, 0, radialRate]
        var options = SteelOptions()
        options.massMatrixInterval = 100
        var input = try ColoredSceneInput(name: "two radial sliders", model: model, state: state, options: options, frameDuration: Double(dt), substeps: 1)
        input.localWorldCount = 2
        input.bodies[2].world = 1
        input.bodies[3].world = 1
        let scene = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: scene, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        try solver.resetHistory(worldMask: [true, false, false])
        state.appliedTau = [3, 0, 3, 0]
        try solver.uploadControls(state)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        solver.download(into: &state)
        let newRadius = 1 + radialRate * dt
        // History is per batch plane, so both local worlds refresh their factor.
        XCTAssertEqual(state.qd[0], 3 * dt / (2 + newRadius * newRadius), accuracy: 1e-6)
        XCTAssertEqual(state.qd[2], 3 * dt / (2 + newRadius * newRadius), accuracy: 1e-6)
    }

    func testRefreshCadenceWithChangingLeverAndExternalTorque() throws {
        let (solver, initial) = try fixture(interval: 2)
        for kickAt in [1, 2] {
            try solver.upload(initial)
            try solver.advance(frames: kickAt, substeps: 1, dt: dt)
            var state = initial
            state.appliedTau[0] = 3
            try solver.uploadControls(state)
            try solver.advance(frames: 1, substeps: 1, dt: dt)
            solver.download(into: &state)
            let heldRadius = kickAt == 1 ? 1 : 1 + Float(kickAt) * dt * radialRate
            XCTAssertEqual(state.qd[0], dt * 3 / (2 + heldRadius * heldRadius), accuracy: 2e-5)
        }
    }

    func testOffCadenceContactUsesCurrentJacobianWithCachedMass() throws {
        let (solver, initial) = try fixture(interval: 8, obstacle: true)
        try solver.advance(frames: 2, substeps: 1, dt: dt)
        var state = initial
        solver.download(into: &state)
        // Unit normal (0.6, 0.8) gives J = [0.8 * current radius, 0.6].
        // The skipped factor still has the previous angular inertia, 2 + 1².
        let angularJ: Float = 0.8 * (1 + dt * radialRate)
        let impulse = (0.6 * radialRate) / (angularJ * angularJ / 3 + 0.36)
        XCTAssertEqual(state.qd[0], -impulse * angularJ / 3, accuracy: 0.002)
        XCTAssertEqual(state.qd[1], radialRate - 0.6 * impulse, accuracy: 0.002)
    }

    func testChangingInertiaRefreshesBeforeScheduledStep() throws {
        let (solver, initial) = try fixture(interval: 8)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        var change = SteelJointDOFUpdate()
        change.armature = 2
        try solver.updateJointDOF(0, change)
        var state = initial
        state.appliedTau[0] = 3
        try solver.uploadControls(state)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        solver.download(into: &state)
        let radius: Float = 1 + dt * radialRate
        XCTAssertEqual(state.qd[0], dt * 3 / (4 + radius * radius), accuracy: 2e-5)
    }

    func testUnifiedThreeLevelCadenceFreeBodyRestingAndGuardrails() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let box = SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .box(F3(repeating: 0.1)), friction: 0.5)
        var model = SteelModel(articulations: [SteelArticulation(bodies: [box], joints: [SteelJoint(type: .free, parent: -1, child: 0)])],
                               worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var initial = SteelState(model: model)
        initial.q[2] = 0.25 // drop from 0.25m onto ground (resting COM z = 0.10m)

        func runBox(collisionInterval: Int?, prepareInterval: Int) throws -> Float {
            var options = SteelOptions()
            options.prepareInterval = prepareInterval
            options.iterations = 8
            options.velocityIterations = 0
            let input = try ColoredSceneInput(name: "box drop", model: model, state: initial, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            solver.collisionInterval = collisionInterval
            XCTAssertEqual(solver.effectiveCollisionInterval, collisionInterval ?? 4)
            XCTAssertEqual(solver.effectivePrepareInterval, min(prepareInterval, solver.effectiveCollisionInterval))
            try solver.advance(frames: 45, substeps: 4, dt: 1.0 / 240.0)
            var out = initial
            solver.download(into: &out)
            XCTAssertTrue(out.q.allSatisfy { $0.isFinite })
            XCTAssertTrue(out.qd.allSatisfy { $0.isFinite })
            return out.q[2]
        }

        let zRef = try runBox(collisionInterval: 4, prepareInterval: 1)
        let zPrep2 = try runBox(collisionInterval: 4, prepareInterval: 2)
        let zPrep4 = try runBox(collisionInterval: 4, prepareInterval: 4)
        let zCol2 = try runBox(collisionInterval: 2, prepareInterval: 2)
        XCTAssertEqual(zRef, 0.1, accuracy: 0.002)
        XCTAssertEqual(zPrep2, zRef, accuracy: 0.002)
        XCTAssertEqual(zPrep4, zRef, accuracy: 0.002)
        XCTAssertEqual(zCol2, zRef, accuracy: 0.002)
    }

    func testInvalidAmortizationIntervalsThrow() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let box = SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .box(F3(repeating: 0.1)), friction: 0.5)
        var model = SteelModel(articulations: [SteelArticulation(bodies: [box], joints: [SteelJoint(type: .free, parent: -1, child: 0)])],
                               worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        let initial = SteelState(model: model)

        func assertUnsupported(_ label: String, _ block: () throws -> Void) {
            XCTAssertThrowsError(try block(), label) { error in
                guard case SteelConfigurationError.unsupported = error else {
                    XCTFail("\(label): expected SteelConfigurationError.unsupported, got \(error)")
                    return
                }
            }
        }

        // prepareInterval <= 0 or > substeps throws at ColoredSolver.init.
        for badPrep in [0, -1, 5] {
            var options = SteelOptions()
            options.prepareInterval = badPrep
            let input = try ColoredSceneInput(name: "bad prep \(badPrep)", model: model, state: initial, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            assertUnsupported("prepareInterval=\(badPrep)") {
                _ = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            }
        }

        // contactCompliance + prepareInterval > 1 throws.
        do {
            var options = SteelOptions()
            options.prepareInterval = 4
            options.contactCompliance = true
            let input = try ColoredSceneInput(name: "box compl", model: model, state: initial, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            assertUnsupported("contactCompliance") {
                _ = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            }
        }

        // finite contactGapGate + prepareInterval > 1 throws.
        do {
            var options = SteelOptions()
            options.prepareInterval = 4
            options.contactGapGate = 0.005
            let input = try ColoredSceneInput(name: "box gate", model: model, state: initial, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            assertUnsupported("finite contactGapGate") {
                _ = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            }
        }

        // NMIMIC > 0 + prepareInterval > 1 throws.
        do {
            let link = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
            let pair = SteelArticulation(bodies: [link, link], joints: [
                SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0)),
                SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(0, 1, 0)),
            ])
            var mimicModel = SteelModel(articulations: [pair], worlds: 1, gravity: .zero)
            mimicModel.groundEnabled = false
            mimicModel.mimicConstraints = [.init(followerDof: 1, leaderDof: 0, followerCoordinate: 1, leaderCoordinate: 0,
                                                 offset: 0, scale: 1)]
            let mimicState = SteelState(model: mimicModel)
            var options = SteelOptions()
            options.prepareInterval = 4
            let input = try ColoredSceneInput(name: "mimic", model: mimicModel, state: mimicState, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            assertUnsupported("NMIMIC > 0") {
                _ = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            }
        }

        // NLOOP > 0 + prepareInterval > 1 throws.
        do {
            let link = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
            let chain = SteelArticulation(bodies: [link, link], joints: [
                SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1)),
                SteelJoint(type: .revolute, parent: 0, child: 1, axis: F3(0, 0, 1)),
            ])
            var loopModel = SteelModel(
                articulations: [chain], worlds: 1, gravity: .zero,
                closures: [SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false)])
            loopModel.groundEnabled = false
            let loopState = SteelState(model: loopModel)
            var options = SteelOptions()
            options.prepareInterval = 4
            let input = try ColoredSceneInput(name: "loop", model: loopModel, state: loopState, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            XCTAssertGreaterThan(packed.constants["NLOOP"] ?? 0, 0)
            assertUnsupported("NLOOP > 0") {
                _ = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            }
        }

        // Runtime collisionInterval <= 0, > substeps, or prepareInterval > effectiveCollisionInterval throws.
        do {
            let options = SteelOptions()
            let input = try ColoredSceneInput(name: "runtime interval", model: model, state: initial, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)

            solver.collisionInterval = 0
            assertUnsupported("collisionInterval=0") {
                try solver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
            }
            solver.collisionInterval = 5
            assertUnsupported("collisionInterval=5") {
                try solver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
            }
            solver.collisionInterval = 2
            solver.prepareInterval = 4
            assertUnsupported("prepareInterval > collisionInterval") {
                try solver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
            }
            solver.collisionInterval = nil
            solver.detectsContactsEverySubstep = true
            solver.prepareInterval = 4
            assertUnsupported("prepareInterval > 1 with detectsContactsEverySubstep") {
                try solver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
            }
        }
    }

    func testFrozenPrepareJointLimitAndRowDriveNoOvershoot() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // 1 kg slider moving at 5 m/s towards an upper limit at 0.21 m.
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        var joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))
        joint.limitUpper = 0.21
        var model = SteelModel(articulations: [SteelArticulation(bodies: [body], joints: [joint])],
                               worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.q[0] = 0.0
        initial.qd[0] = 5.0

        for nPrep in [1, 2, 4] {
            var options = SteelOptions()
            options.prepareInterval = nPrep
            options.iterations = 8
            options.velocityIterations = 0
            let input = try ColoredSceneInput(name: "slider limit \(nPrep)", model: model, state: initial, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            solver.collisionInterval = 4
            XCTAssertEqual(solver.effectivePrepareInterval, nPrep)
            var maxQ: Float = -Float.infinity
            var out = initial
            for _ in 0..<10 {
                try solver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
                solver.download(into: &out)
                maxQ = max(maxQ, out.q[0])
            }
            XCTAssertLessThanOrEqual(maxQ, 0.212, "N_prep=\(nPrep) overshot limit 0.21 m (maxQ=\(maxQ))")
            XCTAssertEqual(out.q[0], 0.21, accuracy: 0.002, "N_prep=\(nPrep) did not stop cleanly at 0.21 m")
            XCTAssertEqual(out.qd[0], 0.0, accuracy: 0.05, "N_prep=\(nPrep) retained speed \(out.qd[0]) after limit")
        }

        // Row-mode drive towards target 0.20 m: frozen micro-steps must not overshoot.
        var drivenJoint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))
        drivenJoint.targetKe = 2000
        drivenJoint.targetKd = 100
        drivenJoint.effortLimit = 500
        var driveModel = SteelModel(articulations: [SteelArticulation(bodies: [body], joints: [drivenJoint])],
                                    worlds: 1, gravity: .zero)
        driveModel.groundEnabled = false
        var driveInit = SteelState(model: driveModel)
        driveInit.q[0] = 0.0
        driveInit.qd[0] = 0.0
        driveInit.targetPos[0] = 0.20

        func runRowDrive(nPrep: Int) throws -> (finalQ: Float, maxQ: Float) {
            var options = SteelOptions()
            options.prepareInterval = nPrep
            options.iterations = 8
            options.velocityIterations = 0
            let input = try ColoredSceneInput(name: "row drive \(nPrep)", model: driveModel, state: driveInit, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            solver.collisionInterval = 4
            var maxQ: Float = -Float.infinity
            var out = driveInit
            for _ in 0..<25 {
                try solver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
                solver.download(into: &out)
                maxQ = max(maxQ, out.q[0])
            }
            return (out.q[0], maxQ)
        }

        let driveRef = try runRowDrive(nPrep: 1)
        let drivePrep4 = try runRowDrive(nPrep: 4)
        XCTAssertEqual(drivePrep4.finalQ, driveRef.finalQ, accuracy: 0.003)
        XCTAssertLessThanOrEqual(drivePrep4.maxQ, driveRef.maxQ + 0.005)
    }

    func testFrozenPrepareBouncingBallNoSinking() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let radius: Float = 0.1
        var ball = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: radius), friction: 0.3)
        ball.restitution = 0.8
        let heights: [Float] = (0..<24).map { i in 0.40 + Float(i) * (0.32 / 23.0) }
        let cadences: [(nCol: Int, nPrep: Int)] = [(1, 1), (4, 1), (2, 2), (4, 2), (4, 4)]

        // Pack all 24 balls side-by-side (1 m apart along x) so every height is swept in parallel.
        let trees = heights.map { _ in
            SteelArticulation(bodies: [ball], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        }
        var model = SteelModel(articulations: trees, worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundRestitution = 0.8
        var initial = SteelState(model: model)
        for (i, h) in heights.enumerated() {
            initial.q[i * 7 + 0] = Float(i) * 1.0
            initial.q[i * 7 + 2] = h
        }
        var options = SteelOptions()
        options.iterations = 8
        options.velocityIterations = 0
        let input = try ColoredSceneInput(name: "bounce sweep 24", model: model, state: initial, options: options,
                                          frameDuration: 1.0 / 60.0, substeps: 4)
        let packed = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)

        for (nCol, nPrep) in cadences {
            solver.reset()
            solver.collisionInterval = nCol
            solver.prepareInterval = nPrep
            var minZ = [Float](repeating: .infinity, count: heights.count)
            var peakAfterBounce = [Float](repeating: 0, count: heights.count)
            var bounced = [Bool](repeating: false, count: heights.count)
            var out = initial
            for _ in 0..<50 {
                try solver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
                solver.download(into: &out)
                for i in 0..<heights.count {
                    let z = out.q[i * 7 + 2]
                    let vz = out.qd[i * 6 + 2]
                    minZ[i] = min(minZ[i], z)
                    if vz > 0.5 { bounced[i] = true }
                    if bounced[i] { peakAfterBounce[i] = max(peakAfterBounce[i], z) }
                }
            }
            var lostBounces = 0
            for (i, h) in heights.enumerated() {
                XCTAssertGreaterThanOrEqual(minZ[i], radius - 0.005,
                                            "(\(nCol),\(nPrep)) h=\(h) ball sank to minZ=\(minZ[i])")
                let dropClearance = h - radius
                let reboundClearance = peakAfterBounce[i] - radius
                if !bounced[i] || reboundClearance <= 0.30 * dropClearance {
                    lostBounces += 1
                }
            }
            XCTAssertEqual(lostBounces, 0, "(\(nCol),\(nPrep)) lost \(lostBounces)/24 bounces")
        }

        // Articulated slider-sphere bounce onto ground.
        let sliderJoint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        var sliderModel = SteelModel(articulations: [SteelArticulation(bodies: [ball], joints: [sliderJoint])],
                                     worlds: 1, gravity: F3(0, 0, -9.81))
        sliderModel.groundEnabled = true
        sliderModel.groundRestitution = 0.8
        var sliderInit = SteelState(model: sliderModel)
        sliderInit.q[0] = 0.55
        let sliderInput = try ColoredSceneInput(name: "slider bounce", model: sliderModel, state: sliderInit,
                                                options: options, frameDuration: 1.0 / 60.0, substeps: 4)
        let sliderPacked = try ColoredScenePacker.pack(sliderInput)
        let sliderSolver = try ColoredSolver(scene: sliderPacked, device: device, keepsGPUWarm: false)
        for (nCol, nPrep) in [(4, 1), (4, 2), (4, 4)] {
            sliderSolver.reset()
            sliderSolver.collisionInterval = nCol
            sliderSolver.prepareInterval = nPrep
            var peakAfterBounce: Float = 0
            var bounced = false
            var out = sliderInit
            for _ in 0..<50 {
                try sliderSolver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
                sliderSolver.download(into: &out)
                if out.qd[0] > 0.5 { bounced = true }
                if bounced { peakAfterBounce = max(peakAfterBounce, out.q[0]) }
            }
            XCTAssertTrue(bounced, "slider-sphere (\(nCol),\(nPrep)) failed to bounce")
            XCTAssertGreaterThan(peakAfterBounce - radius, 0.30 * (0.55 - radius),
                                 "slider-sphere (\(nCol),\(nPrep)) weak rebound \(peakAfterBounce)")
        }
    }

    func testFrozenPrepareArticulatedSliderSphereDropNoSinking() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let radius: Float = 0.05
        let sphere = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: radius), friction: 0.5)
        let slider = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        var model = SteelModel(articulations: [SteelArticulation(bodies: [sphere], joints: [slider])],
                               worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var initial = SteelState(model: model)
        initial.q[0] = 0.3 + radius

        func runSliderDrop(nPrep: Int) throws -> (minZ: Float, finalZ: Float) {
            var options = SteelOptions()
            options.prepareInterval = nPrep
            options.iterations = 8
            options.velocityIterations = 0
            let input = try ColoredSceneInput(name: "slider sphere \(nPrep)", model: model, state: initial, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            solver.collisionInterval = 4
            var minZ: Float = Float.infinity
            var out = initial
            for _ in 0..<45 {
                try solver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
                solver.download(into: &out)
                minZ = min(minZ, out.q[0])
            }
            return (minZ, out.q[0])
        }

        let ref = try runSliderDrop(nPrep: 1)
        let prep4 = try runSliderDrop(nPrep: 4)
        XCTAssertGreaterThanOrEqual(prep4.minZ, radius - 0.005, "N_prep=4 slider sphere sank to minZ=\(prep4.minZ)")
        XCTAssertEqual(prep4.minZ, ref.minZ, accuracy: 0.005)
        XCTAssertEqual(prep4.finalZ, radius, accuracy: 0.003)

        // Same-articulation dense contact (A_DENSE): base on a locked slider + child slider sphere
        // dropping 0.3 m onto the base so both links are dynamic links of one articulation (peakDenseRows > 0).
        let base = SteelBody(mass: 1000, inertia: F3(repeating: 100), shape: .box(F3(0.5, 0.5, 0.05)), friction: 0.5)
        var baseSlider = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        baseSlider.limitLower = 0
        baseSlider.limitUpper = 0
        let denseArt = SteelArticulation(bodies: [base, sphere], joints: [
            baseSlider,
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(0, 0, 1))
        ])
        var denseModel = SteelModel(articulations: [denseArt], worlds: 1, gravity: F3(0, 0, -9.81))
        denseModel.groundEnabled = false
        var denseInit = SteelState(model: denseModel)
        denseInit.q[0] = 0
        denseInit.q[1] = 0.05 + radius + 0.30 // 0.30 m above top of base (z = 0.05)

        func runDenseDrop(nPrep: Int) throws -> (minZ: Float, finalZ: Float, peakDenseRows: Int) {
            var options = SteelOptions()
            options.prepareInterval = nPrep
            options.iterations = 8
            options.velocityIterations = 0
            let input = try ColoredSceneInput(name: "dense slider \(nPrep)", model: denseModel, state: denseInit, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            solver.collisionInterval = 4
            var minZ: Float = Float.infinity
            var out = denseInit
            for _ in 0..<45 {
                try solver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
                solver.download(into: &out)
                minZ = min(minZ, out.q[1])
            }
            return (minZ, out.q[1], solver.statistics.peakDenseRows)
        }

        let denseRef = try runDenseDrop(nPrep: 1)
        let densePrep4 = try runDenseDrop(nPrep: 4)
        XCTAssertGreaterThan(denseRef.peakDenseRows, 0, "expected same-articulation contact to use A_DENSE")
        XCTAssertGreaterThan(densePrep4.peakDenseRows, 0, "expected same-articulation contact to use A_DENSE at N_prep=4")
        let restingZ: Float = 0.05 + radius
        XCTAssertGreaterThanOrEqual(densePrep4.minZ, restingZ - 0.005, "N_prep=4 dense slider sank to minZ=\(densePrep4.minZ)")
        XCTAssertEqual(densePrep4.minZ, denseRef.minZ, accuracy: 0.005)
        XCTAssertEqual(densePrep4.finalZ, restingZ, accuracy: 0.003)
    }

    func testFrozenPrepareDenseBounceAndDepenetrationCap() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let radius: Float = 0.1
        let baseHalfZ: Float = 0.05

        // 1. A_DENSE bounce: two links of one articulation (base on a slider, ball on a child slider).
        var bounceBase = SteelBody(mass: 1000, inertia: F3(repeating: 100), shape: .box(F3(0.5, 0.5, baseHalfZ)), friction: 0.3)
        bounceBase.restitution = 0.8
        var bounceBall = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: radius), friction: 0.3)
        bounceBall.restitution = 0.8
        var baseSlider = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        baseSlider.limitLower = 0
        baseSlider.limitUpper = 0
        let bounceArt = SteelArticulation(bodies: [bounceBase, bounceBall], joints: [
            baseSlider,
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(0, 0, 1))
        ])
        var bounceModel = SteelModel(articulations: [bounceArt], worlds: 1, gravity: F3(0, 0, -9.81))
        bounceModel.groundEnabled = false
        let contactZ = baseHalfZ + radius
        let dropClearance: Float = 0.45
        var bounceInit = SteelState(model: bounceModel)
        bounceInit.q[0] = 0
        bounceInit.q[1] = contactZ + dropClearance

        var bounceOptions = SteelOptions()
        bounceOptions.iterations = 8
        bounceOptions.velocityIterations = 0
        let bounceInput = try ColoredSceneInput(name: "dense bounce", model: bounceModel, state: bounceInit,
                                                options: bounceOptions, frameDuration: 1.0 / 60.0, substeps: 4)
        let bouncePacked = try ColoredScenePacker.pack(bounceInput)
        let bounceSolver = try ColoredSolver(scene: bouncePacked, device: device, keepsGPUWarm: false)

        for (nCol, nPrep) in [(1, 1), (4, 1), (4, 2), (4, 4)] {
            bounceSolver.collisionInterval = nCol
            bounceSolver.prepareInterval = nPrep
            try bounceSolver.upload(bounceInit)
            var peakAfterBounce: Float = 0
            var bounced = false
            var out = bounceInit
            for _ in 0..<50 {
                try bounceSolver.advance(frames: 1, substeps: 4, dt: 1.0 / 240.0)
                bounceSolver.download(into: &out)
                if out.qd[1] > 0.5 { bounced = true }
                if bounced { peakAfterBounce = max(peakAfterBounce, out.q[1]) }
            }
            XCTAssertGreaterThan(bounceSolver.statistics.peakDenseRows, 0, "A_DENSE bounce (\(nCol),\(nPrep)) must use dense rows")
            XCTAssertTrue(bounced, "A_DENSE bounce (\(nCol),\(nPrep)) failed to bounce")
            XCTAssertGreaterThan(peakAfterBounce - contactZ, 0.30 * dropClearance,
                                 "A_DENSE bounce (\(nCol),\(nPrep)) weak rebound \(peakAfterBounce - contactZ)")
        }

        // 2. A_DENSE per-body depenetration cap: ball started 20 mm inside another link of its articulation
        //    (maxDepenetrationSpeed = 0.1 m/s, zero gravity, base on a slider so peakDenseRows > 0).
        //    After 4 frames (4/60 s = 0.0667 s) at 0.1 m/s max depenetration speed, it should move ~6.7 mm
        //    and remain ~13 mm deep instead of being thrown clear.
        var capBase = SteelBody(mass: 1000, inertia: F3(repeating: 100), shape: .box(F3(0.5, 0.5, baseHalfZ)), friction: 0)
        capBase.maxDepenetrationSpeed = 0.1
        var capBall = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: radius), friction: 0)
        capBall.maxDepenetrationSpeed = 0.1
        let capArt = SteelArticulation(bodies: [capBase, capBall], joints: [
            baseSlider,
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(0, 0, 1))
        ])
        var capModel = SteelModel(articulations: [capArt], worlds: 1, gravity: .zero)
        capModel.groundEnabled = false
        var capInit = SteelState(model: capModel)
        capInit.q[0] = 0
        capInit.q[1] = contactZ - 0.020 // 20 mm penetration

        let capInput = try ColoredSceneInput(name: "dense depen cap", model: capModel, state: capInit,
                                             options: bounceOptions, frameDuration: 1.0 / 60.0, substeps: 4)
        let capPacked = try ColoredScenePacker.pack(capInput)
        let capSolver = try ColoredSolver(scene: capPacked, device: device, keepsGPUWarm: false)

        for (nCol, nPrep) in [(1, 1), (2, 2), (4, 4)] {
            capSolver.collisionInterval = nCol
            capSolver.prepareInterval = nPrep
            try capSolver.upload(capInit)
            try capSolver.advance(frames: 4, substeps: 4, dt: 1.0 / 240.0)
            var out = capInit
            capSolver.download(into: &out)
            XCTAssertGreaterThan(capSolver.statistics.peakDenseRows, 0, "A_DENSE cap (\(nCol),\(nPrep)) must use dense rows")
            let depth = contactZ - out.q[1]
            XCTAssertGreaterThan(depth, 0.010, "A_DENSE cap (\(nCol),\(nPrep)) over-depenetrated (depth=\(depth))")
            XCTAssertLessThan(depth, 0.017, "A_DENSE cap (\(nCol),\(nPrep)) barely moved (depth=\(depth))")
        }
    }

    func testSteelMetalSolverRejectsPrepareIntervalGreaterThanOne() throws {
        let box = SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .box(F3(repeating: 0.1)))
        var model = SteelModel(articulations: [SteelArticulation(bodies: [box], joints: [SteelJoint(type: .free, parent: -1, child: 0)])],
                               worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var options = SteelOptions()
        options.prepareInterval = 4
        XCTAssertThrowsError(try SteelMetalSolver(model: model, options: options)) { error in
            guard case SteelConfigurationError.unsupported = error else {
                XCTFail("expected SteelConfigurationError.unsupported, got \(error)")
                return
            }
        }
    }

    func testPrepareIntervalPatchFrictionSlopeHoldsWithoutOverPulling() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        let slopeRad = Float(20.0 * Double.pi / 180.0)
        let gravity = F3(9.81 * sin(slopeRad), 0, -9.81 * cos(slopeRad))
        let half = F3(0.1, 0.1, 0.05)
        let body = SteelBody(mass: 1.0, inertia: F3(0.004, 0.004, 0.006), shape: .box(half), friction: 0.7)
        let art = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: gravity)
        model.groundEnabled = true
        model.groundFriction = 0.7

        var initial = SteelState(model: model)
        initial.q[2] = half.z

        var options = SteelOptions()
        options.frictionModel = .patch
        options.contactWarmStart = true
        options.iterations = 12
        options.velocityIterations = 0

        let input = try ColoredSceneInput(name: "patch slope", model: model, state: initial,
                                          options: options, frameDuration: 1.0 / 60.0, substeps: 4)
        let packed = try ColoredScenePacker.pack(input)
        XCTAssertEqual(packed.constants["PATCH"], 1)
        XCTAssertEqual(packed.constants["F_ANCHOR_BETA"] ?? 0, 0.2, accuracy: 1e-6)
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)

        var xByCadence: [(Int, Int, Float)] = []
        for (nCol, nPrep) in [(4, 1), (4, 2), (4, 4)] {
            solver.collisionInterval = nCol
            solver.prepareInterval = nPrep
            try solver.upload(initial)
            try solver.advance(frames: 60, substeps: 4, dt: 1.0 / 240.0)
            var out = initial
            solver.download(into: &out)
            XCTAssertTrue(out.q.allSatisfy(\.isFinite) && out.qd.allSatisfy(\.isFinite))
            XCTAssertLessThan(abs(out.q[0]), 2e-3,
                              "patch slope (\(nCol),\(nPrep)) drifted/over-pulled: x=\(out.q[0])")
            XCTAssertLessThan(abs(out.qd[0]), 5e-3,
                              "patch slope (\(nCol),\(nPrep)) failed to hold at rest: vx=\(out.qd[0])")
            xByCadence.append((nCol, nPrep, out.q[0]))
        }
        let refX = xByCadence[0].2
        for (nCol, nPrep, x) in xByCadence.dropFirst() {
            XCTAssertEqual(x, refX, accuracy: 1e-3,
                           "patch slope (\(nCol),\(nPrep)) x=\(x) diverged from (4,1) ref=\(refX)")
        }
    }

    func testPrepareIntervalContactHertzRestingDepthMatches() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        let half = F3(0.1, 0.1, 0.1)
        let body = SteelBody(mass: 1.0, inertia: F3(repeating: 1.0 * 0.04 / 6.0), shape: .box(half))
        let art = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.6

        var initial = SteelState(model: model)
        initial.q[2] = 0.105

        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        options.contactHertz = 30.0
        options.contactDampingRatio = 1.0

        let input = try ColoredSceneInput(name: "hertz cadence", model: model, state: initial,
                                          options: options, frameDuration: 1.0 / 60.0, substeps: 4)
        let packed = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)

        func settledDepth(nCol: Int, nPrep: Int) throws -> Float {
            solver.collisionInterval = nCol
            solver.prepareInterval = nPrep
            try solver.upload(initial)
            try solver.advance(frames: 60, substeps: 4, dt: 1.0 / 240.0)
            var out = initial
            solver.download(into: &out)
            XCTAssertTrue(out.q.allSatisfy(\.isFinite) && out.qd.allSatisfy(\.isFinite))
            return half.z - out.q[2]
        }

        let depthRef = try settledDepth(nCol: 4, nPrep: 1)
        let depthFrozen = try settledDepth(nCol: 4, nPrep: 4)
        XCTAssertGreaterThan(depthRef, 100e-6, "Hertz (4,1) must produce soft settling (> 100 um)")
        XCTAssertGreaterThan(depthFrozen, 100e-6, "Hertz (4,4) must produce soft settling (> 100 um)")
        XCTAssertEqual(depthFrozen, depthRef, accuracy: 25e-6,
                       "Hertz resting depth (4,4)=\(depthFrozen) must match (4,1)=\(depthRef)")
    }

    func testEncodeStepRollbackRestoresPrepBlockCount() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        struct CallbackAbort: Error {}
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.1))
        let tree = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
        let model = SteelModel(articulations: [tree], worlds: 1)
        var initial = SteelState(model: model)
        initial.q[2] = 0.12

        var options = SteelOptions()
        options.iterations = 8
        options.prepareInterval = 2
        let dt: Float = 1.0 / 240.0
        let input = try ColoredSceneInput(
            name: "encode rollback", model: model, state: initial,
            options: options, frameDuration: Double(4 * dt), substeps: 4)
        let packed = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        solver.collisionInterval = 4
        let refSolver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        refSolver.collisionInterval = 4

        let queue = try XCTUnwrap(device.makeCommandQueue())
        let abortedCmd = try XCTUnwrap(queue.makeCommandBuffer())
        XCTAssertThrowsError(try solver.encodeStep(
            into: abortedCmd, substeps: 4, dt: dt, frameSubsteps: 4,
            afterSubstep: { _, index in
                if index == 2 { throw CallbackAbort() }
            })) { error in
            XCTAssertTrue(error is CallbackAbort)
        }
        XCTAssertEqual(solver.substepCount, 0, "aborted encodeStep must roll back substepCount")
        XCTAssertEqual(solver.prepBlockCount, 0, "aborted encodeStep must roll back prepBlockCount")

        // Subsequent valid encodeStep must match a fresh solver (history parity did not flip).
        let validCmd = try XCTUnwrap(queue.makeCommandBuffer())
        try solver.encodeStep(into: validCmd, substeps: 8, dt: dt, frameSubsteps: 4)
        validCmd.commit()
        validCmd.waitUntilCompleted()
        XCTAssertNil(validCmd.error)
        try refSolver.advance(frames: 2, substeps: 4, dt: dt)

        var out = initial, ref = initial
        solver.download(into: &out)
        refSolver.download(into: &ref)
        for i in ref.q.indices {
            XCTAssertEqual(out.q[i], ref.q[i], accuracy: 1e-6)
        }
        for i in ref.qd.indices {
            XCTAssertEqual(out.qd[i], ref.qd[i], accuracy: 1e-6)
        }
    }

    func testEncodeStepValidatesAmortizationIntervals() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.1))
        let tree = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
        let model = SteelModel(articulations: [tree], worlds: 1)
        var initial = SteelState(model: model)
        initial.q[2] = 0.2

        let dt: Float = 1.0 / 240.0
        let input = try ColoredSceneInput(
            name: "encode validate", model: model, state: initial,
            options: SteelOptions(), frameDuration: Double(4 * dt), substeps: 4)
        let packed = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        func assertUnsupported(_ label: String, _ block: () throws -> Void) {
            XCTAssertThrowsError(try block(), label) { error in
                guard case SteelConfigurationError.unsupported = error else {
                    XCTFail("\(label): expected SteelConfigurationError.unsupported, got \(error)")
                    return
                }
            }
        }

        solver.prepareInterval = 5
        assertUnsupported("prepareInterval > frameSubsteps") {
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            try solver.encodeStep(into: cmd, substeps: 4, dt: dt, frameSubsteps: 4)
        }

        solver.prepareInterval = 0
        assertUnsupported("prepareInterval <= 0") {
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            try solver.encodeStep(into: cmd, substeps: 4, dt: dt, frameSubsteps: 4)
        }

        solver.prepareInterval = 4
        solver.collisionInterval = 2
        assertUnsupported("prepareInterval > collisionInterval") {
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            try solver.encodeStep(into: cmd, substeps: 4, dt: dt, frameSubsteps: 4)
        }

        solver.prepareInterval = 2
        solver.collisionInterval = 6
        assertUnsupported("collisionInterval > frameSubsteps") {
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            try solver.encodeStep(into: cmd, substeps: 4, dt: dt, frameSubsteps: 4)
        }

        // Valid intervals with a short trailing chunk (10 = 4 + 4 + 2) must validate against
        // full frameSubsteps (4) and succeed.
        solver.collisionInterval = 4
        solver.prepareInterval = 4
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        try solver.encodeStep(into: cmd, substeps: 10, dt: dt, frameSubsteps: 4)
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertNil(cmd.error)
    }

    func testFrozenContactHertzWeightFollowsPhiSign() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        let radius: Float = 0.1
        let body = SteelBody(mass: 1.0, inertia: F3(repeating: 0.004), shape: .sphere(radius: radius), friction: 0.5)
        let art = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.5

        let dt: Float = 1.0 / 240.0
        var hertzOptions = SteelOptions()
        hertzOptions.iterations = 12
        hertzOptions.velocityIterations = 0
        hertzOptions.contactHertz = 30.0
        hertzOptions.contactDampingRatio = 1.0

        var rigidOptions = hertzOptions
        rigidOptions.contactHertz = nil

        // Case 1: Speculative contact (phi > 0 at substep 0) closes into phi <= 0 inside a frozen block.
        var closingInit = SteelState(model: model)
        closingInit.q[2] = radius + 0.002
        closingInit.qd[2] = -2.0

        func runClosing(_ options: SteelOptions, nCol: Int, nPrep: Int) throws -> SteelState {
            var opts = options
            opts.prepareInterval = nPrep
            let input = try ColoredSceneInput(
                name: "hertz closing", model: model, state: closingInit,
                options: opts, frameDuration: Double(4 * dt), substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            solver.collisionInterval = nCol
            try solver.advance(frames: 1, substeps: 4, dt: dt)
            var out = closingInit
            solver.download(into: &out)
            return out
        }

        let closingRef = try runClosing(hertzOptions, nCol: 4, nPrep: 1)
        let closingFrozen = try runClosing(hertzOptions, nCol: 4, nPrep: 4)
        let closingRigid = try runClosing(rigidOptions, nCol: 4, nPrep: 4)

        let penRef = radius - closingRef.q[2]
        let penFrozen = radius - closingFrozen.q[2]
        let penRigid = radius - closingRigid.q[2]
        XCTAssertGreaterThan(penRef, 0, "Hertz (4,1) closing contact must penetrate softly")
        XCTAssertGreaterThan(penFrozen, penRigid + 5e-4,
                             "Hertz (4,4) closing contact must use spring weight, not rigid 1.0 (frozen=\(penFrozen), rigid=\(penRigid))")
        XCTAssertEqual(penFrozen, penRef, accuracy: 5e-4,
                       "Hertz (4,4) closing penetration must match (4,1) (frozen=\(penFrozen), ref=\(penRef))")

        // Case 2: Loaded contact (phi <= 0 at substep 0) opens into phi > 0 inside a frozen block.
        var openingInit = SteelState(model: model)
        openingInit.q[2] = radius - 0.001
        openingInit.qd[2] = 2.0

        func runOpening(nCol: Int, nPrep: Int) throws -> SteelState {
            var opts = hertzOptions
            opts.prepareInterval = nPrep
            let input = try ColoredSceneInput(
                name: "hertz opening", model: model, state: openingInit,
                options: opts, frameDuration: Double(4 * dt), substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            solver.collisionInterval = nCol
            try solver.advance(frames: 1, substeps: 4, dt: dt)
            var out = openingInit
            solver.download(into: &out)
            return out
        }

        let openingRef = try runOpening(nCol: 4, nPrep: 1)
        let openingFrozen = try runOpening(nCol: 4, nPrep: 4)
        XCTAssertGreaterThan(openingFrozen.q[2], radius, "Opening contact must separate above ground")
        XCTAssertEqual(openingFrozen.q[2], openingRef.q[2], accuracy: 5e-4)
        XCTAssertEqual(openingFrozen.qd[2], openingRef.qd[2], accuracy: 5e-2)
    }

    func testMassMatrixIntervalCountsElapsedSubstepsWithPrepareInterval() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        // Unit-mass slider on a hinge: angular inertia is exactly 2 + r^2.
        let base = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let slider = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let arm = SteelArticulation(bodies: [base, slider], joints: [
            SteelJoint(type: .revolute, parent: -1, child: 0),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0)),
        ])
        var model = SteelModel(articulations: [arm], worlds: 1, gravity: .zero)
        model.groundEnabled = false

        var state = SteelState(model: model)
        state.q[1] = 1.0
        state.qd[1] = radialRate

        var options = SteelOptions()
        options.massMatrixInterval = 3
        options.prepareInterval = 2
        options.velocityIterations = 0

        // 4 substeps per frame: prepares happen at substeps 0, 2, 4, 6, 8, 10.
        // With massMatrixInterval = 3, elapsed substeps since last factor trigger
        // refactors at substeps 0, 4 (elapsed 4 >= 3), 8 (elapsed 4 >= 3) — NOT 0, 6, 12.
        let input = try ColoredSceneInput(
            name: "mass interval elapsed", model: model, state: state,
            options: options, frameDuration: Double(4 * dt), substeps: 4)
        let packed = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        solver.collisionInterval = 4

        // Frame 0 (substeps 0..3): no torque; slider moves from r=1.0 to r=1.4.
        try solver.advance(frames: 1, substeps: 4, dt: dt)
        solver.download(into: &state)
        let r4 = state.q[1]
        XCTAssertEqual(r4, 1.0 + 4 * dt * radialRate, accuracy: 1e-5)

        // Frame 1 (substeps 4..7): apply torque = 3. Substep 4 refactors at r4, substep 6 reuses I(r4).
        let torque: Float = 3.0
        state.appliedTau = [torque, 0]
        try solver.uploadControls(state)
        try solver.advance(frames: 1, substeps: 4, dt: dt)
        solver.download(into: &state)
        let qdAfterFrame1 = state.qd[0]
        let expectedI4 = 2.0 + r4 * r4
        // Note: Articulation.metal integrates over dt_block = 2*dt at substep 4 (factor at r4) and
        // substep 6 (reuse I(r4)), so total delta qd over the 4 substeps uses I(r4) for both blocks.
        // Wait: Coriolis term -2*r*rdot*omega acts on omega once omega != 0 in the second block, so
        // compare directly against the exact 2-block step using I4 (and verify it does NOT match I0=3).
        let r6 = r4 + 2 * dt * radialRate
        let omegaMid = torque * (2 * dt) / expectedI4
        let coriolis = -2 * r6 * radialRate * omegaMid
        let expectedAfterFrame1 = omegaMid + (torque + coriolis) * (2 * dt) / expectedI4
        XCTAssertEqual(qdAfterFrame1, expectedAfterFrame1, accuracy: 1e-4,
                       "Substep 4 must refactor at r4 (I=\(expectedI4)) and substep 6 must reuse I(r4)")

        // Frame 2 (substeps 8..11): substep 8 refactors at r8, substep 10 reuses I(r8).
        let r8 = state.q[1]
        XCTAssertEqual(r8, 1.0 + 8 * dt * radialRate, accuracy: 1e-4)
        let expectedI8 = 2.0 + r8 * r8
        try solver.advance(frames: 1, substeps: 4, dt: dt)
        solver.download(into: &state)
        let qdAfterFrame2 = state.qd[0]
        let coriolis8 = -2 * r8 * radialRate * qdAfterFrame1
        let omegaMid2 = qdAfterFrame1 + (torque + coriolis8) * (2 * dt) / expectedI8
        let r10 = r8 + 2 * dt * radialRate
        let coriolis10 = -2 * r10 * radialRate * omegaMid2
        let expectedAfterFrame2 = omegaMid2 + (torque + coriolis10) * (2 * dt) / expectedI8
        XCTAssertEqual(qdAfterFrame2, expectedAfterFrame2, accuracy: 2e-4,
                       "Substep 8 must refactor at r8 (I=\(expectedI8)) and substep 10 must reuse I(r8)")
    }

    func testPrepareIntervalFreeBodyExternalForceReachesGround() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        let half = F3(0.1, 0.1, 0.1)
        let body = SteelBody(mass: 1.0, inertia: F3(repeating: 1.0 * 0.04 / 6.0), shape: .box(half), friction: 0.5)
        let art = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        // Zero gravity so only the external body wrench accelerates the box into the ground.
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = true
        model.groundFriction = 0.5

        var initial = SteelState(model: model)
        initial.q[2] = half.z + 0.008 // gap = 8 mm > default contact gap
        initial.bodyWrenches = [0, 0, -200.0, 0, 0, 0]

        let dt: Float = 1.0 / 240.0
        func runBox(nCol: Int, nPrep: Int) throws -> Float {
            var options = SteelOptions()
            options.iterations = 12
            options.velocityIterations = 0
            options.prepareInterval = nPrep
            let input = try ColoredSceneInput(
                name: "free wrench reach", model: model, state: initial,
                options: options, frameDuration: Double(4 * dt), substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            solver.collisionInterval = nCol
            try solver.advance(frames: 4, substeps: 4, dt: dt)
            var out = initial
            solver.download(into: &out)
            XCTAssertTrue(out.q.allSatisfy(\.isFinite) && out.qd.allSatisfy(\.isFinite))
            return out.q[2]
        }

        let zRef = try runBox(nCol: 4, nPrep: 1)
        let zFrozen = try runBox(nCol: 4, nPrep: 4)
        XCTAssertGreaterThan(zFrozen, half.z - 5e-3,
                             "Free box pushed by external wrench at (4,4) must not tunnel through ground (z=\(zFrozen))")
        XCTAssertEqual(zFrozen, zRef, accuracy: 3e-3,
                       "Free box pushed by external wrench (4,4)=\(zFrozen) must match (4,1)=\(zRef)")
    }
}
