// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import XCTest
import Scene
@testable import Solver

final class SteelContactTreeTests: XCTestCase {
    private func model(
        count: Int, worlds: Int = 1, offset: Float = 0.03,
        scale: Float = 1, payload: Float = 50
    ) -> SteelModel {
        var parts = [SteelArticulation]()
        for i in 0..<count {
            let mass: Float = i == count - 1 ? payload : 1
            let x: Float = i == count - 1 ? offset * scale : 0
            let z = (0.1 + Float(i) * 0.2) * scale
            parts.append(SteelSystemTests.freeBox(half: F3(repeating: 0.1 * scale), mass: mass, at: F3(x, 0, z)))
        }
        return SteelModel(articulations: parts, worlds: worlds)
    }
    private var options: SteelOptions {
        var o = SteelOptions()
        // steel-metal's patch wrench, friction law (not Newton's defaults)
        o.patchWrenchContacts = true
        o.frictionModel = .steelMetal
        o.contactRegularization = 0
        o.angularDamping = 0
        o.iterations = 12
        o.velocityIterations = 1
        return o
    }

    func testMixedBatchesHoldReleaseAndSlideIndependently() throws {
        let dt: Float = 1 / 240, duration: Float = 0.25
        for (count, worlds) in [(2, 33), (20, 3)] {
            let model = model(count: count, worlds: worlds, offset: 0)
            let capacity = SteelCapacity(maxRowsPerWorld: count * 32)
            let gpu = try SteelMetalSolver(model: model, options: options, capacity: capacity)
            // Row capacity is sized for one substep's speculative margin.
            gpu.contactCadence = .everySubstep
            XCTAssertNotNil(gpu.contactTrees)
            var state = SteelState(model: model)
            gpu.upload(state)
            try gpu.run(steps: 24, dt: dt)
            gpu.download(into: &state)
            let initial = state.q, initialVelocity = state.qd
            for world in 0..<worlds {
                if world % 3 == 1 { state.appliedTau[(world * count + count - 1) * 6 + 2] = 50 * 20 }
                if world % 3 == 2 {
                    for body in 0..<count {
                        state.appliedTau[(world * count + body) * 6] = (body == count - 1 ? 50 : 1) * 10
                    }
                }
            }
            gpu.uploadControls(state)
            try gpu.run(steps: 60, dt: dt)
            gpu.download(into: &state)
            for world in 0..<worlds {
                let top = world * count + count - 1, q = top * 7, d = top * 6
                XCTAssertTrue(state.q[(world * count * 7)..<((world + 1) * count * 7)].allSatisfy(\.isFinite))
                if world % 3 == 0 {
                    XCTAssertEqual(state.q[q + 2], initial[q + 2], accuracy: 0.001)
                    XCTAssertEqual(state.q[q], initial[q], accuracy: 0.001)
                } else if world % 3 == 1 {
                    // The top body must leave its support and obey the
                    // independent constant-force velocity solution.
                    // Position retains the engine's semi-implicit Euler
                    // quadrature: its known O(h) error is an integration
                    // limitation, separate from a stale contact impulse.
                    let a: Float = 20 - 9.81
                    XCTAssertEqual(
                        state.q[q + 2] - initial[q + 2],
                        initialVelocity[d + 2] * duration + 0.5 * a * duration * (duration + dt), accuracy: 0.001)
                    XCTAssertEqual(state.qd[d + 2], a * duration, accuracy: 0.001)
                } else {
                    XCTAssertGreaterThan(state.q[q] - initial[q], 0.05)
                }
            }
            // Remove the lift and let the heavy payload land again. The
            // lower support must survive both loss and return of load;
            // checking the airborne payload alone would miss that failure.
            for world in 0..<worlds where world % 3 == 1 {
                state.appliedTau[(world * count + count - 1) * 6 + 2] = 0
            }
            gpu.uploadControls(state)
            for _ in 0..<60 {
                try gpu.run(steps: 4, dt: dt)
                gpu.download(into: &state)
                for world in 0..<worlds where world % 3 == 1 {
                    for body in 0..<count - 1 {
                        let q = (world * count + body) * 7
                        XCTAssertEqual(
                            state.q[q + 2], initial[q + 2], accuracy: 0.005, "support through unloading/reloading")
                    }
                }
            }
            for world in 0..<worlds where world % 3 == 1 {
                let top = world * count + count - 1
                XCTAssertEqual(
                    state.q[top * 7 + 2], initial[top * 7 + 2], accuracy: 0.005, "payload lands and stays supported")
                XCTAssertLessThan(abs(state.qd[top * 6 + 2]), 0.02)
            }
        }
    }

    func testDirectPathRejectsInfeasibleWrenchesAndAuthoredSoftness() throws {
        for behavior in ["rest", "release", "closingEdge", "slide", "tip", "combined", "soft"] {
            let parts = [
                SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1)),
                SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(10, 0, 10)),
            ]
            let model = SteelModel(articulations: parts, worlds: 1)
            var o = options
            if behavior == "soft" { o.contactRegularization = 0.0125 }
            var state = SteelState(model: model)
            if behavior == "release" { state.qd[2] = 1 }
            // The center opens, but one edge is still approaching the plane.
            // A zero normal reaction is invalid for that witness.
            if behavior == "closingEdge" {
                state.qd[2] = 1
                state.qd[3] = 20
            }
            if behavior == "slide" { state.qd[0] = 1 }
            if behavior == "tip" { state.appliedTau[4] = 2 }
            if behavior == "combined" {
                // Individually admissible sliding/spin impulses cannot each
                // spend the same Coulomb pressure budget independently.
                state.appliedTau[0] = 0.55 * 9.81
                state.appliedTau[5] = 0.075 * 9.81
            }
            let dt: Float = 1 / 240
            let cpu = SteelCPUSolver(model: model, options: o)
            cpu.prepareStep(state, dt: dt)
            cpu.buildRows(state, contacts: cpu.collide(state, dt: dt), dt: dt)
            cpu.computeResponses(dt: dt)
            cpu.computeRhs(dt: dt)
            cpu.vOut = cpu.vHat
            XCTAssertEqual(
                !cpu.solveContactTrees(world: 0, unbiased: false, dt: dt).isEmpty,
                (behavior == "rest" || behavior == "release"), behavior)
            let gpu = try SteelMetalSolver(model: model, options: o)
            gpu.upload(state)
            try gpu.run(steps: 1, dt: dt)
            let count = gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self).pointee
            let selected = gpu.bTreeRows.contents().assumingMemoryBound(to: UInt32.self)
            if behavior == "release" {
                let lambda = gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)
                for row in 0..<Int(count) { XCTAssertEqual(lambda[row], 0, accuracy: 1e-6) }
            }
            XCTAssertEqual(
                (0..<Int(count)).contains { selected[$0] != 0 }, (behavior == "rest" || behavior == "release"), behavior
            )
        }
    }

    func testNativeOffsetLoadsAcrossLengthScales() throws {
        for scale: Float in [0.01, 1, 10] {
            let model = model(count: 5, scale: scale, payload: 1000)
            let capacity = SteelCapacity(maxRowsPerWorld: 512)
            let dt: Float = 1 / 240
            for backend in ["cpu", "serial"] {
                var state = SteelState(model: model)
                let cpu = SteelCPUSolver(model: model, options: options, capacity: capacity)
                let gpu =
                    backend == "cpu" ? nil : try SteelMetalSolver(model: model, options: options, capacity: capacity)
                gpu?.upload(state)
                for _ in 0..<120 {
                    if let gpu {
                        try gpu.run(steps: 1, dt: dt)
                        gpu.download(into: &state)
                    } else {
                        try cpu.stepChecked(&state, dt: dt)
                    }
                }
                for i in 0..<5 {
                    XCTAssertEqual(
                        state.q[i * 7 + 2], model.initialQ[i * 7 + 2], accuracy: max(2e-6, scale * 0.0002),
                        "\(backend) scale \(scale)")
                    XCTAssertEqual(
                        state.q[i * 7], model.initialQ[i * 7], accuracy: max(2e-6, scale * 0.0002),
                        "\(backend) scale \(scale)")
                }
            }
        }
    }

    func testNearButInactiveCandidatesDoNotDisableSupport() throws {
        let model = model(count: 5, scale: 0.01, payload: 1000)
        let cpu = SteelCPUSolver(model: model, options: options, capacity: SteelCapacity(maxRowsPerWorld: 512))
        let state = SteelState(model: model), dt: Float = 1 / 240
        cpu.prepareStep(state, dt: dt)
        cpu.buildRows(state, contacts: cpu.collide(state, dt: dt), dt: dt)
        cpu.computeResponses(dt: dt)
        cpu.computeRhs(dt: dt)
        cpu.vOut = cpu.vHat
        let r = cpu.rows[0]
        var separated = 0
        for i in 0..<r.count where r.type[i] == .contact {
            var speed = r.rhs[i]
            for side in 0..<2 {
                for d in 0..<Int(r.blockWidth[i][side]) {
                    speed +=
                        r.J[i * cpu.rowStride + side * cpu.blockDofs + d] * cpu.vHat[Int(r.blockStart[i][side]) + d]
                }
            }
            if r.phi[i] > 1e-6 && speed > 0 { separated += 1 }
        }
        XCTAssertGreaterThan(separated, 0)
        XCTAssertFalse(cpu.solveContactTrees(world: 0, unbiased: false, dt: dt).isEmpty)
    }

    func testUnequalArticulationWindowsRetainTheOrdinarySolver() throws {
        var fixed = SteelSystemTests.worldFixedBox()
        fixed.joints[0].parentAnchor.position.x = 10
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1)),
                SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.3)), fixed,
            ], worlds: 2)
        // Move the zero-DOF articulation to the second world. The DOF windows
        // remain equal and contiguous; the articulation windows no longer do.
        model.articulationWorld[2] = 1
        model.bodyWorld[2] = 1
        XCTAssertFalse(steelSupportsContactTreeLayout(model))
        let cpu = SteelCPUSolver(model: model, options: options)
        XCTAssertFalse(cpu.contactTreeLayoutSupported)
        let gpu = try SteelMetalSolver(model: model, options: options)
        XCTAssertNil(gpu.contactTrees)
        var state = SteelState(model: model)
        gpu.upload(state)
        try gpu.run(steps: 1, dt: 1 / 240)
        gpu.download(into: &state)
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
        for d in 0..<12 { XCTAssertEqual(state.qd[d], state.qd[12 + d], accuracy: 1e-5) }
    }

    func testLongNativeOffsetSupport() throws {
        guard ProcessInfo.processInfo.environment["STEEL_TREE_LONG"] == "1" else {
            throw XCTSkip("ten-second native support qualification")
        }
        for count in [20, 40] {
            for rate: Float in [120, 240] {
                for backend in ["cpu", "serial"] {
                    let model = model(count: count), dt = 1 / rate
                    let capacity = SteelCapacity(maxRowsPerWorld: count * 32)
                    var state = SteelState(model: model)
                    let cpu = SteelCPUSolver(model: model, options: options, capacity: capacity)
                    let gpu =
                        backend == "cpu"
                        ? nil : try SteelMetalSolver(model: model, options: options, capacity: capacity)
                    gpu?.upload(state)
                    var loss: Float = 0, drift: Float = 0, tilt: Float = 0, lateSpeed: Float = 0
                    // Sample at 60 Hz; the existing five-body qualification matrix
                    // separately checks every substep with fresh external contacts.
                    let chunk = Int(rate / 60)
                    for sample in 0..<600 {
                        if let gpu {
                            try gpu.run(steps: chunk, dt: dt)
                            gpu.download(into: &state)
                        } else {
                            for _ in 0..<chunk { try cpu.stepChecked(&state, dt: dt) }
                        }
                        for i in 0..<count {
                            loss = max(loss, model.initialQ[i * 7 + 2] - state.q[i * 7 + 2])
                            drift = max(
                                drift,
                                length(
                                    SIMD2(
                                        state.q[i * 7] - model.initialQ[i * 7],
                                        state.q[i * 7 + 1] - model.initialQ[i * 7 + 1])))
                            let q = Quat(
                                ix: state.q[i * 7 + 3], iy: state.q[i * 7 + 4], iz: state.q[i * 7 + 5],
                                r: state.q[i * 7 + 6])
                            tilt = max(tilt, length(q.act(F3(0, 0, 1)) - F3(0, 0, 1)))
                            if sample >= 60 {
                                lateSpeed = max(
                                    lateSpeed, length(F3(state.qd[i * 6], state.qd[i * 6 + 1], state.qd[i * 6 + 2])))
                            }
                        }
                    }
                    print(
                        "TREE_NATIVE \(backend) count=\(count) rate=\(rate) loss=\(loss) drift=\(drift) tilt=\(tilt) lateSpeed=\(lateSpeed)"
                    )
                    XCTAssertLessThan(loss, 0.005)
                    XCTAssertLessThan(drift, 0.01)
                    XCTAssertLessThan(tilt, 0.02)
                    XCTAssertLessThan(lateSpeed, 0.02)
                }
            }
        }
    }

    func testBranchesFramesWeldsAndTopologyRejection() throws {
        for mode in ["branch", "weld", "frame", "cycle", "floating"] {
            var parts: [SteelArticulation] = []
            if mode == "branch" {
                parts.append(SteelSystemTests.freeBox(half: F3(0.25, 0.1, 0.1), mass: 1, at: F3(0, 0, 0.1)))
                for x: Float in [-0.13, 0.13] {
                    parts.append(SteelSystemTests.freeBox(half: F3(0.08, 0.1, 0.1), mass: 50, at: F3(x, 0, 0.3)))
                }
            } else if mode == "cycle" {
                for x: Float in [-0.13, 0.13] {
                    parts.append(SteelSystemTests.freeBox(half: F3(0.08, 0.1, 0.1), mass: 1, at: F3(x, 0, 0.1)))
                }
                parts.append(SteelSystemTests.freeBox(half: F3(0.25, 0.1, 0.1), mass: 1, at: F3(0, 0, 0.3)))
            } else {
                var base = SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
                if mode == "weld" {
                    let payload = SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 50, at: .zero)
                    base.bodies.append(payload.bodies[0])
                    base.joints.append(
                        SteelJoint(
                            type: .fixed, parent: 0, child: 1,
                            parentAnchor: Transform(position: F3(0.03, 0, 0.2), rotation: Quat(real: 1, imag: .zero))))
                }
                if mode == "frame" { base.joints[0].parentAnchor.rotation = Quat(angle: .pi / 2, axis: F3(0, 0, 1)) }
                parts.append(base)
                if mode == "floating" {
                    parts.append(SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.3)))
                }
            }
            parts.append(SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(20, 0, 10)))
            var model = SteelModel(articulations: parts, worlds: 1)
            model.groundEnabled = mode != "floating"
            if mode == "weld" { model.collisionExcluded.insert(1) }
            var options = SteelOptions()
            // steel-metal's patch wrench, friction law (not Newton's defaults)
            options.patchWrenchContacts = true
            options.frictionModel = .steelMetal
            options.contactRegularization = 0
            options.angularDamping = 0
            let cpu = SteelCPUSolver(model: model, options: options)
            let state = SteelState(model: model), dt: Float = 1 / 240
            cpu.prepareStep(state, dt: dt)
            let contacts = cpu.collide(state, dt: dt).map { input -> SteelCPUSolver.ContactPoint in
                var c = input
                let center = (c.pointA + c.pointB) * 0.5
                c.pointA = center
                c.pointB = center
                return c
            }
            cpu.buildRows(state, contacts: contacts, dt: dt)
            cpu.computeResponses(dt: dt)
            cpu.computeRhs(dt: dt)
            cpu.vOut = cpu.vHat
            let selected = cpu.solveContactTrees(world: 0, unbiased: false, dt: dt)
            let eligible = mode != "cycle" && mode != "floating"
            XCTAssertEqual(!selected.isEmpty, eligible, mode)
            for row in selected {
                for side in 0..<2 {
                    let start = Int(cpu.rows[0].blockStart[row][side])
                    for d in 0..<Int(cpu.rows[0].blockWidth[row][side]) {
                        XCTAssertEqual(cpu.vOut[start + d], 0, accuracy: 2e-4, mode)
                    }
                }
            }
            let gpu = try SteelMetalSolver(model: model, options: options)
            gpu.upload(state)
            try gpu.run(steps: 1, dt: dt)
            let count = Int(gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self).pointee)
            let mask = gpu.bTreeRows.contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertEqual((0..<count).contains { mask[$0] != 0 }, eligible)
        }
    }

    func testIndependentComponentSurvivesSlidingAndArticulatedNeighbors() throws {
        var parts = [
            SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 50, at: F3(0, 0, 0.1)),
            SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(2, 0, 0.1)),
        ]
        var rotor = SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(4, 0, 0.1))
        rotor.joints[0].type = .revolute
        parts.append(rotor)
        for x: Float in [10, 12] {
            var fixed = SteelSystemTests.worldFixedBox()
            fixed.joints[0].parentAnchor.position.x = x
            parts.append(fixed)
        }
        let model = SteelModel(articulations: parts, worlds: 1)
        var options = SteelOptions()
        // steel-metal's patch wrench, friction law (not Newton's defaults)
        options.patchWrenchContacts = true
        options.frictionModel = .steelMetal
        options.contactRegularization = 0
        options.angularDamping = 0
        let cpu = SteelCPUSolver(model: model, options: options)
        var state = SteelState(model: model)
        state.qd[6] = 1
        state.qd[12] = 0.1
        let dt: Float = 1 / 240
        cpu.prepareStep(state, dt: dt)
        cpu.buildRows(state, contacts: cpu.collide(state, dt: dt), dt: dt)
        cpu.computeResponses(dt: dt)
        cpu.computeRhs(dt: dt)
        cpu.vOut = cpu.vHat
        let selected = cpu.solveContactTrees(world: 0, unbiased: false, dt: dt)
        XCTAssertEqual(selected.count, 6)
        for row in selected {
            for side in 0..<2 where cpu.rows[0].blockWidth[row][side] > 0 {
                XCTAssertEqual(cpu.rows[0].blockStart[row][side], 0)
            }
        }
        for d in 6..<model.dofCount { XCTAssertEqual(cpu.vOut[d], cpu.vHat[d]) }
    }

    func testDirectTreeLoadEquations() throws {
        for count in [5, 20, 40] {
            for payload: Float in [1, 50, 1000] {
                for offset: Float in [0, 0.03] {
                    var bodies: [SteelArticulation] = []
                    for i in 0..<count {
                        let mass: Float = i == count - 1 ? payload : 1
                        let x: Float = i == count - 1 ? offset : 0
                        let z: Float = 0.1 + Float(i) * 0.2
                        bodies.append(SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: mass, at: F3(x, 0, z)))
                    }
                    let model = SteelModel(articulations: bodies, worlds: 1)
                    var options = SteelOptions()
                    // steel-metal's patch wrench, friction law (not Newton's defaults)
                    options.patchWrenchContacts = true
                    options.frictionModel = .steelMetal
                    options.contactRegularization = 0
                    options.angularDamping = 0
                    let cpu = SteelCPUSolver(
                        model: model, options: options, capacity: SteelCapacity(maxRowsPerWorld: count * 32))
                    let state = SteelState(model: model), dt: Float = 1 / 240
                    cpu.prepareStep(state, dt: dt)
                    // The independent equilibrium below assumes zero gap. Native
                    // Float coordinates at 8 m have tiny signed gaps and therefore a
                    // nonzero authored recovery target; cover those in the live test.
                    let contacts = cpu.collide(state, dt: dt).map { input -> SteelCPUSolver.ContactPoint in
                        var contact = input
                        let center = (contact.pointA + contact.pointB) * 0.5
                        contact.pointA = center
                        contact.pointB = center
                        return contact
                    }
                    cpu.buildRows(state, contacts: contacts, dt: dt)
                    cpu.computeResponses(dt: dt)
                    cpu.computeRhs(dt: dt)
                    cpu.vOut = cpu.vHat
                    XCTAssertFalse(cpu.solveContactTrees(world: 0, unbiased: false, dt: dt).isEmpty)
                    let peak = cpu.vOut.map(abs).max()!
                    XCTAssertLessThan(peak, 2e-4)
                    // Compare the complete generalized reaction with gravity directly,
                    // independently of the mass-factor/Jacobian inverse used above.
                    var reaction = Array(repeating: Double(0), count: model.dofCount)
                    let rows = cpu.rows[0]
                    for i in 0..<rows.count {
                        for side in 0..<2 {
                            let start = Int(rows.blockStart[i][side]), width = Int(rows.blockWidth[i][side])
                            for d in 0..<width {
                                reaction[start + d] +=
                                    Double(rows.J[i * cpu.rowStride + side * cpu.blockDofs + d])
                                    * Double(rows.lambda[i])
                            }
                        }
                    }
                    for i in 0..<count {
                        let expected = Double(i == count - 1 ? payload : 1) * 9.81 * Double(dt)
                        XCTAssertEqual(reaction[i * 6 + 2], expected, accuracy: max(expected * 0.001, 1e-6))
                        for d in [0, 1, 3, 4, 5] { XCTAssertEqual(reaction[i * 6 + d], 0, accuracy: 1e-5) }
                    }
                }
            }
        }
    }
}
