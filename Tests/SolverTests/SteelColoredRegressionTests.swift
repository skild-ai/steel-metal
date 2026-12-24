// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd
@testable import Solver

/// Colored-solver state that must not depend on body order, observables or the reset path taken.
final class SteelColoredRegressionTests: XCTestCase {
    private let dt: Float = 1 / 240
    private let identity = Quat(real: 1, imag: .zero)

    private func solver(_ input: ColoredSceneInput, worlds: Int = 1) throws -> (ColoredSolver, ColoredPackedScene) {
        let scene = try ColoredScenePacker.pack(input)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        return (try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false, batchWorlds: worlds), scene)
    }

    private func advance(_ solver: ColoredSolver, _ steps: Int) throws {
        for _ in 0..<steps {
            let command = try solver.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
        }
    }

    private func restingBox(friction: Float, ground: Float, gravity: F3) -> SteelModel {
        let body = SteelBody(mass: 1, inertia: F3(0.0027, 0.0035, 0.0045), shape: .box(F3(0.09, 0.075, 0.05)),
                             friction: friction)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [
            .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0.05), rotation: identity))
        ])], worlds: 1, gravity: gravity)
        model.groundEnabled = true
        model.groundFriction = ground
        return model
    }

    func testFrictionAnchorsCarryBetweenShapesOfUnequalFriction() throws {
        var options = SteelOptions()
        options.frictionModel = .patch
        options.contactWarmStart = true
        options.iterations = 12
        options.velocityIterations = 0
        options.angularDamping = 0
        // Below the slip limit the anchors hold the box where it stopped, whichever shape is the slicker.
        for (box, ground) in [(Float(0.7), Float(0.7)), (0.5, 1.0), (1.0, 0.5)] {
            let model = restingBox(friction: box, ground: ground, gravity: F3(1.5, 0, -9.81))
            let input = try ColoredSceneInput(name: "unequal anchors", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            let (colored, _) = try solver(input)
            colored.detectsContactsEverySubstep = true
            try advance(colored, 60)
            let settled = colored.bodyFrame(0).position
            try advance(colored, 240)
            XCTAssertLessThan(simd_distance(settled, colored.bodyFrame(0).position), 2e-5, "box \(box) ground \(ground)")
        }
    }

    func testMaskedStateResetRestoresAFracturedClosure() throws {
        let hung = SteelArticulation(bodies: [SteelBody(mass: 2, inertia: F3(repeating: 0.02))], joints: [
            SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 1), rotation: identity))
        ])
        let model = SteelModel(articulations: [hung], worlds: 1, gravity: F3(0, 0, -10))
        var input = try ColoredSceneInput(name: "fractured pin", model: model, state: SteelState(model: model),
                                          options: SteelOptions(), frameDuration: Double(dt), substeps: 1)
        var pin = ColoredSceneInput.Closure(bodyA: -1, bodyB: 0, anchorA: SIMD3(0, 0, 1.2), anchorB: SIMD3(0, 0, 0.2))
        pin.fracture = 50
        pin.fractureCountsForce = true
        input.closures = [pin]
        let (colored, scene) = try solver(input)
        try advance(colored, 30)
        XCTAssertEqual(colored.bodyFrame(0).position.z, 1, accuracy: 1e-3)
        // Ten times the weight breaks the 50 N pin, and the body falls.
        try colored.setWorldGravity([SIMD3(0, 0, -100)])
        try advance(colored, 1)
        try colored.setWorldGravity([SIMD3(0, 0, -10)])
        try advance(colored, 30)
        XCTAssertLessThan(colored.bodyFrame(0).position.z, 0.95)
        try colored.resetState(from: scene, worldMask: [true])
        try advance(colored, 30)
        XCTAssertEqual(colored.bodyFrame(0).position.z, 1, accuracy: 1e-3)
    }

    func testDisabledClosureTakesNoneOfTheRowBudget() throws {
        func hung(at x: Float) -> SteelArticulation {
            SteelArticulation(bodies: [SteelBody(mass: 2, inertia: F3(repeating: 0.02))], joints: [
                SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(x, 0, 1), rotation: identity))
            ])
        }
        let model = SteelModel(articulations: [hung(at: 0), hung(at: 2)], worlds: 1, gravity: F3(0, 0, -10))
        var input = try ColoredSceneInput(name: "budgeted pins", model: model, state: SteelState(model: model),
                                          options: SteelOptions(), frameDuration: Double(dt), substeps: 1)
        var off = ColoredSceneInput.Closure(bodyA: -1, bodyB: 0, anchorA: SIMD3(0, 0, 1.2), anchorB: SIMD3(0, 0, 0.2))
        off.enabled = false
        let on = ColoredSceneInput.Closure(bodyA: -1, bodyB: 1, anchorA: SIMD3(2, 0, 1.2), anchorB: SIMD3(0, 0, 0.2))
        input.closures = [off, on]
        // Room for one pin's three rows.
        input.options.constraintFamilies = .init(articulation: 3)
        let (colored, _) = try solver(input)
        try advance(colored, 30)
        XCTAssertTrue(colored.constraintOverflow().allSatisfy { $0 == 0 })
        XCTAssertEqual(colored.bodyFrame(1).position.z, 1, accuracy: 1e-3)
        XCTAssertLessThan(colored.bodyFrame(0).position.z, 0.95)
    }

    func testSleepingArticulationRestsWhetherOrNotItsContactForceIsObserved() throws {
        // A slider held by friction against a tilted gravity falls asleep; its skipped contact must
        // not let gravity move it, with or without a contact-force observable compiled in.
        let body = SteelBody(mass: 2, inertia: F3(repeating: 1), shape: .sphere(radius: 0.25), friction: 1)
        let slide = SteelJoint(type: .prismatic, parent: -1, child: 0,
                               parentAnchor: Transform(position: F3(0, 0, 0.25), rotation: identity),
                               axis: F3(1, 0, 0), armature: 0)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [slide])], worlds: 1, gravity: F3(0.5, 0, -10))
        model.groundEnabled = true
        var traces: [[Float]] = []
        for observed in [false, true] {
            var options = SteelOptions()
            options.observables = observed ? [.contactForce] : []
            options.sleepEnabled = true
            options.sleepSteps = 1
            let input = try ColoredSceneInput(name: "sleeping slider", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            let (colored, _) = try solver(input)
            var trace: [Float] = []
            for _ in 0..<120 {
                try advance(colored, 1)
                trace.append(colored.bodyFrame(0).position.x)
            }
            XCTAssertEqual(colored.bodyAwake(), [false], "observed \(observed)")
            XCTAssertEqual(trace[10], trace[119], "observed \(observed)")
            traces.append(trace)
        }
        XCTAssertEqual(traces[0], traces[1])
    }

    func testLooseConvergenceThresholdStopsAfterFirstSweep() throws {
        let model = restingBox(friction: 0.7, ground: 0.7, gravity: F3(1.5, 0, -9.81))
        func pose(iterations: Int, epsilon: Float) throws -> [Float] {
            var options = SteelOptions()
            options.iterations = iterations
            options.velocityIterations = 0
            options.convergenceEpsilon = epsilon
            let input = try ColoredSceneInput(name: "sweep count", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            let (simulation, _) = try solver(input)
            try advance(simulation, 1)
            return Array(simulation.bodyPoses(world: 0))
        }
        let single = try pose(iterations: 1, epsilon: 0)
        let full = try pose(iterations: 16, epsilon: 0)
        let early = try pose(iterations: 16, epsilon: 1)
        XCTAssertNotEqual(single, full)
        XCTAssertEqual(early, single)
    }

    func testConvergenceEpsilonEarlyExitMatchesFullSweeps() throws {
        let model = restingBox(friction: 0.7, ground: 0.7, gravity: F3(1.5, 0, -9.81))
        var fullOptions = SteelOptions()
        fullOptions.frictionModel = .patch
        fullOptions.contactWarmStart = true
        fullOptions.iterations = 16
        fullOptions.velocityIterations = 0
        fullOptions.convergenceEpsilon = 0

        var earlyOptions = fullOptions
        earlyOptions.convergenceEpsilon = 1e-5

        let fullInput = try ColoredSceneInput(name: "full sweeps", model: model, state: SteelState(model: model),
                                              options: fullOptions, frameDuration: Double(dt), substeps: 1)
        let earlyInput = try ColoredSceneInput(name: "early exit", model: model, state: SteelState(model: model),
                                               options: earlyOptions, frameDuration: Double(dt), substeps: 1)
        let (fullSolver, fullScene) = try solver(fullInput)
        let (earlySolver, earlyScene) = try solver(earlyInput)
        XCTAssertEqual(fullScene.constants["TRACK_CONVERGENCE"], 0)
        XCTAssertEqual(earlyScene.constants["TRACK_CONVERGENCE"], 1)
        fullSolver.detectsContactsEverySubstep = true
        earlySolver.detectsContactsEverySubstep = true
        try advance(fullSolver, 120)
        try advance(earlySolver, 120)
        XCTAssertLessThan(simd_distance(fullSolver.bodyFrame(0).position, earlySolver.bodyFrame(0).position), 1e-4)
        XCTAssertTrue(earlySolver.bodyPoses(world: 0).allSatisfy(\.isFinite))

        // Serial Metal and CPU solvers honor the same convergenceEpsilon.
        let serialFull = try SteelMetalSolver(model: model, options: fullOptions)
        let serialEarly = try SteelMetalSolver(model: model, options: earlyOptions)
        let cpuFull = SteelCPUSolver(model: model, options: fullOptions)
        let cpuEarly = SteelCPUSolver(model: model, options: earlyOptions)
        var sFull = SteelState(model: model), sEarly = SteelState(model: model)
        var cFull = SteelState(model: model), cEarly = SteelState(model: model)
        serialFull.upload(sFull)
        serialEarly.upload(sEarly)
        try serialFull.run(steps: 120, dt: dt)
        try serialEarly.run(steps: 120, dt: dt)
        serialFull.download(into: &sFull)
        serialEarly.download(into: &sEarly)
        for _ in 0..<120 {
            try cpuFull.stepChecked(&cFull, dt: dt)
            try cpuEarly.stepChecked(&cEarly, dt: dt)
        }
        let sFullPos = SIMD3<Float>(sFull.q[0], sFull.q[1], sFull.q[2])
        let sEarlyPos = SIMD3<Float>(sEarly.q[0], sEarly.q[1], sEarly.q[2])
        let cFullPos = SIMD3<Float>(cFull.q[0], cFull.q[1], cFull.q[2])
        let cEarlyPos = SIMD3<Float>(cEarly.q[0], cEarly.q[1], cEarly.q[2])
        XCTAssertLessThan(simd_distance(sFullPos, sEarlyPos), 1e-4)
        XCTAssertLessThan(simd_distance(cFullPos, cEarlyPos), 1e-4)
    }

    func testHeavinessPriorityKeepsLoadBearingContactsExactUnderBatchOverflow() throws {
        // One heavy tray on the ground carrying a two-block load stack plus 60 tiny grains (2000x
        // lighter). The lower block has degree 8 (4 on the tray + 4 from the upper block), so with
        // >50 active bodies choose_palette picks exact >= 8 and overflows the tray's light grains
        // into mass-split batches; all 8 load-bearing contacts on the tray (ground + lower block)
        // must keep exact colors while the grains share the batches.
        let tray = SteelBody(mass: 1.0, inertia: F3(repeating: 0.05), shape: .box(F3(0.45, 0.45, 0.04)), friction: 0.6)
        let load = SteelBody(mass: 0.2, inertia: F3(repeating: 0.002), shape: .box(F3(0.05, 0.05, 0.04)), friction: 0.6)
        let grain = SteelBody(mass: 0.0005, inertia: F3(repeating: 1e-7), shape: .sphere(radius: 0.015), friction: 0.5)

        var articulations: [SteelArticulation] = [
            .init(bodies: [tray], joints: [
                .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0.04), rotation: identity), armature: 0)
            ]),
            .init(bodies: [load], joints: [
                .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0.12), rotation: identity), armature: 0)
            ]),
            .init(bodies: [load], joints: [
                .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0.20), rotation: identity), armature: 0)
            ]),
        ]
        var placed = 0
        for ix in -4...4 {
            for iy in -4...4 {
                guard placed < 60 else { break }
                if abs(ix) <= 1 && abs(iy) <= 1 { continue } // leave center clear for the medium block
                let x = Float(ix) * 0.095
                let y = Float(iy) * 0.095
                articulations.append(.init(bodies: [grain], joints: [
                    .init(type: .free, parent: -1, child: 0,
                          parentAnchor: Transform(position: F3(x, y, 0.095), rotation: identity), armature: 0)
                ]))
                placed += 1
            }
        }
        var model = SteelModel(articulations: articulations, worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var options = SteelOptions()
        options.frictionModel = .point
        options.iterations = 10
        let input = try ColoredSceneInput(name: "heavy over clutter", model: model, state: SteelState(model: model),
                                          options: options, frameDuration: Double(dt), substeps: 2)
        let (colored, _) = try solver(input)
        colored.detectsContactsEverySubstep = true
        try advance(colored, 8)

        let (pairs, exact) = colored.contactBodies()
        let colorBuckets = colored.propagationContactColors()
        var colorOf = [Int: Int]()
        for (c, list) in colorBuckets.enumerated() {
            for idx in list { colorOf[idx] = c }
        }
        var heavyColors: [Int] = []
        var grainBatchCount = 0
        for (idx, pair) in pairs.enumerated() {
            guard let c = colorOf[idx] else { continue }
            let a = pair.x, b = pair.y
            let touchesTray = (a == 0 || b == 0)
            guard touchesTray else { continue }
            let other = (a == 0) ? b : a
            if other == -1 || other == 1 {
                heavyColors.append(c)
            } else if other >= 3 && c >= exact {
                grainBatchCount += 1
            }
        }
        XCTAssertGreaterThanOrEqual(heavyColors.count, 8, "expected ground and load contacts on tray")
        XCTAssertGreaterThan(grainBatchCount, 0, "expected light grains to overflow into batches")
        XCTAssertTrue(heavyColors.allSatisfy { $0 < exact },
                      "load-bearing contacts must stay in exact colors (< \(exact)), got \(heavyColors)")
    }

    func testSmallScenePaletteAndOpposedMultiShapeGripInterleave() throws {
        // A plate pinched between two multi-shape fingers of equal mass (3 active bodies, 32
        // contacts on the plate, 16 per finger). Because carrying < 50 and 32 <= limit, no body
        // should be forced into Jacobi batches, and per-witness bidding must interleave both
        // fingers across exact colors instead of serializing one side ahead of the other.
        let plate = SteelBody(mass: 0.1, inertia: F3(repeating: 0.002), shape: .box(F3(0.02, 0.25, 0.25)), friction: 1.0)
        let finger = SteelBody(mass: 0.03, inertia: F3(repeating: 0.0005), shape: .sphere(radius: 0.015), friction: 1.0)
        let model = SteelModel(articulations: [
            .init(bodies: [plate], joints: [
                .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0), rotation: identity), armature: 0)
            ]),
            .init(bodies: [finger], joints: [
                .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(-0.0345, 0, 0), rotation: identity), armature: 0)
            ]),
            .init(bodies: [finger], joints: [
                .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0.0345, 0, 0), rotation: identity), armature: 0)
            ]),
        ], worlds: 1, gravity: .zero)
        var options = SteelOptions()
        options.frictionModel = .point
        options.contactReduction = false
        var input = try ColoredSceneInput(name: "opposed multi-shape grip", model: model, state: SteelState(model: model),
                                          options: options, frameDuration: Double(dt), substeps: 1)
        // Replace each finger's single sphere with a 4x4 grid of touching sphere pads (16 contacts/side).
        let leftTemplate = input.shapes[1]
        let rightTemplate = input.shapes[2]
        input.shapes.removeLast(2)
        for iy in 0..<4 {
            for iz in 0..<4 {
                let y = (Double(iy) - 1.5) * 0.08
                let z = (Double(iz) - 1.5) * 0.08
                var ls = leftTemplate
                ls.pose.position = SIMD3(0, y, z)
                input.shapes.append(ls)
                var rs = rightTemplate
                rs.pose.position = SIMD3(0, y, z)
                input.shapes.append(rs)
            }
        }
        let (colored, _) = try solver(input)
        colored.detectsContactsEverySubstep = true
        try advance(colored, 1)

        let (pairs, exact) = colored.contactBodies()
        let colorBuckets = colored.propagationContactColors()
        var leftColors: [Int] = [], rightColors: [Int] = []
        for (c, list) in colorBuckets.enumerated() {
            for idx in list {
                let p = pairs[idx]
                if (p.x == 0 && p.y == 1) || (p.x == 1 && p.y == 0) { leftColors.append(c) }
                if (p.x == 0 && p.y == 2) || (p.x == 2 && p.y == 0) { rightColors.append(c) }
            }
        }
        XCTAssertGreaterThanOrEqual(leftColors.count, 16)
        XCTAssertGreaterThanOrEqual(rightColors.count, 16)
        XCTAssertGreaterThanOrEqual(exact, leftColors.count + rightColors.count,
                                    "small scene fitting within limit must not force batches")
        XCTAssertTrue(leftColors.allSatisfy { $0 < exact } && rightColors.allSatisfy { $0 < exact })
        XCTAssertGreaterThan(try XCTUnwrap(leftColors.max()), try XCTUnwrap(rightColors.min()),
                             "left and right finger contacts must interleave across colors")
        XCTAssertGreaterThan(try XCTUnwrap(rightColors.max()), try XCTUnwrap(leftColors.min()),
                             "left and right finger contacts must interleave across colors")
    }
}
