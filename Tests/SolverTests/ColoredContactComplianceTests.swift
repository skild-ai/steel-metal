// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd
@testable import Solver

final class ColoredContactComplianceTests: XCTestCase {
    private let dt: Double = 1.0 / 120.0

    private func compliantBoxOnPlaneScene(
        gravity: SIMD3<Double> = SIMD3(4.0, 0.0, -9.81),
        stiffness: Double = 2.0e4,
        damping: Double = 200.0,
        friction: Double = 0.8,
        iterations: Int = 4,
        anchorBeta: Double? = 0.2,
        warmStart: Bool = true
    ) throws -> ColoredSceneInput {
        let half = F3(repeating: 0.1)
        var box = SteelSystemTests.freeBox(half: half, mass: 1.0, at: F3(0, 0, 0.1))
        box.bodies[0].friction = Float(friction)
        var model = SteelModel(articulations: [box], worlds: 1, gravity: F3(gravity))
        model.groundEnabled = true
        model.groundFriction = Float(friction)
        var options = SteelOptions()
        options.iterations = iterations
        options.velocityIterations = 0
        options.contactCompliance = true
        options.contactWarmStart = warmStart
        if let anchorBeta {
            options.frictionAnchorBeta = Float(anchorBeta)
        }
        let state = SteelState(model: model)
        var scene = try ColoredSceneInput(
            name: "compliant box on plane", model: model, state: state,
            options: options, frameDuration: dt, substeps: 1)
        for i in scene.shapes.indices {
            scene.shapes[i].stiffness = stiffness
            scene.shapes[i].damping = damping
            scene.shapes[i].friction = friction
        }
        scene.options.frictionAnchorBeta = anchorBeta
        scene.options.warmStart = warmStart
        scene.options.compliance = true
        return scene
    }

    func testDefaultFrictionAnchorBetaRemainsZeroWithContactComplianceUnlessExplicit() {
        var options = SteelOptions()
        options.contactCompliance = true
        XCTAssertEqual(options.frictionAnchorBeta, 0)
        options.frictionAnchorBeta = 0.2
        XCTAssertEqual(options.frictionAnchorBeta, 0.2)
        options.frictionModel = .newtonBisection
        XCTAssertEqual(options.frictionAnchorBeta, 0.2)
    }

    func testCompliantContactsAllowFrictionAnchorsAndWarmStart() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let steps = 80

        struct Result {
            let finalX: Float
            let finalZ: Float
            let finalVx: Float
            let finalVz: Float
        }

        func runCase(anchorBeta: Double, warmStart: Bool) throws -> Result {
            let scene = try compliantBoxOnPlaneScene(
                gravity: SIMD3(4.0, 0.0, -9.81),
                stiffness: 2.0e3,
                damping: 80.0,
                friction: 0.8,
                iterations: 4,
                anchorBeta: anchorBeta,
                warmStart: warmStart)
            let packed = try ColoredScenePacker.pack(scene)
            XCTAssertEqual(packed.constants["COMPL"], 1)
            XCTAssertEqual(packed.constants["PATCH"], anchorBeta > 0 ? 1 : 0)
            if warmStart {
                XCTAssertGreaterThan(packed.settings.warmStartScale, 0)
            } else {
                XCTAssertEqual(packed.settings.warmStartScale, 0)
            }
            let solver = try ColoredSolver(scene: packed, device: device)
            for _ in 0..<steps {
                try solver.step()
            }
            solver.waitUntilIdle()
            let poses = solver.bodyPoses(world: 0)
            let twists = try solver.bodyTwists(world: 0)
            XCTAssertEqual(poses.count, 8)
            XCTAssertEqual(twists.count, 1)
            let p = SIMD3<Float>(poses[0], poses[1], poses[2])
            let v = twists[0].linear
            let w = twists[0].angular
            XCTAssertTrue(p.x.isFinite && p.y.isFinite && p.z.isFinite)
            XCTAssertTrue(v.x.isFinite && v.y.isFinite && v.z.isFinite)
            XCTAssertTrue(w.x.isFinite && w.y.isFinite && w.z.isFinite)
            // Compliant spring (series stiffness 1000 N/m under 9.81 N) settles noticeably below rigid z = 0.1.
            XCTAssertLessThan(p.z, 0.098, "expected compliant indentation for beta=\(anchorBeta) warmStart=\(warmStart)")
            XCTAssertGreaterThan(p.z, 0.080, "expected bounded compliant indentation for beta=\(anchorBeta) warmStart=\(warmStart)")
            return Result(finalX: p.x, finalZ: p.z, finalVx: v.x, finalVz: v.z)
        }

        let noAnchorCold = try runCase(anchorBeta: 0, warmStart: false)
        let anchorCold = try runCase(anchorBeta: 0.2, warmStart: false)
        let noAnchorWarm = try runCase(anchorBeta: 0, warmStart: true)
        let anchorWarm = try runCase(anchorBeta: 0.2, warmStart: true)

        // With shear (4 N) well inside the friction cone (0.8 * 9.81 = 7.85 N),
        // persistent friction anchors must keep tangential drift smaller than point friction.
        XCTAssertLessThan(abs(anchorCold.finalX), abs(noAnchorCold.finalX) + 1e-4)
        XCTAssertLessThan(abs(anchorWarm.finalX), 5e-3)
        XCTAssertLessThan(abs(anchorWarm.finalVx), 0.05)
        XCTAssertLessThan(abs(noAnchorWarm.finalVz), 0.05)
    }

    func testCompliantStackFrictionAnchorsReduceTangentialCreep() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let half = F3(0.2, 0.2, 0.05)
        let friction: Float = 0.8
        var bottom = SteelSystemTests.freeBox(half: half, mass: 1.0, at: F3(0, 0, 0.048))
        var top = SteelSystemTests.freeBox(half: half, mass: 1.0, at: F3(0, 0, 0.146))
        bottom.bodies[0].friction = friction
        top.bodies[0].friction = friction
        var model = SteelModel(articulations: [bottom, top], worlds: 1, gravity: F3(3.0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = friction

        func topDrift(anchorBeta: Double, warmStart: Bool) throws -> Float {
            var options = SteelOptions()
            options.iterations = 4
            options.velocityIterations = 0
            options.contactCompliance = true
            options.contactWarmStart = warmStart
            options.frictionAnchorBeta = Float(anchorBeta)
            var scene = try ColoredSceneInput(
                name: "compliant stack shear", model: model, state: SteelState(model: model),
                options: options, frameDuration: dt, substeps: 1)
            for i in scene.shapes.indices {
                scene.shapes[i].stiffness = 2.0e4
                scene.shapes[i].damping = 200.0
                scene.shapes[i].friction = Double(friction)
            }
            let packed = try ColoredScenePacker.pack(scene)
            let solver = try ColoredSolver(scene: packed, device: device)
            for _ in 0..<120 {
                try solver.step()
            }
            solver.waitUntilIdle()
            let poses = solver.bodyPoses(world: 0)
            let topX = poses[8]
            let topZ = poses[10]
            XCTAssertTrue(topX.isFinite && topZ.isFinite)
            XCTAssertGreaterThan(topZ, 0.13, "top slab should remain stacked")
            return abs(topX)
        }

        let pointCold = try topDrift(anchorBeta: 0, warmStart: false)
        let anchorCold = try topDrift(anchorBeta: 0.2, warmStart: false)
        let anchorWarm = try topDrift(anchorBeta: 0.2, warmStart: true)
        XCTAssertGreaterThan(pointCold, 1e-4, "expected measurable tangential creep without anchors")
        XCTAssertLessThan(anchorCold, pointCold * 0.5, "expected friction anchors to cut tangential creep")
        XCTAssertLessThan(anchorWarm, pointCold * 0.5, "expected friction anchors + warm-start to cut tangential creep")
    }

    func testCompliantContactsStillRejectIncompatibleOptions() throws {
        var scene = try compliantBoxOnPlaneScene(anchorBeta: 0.2, warmStart: true)
        scene.options.velocityIterations = 1
        XCTAssertThrowsError(try ColoredScenePacker.pack(scene))

        scene = try compliantBoxOnPlaneScene(anchorBeta: 0.2, warmStart: true)
        scene.options.regularization = 0.01
        XCTAssertThrowsError(try ColoredScenePacker.pack(scene))

        scene = try compliantBoxOnPlaneScene(anchorBeta: 0.2, warmStart: true)
        scene.options.sharedAnchor = true
        XCTAssertThrowsError(try ColoredScenePacker.pack(scene))

        scene = try compliantBoxOnPlaneScene(anchorBeta: 0.2, warmStart: true)
        scene.options.sharedFrictionAnchor = true
        XCTAssertThrowsError(try ColoredScenePacker.pack(scene))

        scene = try compliantBoxOnPlaneScene(anchorBeta: 0.2, warmStart: false)
        scene.options.frictionPositionIterations = 0
        XCTAssertThrowsError(try ColoredScenePacker.pack(scene))

        scene = try compliantBoxOnPlaneScene(anchorBeta: 0, warmStart: true)
        scene.options.frictionMode = .bisection
        XCTAssertThrowsError(try ColoredScenePacker.pack(scene))
    }
}
