// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
@testable import Solver
import XCTest
import simd

final class ColoredContactDetectionTests: XCTestCase {
    private func body(at position: SIMD3<Double> = .zero) -> ColoredSceneInput.Body {
        .init(mass: 1, inertia: [1, 0, 0, 0, 1, 0, 0, 0, 1], centreOfMass: .zero, pose: .init(position: position))
    }

    /// Leave every other stage identical so a mismatch points at the optimization under test.
    private func solvers(_ input: ColoredSceneInput, comparing key: String) throws -> (ColoredSolver, ColoredSolver) {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let packed = try ColoredScenePacker.pack(input)
        XCTAssertEqual(packed.constants[key], 1, key)
        var reference = packed
        reference.constants[key] = 0
        let optimized = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        let fallback = try ColoredSolver(scene: reference, device: device, keepsGPUWarm: false)
        optimized.detectsContactsEverySubstep = true
        fallback.detectsContactsEverySubstep = true
        return (optimized, fallback)
    }

    private func advance(_ solver: ColoredSolver) throws {
        let command = try solver.step()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
    }

    func testCombinedWorldBudgetsTrackWorldZeroAndRespondingGlobal() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var input = ColoredSceneInput(name: "world-local contact budgets")
        input.localWorldCount = 2
        input.options.constraintFamilies = .init(propagation: 3)
        input.options.frictionMode = .point
        input.bodies = [body(at: SIMD3(0, 0, 0.09)), body(at: SIMD3(3, 0, 2)), body(at: SIMD3(6, 0, 2))]
        input.bodies[1].world = 1
        input.bodies[2].world = -1
        for i in input.bodies.indices {
            var shape = input.box(body: i, pose: .init(), halfExtents: SIMD3(repeating: 0.1), friction: 1)
            shape.world = input.bodies[i].world
            shape.group = 1
            input.shapes.append(shape)
        }
        input.shapes.append(ColoredSceneInput.plane(friction: 1))
        let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
        try advance(solver)
        XCTAssertEqual(solver.constraintOverflow(), [4, 0, 4])
        solver.resetConstraintFlags(mask: [true, false, false])
        XCTAssertEqual(solver.constraintOverflow(), [0, 0, 4])
        solver.resetConstraintFlags(mask: [false, false, true])
        XCTAssertEqual(solver.constraintOverflow(), [0, 0, 0])
    }

    private func compareFrame(_ solver: ColoredSolver, _ reference: ColoredSolver) throws {
        try advance(solver)
        try advance(reference)
        try solver.checkCapacity()
        try reference.checkCapacity()
        let poses = solver.bodyPoses(world: 0)
        let context = "\(solver.scene.name), frame \(solver.frame)"
        XCTAssertTrue(poses.allSatisfy(\.isFinite), context)
        XCTAssertEqual(poses.map(\.bitPattern), reference.bodyPoses(world: 0).map(\.bitPattern), context)
        XCTAssertEqual(solver.statistics, reference.statistics, context)
    }

    func testNearlyFlatHullRetainsEachPenetratingCornerAtItsDepth() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // Newton's near-planar sole. Raising one corner by 20 µm splits the
        // bottom into two triangles. All four corners still penetrate the slab.
        let half = SIMD3<Float>(0.0205, 0.027, 0.0065)
        var corners = (0..<8).map { i in
            SIMD3(i & 1 == 0 ? -half.x : half.x, i & 2 == 0 ? -half.y : half.y, i & 4 == 0 ? -half.z : half.z)
        }
        corners[0].z += 2e-5
        let triangles = [[2, 1, 0], [1, 2, 3], [5, 4, 0], [0, 1, 5], [1, 3, 5], [5, 3, 7],
                         [0, 4, 6], [6, 2, 0], [7, 3, 6], [6, 3, 2], [4, 5, 6], [6, 5, 7]]
        let planes = triangles.map { triangle in
            let a = corners[triangle[0]], b = corners[triangle[1]], c = corners[triangle[2]]
            let normal = simd_normalize(simd_cross(b - a, c - a))
            return SIMD4(normal, simd_dot(normal, a))
        }
        let slabTop: Float = -half.z + 0.0002
        for reversed in [false, true] {
            var input = ColoredSceneInput(name: "near-planar sole on a slab")
            input.gravity = .zero
            input.substeps = 1
            input.bodies = [body(), body()]
            input.options.observables = [.contactForce]
            input.options.contactReductionPolicy = .allWitnesses
            var slab = input.box(body: 1, pose: .init(position: SIMD3(0, 0, Double(slabTop) - 0.1)),
                                 halfExtents: SIMD3(0.5, 0.5, 0.1), friction: 0)
            var sole = ColoredSceneInput.Shape(body: 0, pose: .init(), geometry: .convexHull, friction: 0)
            sole.hull = input.addHull(vertices: corners, facePlanes: planes,
                                      faceStart: (0...triangles.count).map { UInt32($0 * 3) },
                                      faceVertices: triangles.flatMap { $0.map(UInt32.init) })
            slab.group = 1
            sole.group = 1
            slab.gap = 0
            sole.gap = 0
            input.shapes = reversed ? [slab, sole] : [sole, slab]
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            try advance(solver)
            let points = solver.contactForces().map(\.point)
            XCTAssertEqual(points.count, 4)
            for corner in corners.prefix(4) {
                let expected = SIMD3(corner.x, corner.y, (corner.z + slabTop) * 0.5)
                XCTAssertLessThan(try XCTUnwrap(points.map { simd_distance($0, expected) }.min()), 1e-6)
            }
        }
    }

    func testClippedConvexContactsKeepFeaturesAtTheirOwnScale() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // The square faces overlap only at a corner. A long sliver keeps its
        // two ends, and reducing the input face size preserves a tiny patch.
        let cases: [(half: Double, dx: Double, dy: Double, contacts: Int)] = [
            (0.1, 0.001, 0.001, 1), (0.1, 0.0005, 0.015, 2),
            (0.1, 0.0035, 0.0035, 4), (0.0007, 0.001, 0.001, 4),
        ]
        for sample in cases {
            var input = ColoredSceneInput(name: "clipped hull corner")
            input.gravity = .zero
            input.substeps = 1
            input.options.contactReductionPolicy = .allWitnesses
            let width = 2 * sample.half
            input.bodies = [body(at: SIMD3(width - sample.dx, width - sample.dy, 0))]
            let extent = SIMD3(sample.half, sample.half, 0.05)
            func hull(_ bodyID: Int, at z: Double) -> ColoredSceneInput.Shape {
                var shape = input.box(body: bodyID, pose: .init(position: SIMD3(0, 0, z)),
                                      halfExtents: extent, friction: 0)
                shape.geometry = .convexHull
                shape.group = 1
                shape.gap = 0.001
                return shape
            }
            input.shapes = [hull(-1, at: -0.05), hull(0, at: 0.0501)]
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            try advance(solver)
            try solver.checkCapacity()
            XCTAssertEqual(solver.statistics.contacts, sample.contacts, "face half extent and overlap \(sample)")
        }
    }

    func testCapsulePairSupportsBothEndsOfAContactLine() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for (tilt, count) in [(0.005, 2), (0.35, 1)] {
            var input = ColoredSceneInput(name: "capsule contact line")
            input.gravity = .zero
            input.substeps = 1
            input.options.contactReductionPolicy = .allWitnesses
            input.bodies = [body(at: SIMD3(0.0309, 0, 0))]
            let rotation = SIMD4(0, sin(tilt / 2), 0, cos(tilt / 2))
            var moving = input.capsule(body: 0, pose: .init(rotation: rotation), radius: 0.0155,
                                       halfHeight: 0.014, friction: 0.5)
            var support = input.capsule(body: -1, pose: .init(), radius: 0.0155,
                                        halfHeight: 0.014, friction: 0.5)
            moving.gap = 0.00015
            support.gap = 0.00015
            moving.group = 1
            support.group = 1
            input.shapes = [support, moving]
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            try advance(solver)
            XCTAssertEqual(solver.statistics.contacts, count, "capsule tilt \(tilt)")
        }
    }

    func testTiltedCylinderKeepsACapFootprintOnAPlane() throws {
        var input = ColoredSceneInput(name: "cylinder cap on plane")
        input.gravity = .zero
        input.substeps = 1
        input.options.contactReductionPolicy = .allWitnesses
        let tilt = simd_quatd(angle: 0.08, axis: SIMD3(0, 1, 0)).vector
        input.bodies = [body(at: SIMD3(0, 0, 0.047))]
        var cap = input.curved(body: 0, pose: .init(rotation: tilt),
                               kind: .cylinder, size: SIMD3(0.03, 0.05, 0), friction: 0)
        cap.group = 1
        input.shapes = [ColoredSceneInput.plane(friction: 0), cap]
        let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input),
                                        device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try advance(solver)
        XCTAssertGreaterThanOrEqual(solver.statistics.peakDetectedContacts, 3)
    }

    func testCurvedPairsKeepTheirBearingFootprint() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for (other, capsule) in [("box", false), ("cylinder", false), ("hull", true)] {
            var input = ColoredSceneInput(name: "curved patch against \(other)")
            input.gravity = .zero
            input.substeps = 1
            input.options.contactReductionPolicy = .allWitnesses
            input.bodies = [body(at: SIMD3(0, 0, capsule ? 0.07 : 0.0998))]
            var support = other == "cylinder"
                ? input.curved(body: -1, pose: .init(), kind: .cylinder, size: SIMD3(0.07, 0.05, 0), friction: 0)
                : input.box(body: -1, pose: .init(), halfExtents: SIMD3(0.1, 0.1, 0.05), friction: 0)
            if other == "hull" { support.geometry = .convexHull }
            var moving = capsule
                ? input.capsule(body: 0, pose: .init(rotation: simd_quatd(angle: .pi / 2, axis: SIMD3(0, 1, 0)).vector),
                                radius: 0.021, halfHeight: 0.027, friction: 0)
                : input.curved(body: 0, pose: .init(), kind: .cylinder, size: SIMD3(0.04, 0.05, 0), friction: 0)
            moving.group = 1
            support.group = 1
            input.shapes = [support, moving]
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            try advance(solver)
            try solver.checkCapacity()
            XCTAssertGreaterThanOrEqual(solver.statistics.peakDetectedContacts, 2, other)
        }
    }

    func testSphereRestsOnFlatCylinderCapAtOnePoint() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let start = SIMD3<Double>(0.123, -0.4, 0.045)
        for reversed in [false, true] {
            var input = ColoredSceneInput(name: "sphere on narrow flat cap")
            input.substeps = 4
            input.iterations = 16
            let inertia = 0.4 * 0.0027 * 0.02 * 0.02
            input.bodies = [.init(mass: 0.0027, inertia: [inertia, 0, 0, 0, inertia, 0, 0, 0, inertia],
                                  centreOfMass: .zero, pose: .init(position: start))]
            var ball = input.sphere(body: 0, pose: .init(), radius: 0.02, friction: 0.12)
            var tee = input.curved(body: -1, pose: .init(position: SIMD3(0.12, -0.4, 0.0125)),
                                   kind: .cylinder, size: SIMD3(0.008, 0.0125, 0), friction: 0.15)
            ball.group = 1
            tee.group = 1
            input.shapes = reversed ? [tee, ball] : [ball, tee]
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            solver.detectsContactsEverySubstep = true
            for _ in 0..<60 { try advance(solver) }
            XCTAssertEqual(solver.statistics.peakDetectedContacts, 1)
            XCTAssertLessThan(simd_distance(solver.bodyFrame(0).position, SIMD3<Float>(start)), 1e-5)
        }
    }

    func testCapsuleAndCylinderAtCupHandleContactThreshold() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // Frame 399 of cup_unpacking. Projecting the positive capsule endpoint on
        // the cylinder rim independently gives a surface separation of 0.003173882 m.
        let pose = ColoredSceneInput.Pose(
            position: SIMD3(0.06024239, 0.006360091, 0.030940808),
            rotation: SIMD4(-0.15479268, -0.13646598, -0.950025, -0.23424082))
        for (reach, expected) in [(0.0031793313, 1), (0.00315, 0)] {
            for reversed in [false, true] {
                var input = ColoredSceneInput(name: "cup handle and cylinder")
                input.gravity = .zero
                input.substeps = 1
                input.bodies = [body()]
                var handle = input.capsule(body: 0, pose: .init(), radius: 0.0155, halfHeight: 0.014, friction: 0)
                var cup = input.curved(body: -1, pose: pose, kind: .cylinder, size: SIMD3(0.046, 0.02, 0), friction: 0)
                handle.group = 1
                cup.group = 1
                handle.gap = reach / 2
                cup.gap = reach / 2
                input.shapes = reversed ? [cup, handle] : [handle, cup]
                let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
                solver.detectsContactsEverySubstep = true
                try advance(solver)
                try solver.checkCapacity()
                XCTAssertEqual(solver.statistics.peakPairs, 1)
                XCTAssertEqual(solver.statistics.peakDetectedContacts, expected)
            }
        }
    }

    func testBallReboundsWithinACachedCellAndAcrossANegativeCellBoundary() throws {
        var input = ColoredSceneInput(name: "two rebounds")
        input.gravity = .zero
        input.substeps = 4
        input.bodies = [body()]
        input.bodies[0].twist = (SIMD3(6, 0, 0), .zero)
        var ball = input.sphere(body: 0, pose: .init(), radius: 0.02, friction: 0)
        ball.group = 1
        ball.restitution = 1
        input.shapes.append(ball)
        // These distant shapes set the cell size. The first impact is inside cell 0.
        // The second requires enabling a previously clear pair bit, in the next mask word.
        var distant = input.sphere(body: -1, pose: .init(), radius: 1, friction: 0)
        for i in 1...29 {
            distant.pose.position.x = Double(50 + i * 3)
            input.shapes.append(distant)
        }
        distant.pose.position.x = 0.3
        input.shapes.append(distant)
        var target = ball
        target.body = -1
        for x in [0.8, -4.2] {
            target.pose.position.x = x
            input.shapes.append(target)
        }
        input.excludedShapePairs = [(0, 30)]
        let (solver, reference) = try solvers(input, comparing: "PAIR_CELL_MASKS")
        let cell = try XCTUnwrap(solver.scene.constants["F_GRID_CELL"])
        XCTAssertGreaterThan(cell, 1)
        XCTAssertLessThan(cell, 4)
        try compareFrame(solver, reference)
        XCTAssertEqual(solver.statistics.peakPairs, 0, "sharing a cell alone must not emit a pair")
        var x = [solver.bodyFrame(0).position.x]
        for _ in 1..<85 {
            try compareFrame(solver, reference)
            x.append(solver.bodyFrame(0).position.x)
        }
        XCTAssertGreaterThan(try XCTUnwrap(x.max()), 0.65)
        XCTAssertLessThan(try XCTUnwrap(x.max()), 0.8)
        XCTAssertLessThan(try XCTUnwrap(x.min()), -4)
        XCTAssertGreaterThan(try XCTUnwrap(x.min()), -4.2)
        XCTAssertGreaterThan(try XCTUnwrap(x.last), -2)
        XCTAssertEqual(solver.statistics.peakPairs, 1)
    }

    /// One sorted body-pair run. Only the endpoints are spatial extremes, and the
    /// negative endpoint has two identical witnesses. Both must keep a solver row.
    private func spheresOnPlane(_ count: Int) -> ColoredSceneInput {
        var input = ColoredSceneInput(name: "\(count) witnesses")
        input.bodies = [body(at: SIMD3(0, 0, 0.048))]
        input.options.bodyPairCellSize = 1
        input.shapes = [ColoredSceneInput.plane(friction: 0)]
        var sphere = input.sphere(body: 0, pose: .init(), radius: 0.05, friction: 0)
        sphere.group = 1
        let positions = [-0.014, -0.014] + Array(repeating: 0, count: count - 3) + [0.014]
        for x in positions {
            sphere.pose.position.x = x
            input.shapes.append(sphere)
        }
        return input
    }

    func testInvalidShapeFilterIsRejectedBeforePacking() throws {
        var input = spheresOnPlane(3)
        for invalid in [-1, input.shapes.count] {
            input.excludedShapePairs = [(0, invalid)]
            XCTAssertThrowsError(try ColoredScenePacker.pack(input)) { error in
                XCTAssertTrue(String(describing: error).contains("excluded shape pair"))
            }
        }
    }

    func testReportedCadenceFollowsTheActiveDetectionPolicy() throws {
        let solver = try ColoredSolver(scene: ColoredScenePacker.pack(spheresOnPlane(3)),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        XCTAssertTrue(solver.contactPath.contains("once per frame"))
        solver.detectionSlack = 0.25
        XCTAssertTrue(solver.contactPath.contains("0.25 body radii"))
        solver.detectsContactsEverySubstep = true
        XCTAssertTrue(solver.contactPath.contains("every substep"))
        solver.detectsContactsEverySubstep = false
        solver.detectionSlack = 0
        XCTAssertTrue(solver.contactPath.contains("once per frame"))
    }

    func testReductionKeepsTiedExtremesAtAndAcrossTheSIMDRunBoundary() throws {
        for count in [31, 32, 33] {
            let (solver, reference) = try solvers(spheresOnPlane(count), comparing: "REDUCE_RUNS")
            try compareFrame(solver, reference)
            XCTAssertEqual(solver.statistics.peakDetectedContacts, count)
            XCTAssertEqual(solver.statistics.peakLargeShapes, 1)
            // With just one moving body each retained witness needs a distinct color.
            XCTAssertEqual(solver.statistics.colors, 3, "\(count) witnesses")
        }
    }

    func testReductionHashTablePreservesDistinctGridCellsAndEliminatesClusterInteriors() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        func compareHashVsLinear(_ input: ColoredSceneInput) throws -> (ColoredSolver, ColoredSolver) {
            let packed = try ColoredScenePacker.pack(input)
            XCTAssertGreaterThan(packed.constants["RH"] ?? 0, 0)
            var linear = packed
            linear.constants["RH"] = 0
            let hashed = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            let reference = try ColoredSolver(scene: linear, device: device, keepsGPUWarm: false)
            hashed.detectsContactsEverySubstep = true
            reference.detectsContactsEverySubstep = true
            try compareFrame(hashed, reference)
            return (hashed, reference)
        }

        // 1. 120 distinct packed cells centered around the body COM:
        //    cx = -29 + 8*i (packed cx+32 = 3 + 8*i, i in 0..<8), cy = -8 + j (packed cy+32 = 24 + j, j in 0..<15).
        //    Tests high-bit mixing of cy (bits 11..16) before masking by (rh - 1) against linear scan (RH = 0).
        var gridInput = ColoredSceneInput(name: "reduction-grid-120")
        gridInput.gravity = .zero
        gridInput.substeps = 1
        gridInput.options.contactReductionPolicy = .spatialExtremes
        gridInput.options.bodyPairCellSize = 0.06
        gridInput.options.maxContacts = 256
        gridInput.bodies = [body(at: SIMD3(0, 0, 0.049))]
        var plane = ColoredSceneInput.plane(friction: 0)
        plane.group = 1
        gridInput.shapes = [plane]
        let cell = 0.06
        for i in 0..<8 {
            let cx = Double(-29 + 8 * i)
            for j in 0..<15 {
                let cy = Double(-8 + j)
                var s = gridInput.sphere(body: 0, pose: .init(position: SIMD3((cx + 0.5) * cell, (cy + 0.5) * cell, 0)), radius: 0.05, friction: 0)
                s.group = 1
                gridInput.shapes.append(s)
            }
        }
        let (gridSolver, gridRef) = try compareHashVsLinear(gridInput)
        XCTAssertEqual(gridSolver.statistics.peakDetectedContacts, 120)
        XCTAssertEqual(gridSolver.propagationContactColors().flatMap { $0 }.count, 120)
        XCTAssertEqual(gridSolver.propagationContactColors(), gridRef.propagationContactColors())

        // 2. 80 contacts sharing one spatial cell in a single large unit (> 64 contacts) to exercise
        //    the hash-table probe path and verify a single canonical leader eliminates interior points.
        var clusterInput = ColoredSceneInput(name: "reduction-cluster-80")
        clusterInput.gravity = .zero
        clusterInput.substeps = 1
        clusterInput.options.contactReductionPolicy = .spatialExtremes
        clusterInput.options.bodyPairCellSize = 1
        clusterInput.options.maxContacts = 256
        clusterInput.bodies = [body(at: SIMD3(0, 0, 0.049))]
        clusterInput.shapes = [plane]
        for k in 0..<80 {
            let x = 0.001 + Double(k % 10) * 0.002
            let y = 0.001 + Double(k / 10) * 0.002
            var s = clusterInput.sphere(body: 0, pose: .init(position: SIMD3(x, y, 0)), radius: 0.05, friction: 0)
            s.group = 1
            clusterInput.shapes.append(s)
        }
        let (clusterSolver, clusterRef) = try compareHashVsLinear(clusterInput)
        XCTAssertEqual(clusterSolver.statistics.peakDetectedContacts, 80)
        let clusterSurvivors = clusterSolver.propagationContactColors().flatMap { $0 }.count
        XCTAssertLessThanOrEqual(clusterSurvivors, 7)
        XCTAssertGreaterThanOrEqual(clusterSurvivors, 4)
        XCTAssertEqual(clusterSolver.propagationContactColors(), clusterRef.propagationContactColors())
    }

    func testContactOrderAcrossTheLocalRefreshRunLimit() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let threads = try XCTUnwrap(ColoredStepCode.groupSizes(bodies: 2)["refresh_threads"])
        let cutoff = ColoredStepCode.refreshRunsPerThread * Int(threads)
        for extra in 0...1 {
            var input = ColoredSceneInput(name: "contact-order boundary")
            input.gravity = .zero
            input.substeps = 1
            input.options.contactReductionPolicy = .allWitnesses
            input.options.maxPairs = cutoff
            input.options.maxContacts = cutoff + 1
            input.bodies = Array(repeating: body(at: SIMD3(0, 0, 0.099)), count: 2)
            var slab = input.box(body: -1, pose: .init(), halfExtents: SIMD3(7, 4, 0.05), friction: 0)
            slab.group = 1
            input.shapes = [slab]
            // Every box has four penetrating corners. The two compound bodies have no mutual contacts.
            for i in 0..<(cutoff / 4) {
                let p = SIMD3(0.3 * Double(i % 32 - 16), 0.3 * Double(i / 32 - 8), 0)
                var box = input.box(body: i % 2, pose: .init(position: p), halfExtents: .init(repeating: 0.05), friction: 0)
                box.group = 1
                input.shapes.append(box)
            }
            if extra == 1 {
                var sphere = input.sphere(body: 0, pose: .init(position: SIMD3(6, 0, 0)), radius: 0.05, friction: 0)
                sphere.group = 1
                input.shapes.append(sphere)
            }
            var schedules: [[[Int]]] = []
            for sequenced in [false, true] {
                input.options.sequenced = sequenced
                let packed = try ColoredScenePacker.pack(input)
                XCTAssertEqual(packed.constants["WIDE"], sequenced ? 1 : 0)
                XCTAssertEqual(packed.constants["BIG"], sequenced ? 1 : 0)
                let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
                solver.detectsContactsEverySubstep = true
                try advance(solver)
                try solver.checkCapacity()
                XCTAssertEqual(solver.statistics.contacts, cutoff + extra)
                let colors = solver.propagationContactColors().map { $0.sorted() }
                XCTAssertEqual(colors.flatMap { $0 }.sorted(), Array(0..<(cutoff + extra)))
                schedules.append(colors)
            }
            XCTAssertEqual(schedules[0], schedules[1], "\(cutoff + extra) witnesses")
        }
    }

    func testQueuedFacePatchesIncludeThePartialThreadgroupAndClearOnSeparation() throws {
        var input = ColoredSceneInput(name: "65 face patches")
        input.gravity = .zero
        input.options.contactReductionPolicy = .allWitnesses
        input.bodies = [body(at: SIMD3(0, 0, 0.099))]
        var slab = input.box(body: -1, pose: .init(), halfExtents: SIMD3(4, 1, 0.05), friction: 0)
        slab.group = 1
        input.shapes = [slab]
        var box = input.box(body: 0, pose: .init(), halfExtents: SIMD3(repeating: 0.05), friction: 0)
        box.group = 1
        for i in -32...32 {
            box.pose.position.x = 0.11 * Double(i)
            input.shapes.append(box)
        }
        let (solver, reference) = try solvers(input, comparing: "PACK_MANIFOLDS")
        try compareFrame(solver, reference)
        XCTAssertEqual(solver.statistics.peakPairs, 65)
        XCTAssertEqual(solver.statistics.contacts, 65 * 4)
        solver.gravity.z = 100
        reference.gravity.z = 100
        for _ in 0..<5 { try compareFrame(solver, reference) }
        XCTAssertEqual(solver.statistics.contacts, 0)
    }

    func testSkewEdgesRejectSeparatedPairsAndKeepEveryHitWhenThePatchQueueFills() throws {
        let rotation =
            simd_quatd(angle: .pi / 4, axis: SIMD3(0, 0, 1))
            * simd_quatd(angle: -.pi / 4, axis: SIMD3(0, 1, 0))
        let x = SIMD3<Double>(1, 0, 0)
        let normal = simd_normalize(simd_cross(x, rotation.act(x)))
        // Both long edges project to zero on their common normal. Only the two
        // short axes of each box contribute to the center distance at first contact.
        let local = rotation.inverse.act(normal)
        let touching = 0.03 * (abs(normal.y) + abs(normal.z) + abs(local.y) + abs(local.z))
        for offset in [0.01, -0.01] {
            var input = ColoredSceneInput(name: "skew rods")
            input.gravity = .zero
            input.options.contactReductionPolicy = .allWitnesses
            input.options.maxContacts = 8192
            input.bodies = [body(at: normal * (touching + offset))]
            var rod = input.box(body: -1, pose: .init(), halfExtents: SIMD3(1, 0.03, 0.03), friction: 0)
            rod.group = 1
            // 65 x 65 one-point patches fit the contact buffer. Their larger job
            // records exceed its temporary queue, so some pairs must finish inline.
            let copies = 65
            input.shapes = Array(repeating: rod, count: copies)
            rod.body = 0
            rod.pose.rotation = rotation.vector
            input.shapes += Array(repeating: rod, count: copies)
            let (solver, reference) = try solvers(input, comparing: "PACK_MANIFOLDS")
            try compareFrame(solver, reference)
            XCTAssertEqual(solver.statistics.peakPairs, copies * copies, "the broad phase admits both cases")
            XCTAssertEqual(solver.statistics.peakDetectedContacts, offset > 0 ? 0 : copies * copies)
        }
    }

    func testPairCapacityReportsDemandAndRejectsTheNextStep() throws {
        var input = spheresOnPlane(33)
        input.options.maxPairs = 32
        let solver = try ColoredSolver(
            scene: ColoredScenePacker.pack(input),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try advance(solver)
        XCTAssertEqual(solver.statistics.peakPairs, 33)
        func checkError(_ error: Error) {
            guard case ColoredSolverError.capacity(let reason) = error else { return XCTFail("\(error)") }
            XCTAssertTrue(reason.contains("solver.max_pairs"), reason)
        }
        XCTAssertThrowsError(try solver.checkCapacity(), "", checkError)
        XCTAssertThrowsError(try solver.step(), "", checkError)
        XCTAssertEqual(solver.frame, 1)
        // Remove one eligible pair and reuse the same solver at its exact limit.
        input.excludedShapePairs = [(0, 33)]
        try solver.reset(initialStateOf: ColoredScenePacker.pack(input))
        try advance(solver)
        try solver.checkCapacity()
        XCTAssertEqual(solver.statistics.peakPairs, 32)

        input.excludedShapePairs = []
        input.options.constraintFamilies = .init()
        let deferred = try ColoredSolver(scene: ColoredScenePacker.pack(input),
                                         device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try deferred.advance(frames: 2, substeps: 1, dt: 1.0 / 240)
        XCTAssertEqual(deferred.constraintOverflow(), [8, 8])
        XCTAssertThrowsError(try deferred.checkConstraintCapacity())
        deferred.resetConstraintFlags(mask: [true, false])
        XCTAssertEqual(deferred.constraintOverflow(), [0, 8])
        XCTAssertEqual(solver.statistics.peakDetectedContacts, 32)
    }

    func testZeroGapConvexCylinderSettlesWithoutRocking() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let sides = 24
        let radius: Float = 0.05
        let halfHeight: Float = 0.05
        let bottom = (0..<sides).map { i -> SIMD3<Float> in
            let a = Float(i) / Float(sides) * 2 * .pi
            return SIMD3(radius * cos(a), radius * sin(a), -halfHeight)
        }
        let top = (0..<sides).map { i -> SIMD3<Float> in
            let a = Float(i) / Float(sides) * 2 * .pi
            return SIMD3(radius * cos(a), radius * sin(a), halfHeight)
        }
        let vertices = bottom + top
        var facePlanes: [SIMD4<Float>] = [SIMD4(0, 0, -1, halfHeight), SIMD4(0, 0, 1, halfHeight)]
        var faceStart: [UInt32] = [0]
        var faceVertices: [UInt32] = (0..<sides).reversed().map(UInt32.init)
        faceStart.append(UInt32(faceVertices.count))
        faceVertices += (0..<sides).map { UInt32(sides + $0) }
        faceStart.append(UInt32(faceVertices.count))
        for i in 0..<sides {
            let next = (i + 1) % sides
            let a = bottom[i], b = bottom[next], c = top[next]
            let normal = simd_normalize(simd_cross(b - a, c - a))
            facePlanes.append(SIMD4(normal, simd_dot(normal, a)))
            faceVertices += [UInt32(i), UInt32(next), UInt32(sides + next), UInt32(sides + i)]
            faceStart.append(UInt32(faceVertices.count))
        }

        let mass = Double(Float.pi * radius * radius * (2 * halfHeight) * 500)
        let ixx = mass * (3 * Double(radius * radius) + Double((2 * halfHeight) * (2 * halfHeight))) / 12
        let izz = 0.5 * mass * Double(radius * radius)
        let initialTilt = 0.05 * Double.pi / 180
        let initialRotation = simd_quatd(angle: initialTilt, axis: SIMD3(0, 1, 0))

        for onBox in [false, true] {
            var input = ColoredSceneInput(name: onBox ? "zero-gap-cylinder-on-box" : "zero-gap-cylinder-on-plane")
            input.gravity = SIMD3(0, 0, -9.81)
            input.substeps = 4
            input.bodies = [
                .init(
                    mass: mass,
                    inertia: [ixx, 0, 0, 0, ixx, 0, 0, 0, izz],
                    centreOfMass: .zero,
                    pose: .init(
                        position: SIMD3(0, 0, Double(halfHeight) + 0.0005),
                        rotation: initialRotation.vector))
            ]
            var cylinder = ColoredSceneInput.Shape(body: 0, pose: .init(), geometry: .convexHull, friction: 0.5)
            cylinder.hull = input.addHull(
                vertices: vertices, facePlanes: facePlanes,
                faceStart: faceStart, faceVertices: faceVertices)
            cylinder.group = 1
            cylinder.gap = 0

            var support: ColoredSceneInput.Shape
            if onBox {
                support = input.box(
                    body: -1, pose: .init(position: SIMD3(0, 0, -0.1)),
                    halfExtents: SIMD3(1, 1, 0.1), friction: 0.5)
                support.group = 1
            } else {
                support = ColoredSceneInput.plane(friction: 0.5)
            }
            support.gap = 0
            input.shapes = [support, cylinder]

            let solver = try ColoredSolver(
                scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            var maxTiltDegrees = 0.0
            var maxLateVerticalSpeed = 0.0
            let totalFrames = 120
            for frame in 0..<totalFrames {
                try advance(solver)
                let orientation = solver.bodyFrame(0, world: 0).orientation
                let q = simd_quatd(
                    ix: Double(orientation.x), iy: Double(orientation.y),
                    iz: Double(orientation.z), r: Double(orientation.w))
                let up = q.act(SIMD3(0, 0, 1))
                let tiltDegrees = acos(min(1, max(-1, up.z))) * 180 / .pi
                maxTiltDegrees = max(maxTiltDegrees, tiltDegrees)
                if frame >= totalFrames / 2 {
                    let twists = try solver.bodyTwists(world: 0)
                    maxLateVerticalSpeed = max(maxLateVerticalSpeed, abs(Double(twists[0].linear.z)))
                }
            }
            let label = onBox ? "box" : "plane"
            XCTAssertLessThan(maxTiltDegrees, 1.0, "\(label) cylinder rocked: max tilt \(maxTiltDegrees) deg")
            XCTAssertLessThan(maxLateVerticalSpeed, 0.02, "\(label) cylinder bounced: max late |vz| \(maxLateVerticalSpeed) m/s")
        }
    }
}
