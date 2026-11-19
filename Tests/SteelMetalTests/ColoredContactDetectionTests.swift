import Metal
@testable import SteelMetal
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
        XCTAssertEqual(solver.statistics.peakDetectedContacts, 32)
    }
}
