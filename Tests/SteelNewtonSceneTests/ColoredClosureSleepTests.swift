import Metal
@testable import SteelMetal
import XCTest

final class ColoredClosureSleepTests: XCTestCase {
    private func fixture(quietTime: Double) throws -> ColoredSolver {
        var input = ColoredSceneInput(name: "closure sleep islands")
        input.gravity = .zero
        input.options.sleeping = true
        input.options.sleepQuietTime = quietTime
        for b in 0..<3 {
            let position = SIMD3<Double>(Double(b) * 2, 0, 0)
            input.bodies.append(
                .init(
                    mass: 1, inertia: [1, 0, 0, 0, 1, 0, 0, 0, 1], centreOfMass: .zero, pose: .init(position: position))
            )
            let shape = input.sphere(body: b, pose: .init(), radius: 0.1, friction: 0.5)
            input.shapes.append(shape)
        }
        input.closures = [.init(bodyA: 0, bodyB: 1, anchorA: SIMD3(1, 0, 0), anchorB: SIMD3(-1, 0, 0))]
        return try ColoredSolver(
            scene: ColoredScenePacker.pack(input),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
    }

    private func step(_ solver: ColoredSolver) throws {
        let command = try solver.step()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
    }

    func testMaskedWarmTablesKeepOtherWorldsProbeChainsAndAnchors() throws {
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for movingGlobal in [false, true] {
            var input = ColoredSceneInput(name: "warm contacts in two worlds")
            input.localWorldCount = 2
            for w in [-1, 0, 1] {
                let b = input.bodies.count
                var body = ColoredSceneInput.Body(mass: 1, inertia: [1,0,0,0,1,0,0,0,1],
                    centreOfMass: .zero, pose: .init())
                body.world = w
                body.kinematic = w < 0 && !movingGlobal
                input.bodies.append(body)
                input.shapes.append(input.sphere(body: b, pose: .init(), radius: 0.1, friction: 0.5))
            }
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: gpu, keepsGPUWarm: false)
            let points = packed.capacity.warmStartHash, anchors = packed.capacity.anchorHash
            let rows = packed.capacity.contacts + packed.capacity.articulationRows
            let words = Int(packed.constants["AVN"]!), records = Int(packed.constants["AVCOUNT"]!)
            let keys = 10 * points, values = keys + 2 * anchors, identities = values + 2 * words * records
            let origin = [UInt32](repeating: 0, count: packed.buffers[.warmStart]!.size / 4)
            for (mask, global) in [([true, false], false), ([false, false], true)] {
                var table = origin
                for g in 0..<2 {
                    for slot in 0..<2 {
                        // Slot 0 is local world 0, slot 1 local world 1. Both generations use
                        // adjacent slots so deleting the first key would break the probe chain.
                        let p = g * points + slot, a = g * anchors + slot, identity = identities + 3 * (g * rows + slot)
                        table[p] = UInt32(slot + 1)
                        table[identity] = UInt32(slot + 1)
                        table[identity + 1] = UInt32(slot + 1)
                        table[2 * points + 4 * p] = 123
                        table[keys + a] = UInt32(slot + 1)
                        // Global support to world-0 body, then a world-1-only anchor.
                        table[values + words * (g * records + slot) + 1] = 5
                        table[values + words * (g * records + slot)] = slot == 0 ? 1 | (2 << 16) : 3 | (3 << 16)
                    }
                }
                table.withUnsafeMutableBufferPointer {
                    solver.clearSelectedWarmHistory($0.baseAddress!, worlds: mask, global: global, bodyOwners: [-1, 0, 1])
                }
                for g in 0..<2 {
                    XCTAssertEqual(table[g * points], 1)
                    XCTAssertEqual(table[g * points + 1], 2)
                    XCTAssertEqual(table[2 * points + 4 * g * points], !global || movingGlobal ? 0 : 123)
                    XCTAssertEqual(table[2 * points + 4 * (g * points + 1)], 123)
                    XCTAssertEqual(table[keys + g * anchors], 1)
                    XCTAssertEqual(table[values + words * g * records + 1], 0)
                    XCTAssertEqual(table[values + words * (g * records + 1) + 1], 5)
                }
            }
        }
    }

    func testCombinedWorldResetKeepsSharedSupportMotionAndUnselectedSleep() throws {
        var input = ColoredSceneInput(name: "two worlds on one global support")
        input.localWorldCount = 2
        input.gravity = SIMD3(0, 0, -10)
        input.options.sleeping = true
        input.options.sleepQuietTime = 0.03
        let inertia: [Double] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        let origin = ColoredSceneInput.Pose()
        for b in 0..<3 {
            var body = ColoredSceneInput.Body(mass: 1, inertia: inertia, centreOfMass: .zero,
                pose: .init(position: b == 0 ? .zero : SIMD3(Double(b) - 1.5, 0, 0.15)))
            body.world = b - 1
            body.kinematic = b == 0
            input.bodies.append(body)
            var shape = b == 0 ? input.box(body: b, pose: origin, halfExtents: SIMD3(2, 1, 0.05), friction: 0.5)
                               : input.sphere(body: b, pose: origin, radius: 0.1, friction: 0.5)
            shape.world = body.world
            shape.group = 1
            input.shapes.append(shape)
        }
        let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: gpu, keepsGPUWarm: false)
        for _ in 0..<40 { try solver.advance(frames: 1, substeps: 1, dt: 0.01) }
        XCTAssertEqual(Array(solver.bodyAwake().suffix(2)), [false, false])
        XCTAssertGreaterThanOrEqual(solver.statistics.peakDetectedContacts, 2)
        let positions = solver.bodyPoses(world: 0), time = solver.time
        try solver.resetHistory(worldMask: [true, false, false])
        XCTAssertEqual(Array(solver.bodyAwake().suffix(2)), [true, false])
        XCTAssertEqual(solver.bodyPoses(world: 0), positions)
        XCTAssertEqual(solver.time, time)
        for _ in 0..<12 { try solver.advance(frames: 1, substeps: 1, dt: 0.01) }
        XCTAssertEqual(Array(solver.bodyAwake().suffix(2)), [false, false])
        let left = solver.bodyFrame(1).position, right = solver.bodyFrame(2).position
        input.bodies[0].pose.position.z += 0.01
        try solver.resetState(from: ColoredScenePacker.pack(input), worldMask: [false, false, true])
        XCTAssertEqual(solver.bodyFrame(0).position.z, 0.01, accuracy: 1e-7)
        XCTAssertEqual(solver.bodyFrame(1).position, left)
        XCTAssertEqual(solver.bodyFrame(2).position, right)
        XCTAssertEqual(Array(solver.bodyAwake().suffix(2)), [false, false])
        try solver.advance(frames: 1, substeps: 1, dt: 0.01)
        XCTAssertEqual(Array(solver.bodyAwake().suffix(2)), [true, true])
    }

    func testClosureOwnersStayAwakeAndIndependentBodySleeps() throws {
        for quietTime in [0.0, 2.0 / 60] {
            let solver = try fixture(quietTime: quietTime)
            for _ in 0..<4 { try step(solver) }
            XCTAssertEqual(solver.bodyAwake(), [true, true, false])
            solver.setPick(body: 2, localPoint: .zero, target: SIMD3<Float>(4, 0, 0))
            try step(solver)
            XCTAssertEqual(solver.bodyAwake(), [true, true, true])
            solver.releasePick()
            solver.reset()
            XCTAssertEqual(solver.bodyAwake(), [true, true, true])
        }
    }

    func testUnsupportedIslandCannotSleepAtZeroQuietTime() throws {
        let solver = try fixture(quietTime: 0)
        solver.gravity = SIMD3(0, 0, -9.81)
        try step(solver)
        XCTAssertEqual(solver.bodyAwake(), [true, true, true])
    }
}
