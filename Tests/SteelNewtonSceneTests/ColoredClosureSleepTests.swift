// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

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

    func testCombinedWorldResetClearsThePlaneHistoryAndKeepsUnselectedState() throws {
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
        // History is per batch plane: selecting one local world clears the whole plane's history.
        try solver.resetHistory(worldMask: [true, false, false])
        XCTAssertEqual(Array(solver.bodyAwake().suffix(2)), [true, true])
        XCTAssertEqual(solver.bodyPoses(world: 0), positions)
        XCTAssertEqual(solver.time, time)
        for _ in 0..<12 { try solver.advance(frames: 1, substeps: 1, dt: 0.01) }
        XCTAssertEqual(Array(solver.bodyAwake().suffix(2)), [false, false])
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
