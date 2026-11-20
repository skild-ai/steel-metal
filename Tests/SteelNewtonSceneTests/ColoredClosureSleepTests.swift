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
