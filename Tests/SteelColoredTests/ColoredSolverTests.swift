import Metal
@testable import SteelColored
import XCTest

final class ColoredSolverTests: XCTestCase {
    private func solver(_ folder: URL) throws -> ColoredSolver {
        try ColoredSolver(scene: try ColoredScenePacker.pack(sceneFolder: folder), device: try XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
    }

    private func poses(_ solver: ColoredSolver) -> [Float] {
        let floats = solver.poses.contents().bindMemory(to: Float.self, capacity: solver.scene.bodyCount * 8)
        return (0..<solver.scene.bodyCount * 8).map { floats[$0] }
    }

    private func step(_ solver: ColoredSolver, frames: Int) throws {
        for _ in 0..<frames {
            let commands = try solver.step()
            commands.waitUntilCompleted()
            XCTAssertNil(commands.error)
        }
    }

    /// The same scene stepped twice gives the same poses bit for bit, and so does a reset.
    func testAStepRepeatsExactly() throws {
        for name in ["kinematic", "ragdoll", "linkages"] {
            let first = try solver(ColoredFixtures.scene(name)), second = try solver(ColoredFixtures.scene(name))
            try step(first, frames: 60)
            try step(second, frames: 60)
            XCTAssertEqual(poses(first), poses(second), "\(name) is not repeatable")
            XCTAssertTrue(poses(first).allSatisfy(\.isFinite), name)
            first.reset()
            try step(first, frames: 60)
            XCTAssertEqual(poses(first), poses(second), "\(name) differs after a reset")
        }
    }

    /// A scene with a free-floating articulation repeats while the keep-warm kernel shares the GPU.
    /// That kernel changes how the frame's threads are scheduled, which is what exposes a loop that
    /// reads what another thread is still writing: the damping of a floating root's angular rate
    /// once raced with the store of that rate, and one run in six of a scene differed. A race
    /// shows in some runs only, so this compares several.
    func testAFloatingArticulationRepeatsBesideTheKeepWarmKernel() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let scene = try ColoredScenePacker.pack(sceneFolder: ColoredFixtures.scene("ragdoll"))
        var outcomes = Set<[Float]>()
        for _ in 0..<8 {
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: true)
            try step(solver, frames: 90)
            outcomes.insert(poses(solver))
        }
        XCTAssertEqual(outcomes.count, 1, "the ragdoll ended in \(outcomes.count) different states over 8 runs")
    }

    /// A scene stepped in one threadgroup and the same scene with prepare and the solve sequenced
    /// over many threadgroups, as large scenes are, give the same poses bit for bit on these
    /// scenes. The two forms do the same arithmetic, but their kernels are compiled with fast
    /// math, which rounds some expressions differently in each: scenes with many contacts (a
    /// pile, a tower) differ in a float's last bit, so they are not compared here.
    func testBothFormsOfTheStepAgree() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for folder in [ColoredFixtures.scene("ragdoll"), ColoredFixtures.scene("linkages"), ColoredFixtures.golden("box_drop")] {
            let file = try ColoredSceneFile(folder: folder)
            let one = try ColoredSolver(scene: try ColoredScenePacker.pack(file, sequenced: false), device: device, keepsGPUWarm: false)
            let many = try ColoredSolver(scene: try ColoredScenePacker.pack(file, sequenced: true), device: device, keepsGPUWarm: false)
            try step(one, frames: 90)
            try step(many, frames: 90)
            XCTAssertEqual(poses(one), poses(many), "\(folder.lastPathComponent): the two forms differ")
        }
    }

    /// A dropped box comes to rest on the ground: it neither falls through nor keeps moving.
    func testADroppedBoxComesToRest() throws {
        let solver = try solver(ColoredFixtures.golden("box_drop"))
        try step(solver, frames: 180)
        let settled = solver.bodyFrame(0).position
        try step(solver, frames: 30)
        let later = solver.bodyFrame(0).position
        XCTAssertGreaterThan(settled.z, 0.01)
        XCTAssertLessThan(settled.z, 1.0)
        XCTAssertEqual(settled.z, later.z, accuracy: 1e-3)
    }

    func testSubstepsAndIterationsChangeWhileRunning() throws {
        let solver = try solver(ColoredFixtures.scene("kinematic"))
        XCTAssertTrue(solver.iterationsAreAdjustable)
        solver.substeps = 2
        solver.iterations = 6
        try step(solver, frames: 30)
        XCTAssertTrue(poses(solver).allSatisfy(\.isFinite))
        XCTAssertEqual(solver.frame, 30)
    }
}
