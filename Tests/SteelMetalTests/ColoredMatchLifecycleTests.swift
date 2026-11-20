import Metal
@testable import SteelMetal
import XCTest

final class ColoredMatchLifecycleTests: XCTestCase {
    private func makeSolver(_ mode: SteelContactMatching, batches: Int, threshold: Float) throws -> ColoredSolver {
        var input = ColoredSceneInput(name: "matching across adaptive collision passes")
        input.gravity = .zero
        input.bodies = [.init(mass: 1, inertia: [1, 0, 0, 0, 1, 0, 0, 0, 1],
                              centreOfMass: .zero, pose: .init(position: SIMD3(0, 0, 0.04999)))]
        input.shapes = [ColoredSceneInput.plane(friction: 0),
                        input.sphere(body: 0, pose: .init(), radius: 0.05, friction: 0)]
        input.shapes[1].group = 1
        input.options.contactMatching = mode
        input.options.contactReductionPolicy = .allWitnesses
        input.options.matchPositionThreshold = threshold
        input.options.matchBodyFrame = false
        return try ColoredSolver(scene: ColoredScenePacker.pack(input),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false, batchWorlds: batches)
    }

    func testResetOfOneReplicaStartsItsContactHistoryAgain() throws {
        let solver = try makeSolver(.latest, batches: 2, threshold: 0.10)
        try solver.advance(frames: 2, substeps: 1, dt: 0.01)
        XCTAssertEqual(try solver.contactMatchReport().current.map(\.previousIndex), [0, 1])
        try solver.reset(worlds: [1: solver.scene])
        XCTAssertEqual(try solver.contactMatchReport().current.map(\.world), [0])
        try solver.advance(frames: 1, substeps: 1, dt: 0.01)
        XCTAssertEqual(try solver.contactMatchReport().current.map(\.previousIndex), [0, -1])
    }

    func testBrokenContactIsReportedUntilNextDetection() throws {
        let solver = try makeSolver(.latest, batches: 1, threshold: 0.0005)
        solver.detectionSlack = 100
        try solver.setWorldGravity([SIMD3(12, 0, 0)])
        try solver.advance(frames: 1, substeps: 4, dt: 0.01)
        let first = try solver.contactMatchReport()
        XCTAssertEqual(first.current.map(\.previousIndex), [-1])
        XCTAssertTrue(first.broken.isEmpty)
        try solver.advance(frames: 1, substeps: 4, dt: 0.01)
        let second = try solver.contactMatchReport()
        XCTAssertEqual(second.current.map(\.previousIndex), [-2])
        XCTAssertEqual(second.broken.map(\.feature), first.current.map(\.feature))
    }

    /// A horizontal acceleration makes one replica request a fresh collision pass while the
    /// other keeps its original sphere-plane witness. A frame contains four collision decisions.
    func testAdaptiveDetectionPreservesEachReplicasLastTwoDetections() throws {
        for mode in [SteelContactMatching.latest, .sticky] {
            for moving in [0, 1] {
                let solver = try makeSolver(mode, batches: 2, threshold: 0.10)
                solver.detectionSlack = 0.001
                var gravity = [SIMD3<Float>](repeating: .zero, count: 2)
                gravity[moving] = SIMD3(12, 0, 0)
                try solver.setWorldGravity(gravity)
                try solver.advance(frames: 1, substeps: 4, dt: 0.01)
                let first = try solver.contactMatchReport()
                XCTAssertEqual(first.current.map(\.world), [0, 1])
                XCTAssertEqual(first.current.filter { $0.world == 1 - moving }.map(\.previousIndex), [-1])
                XCTAssertEqual(first.current.filter { $0.world == moving }.map(\.previousIndex), [0])
                XCTAssertTrue(first.broken.isEmpty)
                try solver.advance(frames: 1, substeps: 4, dt: 0.01)
                let second = try solver.contactMatchReport()
                XCTAssertEqual(second.current.map(\.previousIndex), [0, 1])
                XCTAssertTrue(second.broken.isEmpty)
            }
        }
    }
}
