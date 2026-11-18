import Metal
import SteelMetal
import SteelNewtonScene
import SteelSceneIO
import XCTest

final class ColoredIndependentBatchTests: XCTestCase {
    private func compare(_ folder: URL) throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let input = try ColoredSceneInput(newtonScene: SteelScene.load(from: folder))
        let (packed, worlds) = try ColoredScenePacker.packReplicas(input, worlds: 3)
        XCTAssertEqual(worlds, 3)
        let batch = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: worlds)
        let separate = try (0..<worlds).map { _ in
            try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        }
        for world in 0..<worlds {
            let positions = [Float](repeating: Float(world) * 0.01, count: batch.jointDofCount)
            let velocities = [Float](repeating: 0, count: positions.count)
            batch.setDriveTargets(positions: positions, velocities: velocities, world: world)
            separate[world].setDriveTargets(positions: positions, velocities: velocities)
        }
        // A viewer pull acts on world zero. Each single-world solver is its replica's oracle.
        if folder.lastPathComponent == "box_drop" {
            let target = batch.bodyFrame(0).position + SIMD3<Float>(1, 0, 0)
            let pull = SteelPull(body: 0, localPoint: .zero, target: target)
            XCTAssertTrue(batch.setPull(pull))
            XCTAssertTrue(separate[0].setPull(pull))
        }
        for frame in 0..<8 {
            let commands = try batch.step()
            commands.waitUntilCompleted()
            XCTAssertNil(commands.error)
            for world in 0..<worlds {
                let one = try separate[world].step()
                one.waitUntilCompleted()
                XCTAssertNil(one.error)
                let context = "\(folder.lastPathComponent), world \(world), frame \(frame)"
                XCTAssertEqual(batch.bodyPoses(world: world), separate[world].bodyPoses(world: 0), context)
                XCTAssertTrue(batch.bodyPoses(world: world).allSatisfy(\.isFinite), context)
                var aq = [Float](repeating: 0, count: batch.jointCoordinateCount)
                var av = [Float](repeating: 0, count: batch.jointDofCount)
                var bq = aq, bv = av
                batch.readJointState(coordinates: &aq, rates: &av, world: world)
                separate[world].readJointState(coordinates: &bq, rates: &bv)
                XCTAssertEqual(aq, bq, context)
                XCTAssertEqual(av, bv, context)
                XCTAssertTrue((aq + av).allSatisfy(\.isFinite), context)
                XCTAssertEqual(batch.statistics(world: world).contacts, separate[world].statistics.contacts, context)
                XCTAssertEqual(batch.statistics(world: world).colors, separate[world].statistics.colors, context)
                separate[world].requireCapacity()
            }
            batch.requireCapacity()
        }
        if folder.lastPathComponent == "box_drop" {
            XCTAssertNotEqual(batch.bodyPoses(world: 0), batch.bodyPoses(world: 1))
            XCTAssertTrue(batch.setPull(nil))
            XCTAssertTrue(separate[0].setPull(nil))
        }
        batch.reset()
        for world in 0..<worlds {
            separate[world].reset()
            XCTAssertEqual(batch.bodyPoses(world: world), separate[world].bodyPoses(world: 0))
        }
        for _ in 0..<8 {
            let command = try batch.step()
            command.waitUntilCompleted()
            XCTAssertNil(command.error)
            for world in 0..<worlds {
                let one = try separate[world].step()
                one.waitUntilCompleted()
                XCTAssertNil(one.error)
                XCTAssertEqual(batch.bodyPoses(world: world), separate[world].bodyPoses(world: 0), "after reset, world \(world)")
            }
        }
        batch.requireCapacity()
    }

    func testRagdollAndFreeBody() throws {
        try compare(ColoredFixtures.scene("ragdoll"))
        try compare(ColoredFixtures.golden("box_drop"))
    }
    func testExplicitSpacingSelectsSharedLayout() throws {
        let input = try ColoredSceneInput(newtonScene: SteelScene.load(from: ColoredFixtures.golden("box_drop")))
        let result = try ColoredScenePacker.packReplicas(input, worlds: 3, spacing: 4)
        XCTAssertEqual(result.batchWorlds, 1)
        XCTAssertEqual(result.scene.bodyCount, 3 * input.bodies.count)
    }

    func testCup() throws {
        guard let root = ProcessInfo.processInfo.environment["STEEL_COLORED_SCENES"] else {
            throw XCTSkip("set STEEL_COLORED_SCENES to exported scenes for cup validation")
        }
        try compare(URL(fileURLWithPath: root).appendingPathComponent("cup_unpacking"))
    }
}
