import Metal
@testable import SteelMetal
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
            let positions = [Float](repeating: Float(world) * 0.01, count: packed.jointLayout.dof.count)
            let velocities = [Float](repeating: 0, count: positions.count)
            batch.setDriveTargets(positions: positions, velocities: velocities, world: world)
            separate[world].setDriveTargets(positions: positions, velocities: velocities)
        }
        // Explicitly divergent states catch accidental plane aliasing even where baked
        // targets overwrite controls or the scene has no active drives.
        if folder.lastPathComponent == "box_drop" {
            for world in 0..<worlds {
                let delta = Float(world) * 0.25
                let plane = batch.poses.contents() + world * (batch.poses.length / worlds)
                plane.assumingMemoryBound(to: Float.self)[2] += delta
                separate[world].poses.contents().assumingMemoryBound(to: Float.self)[2] += delta
            }
            if worlds > 1 { XCTAssertNotEqual(batch.bodyPoses(world: 0), batch.bodyPoses(world: 1)) }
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
                var aq = [Float](repeating: 0, count: packed.jointLayout.coordinate.count)
                var av = [Float](repeating: 0, count: packed.jointLayout.dof.count)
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
