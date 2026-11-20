import Metal
import SteelMetal
import SteelNewtonScene
import SteelSceneIO
import XCTest

final class ColoredIndependentBatchTests: XCTestCase {
    private func compare(_ folder: URL, disableContactWarmStart: Bool = false) throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var input = try ColoredSceneInput(newtonScene: SteelScene.load(from: folder))
        if disableContactWarmStart { input.options.warmStart = false }
        let (packed, worlds) = try ColoredScenePacker.packReplicas(input, worlds: 3)
        XCTAssertEqual(worlds, 3)
        let batch = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: worlds)
        let separate = try (0..<worlds).map { _ in
            try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        }
        let shared: any SteelSolving = batch
        XCTAssertEqual(shared.worldCount, worlds)
        let stride = shared.bodiesPerWorld + 1
        let length = worlds * stride * MemoryLayout<SIMD4<Float>>.stride
        let poses = SteelPoseTarget(
            positions: try XCTUnwrap(device.makeBuffer(length: length, options: .storageModeShared)),
            rotations: try XCTUnwrap(device.makeBuffer(length: length, options: .storageModeShared)), posesPerWorld: stride)
        let xyz = poses.positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let xyzw = poses.rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let sentinel = SIMD4<Float>(repeating: -123)
        let q = [Float](repeating: 0, count: worlds * batch.jointCoordinateCount)
        let v = [Float](repeating: 0, count: worlds * batch.jointDofCount)
        var state = SteelState(q: q, qd: v, targetPos: v, targetVel: v)
        for world in 0..<worlds {
            xyz[(world + 1) * stride - 1] = sentinel
            xyzw[(world + 1) * stride - 1] = sentinel
            let target = [Float](repeating: Float(world) * 0.01, count: batch.jointDofCount)
            let rate = [Float](repeating: 0, count: target.count)
            // Exercise free-body force scatter on the single box. The cup fixture has
            // light packing pieces whose authored motion comes entirely from contact.
            let torque = folder.lastPathComponent == "box_drop" ? target : rate
            let range = world * batch.jointDofCount..<(world + 1) * batch.jointDofCount
            state.targetPos.replaceSubrange(range, with: target)
            state.targetVel.replaceSubrange(range, with: rate)
            state.appliedTau.replaceSubrange(range, with: torque)
            var single = SteelState(q: [], qd: target, targetPos: target, targetVel: rate)
            single.appliedTau = torque
            try separate[world].uploadControls(single)
        }
        try shared.uploadControls(state)
        // A viewer pull acts on world zero. Each single-world solver is its replica's oracle.
        if folder.lastPathComponent == "box_drop" {
            let target = batch.bodyFrame(0).position + SIMD3<Float>(1, 0, 0)
            let pull = SteelPull(body: 0, localPoint: .zero, target: target)
            XCTAssertTrue(batch.setPull(pull))
            XCTAssertTrue(separate[0].setPull(pull))
        }
        shared.download(into: &state)
        let initialState = state
        for frame in 0..<8 {
            let commands = try batch.step()
            commands.waitUntilCompleted()
            XCTAssertNil(commands.error)
            try shared.publishPoses(into: poses)
            shared.download(into: &state)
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
                for body in 0..<shared.bodiesPerWorld {
                    let expected = separate[world].bodyFrame(body)
                    XCTAssertEqual(xyz[world * stride + body], SIMD4(expected.position, 0), context)
                    XCTAssertEqual(xyzw[world * stride + body], expected.orientation, context)
                }
                XCTAssertEqual(xyz[(world + 1) * stride - 1], sentinel)
                XCTAssertEqual(xyzw[(world + 1) * stride - 1], sentinel)
                XCTAssertEqual(Array(state.q[world * aq.count..<(world + 1) * aq.count]), bq, context)
                XCTAssertEqual(Array(state.qd[world * av.count..<(world + 1) * av.count]), bv, context)
                XCTAssertEqual(aq, bq, context)
                XCTAssertEqual(av, bv, context)
                XCTAssertTrue((aq + av).allSatisfy(\.isFinite), context)
                XCTAssertEqual(batch.statistics(world: world).contacts, separate[world].statistics.contacts, context)
                XCTAssertEqual(batch.statistics(world: world).colors, separate[world].statistics.colors, context)
                try separate[world].checkCapacity()
            }
            try batch.checkCapacity()
        }
        if folder.lastPathComponent == "box_drop" {
            XCTAssertNotEqual(batch.bodyPoses(world: 0), batch.bodyPoses(world: 1))
            XCTAssertTrue(batch.setPull(nil))
            XCTAssertTrue(separate[0].setPull(nil))
        }
        var invalid = initialState
        invalid.q[batch.jointCoordinateCount] += 1
        let before = (0..<worlds).map { batch.bodyPoses(world: $0) }
        XCTAssertThrowsError(try shared.upload(invalid))
        XCTAssertEqual((0..<worlds).map { batch.bodyPoses(world: $0) }, before)
        try shared.upload(initialState)
        shared.download(into: &state)
        XCTAssertEqual(state.q, initialState.q)
        XCTAssertEqual(state.qd, initialState.qd)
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
        try batch.checkCapacity()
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

    func testCupWithColdContacts() throws {
        guard let root = ProcessInfo.processInfo.environment["STEEL_COLORED_SCENES"] else {
            throw XCTSkip("set STEEL_COLORED_SCENES to exported scenes for cup validation")
        }
        try compare(URL(fileURLWithPath: root).appendingPathComponent("cup_unpacking"), disableContactWarmStart: true)
    }
}
