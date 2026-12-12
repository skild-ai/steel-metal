// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import Solver
import XCTest

final class ColoredEncodedStepTests: XCTestCase {
    func testEncodeStepIntoCallerCommandBufferMatchesAdvance() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let body = SteelBody(mass: 1, inertia: SIMD3(repeating: 0.01), shape: .sphere(radius: 0.1))
        let tree = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
        let model = SteelModel(articulations: [tree], worlds: 1)
        var initial = SteelState(model: model)
        initial.q[2] = 0.5

        var options = SteelOptions()
        options.iterations = 8
        let input = try ColoredSceneInput(
            name: "encode_step_parity", model: model, state: initial,
            options: options, frameDuration: 4.0 / 240.0, substeps: 4)
        let packed = try ColoredScenePacker.pack(input)

        let refSolver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 2)
        let encSolver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 2)

        let dt: Float = 1.0 / 240.0
        try refSolver.advance(frames: 3, substeps: 4, dt: dt)

        guard let queue = device.makeCommandQueue(), let cmd = queue.makeCommandBuffer() else {
            XCTFail("failed to create Metal command buffer")
            return
        }
        var beforeIndices: [Int] = []
        var afterIndices: [Int] = []
        try encSolver.encodeStep(
            into: cmd, substeps: 12, dt: dt, frameSubsteps: 4,
            beforeSubstep: { _, index in beforeIndices.append(index) },
            afterSubstep: { _, index in afterIndices.append(index) })
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertNil(cmd.error)
        try encSolver.checkCapacity()

        XCTAssertEqual(beforeIndices, Array(0..<12))
        XCTAssertEqual(afterIndices, Array(0..<12))

        var refState = SteelState(
            q: Array(repeating: 0, count: 2 * model.coordCount),
            qd: Array(repeating: 0, count: 2 * model.dofCount),
            targetPos: Array(repeating: 0, count: 2 * model.dofCount),
            targetVel: Array(repeating: 0, count: 2 * model.dofCount))
        var encState = refState
        refSolver.download(into: &refState)
        encSolver.download(into: &encState)

        XCTAssertEqual(encState.time, refState.time, accuracy: 1e-6)
        for i in refState.q.indices {
            XCTAssertEqual(encState.q[i], refState.q[i], accuracy: 1e-6, "q[\(i)] mismatch")
        }
        for i in refState.qd.indices {
            XCTAssertEqual(encState.qd[i], refState.qd[i], accuracy: 1e-6, "qd[\(i)] mismatch")
        }
    }
}
