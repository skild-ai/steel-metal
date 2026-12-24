import Metal
import Scene
import Solver
import Utils
import XCTest

final class SteelSparseRowsTests: XCTestCase {
    func testLargeVirtualRowCapCommitsOnlyInitialPrefix() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.05), shape: .box(F3(0.1, 0.1, 0.1)))
        let art = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
        let model = SteelModel(articulations: [art], worlds: 64)
        let solver = try SteelMetalSolver(
            model: model,
            options: SteelOptions(),
            capacity: SteelCapacity(maxRowsPerWorld: 2048, maxContactPairsPerWorld: 16)
        )

        XCTAssertTrue(solver.usesSparseRowBuffers)
        XCTAssertEqual(solver.mappedRowCapacity, 16)
        XCTAssertGreaterThan(solver.sparseRowVirtualBytes, 0)
        XCTAssertLessThan(solver.sparseRowResidentBytes * 8, solver.sparseRowVirtualBytes)

        var state = SteelState(model: model)
        for w in 0..<64 { state.q[w * 7 + 2] = 0.25 }
        solver.upload(state)
        try solver.run(steps: 20, dt: 1.0 / 120.0)
        solver.download(into: &state)
        XCTAssertEqual(solver.mappedRowCapacity, 16)
        for w in 0..<64 {
            XCTAssertTrue(state.q[w * 7 + 2].isFinite)
            XCTAssertGreaterThan(state.q[w * 7 + 2], 0.05)
        }
    }

    func testDynamicSparseRowGrowReplaysAndMatchesCPU() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        // 8 independent 10-DOF chains per world with active limits + drives -> 160 rows/world
        // (> initial 128 mapped rows), well-conditioned for tight CPU/Metal parity.
        let chainsPerWorld = 8
        let linksPerChain = 10
        var articulations: [SteelArticulation] = []
        for _ in 0..<chainsPerWorld {
            var bodies: [SteelBody] = []
            var joints: [SteelJoint] = []
            for i in 0..<linksPerChain {
                bodies.append(SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .none))
                var j = SteelJoint(type: .prismatic, parent: Int32(i - 1), child: Int32(i), axis: F3(1, 0, 0))
                j.limitLower = -0.001
                j.limitUpper = 0.001
                j.targetKe = 10
                j.targetKd = 1
                j.effortLimit = 5
                joints.append(j)
            }
            articulations.append(SteelArticulation(bodies: bodies, joints: joints))
        }
        let model = SteelModel(articulations: articulations, worlds: 2, gravity: F3(1, 0, -9.81))
        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 0

        let cpu = SteelCPUSolver(
            model: model,
            options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 4)
        )
        var cpuState = SteelState(model: model)
        for _ in 0..<5 { try cpu.stepChecked(&cpuState, dt: 0.01) }

        let metal = try SteelMetalSolver(
            model: model,
            options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 4)
        )
        XCTAssertTrue(metal.usesSparseRowBuffers)
        XCTAssertEqual(metal.mappedRowCapacity, 128)

        var metalState = SteelState(model: model)
        metal.upload(metalState)
        try metal.run(steps: 5, dt: 0.01)
        metal.download(into: &metalState)

        // Must have grown past 128 to cover the 150 active rows, while staying below 512.
        XCTAssertGreaterThanOrEqual(metal.mappedRowCapacity, 150)
        XCTAssertLessThanOrEqual(metal.mappedRowCapacity, 256)
        XCTAssertLessThan(metal.sparseRowResidentBytes, metal.sparseRowVirtualBytes)

        for i in 0..<cpuState.q.count {
            XCTAssertEqual(metalState.q[i], cpuState.q[i], accuracy: 1e-4, "q[\(i)]")
            XCTAssertEqual(metalState.qd[i], cpuState.qd[i], accuracy: 1e-3, "qd[\(i)]")
        }
    }

    private func makeSparseGrowModelAndOptions() -> (SteelModel, SteelOptions, SteelCapacity) {
        let chainsPerWorld = 8
        let linksPerChain = 10
        var articulations: [SteelArticulation] = []
        for _ in 0..<chainsPerWorld {
            var bodies: [SteelBody] = []
            var joints: [SteelJoint] = []
            for i in 0..<linksPerChain {
                bodies.append(SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .none))
                var j = SteelJoint(type: .prismatic, parent: Int32(i - 1), child: Int32(i), axis: F3(1, 0, 0))
                j.limitLower = -0.001
                j.limitUpper = 0.001
                j.targetKe = 10
                j.targetKd = 1
                j.effortLimit = 5
                joints.append(j)
            }
            articulations.append(SteelArticulation(bodies: bodies, joints: joints))
        }
        let model = SteelModel(articulations: articulations, worlds: 2, gravity: F3(1, 0, -9.81))
        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 0
        let capacity = SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 4)
        return (model, options, capacity)
    }

    func testResidentNonblockingRunMatchesBlockingAcrossSparseGrowth() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        let (model, options, capacity) = makeSparseGrowModelAndOptions()

        let initState = SteelState(model: model)
        // Single 5-step nonblocking run vs blocking run.
        let blocking1 = try SteelResidentSolver(model: model, initialState: initState, options: options, capacity: capacity)
        try blocking1.run(steps: 5, dt: 0.01, waitUntilCompleted: true)
        var blockingState1 = SteelState(model: model)
        try blocking1.download(into: &blockingState1)

        let async1 = try SteelResidentSolver(model: model, initialState: initState, options: options, capacity: capacity)
        try async1.run(steps: 5, dt: 0.01, waitUntilCompleted: false)
        try async1.synchronize()
        var asyncState1 = SteelState(model: model)
        try async1.download(into: &asyncState1)

        XCTAssertEqual(async1.stepCount, blocking1.stepCount)
        XCTAssertEqual(async1.stepCount, 5)
        XCTAssertGreaterThan(blockingState1.qd.map(abs).max() ?? 0, 1e-3)
        XCTAssertEqual(asyncState1.q, blockingState1.q)
        XCTAssertEqual(asyncState1.qd, blockingState1.qd)

        // Two queued 5-step nonblocking runs vs blocking 10 steps.
        let blocking2 = try SteelResidentSolver(model: model, initialState: initState, options: options, capacity: capacity)
        try blocking2.run(steps: 5, dt: 0.01, waitUntilCompleted: true)
        try blocking2.run(steps: 5, dt: 0.01, waitUntilCompleted: true)
        var blockingState2 = SteelState(model: model)
        try blocking2.download(into: &blockingState2)

        let async2 = try SteelResidentSolver(model: model, initialState: initState, options: options, capacity: capacity)
        try async2.run(steps: 5, dt: 0.01, waitUntilCompleted: false)
        try async2.run(steps: 5, dt: 0.01, waitUntilCompleted: false)
        try async2.synchronize()
        var asyncState2 = SteelState(model: model)
        try async2.download(into: &asyncState2)

        XCTAssertEqual(async2.stepCount, blocking2.stepCount)
        XCTAssertEqual(async2.stepCount, 10)
        XCTAssertEqual(asyncState2.q, blockingState2.q)
        XCTAssertEqual(asyncState2.qd, blockingState2.qd)
    }

    func testResidentCallbacksExecuteExactlyOncePerStepUnderSparseCapacity() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        let (model, options, capacity) = makeSparseGrowModelAndOptions()
        let initState = SteelState(model: model)
        let reference = try SteelResidentSolver(model: model, initialState: initState, options: options, capacity: capacity)
        try reference.run(steps: 5, dt: 0.01, waitUntilCompleted: true)
        var refState = SteelState(model: model)
        try reference.download(into: &refState)

        let resident = try SteelResidentSolver(model: model, initialState: initState, options: options, capacity: capacity)

        let slotCount = 16
        guard let src = resident.device.makeBuffer(length: 4, options: .storageModeShared),
              let beforeBuf = resident.device.makeBuffer(length: slotCount * 4, options: .storageModeShared),
              let afterBuf = resident.device.makeBuffer(length: slotCount * 4, options: .storageModeShared)
        else {
            XCTFail("Failed to allocate callback verification buffers")
            return
        }
        src.contents().assumingMemoryBound(to: UInt32.self).pointee = 1
        memset(beforeBuf.contents(), 0, beforeBuf.length)
        memset(afterBuf.contents(), 0, afterBuf.length)

        var beforeSteps: [Int] = []
        var afterSteps: [Int] = []
        var beforeWriteIdx = 0
        var afterWriteIdx = 0

        try resident.run(
            steps: 5, dt: 0.01, waitUntilCompleted: true,
            beforeStep: { cmd, _, step in
                beforeSteps.append(step)
                let slot = beforeWriteIdx
                beforeWriteIdx += 1
                if slot < slotCount, let blit = cmd.makeBlitCommandEncoder() {
                    blit.copy(from: src, sourceOffset: 0, to: beforeBuf, destinationOffset: slot * 4, size: 4)
                    blit.endEncoding()
                }
            },
            afterStep: { cmd, _, step in
                afterSteps.append(step)
                let slot = afterWriteIdx
                afterWriteIdx += 1
                if slot < slotCount, let blit = cmd.makeBlitCommandEncoder() {
                    blit.copy(from: src, sourceOffset: 0, to: afterBuf, destinationOffset: slot * 4, size: 4)
                    blit.endEncoding()
                }
            }
        )

        XCTAssertEqual(beforeSteps, [0, 1, 2, 3, 4])
        XCTAssertEqual(afterSteps, [0, 1, 2, 3, 4])
        let beforePtr = beforeBuf.contents().assumingMemoryBound(to: UInt32.self)
        let afterPtr = afterBuf.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0..<slotCount {
            let expected: UInt32 = i < 5 ? 1 : 0
            XCTAssertEqual(beforePtr[i], expected, "beforeStep GPU slot \(i)")
            XCTAssertEqual(afterPtr[i], expected, "afterStep GPU slot \(i)")
        }

        var cbState = SteelState(model: model)
        try resident.download(into: &cbState)
        XCTAssertEqual(cbState.q, refState.q)
        XCTAssertEqual(cbState.qd, refState.qd)
    }

    func testResidentCompletionEventSignalsOnlyAfterAllStepsComplete() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        let (model, options, capacity) = makeSparseGrowModelAndOptions()
        let initState = SteelState(model: model)
        let resident = try SteelResidentSolver(
            model: model, initialState: initState, options: options, capacity: capacity)

        guard let event = resident.device.makeSharedEvent(),
              let secondQueue = resident.device.makeCommandQueue()
        else {
            XCTFail("Failed to allocate shared event or second Metal queue")
            return
        }
        resident.completionEvent = event

        let poseBytes = resident.state.bodyPositions.length
        guard let eventCopy = resident.device.makeBuffer(length: poseBytes, options: .storageModeShared),
              let syncedCopy = resident.device.makeBuffer(length: poseBytes, options: .storageModeShared)
        else {
            XCTFail("Failed to allocate pose snapshot buffers")
            return
        }

        try resident.run(steps: 5, dt: 0.01, waitUntilCompleted: false)

        // Second queue waits only on completionEvent (no CPU synchronize first).
        let cmd1 = try XCTUnwrap(secondQueue.makeCommandBuffer())
        cmd1.encodeWaitForEvent(event, value: 5)
        let blit1 = try XCTUnwrap(cmd1.makeBlitCommandEncoder())
        blit1.copy(from: resident.state.bodyPositions, sourceOffset: 0, to: eventCopy, destinationOffset: 0, size: poseBytes)
        blit1.endEncoding()
        cmd1.commit()
        cmd1.waitUntilCompleted()

        // Now synchronize and read poses again.
        try resident.synchronize()
        let cmd2 = try XCTUnwrap(secondQueue.makeCommandBuffer())
        let blit2 = try XCTUnwrap(cmd2.makeBlitCommandEncoder())
        blit2.copy(from: resident.state.bodyPositions, sourceOffset: 0, to: syncedCopy, destinationOffset: 0, size: poseBytes)
        blit2.endEncoding()
        cmd2.commit()
        cmd2.waitUntilCompleted()

        let count = poseBytes / MemoryLayout<Float>.stride
        let p1 = Array(UnsafeBufferPointer(start: eventCopy.contents().assumingMemoryBound(to: Float.self), count: count))
        let p2 = Array(UnsafeBufferPointer(start: syncedCopy.contents().assumingMemoryBound(to: Float.self), count: count))
        XCTAssertEqual(resident.stepCount, 5)
        XCTAssertEqual(p1, p2)
    }
}
