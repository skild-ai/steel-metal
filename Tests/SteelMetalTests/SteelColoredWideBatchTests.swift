import Metal
import SteelCore
@testable import SteelMetal
import XCTest

final class SteelColoredWideBatchTests: XCTestCase {
    private func makeScene() throws -> (ColoredPackedScene, SteelState) {
        let count = ColoredScenePacker.Capacity.wideSolveBodies
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.00144), shape: .sphere(radius: 0.06))
        let rotation = Quat(real: 1, imag: .zero)
        var articulations = (0..<count).map { index in
            let origin = F3(Float(index % 60) * 0.18, Float(index / 60) * 0.18, 0.059)
            let joint = SteelJoint(type: .free, parent: -1, child: 0,
                parentAnchor: Transform(position: origin, rotation: rotation))
            return SteelArticulation(bodies: [body], joints: [joint])
        }
        // Keep an actuated articulation in the large free-body scene so the
        // joint-rate and response planes are exercised along with contact planes.
        articulations.append(SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1)), body],
            joints: [
                SteelJoint(type: .fixed, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(-1, 0, 0.059), rotation: rotation)),
                SteelJoint(type: .prismatic, parent: 0, child: 1, targetKe: 60, targetKd: 5),
            ]))
        let model = SteelModel(articulations: articulations, worlds: 1)
        let initial = SteelState(model: model)
        var options = SteelOptions()
        options.iterations = 4
        var input = try ColoredSceneInput(
            name: "contact grid", model: model, state: initial,
            options: options, frameDuration: 0.004, substeps: 1)
        input.options.maxPairs = 32768
        input.options.maxContacts = 8192
        input.options.maxBodyPairs = 8192
        let packed = try ColoredScenePacker.pack(input)
        XCTAssertEqual(packed.constants["WIDE"], 1)
        return (packed, initial)
    }

    private func makeSolvers(_ packed: ColoredPackedScene) throws -> (ColoredSolver, [ColoredSolver]) {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let batch = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 2)
        let singles = try (0..<2).map { _ in
            try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        }
        return (batch, singles)
    }

    private func verify(
        _ batch: ColoredSolver, _ singles: [ColoredSolver], initial: SteelState, batched: inout SteelState
    ) throws {
        batch.download(into: &batched)
        XCTAssertTrue(batched.q.allSatisfy(\.isFinite) && batched.qd.allSatisfy(\.isFinite))
        try batch.checkCapacity()
        for (world, single) in singles.enumerated() {
            var state = initial
            single.download(into: &state)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
            let qs = world * state.q.count, ds = world * state.qd.count
            let poseError = zip(batched.q[qs..<(qs + state.q.count)], state.q).map { abs($0 - $1) }.max() ?? 0
            let speedError = zip(batched.qd[ds..<(ds + state.qd.count)], state.qd).map { abs($0 - $1) }.max() ?? 0
            XCTAssertLessThan(poseError, 5e-5, "world \(world)")
            XCTAssertLessThan(speedError, 5e-5, "world \(world)")
            XCTAssertEqual(batch.statistics(world: world).contacts, single.statistics.contacts)
            XCTAssertGreaterThan(single.statistics.contacts, 1000)
            try single.checkCapacity()
        }
    }

    func testWideWorldsMatchIndependentSolvesIncludingViewerPullAndProfiledParts() throws {
        let (packed, initial) = try makeScene()
        let (batch, singles) = try makeSolvers(packed)
        let pull = SteelPull(body: 0, localPoint: .zero, target: batch.bodyFrame(0).position + F3(0.24, 0, 0))
        XCTAssertTrue(batch.setPull(pull))
        XCTAssertTrue(singles[0].setPull(pull))
        var controls = initial
        controls.appliedTau[2] = 100
        controls.targetPos[controls.targetPos.count - 1] = 0.3
        try singles[1].uploadControls(controls)
        var batched = SteelState(
            q: initial.q + initial.q, qd: initial.qd + initial.qd,
            targetPos: initial.targetPos + controls.targetPos, targetVel: initial.targetVel + initial.targetVel)
        batched.appliedTau = initial.appliedTau + controls.appliedTau
        try batch.uploadControls(batched)

        try batch.advance(frames: 2, substeps: 1, dt: 0.004)
        for single in singles { try single.advance(frames: 2, substeps: 1, dt: 0.004) }
        try verify(batch, singles, initial: initial, batched: &batched)
        XCTAssertGreaterThan(abs(batched.qd[0] - batched.qd[initial.qd.count]), 0.01)
        let batchedGPU = try XCTUnwrap(batch.lastAdvanceGPUSeconds)
        let singleGPU = try singles.map { try XCTUnwrap($0.lastAdvanceGPUSeconds) }.reduce(0, +)
        XCTAssertGreaterThan(batchedGPU, 0)
        XCTAssertGreaterThan(singleGPU, 0)
        print("Wide contact grid: two worlds / two frames, batch GPU \(batchedGPU) s, separate GPU \(singleGPU) s")

        let parts = try batch.stepProfiledParts()
        XCTAssertGreaterThan(parts.values.map(\.seconds).reduce(0, +), 0)
        for single in singles { try single.advance(frames: 1, substeps: 1, dt: 0.004) }
        try verify(batch, singles, initial: initial, batched: &batched)
    }

    func testWideBatchSteadyStateThroughput() throws {
        try skipUnlessPerformanceReady()
        let (packed, initial) = try makeScene()
        let (batch, singles) = try makeSolvers(packed)
        var batched = SteelState(
            q: initial.q + initial.q, qd: initial.qd + initial.qd,
            targetPos: initial.targetPos + initial.targetPos, targetVel: initial.targetVel + initial.targetVel)
        // Use identical physics in both variants, including the driven joint.
        var controls = initial
        controls.targetPos[controls.targetPos.count - 1] = 0.3
        batched.targetPos = controls.targetPos + controls.targetPos
        let warmup = 12, frames = 32, elapsedFrames = warmup + frames
        typealias Sample = (wall: Double, gpu: Double)
        func measure(_ solvers: [ColoredSolver]) throws -> Sample {
            for _ in 0..<warmup {
                for solver in solvers { try solver.advance(frames: 1, substeps: 1, dt: 0.004) }
            }
            var gpu = 0.0
            let start = ProcessInfo.processInfo.systemUptime
            for _ in 0..<frames {
                for solver in solvers {
                    try solver.advance(frames: 1, substeps: 1, dt: 0.004)
                    gpu += solver.lastAdvanceGPUSeconds ?? 0
                }
            }
            XCTAssertGreaterThan(gpu, 0)
            return (ProcessInfo.processInfo.systemUptime - start, gpu)
        }

        var batchedSamples: [Sample] = [], separateSamples: [Sample] = []
        for round in 0..<7 {
            try batch.upload(batched)
            for single in singles { try single.upload(controls) }
            let batchSample: Sample, separateSample: Sample
            if round.isMultiple(of: 2) {
                batchSample = try measure([batch])
                separateSample = try measure(singles)
            } else {
                separateSample = try measure(singles)
                batchSample = try measure([batch])
            }
            var actual = batched
            try verify(batch, singles, initial: initial, batched: &actual)
            XCTAssertEqual(actual.time, Double(elapsedFrames) * Double(Float(0.004)), accuracy: 1e-12)
            if round > 0 {
                batchedSamples.append(batchSample)
                separateSamples.append(separateSample)
            }
        }
        func median(_ values: [Double]) -> Double {
            let values = values.sorted(), middle = values.count / 2
            return (values[middle - 1] + values[middle]) / 2
        }
        let wallBatch = median(batchedSamples.map(\.wall)), wallSeparate = median(separateSamples.map(\.wall))
        let gpuBatch = median(batchedSamples.map(\.gpu)), gpuSeparate = median(separateSamples.map(\.gpu))
        print("Wide steady state: \(packed.bodyCount) bodies/world, \(batch.statistics.contacts) contacts/world, " +
              "two worlds, \(warmup) warmup and \(frames) timed frames, six measured alternating rounds")
        print("Batch wall \(batchedSamples.map(\.wall)) s, GPU \(batchedSamples.map(\.gpu)) s")
        print("Separate wall \(separateSamples.map(\.wall)) s, GPU \(separateSamples.map(\.gpu)) s")
        print("Median wall batch \(wallBatch) s, separate \(wallSeparate) s, speedup \(wallSeparate / wallBatch)x")
        print("Median GPU batch \(gpuBatch) s, separate \(gpuSeparate) s, speedup \(gpuSeparate / gpuBatch)x")

        // Attribute the gap separately. Extra command-buffer boundaries make these diagnostic only.
        let batchStages = try batch.stepProfiled()
        var separateStages: [ColoredStage: Double] = [:]
        for single in singles {
            for (stage, seconds) in try single.stepProfiled() { separateStages[stage, default: 0] += seconds }
        }
        for stage in batch.stages {
            print("\(stage.rawValue) batch \(batchStages[stage, default: 0]) s, " +
                  "separate \(separateStages[stage, default: 0]) s")
        }
        var actual = batched
        try verify(batch, singles, initial: initial, batched: &actual)
    }
}
