// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd
@testable import Solver

final class SteelFrictionAnchorHistoryTests: XCTestCase {
    // Feed the same solved rows to the production serial finish kernel and to
    // the anchor pass of the production colored solve. A later normal row adds
    // half the final load after the anchor's last tangent projection.
    func testReleaseAgainstFinalLoadOnBothSolvers() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let radius: Float = 0.5, dt: Float = 0.005
        let threshold = Float(1e-5) * radius / dt
        let cases: [(Float, Float, Float, Bool)] = [
            (0.98, -0.1, 2, false), (0.95, -0.1, 2, false), (Float(0.95).nextDown, -0.1, 2, true),
            (0.98, 0, 2, true), (1, 0.1, 2, true),
            (1, -threshold, 2, true), (1, (-threshold).nextDown, 2, false), (0, 0, 0, false),
        ]
        for colored in [false, true] {
            let options = MTLCompileOptions()
            options.languageVersion = .version3_1
            if #available(macOS 15, *) { options.mathMode = .fast } else { options.fastMathEnabled = true }
            let source: String, finish: String, output: Int
            var sizes = Array(repeating: 256, count: 21)
            if colored {
                let m = model(), initial = SteelState(model: m)
                let input = try ColoredSceneInput(name: "anchor finish", model: m, state: initial,
                                                  options: settings, frameDuration: Double(dt), substeps: 1)
                let scene = try ColoredScenePacker.pack(input)
                var constants = scene.constants
                constants["WIDE"] = 1
                constants["BIG"] = 1
                constants["VELITERS"] = 0
                options.preprocessorMacros = constants.reduce(into: [String: NSObject]()) { d, item in
                    d[item.key] = (item.key.hasPrefix("F_") ? "\(Float(item.value))f" : "\(UInt32(item.value))u") as NSString
                }.merging(ColoredStepCode.macros.mapValues { "\($0)u" as NSString }) { _, code in code }
                source = try ColoredShaders(constants: constants).source(of: .solveWide) + Self.coloredFixture
                for (i, key) in [(0, ColoredBuffer.sceneFloats), (2, .poses), (7, .schedule),
                                 (8, .rows), (9, .warmStart)] { sizes[i] = scene.buffers[key]!.size }
                finish = "solve_wide"
                output = 9
            } else {
                options.preprocessorMacros = ["STEEL_BLOCK_DOFS": "1" as NSString]
                source = try SteelShaderResources.serialSource() + Self.serialFixture
                finish = "steel_friction_patch_finish"
                sizes[1] = SteelMetalSolver.frictionPatchPairStride
                sizes[0] = MemoryLayout<SteelMetalSolver.Params>.stride
                output = 1
            }
            let library = try device.makeLibrary(source: source, options: options)
            func pipeline(_ name: String) throws -> MTLComputePipelineState {
                try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: name)))
            }
            let setup = try pipeline("set_anchor_case"), solve = try pipeline(finish), read = try pipeline("read_anchor_case")
            let buffers = try sizes.map { try XCTUnwrap(device.makeBuffer(length: $0, options: .storageModeShared)) }
            let result = try XCTUnwrap(device.makeBuffer(length: 4, options: .storageModeShared))
            for (impulse, velocity, load, keep) in cases {
                for b in buffers { memset(b.contents(), 0, b.length) }
                let command = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
                for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i) }
                var values = SIMD4(impulse, velocity, load, threshold)
                encoder.setBytes(&values, length: 16, index: 21)
                func run(_ p: MTLComputePipelineState, lanes: Int = 1) {
                    encoder.setComputePipelineState(p)
                    encoder.dispatchThreadgroups(.init(width: 1, height: 1, depth: 1),
                                                 threadsPerThreadgroup: .init(width: lanes, height: 1, depth: 1))
                    encoder.memoryBarrier(scope: .buffers)
                }
                run(setup)
                run(solve, lanes: colored ? ColoredStepCode.solveThreads : 1)
                encoder.setBuffer(buffers[output], offset: 0, index: 0)
                encoder.setBuffer(result, offset: 0, index: 1)
                run(read)
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
                XCTAssertEqual(result.contents().load(as: UInt32.self) != 0, keep,
                               "\(colored ? "colored" : "serial") impulse=\(impulse) speed=\(velocity) load=\(load)")
            }
        }
    }

    private var settings: SteelOptions {
        var o = SteelOptions()
        o.frictionModel = .patch
        o.contactWarmStart = true
        o.iterations = 12
        o.velocityIterations = 0
        o.angularDamping = 0
        return o
    }

    private func model() -> SteelModel {
        let body = SteelBody(mass: 1, inertia: F3(0.0027, 0.0035, 0.0045), shape: .box(F3(0.09, 0.075, 0.05)), friction: 0.7)
        var m = SteelModel(articulations: [.init(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])],
                           worlds: 1, gravity: F3(1.5, 0, -9.81))
        m.groundEnabled = true
        m.groundFriction = 0.7
        return m
    }

    func testTranslatingAndTurningLoadedBoxSettlesAndHoldsOnBothSolvers() throws {
        let m = model(), dt: Float = 1 / 240
        var initial = SteelState(model: m)
        initial.q[2] = 0.05
        initial.qd[0] = 0.3
        initial.qd[5] = 3
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let serial = try SteelMetalSolver(model: m, options: settings)
        serial.upload(initial)
        let input = try ColoredSceneInput(name: "sliding rotating box", model: m, state: initial, options: settings,
                                          frameDuration: Double(dt), substeps: 1)
        let colored = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
        colored.detectsContactsEverySubstep = true
        var state = initial
        func advance(_ count: Int) throws -> [(SIMD3<Float>, SIMD4<Float>)] {
            try serial.run(steps: count, dt: dt)
            serial.download(into: &state)
            for _ in 0..<count {
                let cmd = try colored.step()
                cmd.waitUntilCompleted()
                if let error = cmd.error { throw error }
            }
            let pose = colored.bodyFrame(0)
            return [(F3(state.q[0], state.q[1], state.q[2]), SIMD4(state.q[3], state.q[4], state.q[5], state.q[6])),
                    (pose.position, pose.orientation)]
        }
        let moved = try advance(12), resting = try advance(108), held = try advance(120)
        for i in 0..<2 {
            XCTAssertGreaterThan(moved[i].0.x, 0.002)
            XCTAssertGreaterThan(abs(moved[i].1.z), 0.008)
            XCTAssertEqual(held[i].0.z, 0.05, accuracy: 0.0001)
            XCTAssertLessThan(simd_distance(resting[i].0, held[i].0), 0.0001)
            XCTAssertLessThan(simd_distance(resting[i].1, held[i].1), 0.0005)
        }
    }

    /// Read the production history after a completed step. Each record ends with
    /// validity, region owner, allocated row and whether a previous anchor matched.
    private func serialRecords(_ solver: SteelMetalSolver) -> [SIMD4<Int32>] {
        let words = solver.bFrictionPatches.contents().assumingMemoryBound(to: SIMD4<Int32>.self)
        return (0..<SteelMetalSolver.slotsPerPair).map { words[6 + $0 * 7 + 6] }.filter { $0.x != 0 }
    }

    func testFrozenSerialContactsRetainTheirAnchorsUntilWake() throws {
        let m = model(), dt: Float = 1 / 240
        var state = SteelState(model: m)
        state.q[2] = 0.05
        let serial = try SteelMetalSolver(model: m, options: settings)
        serial.upload(state)
        try serial.run(steps: 40, dt: dt)
        XCTAssertEqual(serialRecords(serial).count, 2)
        serial.options.sleepEnabled = true
        serial.options.sleepSteps = 2
        serial.options.sleepLinearSpeed = 0.2
        serial.options.sleepAngularSpeed = 0.2
        try serial.run(steps: 8, dt: dt)
        XCTAssertEqual(serial.bArtAsleep.contents().load(as: UInt32.self), 1)
        XCTAssertEqual(serial.bRowCount.contents().load(as: UInt32.self), 0)
        let frozen = serialRecords(serial)
        XCTAssertEqual(frozen.count, 2)
        XCTAssertTrue(frozen.allSatisfy { $0.z == -1 })
        serial.options.sleepEnabled = false
        try serial.run(steps: 1, dt: dt)
        let resumed = serialRecords(serial)
        XCTAssertEqual(resumed.count, 2)
        XCTAssertTrue(resumed.allSatisfy { $0.z >= 0 && $0.w == 1 }, "both anchors carried through sleep")
        serial.download(into: &state)
        XCTAssertEqual(state.q[2], 0.05, accuracy: 0.001)
    }

    func testCapacityRejectedSerialAnchorRetainsHistoryAndSurvivorUsesFullFriction() throws {
        let m = model(), dt: Float = 1 / 240
        var initial = SteelState(model: m)
        initial.q[2] = 0.05
        let capacity = SteelCapacity(constraintFamilies: .init(articulation: 4, freeBody: 4))
        let solver = try SteelMetalSolver(model: m, options: settings, capacity: capacity)
        solver.upload(initial)
        try solver.run(steps: 1, dt: dt)
        let records = serialRecords(solver)
        XCTAssertEqual(records.count, 2)
        let survivor = try XCTUnwrap(records.first { $0.z >= 0 })
        XCTAssertTrue(records.contains { $0.z == -1 }, "the second anchor has no allocated friction rows")
        let mu = solver.bRowMu.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(mu[Int(survivor.z)], 0.7, accuracy: 1e-5)
        try solver.run(steps: 1, dt: dt)
        XCTAssertTrue(serialRecords(solver).contains { $0.z == -1 && $0.w == 1 },
                      "a rejected contact still matches the preceding geometric support")
    }

    func testCompactPatchListingAndActiveExtentTrackingParityUnderLargeCapacity() throws {
        let m = model(), dt: Float = 1 / 240
        var initial = SteelState(model: m)
        initial.q[2] = 0.05
        initial.qd[0] = 0.25
        initial.qd[5] = 2.0
        var opts = settings
        opts.sleepEnabled = true
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let input = try ColoredSceneInput(name: "large-cap low-contact", model: m, state: initial, options: opts,
                                          frameDuration: Double(dt), substeps: 1)
        let smallScene = try ColoredScenePacker.pack(input)
        var largeCaps = ColoredScenePacker.Capacities.reference
        largeCaps.contacts = 16384
        largeCaps.units = 4096
        let largeScene = try ColoredScenePacker.pack(input, capacities: largeCaps, sequenced: nil)

        let smallSolver = try ColoredSolver(scene: smallScene, device: device, keepsGPUWarm: false)
        let largeSolver = try ColoredSolver(scene: largeScene, device: device, keepsGPUWarm: false)
        smallSolver.detectsContactsEverySubstep = true
        largeSolver.detectsContactsEverySubstep = true

        func stepBoth(_ count: Int) throws -> Double {
            var largeGpuSeconds = 0.0
            for _ in 0..<count {
                let c1 = try smallSolver.step()
                let c2 = try largeSolver.step()
                c1.waitUntilCompleted()
                c2.waitUntilCompleted()
                if let e = c1.error { throw e }
                if let e = c2.error { throw e }
                largeGpuSeconds += c2.gpuEndTime - c2.gpuStartTime
            }
            return largeGpuSeconds
        }

        // Sliding -> settling -> sticking -> sleeping
        _ = try stepBoth(20)
        let fSmallMid = smallSolver.bodyFrame(0), fLargeMid = largeSolver.bodyFrame(0)
        XCTAssertLessThan(simd_distance(fSmallMid.position, fLargeMid.position), 1e-5)
        XCTAssertLessThan(simd_distance(fSmallMid.orientation, fLargeMid.orientation), 1e-5)

        let gpuSec = try stepBoth(120)
        let fSmallEnd = smallSolver.bodyFrame(0), fLargeEnd = largeSolver.bodyFrame(0)
        XCTAssertLessThan(simd_distance(fSmallEnd.position, fLargeEnd.position), 1e-5)
        XCTAssertLessThan(simd_distance(fSmallEnd.orientation, fLargeEnd.orientation), 1e-5)

        // Verify active-extent counters stay tiny compared to WH=32768 / AH=8192 / MAXU=4096.
        let sched = largeSolver.buffers[.schedule]!.contents().assumingMemoryBound(to: UInt32.self)
        let ahOff = Int(largeScene.constants["S_AH_COUNT"]!)
        let whOff = Int(largeScene.constants["S_WH_COUNT"]!)
        let patchOff = Int(largeScene.constants["S_PATCH_COUNT"]!)
        XCTAssertLessThanOrEqual(max(sched[ahOff], sched[ahOff + 1]), 4)
        XCTAssertLessThanOrEqual(max(sched[whOff], sched[whOff + 1]), 16)
        XCTAssertLessThanOrEqual(sched[patchOff], 4)
        XCTAssertEqual(sched[patchOff + 1], 0)

        // Verify reset clears history & extent counters cleanly and repeats bit-for-bit.
        smallSolver.reset()
        largeSolver.reset()
        _ = try stepBoth(20)
        let fLargeReset = largeSolver.bodyFrame(0)
        XCTAssertEqual(fLargeReset.position, fLargeMid.position)
        XCTAssertEqual(fLargeReset.orientation, fLargeMid.orientation)
        print(String(format: "Large-capacity (WH=32768, AH=8192) low-contact GPU: %.3f ms/step over 120 steps",
                     gpuSec * 1000.0 / 120.0))
    }

    private static let serialFixture = """
    kernel void set_anchor_case(device Params& p [[buffer(0)]], device FrictionPatchPair& h [[buffer(1)]],
        device int* meta [[buffer(3)]], device float* jacobian [[buffer(4)]], device float* mu [[buffer(5)]],
        device float* impulse [[buffer(7)]], device float* speed [[buffer(8)]], constant float4& test [[buffer(21)]]) {
        p.worldCount = 1; p.pairCount = 1; p.dt = 0.005f; p.useFrictionPatches = 1;
        h.poseA.q.w = 1; h.extra.x = 0.5f;
        h.records[0].normal.z = 1; h.records[0].meta = int4(1, 0, 1, 0);
        meta[8 + 1] = 1; meta[8 + 5] = 9;  // normal rows 0 and 3
        jacobian[ROW_STRIDE] = 1; mu[1] = 0.5f;
        impulse[4] = 14.0f; // another patch on the same body pair
        impulse[0] = test.z * 0.5f; impulse[3] = test.z * 0.5f; impulse[1] = test.x; speed[0] = test.y;
    }
    kernel void read_anchor_case(const device FrictionPatchPair& h [[buffer(0)]], device uint& value [[buffer(1)]]) {
        value = uint(h.records[0].meta.x);
    }
    """

    private static let coloredFixture = """
    kernel void set_anchor_case(device float4* scene [[buffer(0)]], device float4* poses [[buffer(2)]],
        device uint* schedule [[buffer(7)]], device float4* rows [[buffer(8)]], device float4* speeds [[buffer(14)]],
        device StepParams& p [[buffer(15)]], device SolveStep& step [[buffer(16)]], constant float4& test [[buffer(21)]]) {
        p.dt = 0.005f; step.color = wide_anchors; step.groups = 1;
        scene[SF_PATCH_RADIUS + NS/4u][NS%4u] = 0.5f; poses[P_PREV + 1u].w = 1;
        schedule[S_META] = 1; schedule[S_USTART + 1u] = 3;
        rows[0].z = 1; rows[1].x = 1; rows[2] = float4(0, 1, 0, 0.5f);
        rows[6] = float4(test.z * 0.5f, test.x, 0, 0); rows[ROWS + 6].x = test.z * 0.5f;
        rows[PO].w = 2; rows[PO + 2u].w = 2; // intentionally different from final radius
        rows[PO+3u] = as_type<float4>(uint4(patch_multi,1,MAXC,1u << 16));
        rows[ROWS+PO+3u].y=as_type<float>(3u);
        rows[2u*ROWS+6u].x=14.0f; // unrelated patch, same unit
        speeds[0].x = test.y;
    }
    kernel void read_anchor_case(const device uint* warm [[buffer(0)]], device uint& value [[buffer(1)]]) {
        value = warm[patch_record(1u,0u)+1u] & patch_valid;
    }
    """
}
