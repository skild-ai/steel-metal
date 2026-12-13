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
        for _ in 0..<5 { cpu.step(&cpuState, dt: 0.01) }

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
}
