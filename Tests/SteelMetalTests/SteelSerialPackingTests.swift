import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelSerialPackingTests: XCTestCase {
    func testUnequalArticulatedWorldsAndPartialGroupsRemainIndependent() throws {
        func run(_ worlds: Int, firstCase: Int = 0, steps: Int, switchModes: Bool = false) throws -> (SteelState, Int, Int, [Int32]) {
            let model = SteelModel(articulations: [SteelChainTests.freeBaseBiped(),
                SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 2,
                    restitution: 0.4, at: F3(2,0,0.1))], worlds: worlds)
            let gpu = try SteelMetalSolver(model: model)
            XCTAssertEqual(gpu.serialWorldDofs > 0, worlds >= 32)
            var state = SteelState(model: model)
            let nq = state.q.count/worlds, nd = state.qd.count/worlds
            let boxJoint = Int(model.articulationJointStart[1])
            let boxQ = Int(model.jointQStart[boxJoint])
            let boxDof = Int(model.jointQdStart[boxJoint])
            for w in 0..<worlds {
                let c = (w+firstCase)%7
                // Different ground arrival times, sliding directions and motor loads.
                state.q[w*nq+2] += Float(c)*0.035
                state.q[w*nq+boxQ+2] += Float(c)*0.012
                state.qd[w*nd] = Float(c-3)*0.07
                state.qd[w*nd+boxDof] = Float(3-c)*0.13
                state.qd[w*nd+boxDof+2] = -Float(c)*0.2
                for d in 0..<nd where model.targetKe[w*nd+d] > 0 {
                    state.targetPos[w*nd+d] = 0.08*Float(c-3)
                }
            }
            gpu.upload(state)
            if switchModes {
                for mode: SteelGPUSolveMode in [.serial, .colored, .serial] {
                    gpu.solveMode = mode
                    try gpu.run(steps: steps/3, dt: 1/240)
                }
            } else {
                try gpu.run(steps: steps, dt: 1/240)
            }
            gpu.download(into: &state)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
            let counts = Array(UnsafeBufferPointer(start: gpu.bRowCount.contents()
                .assumingMemoryBound(to: Int32.self), count: worlds))
            return (state,nq,nd,counts)
        }
        // Exact equality across different neighbours and partial final SIMD groups.
        let a = try run(37,steps: 48), b = try run(65,steps: 48)
        XCTAssertEqual(a.0.q, Array(b.0.q.prefix(a.0.q.count)))
        XCTAssertEqual(a.0.qd, Array(b.0.qd.prefix(a.0.qd.count)))
        XCTAssertGreaterThan(Set(a.3).count, 1)
        for w in 7..<37 {
            XCTAssertEqual(Array(a.0.q[w*a.1..<(w+1)*a.1]),
                           Array(a.0.q[(w%7)*a.1..<(w%7+1)*a.1]))
            XCTAssertEqual(Array(a.0.qd[w*a.2..<(w+1)*a.2]),
                           Array(a.0.qd[(w%7)*a.2..<(w%7+1)*a.2]))
        }
        // Switching into colored and back must restore the packed dispatch
        // while retaining per-world warm history and independent state.
        let switched = try run(37,steps: 48,switchModes: true)
        let switchedWide = try run(65,steps: 48,switchModes: true)
        XCTAssertEqual(switched.0.q, Array(switchedWide.0.q.prefix(switched.0.q.count)))
        XCTAssertEqual(switched.0.qd, Array(switchedWide.0.qd.prefix(switched.0.qd.count)))
        // Independent ordinary 32-lane solve; one step isolates arithmetic order
        // from contact-rich trajectory divergence. No force or material retuning.
        let packed = try run(33,steps: 1)
        for c in 0..<7 {
            let single = try run(1,firstCase: c,steps: 1)
            for d in 0..<packed.1 {
                XCTAssertEqual(packed.0.q[c*packed.1+d],single.0.q[d],accuracy: 2e-6)
            }
            for d in 0..<packed.2 {
                XCTAssertEqual(packed.0.qd[c*packed.2+d],single.0.qd[d],accuracy: 2e-5)
            }
        }
    }
    func testWiderArticulationsAndLargerWorldsKeepCooperativeCoverage() throws {
        for arts in [
            [SteelChainTests.chain(links: 25)],
            (0..<6).map { i in SteelSystemTests.freeBox(half: F3(repeating: 0.1),
                mass: 1, at: F3(Float(i),0,0.1)) }
        ] {
            let model = SteelModel(articulations: arts, worlds: 33)
            let gpu = try SteelMetalSolver(model: model)
            XCTAssertEqual(gpu.serialWorldDofs, 0)
            var state = SteelState(model: model)
            gpu.upload(state)
            try gpu.run(steps: 2, dt: 1/240)
            gpu.download(into: &state)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
        }
    }

}
