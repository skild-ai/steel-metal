import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelClosureScheduleTests: XCTestCase {
    func testParallelReservationDropsOnlyCompleteClosuresAtCapacity() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil,"Metal unavailable")
        let bodies = (0..<5).map { _ in SteelArticulation(
            bodies: [SteelBody(mass: 1,inertia: F3(repeating: 1),shape: .none)],
            joints: [SteelJoint(type: .free,parent: -1,child: 0)]) }
        var model = SteelModel(articulations: bodies,worlds: 2,gravity: .zero,
            closures: (0..<4).map { SteelLoopClosure(bodyA: Int32($0),bodyB: Int32($0+1),
                rA: .zero,rB: .zero,lockRotation: $0.isMultiple(of: 2)) })
        model.groundEnabled = false
        for rows in [5,11] { for mode in SteelGPUSolveMode.allCases {
            let gpu = try SteelMetalSolver(model: model,
                capacity: SteelCapacity(maxRowsPerWorld: rows),solveMode: mode)
            gpu.upload(SteelState(model: model))
            XCTAssertThrowsError(try gpu.run(steps: 1,dt: 1/240))
            for usage in gpu.rowCapacityUsage {
                XCTAssertEqual(usage.demanded,18)
                XCTAssertEqual(usage.emitted,rows == 5 ? 3 : 9)
            }
        } }
    }

    func testParallelClosuresPreserveOrderedSolveAndRuntimeSwitches() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil,"Metal unavailable")
        // Many independent first edges feed later shared-owner edges. Each
        // owner is a two-link articulation, not an independent-body shortcut.
        let bodies = (0..<24).map { i in
            SteelArticulation(bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 0.2), shape: .none),
                SteelBody(mass: 0.3, inertia: F3(repeating: 0.1), shape: .none)],
                joints: [SteelJoint(type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(Float(i)*0.1,0,2), rotation: Quat(real: 1,imag: .zero))),
                    SteelJoint(type: .revolute, parent: 0, child: 1, axis: F3(0,0,1))])
        }
        var closures: [SteelLoopClosure] = []
        for i in stride(from: 0,to: 24,by: 2) {
            closures.append(SteelLoopClosure(bodyA: Int32(i*2+1),bodyB: Int32((i+1)*2+1),
                rA: F3(0.1,0,0),rB: .zero,lockRotation: false,armature: 0.5))
        }
        for i in 0..<23 {
            closures.append(SteelLoopClosure(bodyA: Int32(i*2+1),bodyB: Int32((i+1)*2),
                rA: F3(0.1,0,0),rB: .zero,lockRotation: i.isMultiple(of: 3)))
        }
        closures[0].fracture = 0.001
        closures[0].fractureLinear = true
        var m = SteelModel(articulations: bodies,worlds: 3,gravity: .zero,closures: closures)
        m.groundEnabled = false
        let schedule = SteelClosureSchedule(m)
        XCTAssertEqual(schedule.parallelism,8)
        XCTAssertEqual(schedule.order.sorted(),m.closureBodyA.indices.map(Int32.init))
        var o = SteelOptions();o.iterations = 2;o.velocityIterations = 1
        o.closureExtraIterations = 2;o.angularDamping = 0
        let baseline = try SteelMetalSolver(model: m,options: o,
            capacity: SteelCapacity(maxRowsPerWorld: 256),solveMode: .serial)
        let parallel = try SteelMetalSolver(model: m,options: o,
            capacity: SteelCapacity(maxRowsPerWorld: 256),solveMode: .colored)
        var initial = SteelState(model: m)
        for d in initial.qd.indices {
            initial.qd[d] = 0.01*sin(Float(d))
            initial.appliedTau[d] = 0.1*cos(Float(d))
        }
        baseline.upload(initial);parallel.upload(initial)
        for step in 0..<24 {
            parallel.solveMode = step.isMultiple(of: 3) ? .serial : .colored
            try baseline.run(steps: 1,dt: 1/240)
            try parallel.run(steps: 1,dt: 1/240)
            var a = initial,b = initial
            baseline.download(into: &a);parallel.download(into: &b)
            XCTAssertEqual(a.q,b.q,"pose at step \(step)")
            XCTAssertEqual(a.qd,b.qd,"velocity at step \(step)")
            XCTAssertEqual(baseline.debugSnapshot().positionImpulses,
                           parallel.debugSnapshot().positionImpulses)
            XCTAssertEqual(baseline.brokenClosureCount,parallel.brokenClosureCount)
        }
        XCTAssertGreaterThan(parallel.brokenClosureCount,0)
        parallel.resetHistory()
        XCTAssertEqual(parallel.brokenClosureCount,0)
    }
}
