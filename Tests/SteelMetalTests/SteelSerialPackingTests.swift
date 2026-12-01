// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal
import Darwin

final class SteelSerialPackingTests: XCTestCase {
    func testFactorRowStorageCountsOnlyEndpointsInOneWorld() throws {
        let body = SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: .zero)
        for (articulations, entries, width) in [([body], 6, 8), ([body, body], 12, 16)] {
            let model = SteelModel(articulations: articulations, worlds: 2)
            let solver = try SteelMetalSolver(model: model, options: .newtonSteel)
            XCTAssertTrue(solver.factorRows)
            XCTAssertEqual(solver.longestFactorRow, entries)
            XCTAssertEqual(solver.rowBlockDofs, width)
        }
    }

    func testLargeNewtonFactorWorldsSelectLaneLayout() throws {
        var model = SteelModel(
            articulations: [SteelChainTests.chain(links: 25)], worlds: 1024, gravity: .zero)
        model.groundEnabled = false
        for w in 0..<model.worldCount {
            model.targetKe[w * 25 + 24] = 50
            model.targetKd[w * 25 + 24] = 2
            model.limitLower[w * 25 + 24] = -0.01
            model.limitUpper[w * 25 + 24] = 0.01
        }
        let gpu = try SteelMetalSolver(model: model, options: .newtonSteel)
        XCTAssertTrue(gpu.factorRows)
        XCTAssertEqual(gpu.serialWorldDofs, 25)
        var state = SteelState(model: model)
        for w in 0..<model.worldCount { state.targetPos[w * 25 + 24] = 0.1 }
        gpu.upload(state)
        try gpu.run(steps: 2, dt: 1 / 240)
        gpu.download(into: &state)
        XCTAssertTrue((state.q + state.qd).allSatisfy(\.isFinite))
        XCTAssertGreaterThan(gpu.debugSnapshot().rowCount, 0)
    }

    func testSixtyFourDofLaneVelocityFitsThreadgroupMemory() throws {
        var joints = [SteelJoint(type: .free, parent: -1, child: 0)]
        for index in 1...19 {
            joints.append(SteelJoint(type: .ball, parent: Int32(index - 1), child: Int32(index), armature: 0.001))
        }
        joints.append(SteelJoint(
            type: .prismatic, parent: 19, child: 20, armature: 0.001,
            targetKe: 50, targetKd: 2, targetPosition: 0.1,
            limitLower: -0.01, limitUpper: 0.01))
        let art = SteelArticulation(
            bodies: (0..<21).map { _ in SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none) },
            joints: joints)
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        XCTAssertEqual(model.dofCount, 64)
        let original = ProcessInfo.processInfo.environment["STEEL_LAYOUT"]
        setenv("STEEL_LAYOUT", "lane", 1)
        defer {
            if let original { setenv("STEEL_LAYOUT", original, 1) }
            else { unsetenv("STEEL_LAYOUT") }
        }
        let gpu = try SteelMetalSolver(model: model, options: .newtonSteel)
        XCTAssertTrue(gpu.factorRows)
        XCTAssertEqual(gpu.serialWorldDofs, 64)
        var state = SteelState(model: model)
        gpu.upload(state)
        try gpu.run(steps: 2, dt: 1 / 240)
        gpu.download(into: &state)
        XCTAssertTrue((state.q + state.qd).allSatisfy(\.isFinite))
        XCTAssertGreaterThan(gpu.debugSnapshot().rowCount, 0)
    }

    func testUnequalArticulatedWorldsAndPartialGroupsRemainIndependent() throws {
        func run(_ worlds: Int, firstCase: Int = 0, steps: Int) throws -> (SteelState, Int, Int, [Int32]) {
            let model = SteelModel(
                articulations: [
                    SteelChainTests.freeBaseBiped(),
                    SteelSystemTests.freeBox(
                        half: F3(repeating: 0.1), mass: 2,
                        restitution: 0.4, at: F3(2, 0, 0.1)),
                ], worlds: worlds)
            let gpu = try SteelMetalSolver(model: model)
            XCTAssertEqual(gpu.serialWorldDofs > 0, worlds >= 32)
            var state = SteelState(model: model)
            let nq = state.q.count / worlds, nd = state.qd.count / worlds
            let boxJoint = Int(model.articulationJointStart[1])
            let boxQ = Int(model.jointQStart[boxJoint])
            let boxDof = Int(model.jointQdStart[boxJoint])
            for w in 0..<worlds {
                let c = (w + firstCase) % 7
                // Different ground arrival times, sliding directions and motor loads.
                state.q[w * nq + 2] += Float(c) * 0.035
                state.q[w * nq + boxQ + 2] += Float(c) * 0.012
                state.qd[w * nd] = Float(c - 3) * 0.07
                state.qd[w * nd + boxDof] = Float(3 - c) * 0.13
                state.qd[w * nd + boxDof + 2] = -Float(c) * 0.2
                for d in 0..<nd where model.targetKe[w * nd + d] > 0 {
                    state.targetPos[w * nd + d] = 0.08 * Float(c - 3)
                }
            }
            gpu.upload(state)
            try gpu.run(steps: steps, dt: 1 / 240)
            gpu.download(into: &state)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
            let counts = Array(
                UnsafeBufferPointer(
                    start: gpu.bRowCount.contents()
                        .assumingMemoryBound(to: Int32.self), count: worlds))
            return (state, nq, nd, counts)
        }
        // Exact equality across different neighbours and partial final SIMD groups.
        let a = try run(37, steps: 48), b = try run(65, steps: 48)
        XCTAssertEqual(a.0.q, Array(b.0.q.prefix(a.0.q.count)))
        XCTAssertEqual(a.0.qd, Array(b.0.qd.prefix(a.0.qd.count)))
        XCTAssertGreaterThan(Set(a.3).count, 1)
        for w in 7..<37 {
            XCTAssertEqual(
                Array(a.0.q[w * a.1..<(w + 1) * a.1]),
                Array(a.0.q[(w % 7) * a.1..<(w % 7 + 1) * a.1]))
            XCTAssertEqual(
                Array(a.0.qd[w * a.2..<(w + 1) * a.2]),
                Array(a.0.qd[(w % 7) * a.2..<(w % 7 + 1) * a.2]))
        }
        // Independent ordinary 32-lane solve; one step isolates arithmetic order
        // from contact-rich trajectory divergence. No force or material retuning.
        let packed = try run(33, steps: 1)
        for c in 0..<7 {
            let single = try run(1, firstCase: c, steps: 1)
            for d in 0..<packed.1 {
                XCTAssertEqual(packed.0.q[c * packed.1 + d], single.0.q[d], accuracy: 2e-6)
            }
            for d in 0..<packed.2 {
                XCTAssertEqual(packed.0.qd[c * packed.2 + d], single.0.qd[d], accuracy: 2e-5)
            }
        }
    }
    func testWiderArticulationsAndLargerWorldsKeepCooperativeCoverage() throws {
        for arts in [
            [SteelChainTests.chain(links: 25)],
            (0..<6).map { i in
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1),
                    mass: 1, at: F3(Float(i), 0, 0.1))
            },
        ] {
            let model = SteelModel(articulations: arts, worlds: 33)
            let gpu = try SteelMetalSolver(model: model)
            XCTAssertEqual(gpu.serialWorldDofs, 0)
            var state = SteelState(model: model)
            gpu.upload(state)
            try gpu.run(steps: 2, dt: 1 / 240)
            gpu.download(into: &state)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
        }
    }

}
