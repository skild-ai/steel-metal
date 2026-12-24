// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Scene
@testable import Solver

/// Deep-articulation coverage: multi-link chains exercise the ancestor-chain
/// CRBA fill, deep Cholesky factorizations, multi-link contact Jacobians,
/// and the free-base + limbs shape that robot models take.
final class SteelChainTests: XCTestCase {

    /// N-link serial pendulum chain hanging from the world.
    static func chain(
        links: Int, linkLength l: Float = 0.15,
        mass m: Float = 0.4
    ) -> SteelArticulation {
        var bodies: [SteelBody] = []
        var joints: [SteelJoint] = []
        let i0 = m * l * l / 12
        for k in 0..<links {
            bodies.append(
                SteelBody(
                    mass: m, inertia: F3(repeating: max(i0, 1e-5)),
                    com: F3(0, 0, -l / 2)))
            joints.append(
                SteelJoint(
                    type: .revolute, parent: Int32(k - 1), child: Int32(k),
                    parentAnchor: Transform(
                        position: k == 0 ? F3(0, 0, 1.5) : F3(0, 0, -l),
                        rotation: Quat(real: 1, imag: .zero)),
                    axis: k % 2 == 0 ? F3(0, 1, 0) : F3(1, 0, 0),
                    armature: 0.001))
        }
        return SteelArticulation(bodies: bodies, joints: joints)
    }

    /// Free base with two 3-link legs — the humanoid-shaped topology
    /// (free root + branches), 12 DOFs total.
    static func freeBaseBiped() -> SteelArticulation {
        var bodies: [SteelBody] = [
            SteelBody(
                mass: 3, inertia: F3(0.05, 0.05, 0.03),
                shape: .box(F3(0.1, 0.08, 0.05)))
        ]
        var joints: [SteelJoint] = [
            SteelJoint(
                type: .free, parent: -1, child: 0,
                parentAnchor: Transform(
                    position: F3(0, 0, 0.6),
                    rotation: Quat(real: 1, imag: .zero)))
        ]
        for (leg, sy) in [(0, Float(-0.06)), (1, Float(0.06))] {
            var parent: Int32 = 0
            for seg in 0..<3 {
                let body = Int32(bodies.count)
                bodies.append(
                    SteelBody(
                        mass: 0.5, inertia: F3(repeating: 0.002),
                        com: F3(0, 0, -0.09),
                        shape: seg == 2 ? .sphere(radius: 0.03) : .none,
                        friction: 0.8))
                joints.append(
                    SteelJoint(
                        type: .revolute, parent: parent, child: body,
                        parentAnchor: Transform(
                            position: seg == 0 ? F3(0, sy, -0.05) : F3(0, 0, -0.18),
                            rotation: Quat(real: 1, imag: .zero)),
                        axis: F3(0, 1, 0), armature: 0.002,
                        targetKe: 60, targetKd: 3,
                        limitLower: -1.6, limitUpper: 1.6, velocityLimit: 12))
                parent = body
                _ = leg
            }
        }
        return SteelArticulation(bodies: bodies, joints: joints)
    }

    func testChainEnergyAndMomentumSanity() throws {
        // 8-link chain released horizontally: energy bounded (no secular
        // growth) over 10k steps at 1 ms.
        let model = SteelModel(articulations: [Self.chain(links: 8)], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.q[0] = 1.5  // swing the first joint out
        func energy() -> Float {
            solver.qdWork = state.qd
            solver.forwardKinematics(state)
            solver.inverseDynamics(state)
            var e: Float = 0
            for b in 0..<model.bodyCount {
                let m = model.bodyMass[b]
                e += -simd_dot(model.gravity, solver.bodyComWorld[b]) * m
                let v = solver.bodyV[b]
                let rCom = solver.bodyComWorld[b] - solver.articulationOrigin[0]
                let vCom = v.lin + simd_cross(v.ang, rCom)
                e += 0.5 * m * simd_length_squared(vCom)
                let iW =
                    simd_float3x3(solver.bodyQ[b].rotation)
                    * simd_float3x3(diagonal: model.bodyInertia[b])
                    * simd_float3x3(solver.bodyQ[b].rotation).transpose
                e += 0.5 * simd_dot(v.ang, iW * v.ang)
            }
            // Authored rotor armature stores kinetic energy too. Omitting it
            // mistakes transfer into fast joint rotors for numerical damping.
            for d in 0..<model.dofCount { e += 0.5 * model.armature[d] * state.qd[d] * state.qd[d] }
            return e
        }
        let e0 = energy()
        var maxExcursion: Float = 0
        for _ in 0..<10000 {
            try solver.stepChecked(&state, dt: 0.001)
            maxExcursion = max(maxExcursion, abs(energy() - e0))
        }
        // Bound long-horizon error in the complete physical energy. Both
        // secular growth and excessive numerical dissipation are failures.
        let final = energy()
        XCTAssertLessThan(
            final - e0, 0.05 * max(abs(e0), 1),
            "secular energy growth: \(final - e0) from \(e0)")
        XCTAssertGreaterThan(
            final - e0, -0.12 * max(abs(e0), 1),
            "excess dissipation: \(final - e0) from \(e0)")
        XCTAssertLessThan(
            maxExcursion, 0.25 * max(abs(e0), 1),
            "unbounded energy excursion \(maxExcursion)")
    }

    func testBipedDropsStandsAndMatchesMetal() throws {
        // The biped drops, feet contact the plane, drives hold a crouch.
        // CPU and Metal must agree over the contact-rich horizon.
        let model = SteelModel(articulations: [Self.freeBaseBiped()], worlds: 2)
        let cpu = SteelCPUSolver(model: model)
        var sc = SteelState(model: model)
        for d in 0..<model.dofCount where model.targetKe[d] > 0 {
            sc.targetPos[d] = 0.3
        }
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("no Metal device")
        }
        let gpu = try SteelMetalSolver(model: model)
        gpu.upload(sc)
        var sg = sc

        for _ in 0..<300 { try cpu.stepChecked(&sc, dt: 0.004) }
        try gpu.run(steps: 300, dt: 0.004)
        gpu.download(into: &sg)

        // Both simulations keep the base above the ground and finite.
        for s in [sc, sg] {
            XCTAssertTrue(s.q.allSatisfy { $0.isFinite })
            XCTAssertGreaterThan(s.q[2], 0.1, "base fell through")
        }
        // Trajectory agreement to fp32 contact-rich tolerance.
        for i in 0..<sc.q.count {
            XCTAssertEqual(
                sc.q[i], sg.q[i], accuracy: 3e-2,
                "q[\(i)] diverged cpu=\(sc.q[i]) gpu=\(sg.q[i])")
        }
    }

    func testTwelveDofMassMatrixSPD() {
        // Deep-chain CRBA must produce an SPD matrix (Cholesky succeeds with
        // no clamping): verify L L^T reconstructs H to fp32 tolerance.
        let model = SteelModel(articulations: [Self.chain(links: 12)], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        for i in 0..<12 { state.q[i] = Float(i) * 0.3 - 1.5 }
        solver.qdWork = state.qd
        solver.forwardKinematics(state)
        solver.inverseDynamics(state)
        solver.computeTau(state, dt: 0.002)
        solver.massMatrix()
        solver.factorize()
        let n = 12
        let H = solver.H[0], L = solver.L[0]
        for i in 0..<n {
            for j in 0...i {
                var s: Float = 0
                for k in 0...j { s += L[i * n + k] * L[j * n + k] }
                // massMatrix() already folds armature + drive K into H.
                let want = H[i * n + j]
                XCTAssertEqual(
                    s, want, accuracy: 1e-3 * max(1, abs(want)),
                    "LL^T[\(i)][\(j)]")
            }
        }
    }
}
