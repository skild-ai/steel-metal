// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Metal
import Scene
@testable import Solver

/// Deep-chain explicit-integration regressions. For these fixtures, increasing
/// depth and spin shrinks the useful timestep. n·ω·dt is an empirical warning
/// indicator, not a universal stability bound for arbitrary masses/topologies.
///
/// Earlier experiments rejected midpoint bias re-evaluation, velocity-only
/// backward Euler, one-Newton finite-difference pose/velocity integration and
/// frozen-Jacobian refinement; see history for their implementation/results.
/// No velocity cap is applied. These speed gates supplement, rather than
/// replace, the independent energy/timestep audit in SteelIntegrationAuditTests.
/// A contact-driven WreckingBall failure is not reproduced merely by its
/// authored contact-free startup, which stays finite in that 10-second audit.
final class SteelSpinEdgeTests: XCTestCase {

    /// Hanging rope of ball joints; capsule-like inertia (a near-singular
    /// axial component would explode on ANY coupling and measure that,
    /// not the Coriolis edge).
    static func ballChain(
        links: Int, linkLength l: Float = 0.25,
        mass m: Float = 0.3
    ) -> SteelArticulation {
        var bodies: [SteelBody] = []
        var joints: [SteelJoint] = []
        let i0 = m * l * l / 12
        for k in 0..<links {
            bodies.append(
                SteelBody(
                    mass: m, inertia: F3(i0, i0, i0 * 0.4),
                    com: F3(0, 0, -l / 2)))
            joints.append(
                SteelJoint(
                    type: .ball, parent: Int32(k - 1), child: Int32(k),
                    parentAnchor: Transform(
                        position: k == 0 ? F3(0, 0, 3) : F3(0, 0, -l),
                        rotation: Quat(real: 1, imag: .zero))))
        }
        return SteelArticulation(bodies: bodies, joints: joints)
    }

    /// Velocity growth of a rope whose ROOT spins at `omega`, integrated
    /// for one simulated second with the spin cap parked out of reach.
    func spinGrowth(
        links: Int, omega: Float, dt: Float,
        gravity: F3 = .zero
    ) -> Float {
        let model = SteelModel(
            articulations: [Self.ballChain(links: links)],
            worlds: 1, gravity: gravity)
        var o = SteelOptions()
        o.iterations = 4
        o.velocityIterations = 0
        let cpu = SteelCPUSolver(model: model, options: o)
        var st = SteelState(model: model)
        st.qd[0] = omega
        for j in 1..<links { st.qd[3 * j + (j % 2)] = omega * 0.02 }
        let v0 = st.qd.reduce(Float(0)) { max($0, abs($1)) }
        do {
            for _ in 0..<Int((1.0 / dt).rounded()) { try cpu.stepChecked(&st, dt: dt) }
        } catch {
            return .infinity  // the state blew up
        }
        return st.qd.reduce(Float(0)) { max($0, abs($1)) } / max(v0, 1e-9)
    }

    func testDepthScaledEdgeAndSubstepFix() {
        // Shallow chains are stable at the app rate...
        for links in [2, 4] {
            let g = spinGrowth(links: links, omega: 12, dt: 1.0 / 60)
            print(String(format: "links=%-2d 12rad/s @1/60  %.2fx", links, g))
            XCTAssertLessThan(g, 3, "shallow chain unstable at app rate")
        }
        // ...a 12-link rope is NOT (n·ω·dt = 2.4, past the bound)...
        let deep60 = spinGrowth(links: 12, omega: 12, dt: 1.0 / 60)
        print(
            String(
                format: "links=12 12rad/s @1/60  %@",
                deep60.isFinite ? String(format: "%.0fx", deep60) : "inf"))
        XCTAssertGreaterThan(
            deep60, 100,
            "12-link @1/60 became stable — the depth law changed, re-measure")
        // ...and four substeps bring it back inside (n·ω·dt = 0.6).
        let deep240 = spinGrowth(links: 12, omega: 12, dt: 1.0 / 240)
        print(String(format: "links=12 12rad/s @1/240 %.2fx", deep240))
        XCTAssertLessThan(deep240, 3, "substepped deep chain unstable")
    }

    func testRopeUnderGravityAtSubstepRate() {
        // The user-visible scenario at the substepped rate: a 30-link rope
        // kicked sideways swings and whips without pumping (n·ω·dt ≈ 0.5).
        let g = spinGrowth(
            links: 30, omega: 4, dt: 1.0 / 240,
            gravity: F3(0, 0, -9.81))
        print(String(format: "rope30 4rad/s gravity @1/240  %.2fx", g))
        XCTAssertTrue(g.isFinite, "rope went non-finite at substep rate")
        // Gravity converts height to speed, so allow healthy swing growth;
        // the explosion mode is orders of magnitude, not single digits.
        XCTAssertLessThan(g, 10, "rope pumps energy at substep rate")
    }

    func testAuthoredPendulumAtAppRate() throws {
        let scene = SteelPassivePendulumTests.pendulum()
        let compiled = try SteelSceneCompiler.compile(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity),
            budget: .cpu)
        var options = SteelOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let cpu = SteelCPUSolver(
            model: compiled.model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: max(64, compiled.model.bodyCount * 60)))
        var state = compiled.initialState
        let dt: Float = 1 / 240
        var firstBad: Int?
        var peak: Float = 0
        for step in 0..<(10 * 240) {
            try cpu.stepChecked(&state, dt: dt)
            let maximum = state.qd.reduce(Float(0)) {
                $1.isFinite ? max($0, abs($1)) : .infinity
            }
            peak = max(peak, maximum)
            if firstBad == nil, maximum > 100 || !maximum.isFinite {
                firstBad = step
                break
            }
        }
        XCTAssertNil(firstBad, "pendulum became unstable; peak |qd|=\(peak)")
    }

    func testAuthoredPendulumFitsOneExactMetalTree() throws {
        let scene = SteelPassivePendulumTests.pendulum()
        XCTAssertTrue(
            scene.joints.allSatisfy {
                $0.hingeAxis != nil && $0.stiffnessAng == .infinity
            }, "the planar pendulum must be authored as hard revolute joints")

        let compiled = try SteelSceneCompiler.compile(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity),
            budget: .metal)
        XCTAssertEqual(compiled.model.articulationCount, 1)
        XCTAssertEqual(
            compiled.model.closureBodyA.count, 0,
            "a split closure can visibly stretch the chain")
        XCTAssertEqual(
            compiled.model.dofCount, scene.joints.count,
            "each planar hinge should contribute exactly one DOF")
    }

    func testAuthoredPendulumMetalTopologyStaysFinite() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let scene = SteelPassivePendulumTests.pendulum()
        let compiled = try SteelSceneCompiler.compile(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity),
            budget: .metal)
        var options = SteelOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let capacity = SteelCapacity(
            maxRowsPerWorld: max(64, compiled.model.bodyCount * 60))
        let metal = try SteelMetalSolver(
            model: compiled.model, options: options, capacity: capacity)
        metal.upload(compiled.initialState)
        try metal.run(steps: 10 * 240, dt: 1 / 240)
        var state = compiled.initialState
        metal.download(into: &state)
        let maximum = state.qd.reduce(Float(0)) {
            $1.isFinite ? max($0, abs($1)) : .infinity
        }
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertLessThan(maximum, 100, "Metal pendulum exploded: |qd|=\(maximum)")
    }
}
