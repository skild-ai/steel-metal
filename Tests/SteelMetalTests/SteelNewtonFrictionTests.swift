// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import SteelCore
@testable import SteelMetal

/// Newton's fixed_normal contact friction (SteelFrictionModel.newtonFixedNormal) with and without
/// persistent friction patches: the region and anchor geometry, the Coulomb threshold of a pushed
/// box, the patches' hold under a static load, and agreement of the CPU oracle with every Metal
/// configuration (Documentation/Friction.md).
final class SteelNewtonFrictionTests: XCTestCase {
    static let dt: Float = 1.0 / 240
    static let half: Float = 0.1
    static let mass: Float = 1
    static let mu: Float = 0.5
    static let g: Float = 9.81

    /// One free box per world (0.2 m cube by default) resting on the ground plane, pushed along x by
    /// `forces[w]`.
    static func pushedBoxes(_ forces: [Float], extents: F3 = F3(repeating: half)) -> (SteelModel, SteelState) {
        let e2 = 4 * extents * extents
        let inertia = mass / 12 * F3(e2.y + e2.z, e2.x + e2.z, e2.x + e2.y)
        let art = SteelArticulation(
            bodies: [SteelBody(mass: mass, inertia: inertia, shape: .box(extents), friction: mu)],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: forces.count, gravity: F3(0, 0, -g))
        model.groundFriction = mu
        var state = SteelState(model: model)
        for (w, force) in forces.enumerated() {
            state.q[w * 7 + 2] = extents.z
            state.appliedTau[w * 6] = force
        }
        return (model, state)
    }

    static func options(anchorBeta: Float) -> SteelOptions {
        var options = SteelOptions.newtonSteel
        options.frictionAnchorBeta = anchorBeta
        options.angularDamping = 0
        return options
    }

    enum Backend: CaseIterable { case cpu, immediate, propagation }

    /// Steps every world for `steps` steps and returns each step's state.
    static func run(
        _ model: SteelModel, _ initial: SteelState, _ options: SteelOptions, _ backend: Backend,
        steps: Int
    ) throws -> [SteelState] {
        var state = initial
        var out: [SteelState] = []
        switch backend {
        case .cpu:
            let solver = SteelCPUSolver(model: model, options: options)
            for _ in 0..<steps {
                try solver.stepChecked(&state, dt: dt)
                out.append(state)
            }
        case .immediate, .propagation:
            let configuration: SteelSolverConfiguration = backend == .immediate ? .immediate : .propagation
            let solver = try SteelMetalSolver(model: model, options: options, configuration: configuration)
            solver.upload(state)
            for _ in 0..<steps {
                try solver.run(steps: 1, dt: dt)
                solver.download(into: &state)
                out.append(state)
            }
        }
        return out
    }

    // MARK: Regions and anchors (friction_patches.py `_build`)

    func testSquareFootprintKeepsItsCanonicalDiagonal() {
        let corners = [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(-0.1, 0.1, 0), F3(0.1, 0.1, 0)]
        let regions = steelFrictionRegions(
            centers: corners, normals: Array(repeating: F3(0, 0, 1), count: 4),
            mu: Array(repeating: 0.5, count: 4), radius: 0.17)
        XCTAssertEqual(regions.count, 1)
        XCTAssertEqual(regions[0].members, [0, 1, 2, 3])
        // Isotropic: the lexicographically first corner and the corner farthest from it.
        XCTAssertEqual(regions[0].anchors.map(\.contact), [0, 3])
        XCTAssertEqual(regions[0].anchors[0].location, corners[0])
        XCTAssertEqual(regions[0].anchors[1].location, corners[3])
    }

    func testRectangularFootprintAnchorsAtItsShortEdges() {
        // A 0.4 x 0.1 footprint: the anchors sit at the centers of the two short edges.
        let corners = [F3(-0.2, -0.05, 0), F3(0.2, -0.05, 0), F3(-0.2, 0.05, 0), F3(0.2, 0.05, 0)]
        let regions = steelFrictionRegions(
            centers: corners, normals: Array(repeating: F3(0, 0, 1), count: 4),
            mu: Array(repeating: 0.5, count: 4), radius: 0.3)
        XCTAssertEqual(regions.count, 1)
        let locations = regions[0].anchors.map(\.location).sorted { $0.x < $1.x }
        XCTAssertEqual(locations.count, 2)
        XCTAssertEqual(simd_distance(locations[0], F3(-0.2, 0, 0)), 0, accuracy: 1e-6)
        XCTAssertEqual(simd_distance(locations[1], F3(0.2, 0, 0)), 0, accuracy: 1e-6)
    }

    func testGapFilterRetainsRegionSupportWhileSelectingEligibleWitnesses() {
        let centers = [F3(-0.01, 0, 0), .zero, F3(0.01, 0, 0)]
        let normals = [F3](repeating: F3(0, 0, 1), count: 3), mu = [Float](repeating: 0.5, count: 3)
        let partial = steelFrictionRegions(centers: centers, normals: normals, mu: mu,
                                           radius: 0.2, eligible: [false, true, false])
        XCTAssertEqual(partial.map(\.members), [[0, 1, 2]])
        XCTAssertEqual(partial[0].anchors.map(\.contact), [1])
        XCTAssertFalse(partial[0].carryOnly)
        let filtered = steelFrictionRegions(centers: centers, normals: normals, mu: mu,
                                            radius: 0.2, eligible: [false, false, false])
        XCTAssertEqual(filtered[0].members, [0, 1, 2])
        XCTAssertTrue(filtered[0].carryOnly)
    }

    func testIncompatibleContactsFormSeparateRegions() {
        // Different planes (offset beyond 0.02 r along the normal), different coefficients and
        // tilted normals each start a region of their own.
        let n = F3(0, 0, 1)
        let tilted = simd_normalize(F3(0.2, 0, 1))
        let regions = steelFrictionRegions(
            centers: [F3(0, 0, 0), F3(0.05, 0, 0.01), F3(0, 0.05, 0), F3(-0.05, 0, 0)],
            normals: [n, n, n, tilted], mu: [0.5, 0.5, 0.3, 0.5], radius: 0.17)
        XCTAssertEqual(regions.map(\.members), [[0], [1], [2], [3]])
        XCTAssertTrue(regions.allSatisfy { $0.anchors.count == 1 })
    }

    // MARK: Coulomb threshold

    /// A box pushed below mu m g holds; above it slides at (F - mu m g) / m. Point friction and
    /// patches, on the CPU oracle and every Metal configuration.
    func testPushedBoxHoldsBelowAndSlidesAboveTheCoulombForce() throws {
        let limit = Self.mu * Self.mass * Self.g
        let forces: [Float] = [0.9 * limit, 1.1 * limit]
        let (model, initial) = Self.pushedBoxes(forces)
        let steps = 240
        for beta: Float in [0.2, 0] {
            for backend in Backend.allCases {
                let states = try Self.run(model, initial, Self.options(anchorBeta: beta), backend, steps: steps)
                let end = states[steps - 1]
                let t = Float(steps) * Self.dt
                // Point friction creeps under a static load (what the patches' anchors correct).
                let hold: Float = beta > 0 ? 2e-5 : 1e-3
                XCTAssertLessThan(abs(end.q[0]), hold, "beta \(beta) \(backend): held box moved \(end.q[0]) m")
                let a = (forces[1] - limit) / Self.mass
                XCTAssertEqual(end.qd[6], a * t, accuracy: 0.01 * a * t, "beta \(beta) \(backend): sliding speed")
                XCTAssertEqual(
                    end.q[7], 0.5 * a * t * t, accuracy: 0.02 * 0.5 * a * t * t,
                    "beta \(beta) \(backend): sliding distance")
                // The box stays on the ground and upright.
                for w in 0..<2 { XCTAssertEqual(end.q[w * 7 + 2], Self.half, accuracy: 1e-3) }
            }
        }
    }

    /// The patches' anchors carry the elastic displacement of a held box, so it does not creep under
    /// a static load: after two seconds the anchored box is within 1e-5 m of where it settled.
    func testPatchAnchorsHoldAStaticLoadWithoutCreep() throws {
        let (model, initial) = Self.pushedBoxes([0.95 * Self.mu * Self.mass * Self.g])
        let states = try Self.run(model, initial, Self.options(anchorBeta: 0.2), .cpu, steps: 480)
        let settled = states[59].q[0]
        XCTAssertLessThan(abs(states[479].q[0] - settled), 1e-5, "creep \(states[479].q[0] - settled) m")
    }

    // MARK: CPU and Metal

    /// The Metal port follows the CPU oracle step by step on a tumbling, landing box (regions change,
    /// anchors are matched and released) in every configuration. The box is not a cube: a nearly
    /// square footprint sits on Newton's isotropy threshold, where float32 round-off picks the anchors.
    func testMetalFollowsTheOracle() throws {
        let (model, base) = Self.pushedBoxes([2, -3], extents: F3(0.15, 0.1, 0.07))
        var initial = base
        for w in 0..<2 {
            initial.q[w * 7 + 2] = 0.25 + 0.05 * Float(w)
            let axis = simd_normalize(F3(0.3, 1, 0.2 * Float(w)))
            let rotation = simd_quatf(angle: 0.4 + 0.3 * Float(w), axis: axis)
            initial.q[w * 7 + 3] = rotation.imag.x
            initial.q[w * 7 + 4] = rotation.imag.y
            initial.q[w * 7 + 5] = rotation.imag.z
            initial.q[w * 7 + 6] = rotation.real
            initial.qd[w * 6 + 3] = 1.5
            initial.qd[w * 6 + 1] = 0.4
        }
        for beta: Float in [0.2, 0] {
            let options = Self.options(anchorBeta: beta)
            let reference = try Self.run(model, initial, options, .cpu, steps: 120)
            for backend in [Backend.immediate, .propagation] {
                let states = try Self.run(model, initial, options, backend, steps: 120)
                var worst: Float = 0
                for (a, b) in zip(states, reference) {
                    for (x, y) in zip(a.q, b.q) { worst = max(worst, abs(x - y)) }
                }
                XCTAssertLessThan(worst, 2e-4, "beta \(beta) \(backend): max |q - q_cpu| \(worst)")
            }
        }
    }
}
