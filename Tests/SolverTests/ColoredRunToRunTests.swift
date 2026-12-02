// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd
@testable import Solver

/// The colored step repeats bit for bit from the same inputs: every order the solve depends on is
/// a function of the state, never of which GPU thread got somewhere first.
final class ColoredRunToRunTests: XCTestCase {
    private let identity = Quat(real: 1, imag: .zero)

    private func advance(_ solver: ColoredSolver, _ frames: Int) throws {
        for _ in 0..<frames {
            let command = try solver.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
        }
    }

    /// The rows of each color are swept in row order, so the contacts of a color come in contact
    /// order.
    private func assertColorsInContactOrder(_ solver: ColoredSolver, world: Int = 0, _ context: String) {
        for (color, contacts) in solver.propagationContactColors(world: world).enumerated() {
            XCTAssertEqual(contacts, contacts.sorted(), "\(context), color \(color)")
        }
    }

    /// Forty-eight boxes in three loose layers on a tray that rests on the ground. The tray carries
    /// more contacts than there are exact colors, so its surplus goes to the batches, whose bodies
    /// are shared. Warm starts, friction anchors and momentum carry state from step to step.
    private func trayPile() throws -> ColoredSceneInput {
        let tray = SteelBody(mass: 6, inertia: F3(0.6, 0.6, 1.1), shape: .box(F3(0.5, 0.5, 0.03)), friction: 0.7)
        var articulations = [SteelArticulation(bodies: [tray], joints: [
            SteelJoint(type: .free, parent: -1, child: 0,
                       parentAnchor: Transform(position: F3(0, 0, 0.03), rotation: identity), armature: 0)])]
        let box = SteelBody(mass: 0.4, inertia: F3(repeating: 0.0012), shape: .box(F3(repeating: 0.05)), friction: 0.6)
        for k in 0..<48 {
            let (i, j, layer) = (k % 4, (k / 4) % 4, k / 16)
            let position = F3(Float(i) * 0.21 - 0.315 + 0.01 * Float(layer), Float(j) * 0.21 - 0.315,
                              0.06 + 0.051 + Float(layer) * 0.104)
            let rotation = Quat(angle: 0.15 * Float(i) - 0.1 * Float(j) + 0.2 * Float(layer), axis: F3(0, 0, 1))
            articulations.append(SteelArticulation(bodies: [box], joints: [
                SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: position, rotation: rotation),
                           armature: 0)]))
        }
        var model = SteelModel(articulations: articulations, worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var options = SteelOptions()
        options.contactWarmStart = true
        options.nesterovMomentum = true
        options.frictionAnchorBeta = 0.2
        options.iterations = 6
        return try ColoredSceneInput(name: "tray pile", model: model, state: SteelState(model: model),
                                     options: options, frameDuration: 1.0 / 120, substeps: 2)
    }

    /// Three runs of the pile, two seconds each, end bit for bit equal, as does the middle of the
    /// run; the tray's surplus goes to the batches, and every color's rows are swept in row order.
    func testTrayPileWithBatchesRepeatsBitForBit() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let scene = try ColoredScenePacker.pack(trayPile())
        var runs: [[UInt32]] = [], usedBatches = false
        for run in 0..<3 {
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false)
            var record: [UInt32] = []
            for frame in 0..<240 {
                try advance(solver, 1)
                guard frame % 20 == 0 else { continue }
                assertColorsInContactOrder(solver, "run \(run), frame \(frame)")
                usedBatches = usedBatches || solver.propagationContactColors().count > solver.contactBodies().exactColors
                if frame == 120 { record += solver.bodyPoses(world: 0).map(\.bitPattern) }
            }
            try solver.checkCapacity()
            let poses = solver.bodyPoses(world: 0)
            XCTAssertTrue(poses.allSatisfy(\.isFinite))
            // The boxes stay on the tray (above its top face) and the tray on the ground.
            for body in 1..<49 { XCTAssertGreaterThan(poses[8 * body + 2], 0.06, "box \(body)") }
            record += poses.map(\.bitPattern)
            runs.append(record)
        }
        XCTAssertTrue(usedBatches, "the tray's surplus contacts must go to the batches")
        XCTAssertEqual(runs[0], runs[1])
        XCTAssertEqual(runs[0], runs[2])
    }

    /// Two batched worlds of the pile (a scan of 256 threads instead of 1024): identical inputs
    /// give identical worlds, and two runs end bit for bit equal.
    func testBatchedWorldsRepeatBitForBit() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let scene = try ColoredScenePacker.pack(trayPile())
        var runs: [[UInt32]] = []
        for run in 0..<2 {
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false, batchWorlds: 2)
            for frame in 0..<120 {
                try advance(solver, 1)
                if frame % 30 == 0 {
                    assertColorsInContactOrder(solver, world: 1, "run \(run), frame \(frame)")
                }
            }
            try solver.checkCapacity()
            let worlds = (0..<2).map { solver.bodyPoses(world: $0).map(\.bitPattern) }
            XCTAssertEqual(worlds[0], worlds[1], "run \(run)")
            runs.append(worlds[0])
        }
        XCTAssertEqual(runs[0], runs[1])
    }

    /// Forty spinning tops on carriers that slide down onto the slab at the root of their
    /// articulation, which rests on the ground: every top touches the slab through a
    /// same-articulation (dense) contact with a torsion row, more than one SIMD group of them. The
    /// dense rows are swept in order, so the torsion rows take their places in contact order, and
    /// runs repeat bit for bit.
    func testDenseTorsionRowsFollowContactOrderAndRepeat() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let slab = SteelBody(mass: 20, inertia: F3(2, 2, 4), shape: .box(F3(0.6, 0.6, 0.05)), friction: 0.5)
        let carrier = SteelBody(mass: 0.1, inertia: F3(repeating: 0.1))
        let top = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.05), friction: 0.5)
        var bodies = [slab]
        var joints = [SteelJoint(type: .free, parent: -1, child: 0,
                                 parentAnchor: Transform(position: F3(0, 0, 0.05), rotation: identity), armature: 0)]
        let tops = 40
        for k in 0..<tops {
            var slide = SteelJoint(type: .prismatic, parent: 0, child: Int32(bodies.count))
            slide.axis = F3(0, 0, 1)
            slide.parentAnchor = Transform(position: F3(Float(k % 8) * 0.15 - 0.525, Float(k / 8) * 0.15 - 0.3, 0.1),
                                          rotation: identity)
            bodies.append(carrier)
            var spin = SteelJoint(type: .revolute, parent: Int32(bodies.count - 1), child: Int32(bodies.count))
            spin.axis = F3(0, 0, 1)
            bodies.append(top)
            joints += [slide, spin]
        }
        var model = SteelModel(articulations: [SteelArticulation(bodies: bodies, joints: joints)], worlds: 1,
                               gravity: F3(0, 0, -10))
        model.groundEnabled = true
        var state = SteelState(model: model)
        // The slab's free joint takes seven coordinates and six rates; each top then a slide and a spin.
        for k in 0..<tops {
            state.q[7 + 2 * k] = -1e-5
            state.qd[6 + 2 * k + 1] = 3 + 0.1 * Float(k)
        }
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = 8
        options.contactWarmStart = true
        var input = try ColoredSceneInput(name: "dense torsion tops", model: model, state: state, options: options,
                                          frameDuration: 0.01, substeps: 2)
        for i in input.shapes.indices where input.shapes[i].body > 0 { input.shapes[i].torsionRadius = 0.04 }
        let scene = try ColoredScenePacker.pack(input)
        XCTAssertEqual(scene.constants["TORS"], 1)
        var runs: [[UInt32]] = []
        for run in 0..<3 {
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false)
            var torsionRows = 0
            for frame in 0..<120 {
                try advance(solver, 1)
                let slots = solver.denseTorsionContactSlots()
                XCTAssertEqual(slots, slots.sorted(), "run \(run), frame \(frame)")
                torsionRows = max(torsionRows, slots.count)
            }
            try solver.checkCapacity()
            XCTAssertEqual(torsionRows, tops, "every top must have a torsion row (dense rows \(solver.statistics.peakDenseRows))")
            let twists = try solver.bodyTwists(world: 0)
            // Torsion slows every top.
            for k in 0..<tops { XCTAssertLessThan(abs(twists[2 + 2 * k].angular.z), 3 + 0.1 * Float(k) - 0.1, "top \(k)") }
            runs.append(twists.flatMap { [$0.linear.x, $0.linear.y, $0.linear.z, $0.angular.x, $0.angular.y, $0.angular.z] }
                .map(\.bitPattern) + solver.bodyPoses(world: 0).map(\.bitPattern))
        }
        XCTAssertEqual(runs[0], runs[1])
        XCTAssertEqual(runs[0], runs[2])
    }

    /// A scene of thousands of bodies, whose prepare, coloring and solve the host sequences over
    /// many threadgroups: two runs of close-packed spheres settling onto the ground repeat bit for bit.
    func testWideSceneRepeatsBitForBit() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let count = ColoredScenePacker.Capacity.wideSolveBodies
        let ball = SteelBody(mass: 1, inertia: F3(repeating: 0.00144), shape: .sphere(radius: 0.06), friction: 0.5)
        let articulations = (0..<count).map { index -> SteelArticulation in
            let layer = index / 1200, cell = index % 1200
            let origin = F3(Float(cell % 40) * 0.121 + 0.06 * Float(layer), Float(cell / 40) * 0.121 + 0.06 * Float(layer),
                            0.0605 + 0.1 * Float(layer))
            return SteelArticulation(bodies: [ball], joints: [
                SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: origin, rotation: identity))])
        }
        var model = SteelModel(articulations: articulations, worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var options = SteelOptions()
        options.iterations = 4
        var input = try ColoredSceneInput(name: "sphere bed", model: model, state: SteelState(model: model),
                                          options: options, frameDuration: 1.0 / 120, substeps: 2)
        input.options.maxPairs = 65536
        input.options.maxContacts = 16384
        input.options.maxBodyPairs = 16384
        let scene = try ColoredScenePacker.pack(input)
        XCTAssertEqual(scene.constants["WIDE"], 1)
        var runs: [[UInt32]] = []
        for _ in 0..<2 {
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false)
            try advance(solver, 30)
            try solver.checkCapacity()
            XCTAssertGreaterThan(solver.statistics.contacts, 2000)
            runs.append(solver.bodyPoses(world: 0).map(\.bitPattern))
        }
        XCTAssertEqual(runs[0], runs[1])
    }
}
