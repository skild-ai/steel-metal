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
        options.frictionModel = .patch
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

    /// Sixteen boxes on a kinematic slab, sixteen more on top of them. The colors follow the
    /// greedy first fit in the order of the bids (a fixed hash of a run's first contact): a
    /// contact's exact color is the lowest one that no contact before it in that order holds on
    /// one of its moving bodies, so every lower color holds such a contact. The kinematic slab
    /// conflicts with nothing, so one exact color carries several of its contacts. Runs repeat
    /// bit for bit.
    func testColorsAreFirstFitInBidOrderAndSkipKinematicBodies() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let slab = SteelBody(mass: 0, inertia: F3(repeating: 0), shape: .box(F3(0.6, 0.6, 0.05)), friction: 0.6)
        var articulations = [SteelArticulation(bodies: [slab], joints: [
            SteelJoint(type: .free, parent: -1, child: 0,
                       parentAnchor: Transform(position: F3(0, 0, 0.05), rotation: identity), armature: 0)])]
        let box = SteelBody(mass: 0.4, inertia: F3(repeating: 0.0012), shape: .box(F3(repeating: 0.05)), friction: 0.6)
        for k in 0..<32 {
            let (i, j, layer) = (k % 4, (k / 4) % 4, k / 16)
            let position = F3(Float(i) * 0.22 - 0.33, Float(j) * 0.22 - 0.33, 0.1 + 0.0505 + Float(layer) * 0.101)
            articulations.append(SteelArticulation(bodies: [box], joints: [
                SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: position, rotation: identity),
                           armature: 0)]))
        }
        var model = SteelModel(articulations: articulations, worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = false
        var options = SteelOptions()
        options.iterations = 6
        let input = try ColoredSceneInput(name: "kinematic slab", model: model, state: SteelState(model: model),
                                          options: options, frameDuration: 1.0 / 120, substeps: 2)
        let scene = try ColoredScenePacker.pack(input)
        var runs: [[UInt32]] = []
        for run in 0..<2 {
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false)
            var slabShared = false
            for frame in 0..<120 {
                try advance(solver, 1)
                guard frame % 10 == 9 else { continue }
                let (pairs, exact) = solver.contactBodies()
                let colors = solver.propagationContactColors()
                func moving(_ contact: Int) -> Set<Int> { Set([pairs[contact].x, pairs[contact].y].filter { $0 > 0 }) }
                // Contacts with a color of their own (not waiting in the tail), and each one's run:
                // the consecutive colored contacts of one pair, which bid as their first.
                let tail = solver.tailColor()
                let colored = Set(colors.enumerated().filter { $0.offset != tail }.flatMap(\.element))
                func head(_ contact: Int) -> Int {
                    var c = contact
                    while c > 0 && colored.contains(c - 1) && pairs[c - 1] == pairs[c] { c -= 1 }
                    return c
                }
                func heaviness(_ contact: Int) -> UInt32 {
                    let p = pairs[contact]
                    let compliance = (p.x > 0 ? Float(1.0 / 0.4) : 0) + (p.y > 0 ? Float(1.0 / 0.4) : 0)
                    return compliance > 0 ? UInt32(max(1.0, min(62.0, 32.0 - floor(2.0 * log2(compliance))))) : 63
                }
                func bid(_ contact: Int) -> UInt32 {
                    let h = head(contact)
                    return (heaviness(h) << 26) | ((UInt32(h) &* 0x00f1_bbcd) & 0x03ff_ffff)
                }
                func before(_ other: Int, _ contact: Int) -> Bool {
                    head(other) == head(contact) ? other < contact : bid(other) > bid(contact)
                }
                for (color, contacts) in colors.enumerated() where color < exact {
                    XCTAssertEqual(contacts, contacts.sorted(), "run \(run), frame \(frame), color \(color)")
                    let bodies = contacts.flatMap { moving($0) }
                    XCTAssertEqual(Set(bodies).count, bodies.count, "run \(run), frame \(frame), color \(color) shares a body")
                    slabShared = slabShared || contacts.filter { pairs[$0].x == 0 || pairs[$0].y == 0 }.count > 1
                    for c in contacts {
                        for lower in 0..<color {
                            XCTAssertTrue(colors[lower].contains { before($0, c) && !moving($0).isDisjoint(with: moving(c)) },
                                          "run \(run), frame \(frame): contact \(c) in color \(color) skipped free color \(lower)")
                        }
                    }
                }
            }
            XCTAssertTrue(slabShared, "the kinematic slab must not conflict")
            try solver.checkCapacity()
            let poses = solver.bodyPoses(world: 0)
            for body in 1..<33 { XCTAssertGreaterThan(poses[8 * body + 2], 0.12, "box \(body) stays on the slab") }
            runs.append(poses.map(\.bitPattern))
        }
        XCTAssertEqual(runs[0], runs[1])
    }

    /// Balls thrown down onto a loaded tray land between detections: their contacts were not within
    /// their gaps when the colors were chosen, so they wait in the tail, which shares the tray
    /// with every ball and must be solved one row after another. The tray's own load overflows
    /// into the batches, so the tail's rows are built beside shared bodies. The tail holds rows on
    /// one body, the balls end above the tray, and runs (with and without the keep-warm kernel,
    /// which changes how threads are scheduled) repeat bit for bit.
    func testLateContactsInTheTailAreSolvedInOrder() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let tray = SteelBody(mass: 6, inertia: F3(0.6, 0.6, 1.1), shape: .box(F3(0.5, 0.5, 0.03)), friction: 0.7)
        var articulations = [SteelArticulation(bodies: [tray], joints: [
            SteelJoint(type: .free, parent: -1, child: 0,
                       parentAnchor: Transform(position: F3(0, 0, 0.03), rotation: identity), armature: 0)])]
        let box = SteelBody(mass: 0.4, inertia: F3(repeating: 0.0012), shape: .box(F3(repeating: 0.05)), friction: 0.6)
        for k in 0..<16 {
            let position = F3(Float(k % 4) * 0.21 - 0.315, Float(k / 4) * 0.21 - 0.315, 0.06 + 0.051)
            articulations.append(SteelArticulation(bodies: [box], joints: [
                SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: position, rotation: identity),
                           armature: 0)]))
        }
        let ball = SteelBody(mass: 0.1, inertia: F3(repeating: 0.0001), shape: .sphere(radius: 0.03), friction: 0.5)
        for k in 0..<9 {
            let position = F3(Float(k % 3) * 0.21 - 0.105 + 0.105, Float(k / 3) * 0.21 - 0.105 + 0.105, 0.36)
            articulations.append(SteelArticulation(bodies: [ball], joints: [
                SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: position, rotation: identity),
                           armature: 0)]))
        }
        var model = SteelModel(articulations: articulations, worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var state = SteelState(model: model)
        for k in 0..<9 { state.qd[6 * (17 + k) + 2] = -4 }
        var options = SteelOptions()
        options.contactWarmStart = true
        options.iterations = 6
        let input = try ColoredSceneInput(name: "thrown balls", model: model, state: state, options: options,
                                          frameDuration: 1.0 / 60, substeps: 8)
        let scene = try ColoredScenePacker.pack(input)
        var runs: [[UInt32]] = [], longestTail = 0
        for run in 0..<4 {
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: run % 2 == 1)
            for _ in 0..<60 {
                try advance(solver, 1)
                let colors = solver.propagationContactColors()
                let tail = solver.tailColor()
                if tail < colors.count { longestTail = max(longestTail, colors[tail].count) }
            }
            try solver.checkCapacity()
            let poses = solver.bodyPoses(world: 0)
            for k in 0..<9 { XCTAssertGreaterThan(poses[8 * (17 + k) + 2], 0.06, "ball \(k) stays above the tray") }
            runs.append(poses.map(\.bitPattern))
        }
        XCTAssertGreaterThan(longestTail, 1, "the balls' landings must reach the tail")
        for run in 1..<4 { XCTAssertEqual(runs[0], runs[run], "run \(run)") }
    }

    /// A frictionless box thrown down lands between detections, so its four corner contacts wait in
    /// the tail, all on one body. One sweep (no velocity pass, no warm start) solved in order stops
    /// the box: each corner sees what the corners before it did. Solved side by side, each corner
    /// would take the whole approach and the box would leave the ground.
    ///
    /// A loaded tray beside it puts its surplus in the batches, so the rows are built with shares.
    /// The tail has none: the tray stands where a lookup of the tail's color as a batch would read
    /// its counts, which would make the box respond as if split and leave it falling.
    func testTailRowsSeeTheRowsBeforeThem() throws {
        try checkTailRowsSeeTheRowsBeforeThem(spheres: 0)
    }

    /// The same landing in a scene of thousands of bodies (a bed of spheres resting on the ground far
    /// away, and no tray), whose coloring the host sequences over many threadgroups. Without
    /// batches the wide solve's dispatches take the tail too, and must keep it to one thread.
    func testWideTailRowsSeeTheRowsBeforeThem() throws {
        try checkTailRowsSeeTheRowsBeforeThem(spheres: ColoredScenePacker.Capacity.wideSolveBodies)
    }

    private func checkTailRowsSeeTheRowsBeforeThem(spheres: Int) throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        func scene(trayIndex: Int) throws -> ColoredPackedScene {
            let thrown = SteelBody(mass: 1, inertia: F3(repeating: 0.0067), shape: .box(F3(repeating: 0.1)), friction: 0)
            let tray = SteelBody(mass: 6, inertia: F3(0.6, 0.6, 1.1), shape: .box(F3(0.5, 0.5, 0.03)), friction: 0.7)
            let box = SteelBody(mass: 0.4, inertia: F3(repeating: 0.0012), shape: .box(F3(repeating: 0.05)), friction: 0.6)
            let ball = SteelBody(mass: 1, inertia: F3(repeating: 0.00144), shape: .sphere(radius: 0.06), friction: 0.5)
            func free(_ body: SteelBody, _ position: F3) -> SteelArticulation {
                SteelArticulation(bodies: [body], joints: [
                    SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: position, rotation: identity),
                               armature: 0)])
            }
            var loaded = spheres > 0 ? [] : (0..<16).map { k in free(box, F3(3 + Float(k % 4) * 0.21 - 0.315, Float(k / 4) * 0.21 - 0.315, 0.111)) }
            if spheres == 0 { loaded.insert(free(tray, F3(3, 0, 0.03)), at: trayIndex - 1) }
            let bed = (0..<spheres).map { k in free(ball, F3(6 + Float(k % 60) * 0.13, Float(k / 60) * 0.13, 0.0605)) }
            var model = SteelModel(articulations: [free(thrown, F3(0, 0, 0.16))] + loaded + bed, worlds: 1,
                                   gravity: F3(0, 0, -9.81))
            model.groundEnabled = true
            model.groundFriction = 0
            var state = SteelState(model: model)
            state.qd[2] = -3
            var options = SteelOptions()
            options.iterations = 1
            options.velocityIterations = 0
            options.contactWarmStart = false
            var input = try ColoredSceneInput(name: "thrown box", model: model, state: state,
                                              options: options, frameDuration: 1.0 / 30, substeps: 8)
            if spheres > 0 {
                input.options.maxPairs = 65536
                input.options.maxContacts = 16384
                input.options.maxBodyPairs = 16384
            }
            let packed = try ColoredScenePacker.pack(input)
            XCTAssertEqual(packed.constants["WIDE"] ?? 0, spheres > 0 ? 1 : 0)
            return packed
        }
        // With fewer than eight exact colors, a lookup of the tail's color (63) as a batch for
        // body 0 reads the counts of body 7, the tray.
        let solver = try ColoredSolver(scene: scene(trayIndex: 7), device: device, keepsGPUWarm: false)
        var tailRows = 0
        for _ in 0..<3 {
            try advance(solver, 1)
            let colors = solver.propagationContactColors(), tail = solver.tailColor()
            if tail < colors.count { tailRows = max(tailRows, colors[tail].count) }
        }
        if spheres == 0 {
            XCTAssertLessThan(solver.contactBodies().exactColors, 8, "the tray's surplus must go to the batches")
        }
        let twist = try solver.bodyTwists(world: 0)[0]
        XCTAssertGreaterThan(tailRows, 1, "the landing must reach the tail")
        XCTAssertLessThan(twist.linear.z, 0.2, "the box must not leave the ground")
        XCTAssertGreaterThan(twist.linear.z, -0.5, "the box must stop")
        XCTAssertGreaterThan(solver.bodyPoses(world: 0)[2], 0.09, "the box must stay on the ground")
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

    /// The coloring bid packs 6-bit heaviness (1...63) above a 26-bit odd-multiplier permutation
    /// over `[0, 1 << 26)`. Bids must stay nonzero and unique across the full contact capacity
    /// accepted by `ColoredScenePacker` (including the `1 << 25` and `1 << 26` wrap boundaries),
    /// and the packer must reject capacities past `1 << 26`.
    func testColoringBidsStayUniqueAcrossFullSupportedContactRange() throws {
        let multiplier: UInt32 = 0x00f1_bbcd
        let mask: UInt32 = 0x03ff_ffff // 26 bits: [0, 1 << 26)
        XCTAssertEqual(multiplier & 1, 1, "multiplier must be odd to permute [0, 1 << 26) bijectively")
        // Modular inverse of `multiplier` mod 2^26 via Newton iteration (x *= 2 - m * x).
        var inv: UInt32 = 1
        for _ in 0..<5 { inv = inv &* (2 &- multiplier &* inv) }
        XCTAssertEqual((multiplier &* inv) & mask, 1)

        func bid(heaviness: UInt32, contact: UInt32) -> UInt32 {
            (heaviness << 26) | ((contact &* multiplier) & mask)
        }
        let boundaryContacts: [UInt32] = [
            0, 1, 2,
            (1 << 25) - 1, 1 << 25, (1 << 25) + 1,
            (1 << 26) - 2, (1 << 26) - 1,
        ]
        for heaviness in UInt32(1)...63 {
            var seen = Set<UInt32>()
            for c in boundaryContacts {
                let b = bid(heaviness: heaviness, contact: c)
                XCTAssertNotEqual(b, 0, "run-head bid must remain nonzero (0 is reserved for continuations)")
                XCTAssertTrue(seen.insert(b).inserted, "duplicate bid at heaviness \(heaviness), contact \(c)")
                XCTAssertEqual(((b & mask) &* inv) & mask, c, "permutation must invert uniquely at contact \(c)")
            }
            if heaviness > 1 {
                XCTAssertGreaterThan(bid(heaviness: heaviness, contact: 0),
                                     ((heaviness - 1) << 26) | mask,
                                     "higher heaviness bucket must outrank every lower-bucket bid")
            }
        }
        // Regression check for the prior 25-bit wrap collision: contacts 0 and 1 << 25 must differ.
        XCTAssertNotEqual(bid(heaviness: 32, contact: 0), bid(heaviness: 32, contact: 1 << 25))

        // ColoredScenePacker must cap maxContacts at 1 << 26 so every contact index lies in [0, 1 << 26).
        let ball = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.1), friction: 0.5)
        let model = SteelModel(articulations: [.init(bodies: [ball], joints: [
            .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0.2), rotation: identity))
        ])], worlds: 1, gravity: F3(0, 0, -9.81))
        var input = try ColoredSceneInput(name: "contact cap", model: model, state: SteelState(model: model),
                                          options: SteelOptions(), frameDuration: 1.0 / 120, substeps: 1)
        input.options.maxContacts = (1 << 26) + 1
        XCTAssertThrowsError(try ColoredScenePacker.pack(input))
    }

    /// Saturated overflow runs whose heads sit at stride 8 (multiples of `Capacity.batches`) must
    /// mix higher bits of the run head so starting batches spread across all 8 batches rather than
    /// collapsing onto batch 0, while consecutive contacts inside each run still step across
    /// distinct consecutive batches and runs repeat bit for bit.
    func testOverflowBatchHashSpreadsStrideEightSaturatedRunsAcrossBatches() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let batches = ColoredScenePacker.Capacity.batches
        XCTAssertEqual(batches, 8)

        // Body 0 is a heavy tray resting on the ground (4 contacts (-1, 0) at slots 0..3).
        // Each light box k = 1..64 sits between the tray and a static ceiling slab (body -1),
        // giving 4 ceiling contacts (-1, k) followed by 4 tray contacts (0, k) in sorted body-pair
        // order. Every tray-box run (0, k) therefore starts at contact index 8 * k (exact stride 8).
        // With 65 active bodies (> 50) and 64 boxes of degree 8, choose_palette picks exact = 8 and
        // overflows almost all 64 tray-box runs onto the saturated tray's 8 overflow batches.
        let tray = SteelBody(mass: 10, inertia: F3(repeating: 2), shape: .box(F3(5, 5, 0.0505)), friction: 0.6)
        let box = SteelBody(mass: 0.05, inertia: F3(repeating: 0.0001), shape: .box(F3(0.05, 0.05, 0.05)), friction: 0.6)
        var articulations = [SteelArticulation(bodies: [tray], joints: [
            SteelJoint(type: .free, parent: -1, child: 0,
                       parentAnchor: Transform(position: F3(0, 0, 0.05), rotation: identity), armature: 0)
        ])]
        let boxCount = 64
        for k in 0..<boxCount {
            let x = (Float(k % 8) - 3.5) * 0.25
            let y = (Float(k / 8) - 3.5) * 0.25
            articulations.append(SteelArticulation(bodies: [box], joints: [
                SteelJoint(type: .free, parent: -1, child: 0,
                           parentAnchor: Transform(position: F3(x, y, 0.15), rotation: identity), armature: 0)
            ]))
        }
        var model = SteelModel(articulations: articulations, worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.staticShapes = [.box(F3(5, 5, 0.05))]
        model.staticPoses = [Transform(position: F3(0, 0, 0.2495), rotation: identity)]
        model.staticFriction = [0.6]
        model.staticRestitution = [0]

        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 0
        options.contactWarmStart = false
        let input = try ColoredSceneInput(
            name: "stride-8 overflow distribution", model: model, state: SteelState(model: model),
            options: options, frameDuration: 1.0 / 120, substeps: 1)
        let scene = try ColoredScenePacker.pack(input)

        var runColors: [[[Int]]] = []
        var runPoses: [[UInt32]] = []
        for _ in 0..<2 {
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false)
            solver.detectsContactsEverySubstep = true
            try advance(solver, 1)
            try solver.checkCapacity()

            let (pairs, exact) = solver.contactBodies()
            let colors = solver.propagationContactColors()
            let tail = solver.tailColor()
            runColors.append(colors)
            runPoses.append(solver.bodyPoses(world: 0).map(\.bitPattern))

            XCTAssertEqual(exact, 8, "65 active bodies with degree-8 boxes should pick an 8-color exact palette")
            var colorOf = [Int: Int]()
            for (color, contacts) in colors.enumerated() {
                for c in contacts { colorOf[c] = color }
            }

            var strideEightHeads: [Int] = []
            var headBatchCounts = [Int](repeating: 0, count: batches)
            var contactBatchCounts = [Int](repeating: 0, count: batches)
            var idx = 0
            while idx < pairs.count {
                let pair = pairs[idx]
                var end = idx + 1
                while end < pairs.count && pairs[end] == pair { end += 1 }
                defer { idx = end }

                guard pair.x == 0 && pair.y > 0 else { continue }
                XCTAssertEqual(end - idx, 4, "box \(pair.y) on tray must emit a 4-contact face run")
                XCTAssertEqual(idx % batches, 0, "run head for tray-box \(pair.y) must sit at stride 8 (got \(idx))")
                guard let headColor = colorOf[idx], headColor >= exact, headColor < tail else { continue }
                let startBatch = headColor - exact
                XCTAssertTrue((0..<batches).contains(startBatch))
                strideEightHeads.append(idx)
                headBatchCounts[startBatch] += 1
                for offset in 0..<(end - idx) {
                    let cColor = try XCTUnwrap(colorOf[idx + offset])
                    let expectedBatch = (startBatch + offset) % batches
                    XCTAssertEqual(
                        cColor, exact + expectedBatch,
                        "within-run contact \(idx + offset) (head \(idx)) must advance to consecutive batch \(expectedBatch)")
                    contactBatchCounts[expectedBatch] += 1
                }
            }

            XCTAssertGreaterThanOrEqual(
                strideEightHeads.count, 60,
                "expected >= 60 saturated stride-8 tray-box runs in overflow batches, got \(strideEightHeads.count)")
            let exactStrideEightSteps = zip(strideEightHeads, strideEightHeads.dropFirst()).filter { $1 - $0 == batches }.count
            XCTAssertGreaterThanOrEqual(exactStrideEightSteps, 55, "overflow runs must step at stride 8")
            for batch in 0..<batches {
                XCTAssertGreaterThan(
                    headBatchCounts[batch], 0,
                    "batch \(batch) received zero stride-8 run heads: \(headBatchCounts)")
                XCTAssertGreaterThan(
                    contactBatchCounts[batch], 0,
                    "batch \(batch) received zero overflow contacts: \(contactBatchCounts)")
            }
            let totalOverflowContacts = contactBatchCounts.reduce(0, +)
            XCTAssertGreaterThanOrEqual(
                contactBatchCounts.min() ?? 0, totalOverflowContacts / (2 * batches),
                "overflow contact distribution across batches is too skewed: \(contactBatchCounts)")
        }
        XCTAssertEqual(runColors[0], runColors[1], "colored batch assignment must repeat identically")
        XCTAssertEqual(runPoses[0], runPoses[1], "stride-8 overflow scene must repeat bit for bit")
    }
}
