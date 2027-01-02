// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
@testable import Solver
import Assets
import Scene
import Solver
import simd
import XCTest

final class ColoredSolverTests: XCTestCase {
    private func solver(_ folder: URL) throws -> ColoredSolver {
        try ColoredSolver(
            scene: try ColoredScenePacker.pack(sceneFolder: folder),
            device: try XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
    }

    private func poses(_ solver: ColoredSolver) -> [Float] {
        let floats = solver.poses.contents().bindMemory(to: Float.self, capacity: solver.scene.bodyCount * 8)
        return (0..<solver.scene.bodyCount * 8).map { floats[$0] }
    }

    private func step(_ solver: ColoredSolver, frames: Int) throws {
        for _ in 0..<frames {
            let commands = try solver.step()
            commands.waitUntilCompleted()
            XCTAssertNil(commands.error)
        }
    }

    func testContactWorkReuseMatchesFreshGridAfterMotionAndReset() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var input = try ColoredSceneInput(newtonScene: SteelScene.load(from: ColoredFixtures.scene("ragdoll")))
        input.options.contactReductionPolicy = .spatialExtremes
        let packed = try ColoredScenePacker.pack(input)
        let optimized = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        var original = packed
        for key in ["PAIR_CELL_MASKS", "PACK_MANIFOLDS", "REDUCE_RUNS"] {
            XCTAssertEqual(original.constants[key], 1, key)
            original.constants[key] = 0
        }
        let reference = try ColoredSolver(scene: original, device: device, keepsGPUWarm: false)
        for pass in 0..<2 {
            optimized.reset()
            reference.reset()
            for solver in [optimized, reference] {
                solver.detectsContactsEverySubstep = true
                solver.substeps = pass == 0 ? 4 : 8
            }
            for frame in 0..<32 {
                for solver in [optimized, reference] {
                    solver.gravity = frame < 16 ? SIMD3(0, 0, -9.81) : SIMD3(13, -7, 3)
                    try step(solver, frames: 1)
                }
                XCTAssertEqual(poses(optimized), poses(reference), "pass \(pass), frame \(frame)")
                XCTAssertEqual(optimized.statistics, reference.statistics)
            }
        }
    }

    /// The same scene stepped twice gives the same poses bit for bit, and so does a reset.
    func testAStepRepeatsExactly() throws {
        for name in ["kinematic", "ragdoll", "linkages"] {
            let first = try solver(ColoredFixtures.scene(name)), second = try solver(ColoredFixtures.scene(name))
            try step(first, frames: 60)
            try step(second, frames: 60)
            XCTAssertEqual(poses(first), poses(second), "\(name) is not repeatable")
            XCTAssertTrue(poses(first).allSatisfy(\.isFinite), name)
            first.reset()
            try step(first, frames: 60)
            XCTAssertEqual(poses(first), poses(second), "\(name) differs after a reset")
        }
    }

    /// A scene with a free-floating articulation repeats while the keep-warm kernel shares the GPU.
    /// That kernel changes how the frame's threads are scheduled, which is what exposes a loop that
    /// reads what another thread is still writing: the damping of a floating root's angular rate
    /// once raced with the store of that rate, and one run in six of a scene differed. A race
    /// shows in some runs only, so this compares several.
    func testAFloatingArticulationRepeatsBesideTheKeepWarmKernel() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let scene = try ColoredScenePacker.pack(sceneFolder: ColoredFixtures.scene("ragdoll"))
        var outcomes = Set<[Float]>()
        for _ in 0..<8 {
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: true)
            try step(solver, frames: 90)
            outcomes.insert(poses(solver))
        }
        XCTAssertEqual(outcomes.count, 1, "the ragdoll ended in \(outcomes.count) different states over 8 runs")
    }

    /// A scene stepped in one threadgroup and the same scene with prepare and the solve sequenced
    /// over many threadgroups, as large scenes are, give the same poses bit for bit on these
    /// scenes. The two forms do the same arithmetic, but their kernels are compiled with fast
    /// math, which rounds some expressions differently in each: scenes with many contacts (a
    /// pile, a tower) differ in a float's last bit, so they are not compared here. The kinematic
    /// scene's contacts on its kinematic bodies conflict with nothing, so they take exact colors,
    /// which the sequenced form solves in a kernel of their own: it agrees to rounding.
    func testBothFormsOfTheStepAgree() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for folder in [
            ColoredFixtures.scene("ragdoll"), ColoredFixtures.scene("linkages"), ColoredFixtures.scene("kinematic"),
        ] {
            let input = try ColoredSceneInput(newtonScene: SteelScene.load(from: folder))
            let one = try ColoredSolver(
                scene: try ColoredScenePacker.pack(input, capacities: nil, sequenced: false), device: device,
                keepsGPUWarm: false)
            let many = try ColoredSolver(
                scene: try ColoredScenePacker.pack(input, capacities: nil, sequenced: true), device: device,
                keepsGPUWarm: false)
            try step(one, frames: 90)
            try step(many, frames: 90)
            if folder.lastPathComponent == "kinematic" {
                let difference = zip(poses(one), poses(many)).map { abs($0 - $1) }.max() ?? 0
                XCTAssertLessThan(difference, 1e-5, "kinematic: the two forms differ")
            } else {
                XCTAssertEqual(poses(one), poses(many), "\(folder.lastPathComponent): the two forms differ")
            }
        }
    }

    /// A scene folder reaches the colored step directly, and also as the scene description the
    /// serial solvers compile. The description has hulls of its own for boxes and derives the
    /// body poses from the joints, so the two are not the same numbers, but they are the same
    /// scene: after half a second every body is in the same place to a millimetre.
    func testADescriptionAndItsFolderStepAlike() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let folder = ColoredFixtures.scene("ragdoll")
        let scene = try SteelScene.load(from: folder)
        let direct = try ColoredSolver(
            scene: try ColoredScenePacker.pack(ColoredSceneInput(newtonScene: scene)), device: device,
            keepsGPUWarm: false)
        let description = try NewtonSceneConversion.description(of: scene, lenient: true).description
        let described = try ColoredSolver(
            scene: try ColoredScenePacker.pack(SceneCompiler.coloredInput(description)), device: device,
            keepsGPUWarm: false)
        XCTAssertEqual(direct.scene.bodyCount, described.scene.bodyCount)
        try step(direct, frames: 30)
        try step(described, frames: 30)
        let a = poses(direct), b = poses(described)
        XCTAssertTrue(b.allSatisfy(\.isFinite), folder.lastPathComponent)
        for body in 0..<direct.scene.bodyCount {
            for axis in 0..<3 {
                XCTAssertEqual(
                    a[body * 8 + axis], b[body * 8 + axis], accuracy: 1e-3,
                    "\(folder.lastPathComponent): body \(body), axis \(axis)")
            }
        }
    }

    /// A dropped box comes to rest on the ground: it neither falls through nor keeps moving.
    func testADroppedBoxComesToRest() throws {
        let solver = try solver(ColoredFixtures.golden("box_drop"))
        try step(solver, frames: 180)
        let settled = solver.bodyFrame(0).position
        try step(solver, frames: 30)
        let later = solver.bodyFrame(0).position
        XCTAssertGreaterThan(settled.z, 0.01)
        XCTAssertLessThan(settled.z, 1.0)
        XCTAssertEqual(settled.z, later.z, accuracy: 1e-3)
    }

    func testPerSubstepDetectionCollectsSweepPiecesAndSettlesTheLavaPile() throws {
        guard let root = ProcessInfo.processInfo.environment["STEEL_COLORED_SCENES"] else {
            throw XCTSkip("set STEEL_COLORED_SCENES to exported scenes for collision cadence validation")
        }
        let folders = URL(fileURLWithPath: root)
        let sweepFolder = folders.appendingPathComponent("bolt_sweep")
        let sweep = try solver(sweepFolder)
        sweep.detectsContactsEverySubstep = true
        let document = try SteelScene.load(from: sweepFolder).document
        let info = try XCTUnwrap(document.info)
        guard case .array(let pile)? = info["pile_bodies"], case .array(let bounds)? = info["pile_bin_bounds"],
            case .array(let centers)? = info["pile_piece_centers"], bounds.count == 2, centers.count == pile.count
        else { throw XCTSkip("the bolt sweep scene lacks authored pile bounds") }
        guard case .array(let lo) = bounds[0], case .array(let hi) = bounds[1], lo.count == 3, hi.count == 3
        else { throw XCTSkip("the bolt sweep scene lacks authored pile bounds") }
        let low = try lo.map { Float(try XCTUnwrap($0.doubleValue)) }
        let high = try hi.map { Float(try XCTUnwrap($0.doubleValue)) }
        let required = try XCTUnwrap(info["pile_required_count"]?.intValue)
        try step(sweep, frames: document.targetFrames)
        for (name, peak, capacity, _) in sweep.statistics.peaks(against: sweep.scene.capacity) {
            XCTAssertLessThanOrEqual(peak, capacity, name)
        }
        let worldCenters = try zip(pile, centers).map { body, center in
            guard case .array(let xyz) = center, xyz.count == 3 else {
                throw XCTSkip("the bolt sweep scene lacks an authored piece center")
            }
            let local = try xyz.map { Float(try XCTUnwrap($0.doubleValue)) }
            let frame = sweep.bodyFrame(try XCTUnwrap(body.intValue))
            return frame.position + simd_quatf(vector: frame.orientation).act(SIMD3(local[0], local[1], local[2]))
        }
        let collected = worldCenters.filter { p in
            (0..<3).allSatisfy { (low[$0]...high[$0]).contains(p[$0]) }
        }
        XCTAssertTrue(poses(sweep).allSatisfy(\.isFinite))
        XCTAssertGreaterThanOrEqual(collected.count, required)
        let deckHeight = Float(try XCTUnwrap(info["pile_deck_height"]?.doubleValue))
        // Test the interior with clearance from the edges where a piece can hang over.
        XCTAssertFalse(worldCenters.contains { p in
            (low[0]...high[0]).contains(p.x) && (-0.63...0.18).contains(p.y)
                && p.z > 0 && p.z < deckHeight - 0.001
        })

        let lava = try solver(folders.appendingPathComponent("lava_fall"))
        lava.detectsContactsEverySubstep = true
        try step(lava, frames: 900)
        let resting = (0..<lava.scene.bodyCount).map { lava.bodyFrame($0).position }
        try step(lava, frames: 10)
        for (name, peak, capacity, _) in lava.statistics.peaks(against: lava.scene.capacity) {
            XCTAssertLessThanOrEqual(peak, capacity, name)
        }
        let later = (0..<lava.scene.bodyCount).map { lava.bodyFrame($0).position }
        XCTAssertTrue(poses(lava).allSatisfy(\.isFinite))
        XCTAssertGreaterThan(try XCTUnwrap(later.map(\.z).min()), 0)
        let meanSpeed = zip(resting, later).map { simd_distance($0, $1) * 6 }.reduce(0, +) / Float(later.count)
        XCTAssertLessThan(meanSpeed, 0.005)
    }

    func testPerSubstepDetectionLandsTheBeerPongBallInTheCup() throws {
        guard let root = ProcessInfo.processInfo.environment["STEEL_COLORED_SCENES"] else {
            throw XCTSkip("set STEEL_COLORED_SCENES to exported scenes for collision cadence validation")
        }
        let folder = URL(fileURLWithPath: root).appendingPathComponent("beer_pong")
        let document = try SteelScene.load(from: folder).document
        let info = try XCTUnwrap(document.info)
        let body = try XCTUnwrap(info["tracked_body"]?.intValue)
        guard case .array(let center)? = info["pong_cup_center"], center.count == 2 else {
            throw XCTSkip("the beer pong scene lacks an authored cup center")
        }
        let x = Float(try XCTUnwrap(center[0].doubleValue))
        let y = Float(try XCTUnwrap(center[1].doubleValue))
        let height = Float(try XCTUnwrap(info["pong_cup_height"]?.doubleValue))
        let radius = Float(try XCTUnwrap(info["pong_ball_radius"]?.doubleValue))
        let pong = try solver(folder)
        pong.detectsContactsEverySubstep = true
        try step(pong, frames: document.targetFrames)
        for (name, peak, capacity, _) in pong.statistics.peaks(against: pong.scene.capacity) {
            XCTAssertLessThanOrEqual(peak, capacity, name)
        }
        let ball = pong.bodyFrame(body).position
        XCTAssertLessThan(simd_distance(SIMD2(ball.x, ball.y), SIMD2(x, y)), 0.04)
        XCTAssertGreaterThan(ball.z, radius)
        XCTAssertLessThan(ball.z, height - radius)
    }

    func testSubstepsAndIterationsChangeWhileRunning() throws {
        let solver = try solver(ColoredFixtures.scene("kinematic"))
        XCTAssertTrue(solver.iterationsAreAdjustable)
        solver.substeps = 2
        solver.iterations = 6
        try step(solver, frames: 30)
        XCTAssertTrue(poses(solver).allSatisfy(\.isFinite))
        XCTAssertEqual(solver.frame, 30)
    }

    func testLargePatchCooperativeMatchesSequenced() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var input = ColoredSceneInput(name: "large compound patch")
        input.gravity = SIMD3(0, 0, -9.81)
        input.substeps = 4
        input.iterations = 12
        input.options.sleeping = true
        input.options.sleepQuietTime = 0.25

        // Kinematic ground box (body 0) + one dynamic compound body (body 1) with 20 boxes producing > 64
        // contacts across multiple regions, sliding briefly so previous-anchor history is exercised.
        var ground = ColoredSceneInput.Body(
            mass: 0, inertia: [1, 0, 0, 0, 1, 0, 0, 0, 1], centreOfMass: .zero,
            pose: .init(position: SIMD3(0, 0, -0.5)))
        ground.kinematic = true
        input.bodies.append(ground)
        var groundShape = input.box(body: 0, pose: .init(), halfExtents: SIMD3(20, 20, 0.5), friction: 0.6)
        groundShape.group = 1
        input.shapes.append(groundShape)

        var body = ColoredSceneInput.Body(
            mass: 10,
            inertia: [2, 0, 0, 0, 2, 0, 0, 0, 2],
            centreOfMass: .zero,
            pose: .init(position: SIMD3(0, 0, 0.11))
        )
        body.twist = (linear: SIMD3(0.4, 0.15, 0), angular: .zero)
        input.bodies.append(body)
        for i in 0..<20 {
            // Two clusters separated by 3.0m (> 2 * radius) so multi-region flooding is exercised.
            let cluster = Double(i / 10) * 3.0
            let col = Double(i % 5) * 0.22
            let row = Double((i % 10) / 5) * 0.22
            let boxPose = ColoredSceneInput.Pose(position: SIMD3(cluster + col, row, 0))
            var shape = input.box(body: 1, pose: boxPose, halfExtents: SIMD3(0.08, 0.08, 0.1), friction: 0.6)
            shape.group = 1
            input.shapes.append(shape)
        }

        let fast = try ColoredSolver(
            scene: ColoredScenePacker.pack(input, capacities: nil, sequenced: false), device: device, keepsGPUWarm: false)
        let sequenced = try ColoredSolver(
            scene: ColoredScenePacker.pack(input, capacities: nil, sequenced: true), device: device, keepsGPUWarm: false)
        for frame in 0..<45 {
            try step(fast, frames: 1)
            try step(sequenced, frames: 1)
            XCTAssertEqual(poses(fast), poses(sequenced), "large patch frame \(frame)")
        }
        XCTAssertGreaterThan(fast.statistics.peakDetectedContacts, 64, "test must exercise n > 64 cooperative patch path")
    }

    func testLargePatchCooperativeMultiStaticShapesMatchesSequenced() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var input = ColoredSceneInput(name: "large compound patch multi-static")
        input.gravity = SIMD3(0, 0, -9.81)
        input.substeps = 4
        input.iterations = 12
        input.options.sleeping = true
        input.options.sleepQuietTime = 0.25

        // Three static shapes (body = -1) at slightly staggered heights and distinct frictions so
        // shared_static / fast_static_gap computes distinct per-static-shape minimum gaps within one unit.
        for tile in 0..<3 {
            let x = Double(tile) * 1.6
            let z = -0.5 + Double(tile) * 0.001
            var tileShape = input.box(
                body: -1,
                pose: .init(position: SIMD3(x, 0, z)),
                halfExtents: SIMD3(0.75, 4.0, 0.5),
                friction: 0.4 + Double(tile) * 0.2
            )
            tileShape.group = 1
            input.shapes.append(tileShape)
        }

        // One dynamic compound body with 24 flat boxes spanning all three static tiles (> 64 contacts).
        var body = ColoredSceneInput.Body(
            mass: 12,
            inertia: [3, 0, 0, 0, 3, 0, 0, 0, 3],
            centreOfMass: .zero,
            pose: .init(position: SIMD3(0, 0, 0.105))
        )
        body.twist = (linear: SIMD3(0.25, 0.1, 0), angular: .zero)
        input.bodies.append(body)
        for i in 0..<24 {
            let tile = i / 8
            let local = i % 8
            let x = Double(tile) * 1.6 + Double(local % 4 - 1) * 0.28 - 0.14
            let y = Double(local / 4) * 0.35 - 0.175
            let boxPose = ColoredSceneInput.Pose(position: SIMD3(x, y, 0))
            var shape = input.box(body: 0, pose: boxPose, halfExtents: SIMD3(0.08, 0.08, 0.1), friction: 0.6)
            shape.group = 1
            input.shapes.append(shape)
        }

        let fast = try ColoredSolver(
            scene: ColoredScenePacker.pack(input, capacities: nil, sequenced: false), device: device, keepsGPUWarm: false)
        let sequenced = try ColoredSolver(
            scene: ColoredScenePacker.pack(input, capacities: nil, sequenced: true), device: device, keepsGPUWarm: false)
        for frame in 0..<30 {
            try step(fast, frames: 1)
            try step(sequenced, frames: 1)
            XCTAssertEqual(poses(fast), poses(sequenced), "multi-static large patch frame \(frame)")
        }
        XCTAssertGreaterThan(fast.statistics.peakDetectedContacts, 64, "test must exercise n > 64 cooperative patch path")
    }

    func testImplicitPassiveDampingStableForLowInertiaArticulation() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var input = ColoredSceneInput(name: "low inertia damped pendulum")
        input.gravity = SIMD3(0, 0, -9.81)
        input.substeps = 4
        input.iterations = 8

        // Low-inertia revolute link where dt * passiveDamping / I >> 2 (unstable under explicit damping).
        let inertia: [Double] = [1e-6, 0, 0, 0, 1e-6, 0, 0, 0, 1e-6]
        input.bodies.append(.init(
            mass: 1e-3, inertia: inertia, centreOfMass: SIMD3(0.02, 0, 0),
            pose: .init(position: SIMD3(0, 0, 1))))
        var joint = ColoredSceneInput.Joint(
            kind: .revolute, parent: -1, child: 0, articulation: 0,
            parentFrame: .init(position: SIMD3(0, 0, 1)), childFrame: .init())
        var dof = ColoredSceneInput.Dof(axis: SIMD3(0, 1, 0))
        dof.passiveDamping = 0.05
        joint.dofs = [dof]
        joint.coordinates = [0.0]
        joint.rates = [2.0]
        input.joints.append(joint)

        let packed = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        let aQdOff = Int(try XCTUnwrap(packed.constants["A_QD"]))
        let artBuf = try XCTUnwrap(solver.buffers[.articulations])
        var prevQd: Float = 2.0
        for frame in 1...60 {
            try step(solver, frames: 1)
            let qd = artBuf.contents().bindMemory(to: Float.self, capacity: aQdOff + 1)[aQdOff]
            XCTAssertTrue(qd.isFinite, "frame \(frame) diverged")
            XCTAssertLessThan(abs(qd), 5.0, "frame \(frame) velocity blew up under passive damping: \(qd)")
            if frame <= 5 {
                // Should decay smoothly rather than flipping sign wildly.
                XCTAssertLessThanOrEqual(abs(qd), abs(prevQd) + 0.5, "frame \(frame) oscillated: \(prevQd) -> \(qd)")
            }
            prevQd = qd
        }
        XCTAssertTrue(poses(solver).allSatisfy(\.isFinite))
    }

    func testToyWellImplicitPassiveDampingLimitsRopeEnergySpikes() throws {
        guard let root = ProcessInfo.processInfo.environment["STEEL_COLORED_SCENES"] else {
            throw XCTSkip("set STEEL_COLORED_SCENES to exported scenes for toy_well stability check")
        }
        let folder = URL(fileURLWithPath: root).appendingPathComponent("toy_well")
        let packed = try ColoredScenePacker.pack(sceneFolder: folder)
        let solver = try ColoredSolver(scene: packed, device: try XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        let aQdOff = Int(try XCTUnwrap(packed.constants["A_QD"]))
        let nd = Int(try XCTUnwrap(packed.constants["ND"]))
        let artBuf = try XCTUnwrap(solver.buffers[.articulations])
        var spikeFrames = 0
        for frame in 1...1200 {
            try step(solver, frames: 1)
            if frame >= 500 {
                let art = artBuf.contents().bindMemory(to: Float.self, capacity: aQdOff + nd)
                var sumQd2: Float = 0
                for d in 0..<nd { let v = art[aQdOff + d]; sumQd2 += v * v }
                if sumQd2 > 200 { spikeFrames += 1 }
            }
        }
        XCTAssertTrue(poses(solver).allSatisfy(\.isFinite))
        XCTAssertLessThan(spikeFrames, 50, "toy_well rope should not exhibit frequent energy spikes after lifting")
    }

    /// Serial (SteelResidentSolver + RigidContactGPUProducer) and Colored (ColoredSolver) must both
    /// hold capsules cleanly on top of a thin wide flat cylinder disc under Hertz contact impedance,
    /// with zero tunneling or sideways ejection and matching resting heights.
    func testSerialAndColoredAgreeOnCapsulesDroppingOntoFlatCylinder() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var desc = SceneDescription(name: "flat_cylinder_parity")
        desc.gravity = SIMD3<Double>(0, 0, -9.81)
        desc.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: 3)
        desc.solver.options.iterations = 8
        desc.solver.options.contactWarmStart = true
        desc.solver.options.contactHertz = 90
        desc.solver.options.contactDampingRatio = 6
        desc.solver.options.frictionModel = .point

        // Ground plane + static flat cylinder disc (radius 73 mm, half-height 6 mm, top at z = 12 mm).
        var ground = SceneDescription.Shape(body: nil, geometry: .plane)
        ground.material.friction = 0.35
        desc.shapes.append(ground)
        var discShape = SceneDescription.Shape(
            body: nil,
            pose: ScenePose(position: SIMD3<Double>(0, 0, 0.006)),
            geometry: .cylinder(radius: 0.073, halfLength: 0.006))
        discShape.material.friction = 0.35
        discShape.gap = 0.00015
        desc.shapes.append(discShape)

        let capsuleCount = 8
        let horizontal = simd_quatd(angle: .pi / 2, axis: SIMD3<Double>(0, 1, 0))
        for i in 0..<capsuleCount {
            let angle = Double(i) * (2.0 * .pi / Double(capsuleCount))
            let r = 0.025 + 0.004 * Double(i % 4)
            let z = 0.04 + 0.015 * Double(i)
            let body = SceneDescription.Body(
                name: "cap_\(i)", mass: 0.002,
                inertia: [1e-7, 0, 0, 0, 1e-7, 0, 0, 0, 1e-7])
            let bodyIdx = desc.bodies.count
            desc.bodies.append(body)
            var joint = SceneDescription.Joint(name: "free_\(i)", kind: .free, parent: nil, child: bodyIdx)
            joint.parentFrame = ScenePose(
                position: SIMD3<Double>(r * cos(angle), r * sin(angle), z),
                rotation: horizontal)
            desc.joints.append(joint)
            var shape = SceneDescription.Shape(
                body: bodyIdx,
                geometry: .capsule(radius: 0.00336, halfLength: 0.00792))
            shape.material.friction = 0.35
            shape.gap = 0.00025
            desc.shapes.append(shape)
        }

        // 1. Serial mode (SteelResidentSolver + RigidContactGPUProducer)
        let compiled = try SceneCompiler.compile(
            desc, options: SceneCompileOptions(lenient: true, contacts: .producer))
        let contacts = try XCTUnwrap(compiled.contacts)
        let producer = try contacts.makeGPUProducer(device: device)
        var serialState = compiled.initialState
        let resident = try SteelResidentSolver(
            model: compiled.model, initialState: serialState, producer: producer,
            bodyTargets: contacts.bodyTargets, worldOrigins: contacts.worldOrigins,
            options: compiled.options, capacity: compiled.capacity,
            articulatedContactResponse: compiled.articulatedContactResponse)
        resident.contactCadence = .everySubstep
        try resident.setLinkFrames(compiled.principalRotation)
        let kin = SteelCPUSolver(model: compiled.model)
        let dt = Float(compiled.dt)
        for _ in 0..<90 {
            try resident.run(steps: compiled.substeps, dt: dt)
        }
        try resident.download(into: &serialState)
        let serialPoses = compiled.bodyStates(kin.worldBodyStates(serialState))

        // 2. Colored mode (ColoredSolver, per-substep detection)
        let coloredInput = try SceneCompiler.coloredInput(desc)
        let colored = try ColoredSolver(
            scene: try ColoredScenePacker.pack(coloredInput), device: device, keepsGPUWarm: false)
        colored.detectsContactsEverySubstep = true
        try step(colored, frames: 90)
        let coloredPoses = poses(colored)

        for i in 0..<capsuleCount {
            let sp = serialPoses[i].position
            let cp = SIMD3<Float>(coloredPoses[8 * i], coloredPoses[8 * i + 1], coloredPoses[8 * i + 2])
            let sr = hypot(sp.x, sp.y), cr = hypot(cp.x, cp.y)
            XCTAssertGreaterThan(sp.z, 0.013, "Serial capsule \(i) tunneled through flat cylinder: z=\(sp.z), r=\(sr)")
            XCTAssertLessThan(sr, 0.070, "Serial capsule \(i) ejected sideways off flat cylinder: r=\(sr), z=\(sp.z)")
            XCTAssertGreaterThan(cp.z, 0.013, "Colored capsule \(i) tunneled through flat cylinder: z=\(cp.z), r=\(cr)")
            XCTAssertLessThan(cr, 0.070, "Colored capsule \(i) ejected sideways off flat cylinder: r=\(cr), z=\(cp.z)")
            XCTAssertEqual(sp.z, cp.z, accuracy: 2e-3, "Serial vs Colored resting height mismatch on capsule \(i)")
        }
    }
}
