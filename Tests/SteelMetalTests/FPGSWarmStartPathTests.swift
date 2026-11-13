import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
@testable import SteelMetal

/// Independent rigid worlds warm-start generalized velocities in row order;
/// host-colored models with closure slots split ordered prefix rows from
/// parallel contact additions. Compare both realizations and the serial
/// schedule on a settling pile fed by the production narrow phase.
final class FPGSWarmStartPathTests: XCTestCase {
    private func pileScene() -> PhysicsScene {
        var scene = PhysicsScene(name: "warm start pile")
        scene.settings.gravity = -9.81
        _ = scene.addBody(size: F3(4, 4, 0.2), density: 0, friction: 0.7,
                          position: F3(0, 0, -0.1))
        for index in 0..<12 {
            let column = Float(index % 3), row = Float((index / 3) % 2)
            let layer = Float(index / 6)
            _ = scene.addBody(
                size: F3(0.1, 0.1, 0.1), density: 1000, friction: 0.6,
                position: F3(column * 0.105 - 0.105 + layer * 0.02,
                             row * 0.105 - 0.05, 0.08 + layer * 0.115),
                rotation: Quat(angle: 0.05 * Float(index), axis: F3(0, 0, 1)))
        }
        return scene
    }

    private struct Rig {
        let solver: FPGSMetalSolver
        let reader: FPGSCPUSolver
        let collision: GPUSolver
        let map: [Int]
        var state: FPGSState
    }

    private func rig(scene: PhysicsScene, slots: Int, mode: FPGSGPUSolveMode,
                     device: MTLDevice) throws -> Rig {
        let compiled = try FPGSSceneCompiler.compile(from: scene, budget: .metal)
        XCTAssertTrue(compiled.support.supported, compiled.support.summary)
        var model = compiled.model
        if slots > 0 {
            let placeholder = compiled.bodyMap.fpgsBodyOfSceneBody[1]!
            _ = model.reserveGraspSlots(slots, placeholder: placeholder)
        }
        var options = FPGSOptions()
        options.iterations = 6
        options.velocityIterations = 1
        options.contactMargin = 0.002
        let capacity = FPGSCapacity(maxRowsPerWorld: 4096, maxContactPairsPerWorld: 1024)
        let collision = try GPUSolver(scene: scene, device: device, maxPairsPerBody: 32)
        collision.settings.collisionMargin = options.contactMargin
        let solver = try FPGSMetalSolver(model: model, options: options, capacity: capacity,
                                         device: device, solveMode: mode,
                                         contactStorage: .externalOnly)
        let reader = FPGSCPUSolver(model: model, options: options, capacity: capacity,
                                   contactStorage: .externalOnly)
        let state = compiled.initialState
        solver.upload(state)
        return Rig(solver: solver, reader: reader, collision: collision,
                   map: compiled.bodyMap.sceneBodyOfFPGSBody, state: state)
    }

    private func step(_ rig: inout Rig, dt: Float) throws {
        rig.collision.setDrivenBodyStates(
            rig.reader.bodyPoseStream(rig.state, sceneBodyOfFPGSBody: rig.map).records)
        try rig.collision.synchronize()
        let c = try rig.collision.detectRigidContactsMetal()
        try rig.solver.run(steps: 1, dt: dt, metalContacts: FPGSMetalContactStream(
            records: c.records, materials: c.materials, pairContactCounts: c.pairContactCounts,
            pairShapes: c.pairShapes, pairFeatures: c.pairFeatures, pairWorlds: c.pairWorlds,
            pairCount: c.pairCount, candidatePairCount: c.candidatePairCount,
            pairCapacity: c.pairCapacity))
        rig.solver.download(into: &rig.state)
    }

    private func positions(_ rig: Rig) -> [F3] {
        rig.reader.worldPoses(rig.state).map(\.position)
    }

    func testReleasedClosureSlotMatchesFreeRigidPathAndSerialSchedule() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal") }
        let scene = pileScene()
        var generic = try rig(scene: scene, slots: 1, mode: .colored, device: device)
        var fast = try rig(scene: scene, slots: 0, mode: .colored, device: device)
        var ordered = try rig(scene: scene, slots: 1, mode: .serial, device: device)
        // The slot must route the model off the free-rigid path, or this
        // test would compare the fast path with itself.
        XCTAssertFalse(generic.solver.coloredFreeRigidOnly)
        XCTAssertTrue(fast.solver.coloredFreeRigidOnly)
        XCTAssertFalse(generic.solver.graspIsActive(slot: generic.solver.model.closureBodyA.count - 1))

        let dt: Float = 1.0 / 240
        for _ in 0..<360 {
            try step(&generic, dt: dt)
            try step(&fast, dt: dt)
            try step(&ordered, dt: dt)
        }
        for rig in [generic, fast, ordered] {
            XCTAssertTrue(rig.state.q.allSatisfy(\.isFinite))
            XCTAssertLessThan(rig.state.qd.map(abs).max() ?? 0, 0.05, "pile should have settled")
        }
        let g = positions(generic), f = positions(fast), o = positions(ordered)
        var genericVsFast: Float = 0, genericVsOrdered: Float = 0, fastVsOrdered: Float = 0
        for body in g.indices {
            genericVsFast = max(genericVsFast, simd_length(g[body] - f[body]))
            genericVsOrdered = max(genericVsOrdered, simd_length(g[body] - o[body]))
            fastVsOrdered = max(fastVsOrdered, simd_length(f[body] - o[body]))
            // Every box rests on the floor or on another box, never below it.
            XCTAssertGreaterThan(g[body].z, 0.04, "box \(body) sank")
        }
        // A tumbling pile amplifies sweep-order differences, so the two
        // established schedules already disagree by a few millimetres here.
        // The new path must sit inside that spread: it may not add a source
        // of divergence the free-rigid and serial paths do not share.
        let spread = fastVsOrdered
        XCTAssertLessThan(genericVsFast, 1.5 * spread + 1e-4,
            "generic vs free-rigid \(genericVsFast) exceeds established spread \(spread)")
        XCTAssertLessThan(genericVsOrdered, 1.5 * spread + 1e-4,
            "generic vs serial \(genericVsOrdered) exceeds established spread \(spread)")
        XCTAssertLessThan(genericVsFast, 5e-3)
        XCTAssertLessThan(genericVsOrdered, 5e-3)
    }
}
