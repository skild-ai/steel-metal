import Metal
import SteelCore
import XCTest
import simd
@testable import SteelMetal

/// Colored-solver state that must not depend on body order, observables or the reset path taken.
final class SteelColoredRegressionTests: XCTestCase {
    private let dt: Float = 1 / 240
    private let identity = Quat(real: 1, imag: .zero)

    private func solver(_ input: ColoredSceneInput, worlds: Int = 1) throws -> (ColoredSolver, ColoredPackedScene) {
        let scene = try ColoredScenePacker.pack(input)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        return (try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false, batchWorlds: worlds), scene)
    }

    private func advance(_ solver: ColoredSolver, _ steps: Int) throws {
        for _ in 0..<steps {
            let command = try solver.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
        }
    }

    private func restingBox(friction: Float, ground: Float, gravity: F3) -> SteelModel {
        let body = SteelBody(mass: 1, inertia: F3(0.0027, 0.0035, 0.0045), shape: .box(F3(0.09, 0.075, 0.05)),
                             friction: friction)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [
            .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0.05), rotation: identity))
        ])], worlds: 1, gravity: gravity)
        model.groundEnabled = true
        model.groundFriction = ground
        return model
    }

    func testFrictionAnchorsCarryBetweenShapesOfUnequalFriction() throws {
        var options = SteelOptions.newtonSteel
        options.frictionAnchorBeta = 0.2
        options.contactWarmStart = true
        options.iterations = 12
        options.velocityIterations = 0
        options.angularDamping = 0
        // Below the slip limit the anchors hold the box where it stopped, whichever shape is the slicker.
        for (box, ground) in [(Float(0.7), Float(0.7)), (0.5, 1.0), (1.0, 0.5)] {
            let model = restingBox(friction: box, ground: ground, gravity: F3(1.5, 0, -9.81))
            let input = try ColoredSceneInput(name: "unequal anchors", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            let (colored, _) = try solver(input)
            colored.detectsContactsEverySubstep = true
            try advance(colored, 60)
            let settled = colored.bodyFrame(0).position
            try advance(colored, 240)
            XCTAssertLessThan(simd_distance(settled, colored.bodyFrame(0).position), 2e-5, "box \(box) ground \(ground)")
        }
    }

    func testPinReactionsOfConvertedHingeLoopsKeepTheirOwnObservation() throws {
        // Two pendulums of different mass pinned together at their tips by a revolute loop the
        // packer converts to an inter-body closure, observed through their parent forces beside an
        // unrelated pendulum. The pinned pair's reactions must not depend on the unrelated one.
        func pendulum(mass: Float, at x: Float) -> SteelArticulation {
            SteelArticulation(bodies: [SteelBody(mass: mass, inertia: F3(repeating: 0.01), com: F3(0.5, 0, 0))],
                joints: [SteelJoint(type: .revolute, parent: -1, child: 0,
                                    parentAnchor: Transform(position: F3(x, 0, 1), rotation: identity), axis: F3(0, 1, 0))])
        }
        var options = SteelOptions.newtonSteel
        options.observables = [.bodyParentForce]
        func reactions(unrelatedMass: Float) throws -> [SteelSpatialForce] {
            let model = SteelModel(articulations: [pendulum(mass: unrelatedMass, at: 0), pendulum(mass: 1, at: 3),
                                                   pendulum(mass: 3, at: 3)], worlds: 1, gravity: F3(0, 0, -10))
            var input = try ColoredSceneInput(name: "pin observation", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            var loop = ColoredSceneInput.Joint(
                kind: .revolute, parent: 1, child: 2, articulation: -1,
                parentFrame: .init(position: SIMD3(0.5, 0, 0)), childFrame: .init(position: SIMD3(0.5, 0, 0)))
            loop.loopAxis = SIMD3(0, 1, 0)
            input.joints.append(loop)
            XCTAssertTrue(input.closures.isEmpty)
            let (colored, scene) = try solver(input)
            XCTAssertEqual(scene.constants["NPIN"], 1)
            try advance(colored, 2)
            return colored.bodyParentForces()
        }
        let light = try reactions(unrelatedMass: 1), heavy = try reactions(unrelatedMass: 5)
        XCTAssertGreaterThan(simd_distance(light[0].force, heavy[0].force), 0.001)
        for body in 1...2 {
            XCTAssertGreaterThan(simd_length(light[body].force), 0.01)
            XCTAssertEqual(simd_distance(light[body].force, heavy[body].force), 0, accuracy: 1e-4, "body \(body)")
            XCTAssertEqual(simd_distance(light[body].torque, heavy[body].torque), 0, accuracy: 1e-4, "body \(body)")
        }
    }

    func testSingleWorldResetForgetsMatchedContacts() throws {
        var options = SteelOptions.newtonSteel
        options.contactMatching = .sticky
        let model = restingBox(friction: 0.7, ground: 0.7, gravity: F3(0, 0, -9.81))
        let input = try ColoredSceneInput(name: "sticky reset", model: model, state: SteelState(model: model),
                                          options: options, frameDuration: Double(dt), substeps: 1)
        let (colored, scene) = try solver(input, worlds: 2)
        try advance(colored, 3)
        let before = try colored.contactMatchReport().current
        XCTAssertFalse(before.isEmpty)
        XCTAssertTrue(before.allSatisfy { $0.previousIndex >= 0 })
        try colored.reset(worlds: [0: scene])
        try advance(colored, 1)
        let after = try colored.contactMatchReport().current
        XCTAssertEqual(Set(after.map(\.world)), [0, 1])
        for match in after {
            // World 0 restarted: none of its contacts continue a pre-reset witness.
            XCTAssertEqual(match.previousIndex < 0, match.world == 0, "world \(match.world)")
        }
    }

    func testMaskedStateResetRestoresAFracturedClosure() throws {
        let hung = SteelArticulation(bodies: [SteelBody(mass: 2, inertia: F3(repeating: 0.02))], joints: [
            SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 1), rotation: identity))
        ])
        let model = SteelModel(articulations: [hung], worlds: 1, gravity: F3(0, 0, -10))
        var input = try ColoredSceneInput(name: "fractured pin", model: model, state: SteelState(model: model),
                                          options: .newtonSteel, frameDuration: Double(dt), substeps: 1)
        var pin = ColoredSceneInput.Closure(bodyA: -1, bodyB: 0, anchorA: SIMD3(0, 0, 1.2), anchorB: SIMD3(0, 0, 0.2))
        pin.fracture = 50
        pin.fractureCountsForce = true
        input.closures = [pin]
        let (colored, scene) = try solver(input)
        try advance(colored, 30)
        XCTAssertEqual(colored.bodyFrame(0).position.z, 1, accuracy: 1e-3)
        // Ten times the weight breaks the 50 N pin, and the body falls.
        try colored.setWorldGravity([SIMD3(0, 0, -100)])
        try advance(colored, 1)
        try colored.setWorldGravity([SIMD3(0, 0, -10)])
        try advance(colored, 30)
        XCTAssertLessThan(colored.bodyFrame(0).position.z, 0.95)
        try colored.resetState(from: scene, worldMask: [true])
        try advance(colored, 30)
        XCTAssertEqual(colored.bodyFrame(0).position.z, 1, accuracy: 1e-3)
    }

    func testDisabledClosureTakesNoneOfTheRowBudget() throws {
        func hung(at x: Float) -> SteelArticulation {
            SteelArticulation(bodies: [SteelBody(mass: 2, inertia: F3(repeating: 0.02))], joints: [
                SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(x, 0, 1), rotation: identity))
            ])
        }
        let model = SteelModel(articulations: [hung(at: 0), hung(at: 2)], worlds: 1, gravity: F3(0, 0, -10))
        var input = try ColoredSceneInput(name: "budgeted pins", model: model, state: SteelState(model: model),
                                          options: .newtonSteel, frameDuration: Double(dt), substeps: 1)
        var off = ColoredSceneInput.Closure(bodyA: -1, bodyB: 0, anchorA: SIMD3(0, 0, 1.2), anchorB: SIMD3(0, 0, 0.2))
        off.enabled = false
        let on = ColoredSceneInput.Closure(bodyA: -1, bodyB: 1, anchorA: SIMD3(2, 0, 1.2), anchorB: SIMD3(0, 0, 0.2))
        input.closures = [off, on]
        // Room for one pin's three rows.
        input.options.constraintFamilies = .init(articulation: 3, warnConstraintOverflow: false)
        let (colored, _) = try solver(input)
        try advance(colored, 30)
        XCTAssertTrue(colored.constraintOverflow().allSatisfy { $0 == 0 })
        XCTAssertEqual(colored.bodyFrame(1).position.z, 1, accuracy: 1e-3)
        XCTAssertLessThan(colored.bodyFrame(0).position.z, 0.95)
    }

    func testSleepingArticulationRestsWhetherOrNotItsParentForceIsObserved() throws {
        // A slider held by friction against a tilted gravity falls asleep; its skipped contact must
        // not let gravity move it, with or without a parent-force observable compiled in.
        let body = SteelBody(mass: 2, inertia: F3(repeating: 1), shape: .sphere(radius: 0.25), friction: 1)
        let slide = SteelJoint(type: .prismatic, parent: -1, child: 0,
                               parentAnchor: Transform(position: F3(0, 0, 0.25), rotation: identity),
                               axis: F3(1, 0, 0), armature: 0)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [slide])], worlds: 1, gravity: F3(0.5, 0, -10))
        model.groundEnabled = true
        var traces: [[Float]] = []
        for observed in [false, true] {
            var options = SteelOptions.newtonSteel
            options.observables = observed ? [.bodyParentForce] : []
            options.sleepEnabled = true
            options.sleepSteps = 1
            let input = try ColoredSceneInput(name: "sleeping slider", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            let (colored, _) = try solver(input)
            var trace: [Float] = []
            for _ in 0..<120 {
                try advance(colored, 1)
                trace.append(colored.bodyFrame(0).position.x)
            }
            XCTAssertEqual(colored.bodyAwake(), [false], "observed \(observed)")
            XCTAssertEqual(trace[10], trace[119], "observed \(observed)")
            traces.append(trace)
        }
        XCTAssertEqual(traces[0], traces[1])
    }
}
