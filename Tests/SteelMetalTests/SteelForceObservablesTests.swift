import Metal
import simd
import SteelCore
import XCTest
@testable import SteelMetal

final class SteelForceObservablesTests: XCTestCase {
    private let dt: Float = 1 / 120

    private func forceOutputs(
        model: SteelModel, initial: SteelState, options: SteelOptions
    ) throws -> [([SteelContactForce], [SteelSpatialForce])] {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let serial = try SteelMetalSolver(model: model, options: options, device: device)
        serial.upload(initial)
        try serial.run(steps: 1, dt: dt)
        let coloredInput = try ColoredSceneInput(
            name: "Force outputs", model: model, state: initial, options: options,
            frameDuration: Double(dt), substeps: 1)
        let colored = try ColoredSolver(scene: ColoredScenePacker.pack(coloredInput), device: device, keepsGPUWarm: false)
        let commands = try colored.step()
        commands.waitUntilCompleted()
        if let error = commands.error { throw error }
        try colored.checkCapacity()
        return [(serial.contactForces(), serial.bodyParentForces()), (colored.contactForces(), colored.bodyParentForces())]
    }

    func testIndexedExternalForcesKeepInactiveAndUnusedInputSlotsAtZero() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)
        let joint = SteelJoint(type: .free, parent: -1, child: 0, armature: 0)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [joint])], worlds: 1, gravity: .zero)
        model.contactBodyOfShape = [0, -1]
        model.groundEnabled = false
        var options = SteelOptions.newtonSteel
        options.contactGapGate = 0
        options.observables = [.contactForce]
        var initial = SteelState(model: model)
        initial.qd[2] = -1
        let solver = try SteelMetalSolver(model: model, options: options)
        solver.upload(initial)
        var stream = RigidContactStream(capacity: 4)
        for (feature, z) in [(Int32(11), Float(1)), (22, 0)] {
            stream.append(.init(shapeA: 0, shapeB: 1, worldIndex: 0, feature: feature, pointA: F3(0, 0, z),
                                thicknessA: 0, pointB: .zero, thicknessB: 0, normal: F3(0, 0, -1), friction: 0),
                          material: .init(restitution: 0))
        }
        try solver.run(steps: 1, dt: 0.01, contacts: stream)
        let wrenches = solver.contactForces(for: stream)
        XCTAssertEqual(wrenches.count, 4)
        XCTAssertEqual(wrenches[1].force.z, 100, accuracy: 0.02)
        for i in [0, 2, 3] { XCTAssertEqual(wrenches[i], .init()) }
    }

    func testContactForceUsesPointAndSideBeforeIntegration() throws {
        let shape = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.025), friction: 0)
        let bodies = [Float(0), 0.05].map { x in
            SteelArticulation(bodies: [shape], joints: [
                SteelJoint(type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(x, 0, 0), rotation: Quat(real: 1, imag: .zero)), armature: 0)
            ])
        }
        var model = SteelModel(articulations: bodies, worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.qd[0] = 2
        initial.qd[6] = -1
        var options = SteelOptions.newtonSteel
        options.velocityIterations = 0
        options.frictionAnchorBeta = 0
        options.observables = [.contactForce, .bodyParentForce]
        for (contacts, parent) in try forceOutputs(model: model, initial: initial, options: options) {
            XCTAssertEqual(contacts.count, 1)
            let c = try XCTUnwrap(contacts.first)
            XCTAssertEqual(c.bodyA, 0)
            XCTAssertEqual(c.bodyB, 1)
            XCTAssertEqual(c.point.x, 0.025, accuracy: 1e-6)
            XCTAssertEqual(c.normal, F3(1, 0, 0))
            XCTAssertEqual(c.wrench.force.x, -1.5 / dt, accuracy: 5e-4)
            XCTAssertEqual(c.wrench.torque, .zero)
            XCTAssertTrue(parent.allSatisfy { simd_length($0.force) + simd_length($0.torque) < 5e-4 })
        }
    }

    func testRotatedFreeArmatureSharesImpactMomentumInAnchorAxes() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.025), friction: 0)
        let orientations = [Quat(angle: .pi / 2, axis: F3(0, 0, 1)), Quat(real: 1, imag: .zero)]
        let roots = orientations.enumerated().map { i, q in
            SteelArticulation(bodies: [body], joints: [
                SteelJoint(type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(Float(i) * 0.05, 0, 0), rotation: q), armature: 0)
            ])
        }
        var model = SteelModel(articulations: roots, worlds: 1, gravity: .zero)
        model.groundEnabled = false
        // Native SteelJoint places its free-root spawn pose in q. Newton imports can
        // additionally supply a fixed, rotated joint_X_p basis.
        model.jointXp[0].rotation = orientations[0]
        model.armature[0] = 1
        model.armature[1] = 3
        var state = SteelState(model: model)
        state.qd[1] = -1 // first root approaches along world +X, its negative local Y
        var options = SteelOptions.newtonSteel
        options.velocityIterations = 0
        options.frictionAnchorBeta = 0
        options.observables = [.contactForce]
        for (contacts, _) in try forceOutputs(model: model, initial: state, options: options) {
            let contact = try XCTUnwrap(contacts.first)
            // Effective masses along world X are 1+3 and 1; the plastic impulse is 4/5.
            XCTAssertEqual(contact.wrench.force.x * dt, -0.8, accuracy: 2e-5)
        }
    }

    func testParentBodyWrenchIncludesChildWeightAtStartCOM() throws {
        let root = SteelBody(mass: 2, inertia: F3(repeating: 1))
        let child = SteelBody(mass: 3, inertia: F3(repeating: 1), com: F3(0.25, 0, 0))
        let fixed = SteelArticulation(bodies: [root, child], joints: [
            SteelJoint(type: .fixed, parent: -1, child: 0),
            SteelJoint(type: .fixed, parent: 0, child: 1,
                parentAnchor: Transform(position: F3(1, 0, 0), rotation: Quat(real: 1, imag: .zero)))
        ])
        let free = SteelArticulation(bodies: [root], joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        var model = SteelModel(articulations: [fixed, free], worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        var options = SteelOptions.newtonSteel
        options.velocityIterations = 0
        options.observables = [.bodyParentForce]
        for (contacts, parent) in try forceOutputs(model: model, initial: SteelState(model: model), options: options) {
            XCTAssertTrue(contacts.isEmpty)
            XCTAssertEqual(parent.count, 3)
            XCTAssertEqual(parent[0].force, F3(0, 0, 50))
            XCTAssertEqual(parent[0].torque, F3(0, -37.5, 0))
            XCTAssertEqual(parent[1].force, F3(0, 0, 30))
            XCTAssertEqual(parent[1].torque, .zero)
            XCTAssertLessThan(simd_length(parent[2].force), 1e-5)
        }
    }

    func testAppliedChildWrenchTransmitsToTheParentAtItsCOM() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let chain = SteelArticulation(bodies: [body, body], joints: [
            SteelJoint(type: .fixed, parent: -1, child: 0),
            SteelJoint(type: .fixed, parent: 0, child: 1,
                       parentAnchor: Transform(position: F3(2, 0, 0), rotation: Quat(real: 1, imag: .zero)))
        ])
        var model = SteelModel(articulations: [chain], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.bodyWrenches = [0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 4]
        var options = SteelOptions.newtonSteel
        options.observables = [.bodyParentForce]
        for (_, parents) in try forceOutputs(model: model, initial: state, options: options) {
            XCTAssertEqual(parents[0], SteelSpatialForce(force: F3(0, -3, 0), torque: F3(0, 0, -10)))
            XCTAssertEqual(parents[1], SteelSpatialForce(force: F3(0, -3, 0), torque: F3(0, 0, -4)))
        }
    }

    func testCPULiveInertiaAboutObliqueHinge() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let axis = simd_normalize(F3(1, 1, 0))
        let joint = SteelJoint(type: .revolute, parent: -1, child: 0, axis: axis, armature: 0)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [joint])], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        let solver = SteelCPUSolver(model: model, options: .newtonSteel)
        try solver.stepChecked(&state, dt: dt)
        let tensor = simd_float3x3(rows: [F3(2, 0.5, 0), F3(0.5, 3, 0), F3(0, 0, 4)])
        try solver.setBodyInertia([0], mass: 1, tensor: tensor)
        state.appliedTau[0] = 3
        try solver.stepChecked(&state, dt: dt)
        XCTAssertEqual(state.qd[0], dt, accuracy: 2e-6)
    }

    func testCPUChildCOMWrenchAcceleratesTheHinge() throws {
        let base = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let tip = SteelBody(mass: 2, inertia: F3(repeating: 2), com: F3(0.5, 0, 0))
        let chain = SteelArticulation(bodies: [base, tip], joints: [
            SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1), armature: 0),
            SteelJoint(type: .fixed, parent: 0, child: 1,
                       parentAnchor: Transform(position: F3(0.5, 0, 0), rotation: Quat(real: 1, imag: .zero)))
        ])
        var model = SteelModel(articulations: [chain], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.bodyWrenches = [0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 4]
        let solver = SteelCPUSolver(model: model, options: .newtonSteel)
        try solver.stepChecked(&state, dt: dt)
        // Inertia about the hinge is 1 + 2 + 2*1². Applied moment is 6*1 + 4.
        XCTAssertEqual(state.qd[0], 2 * dt, accuracy: 2e-6)
        state.bodyWrenches.removeLast()
        XCTAssertThrowsError(try solver.stepChecked(&state, dt: dt))
        state.bodyWrenches.append(.infinity)
        XCTAssertThrowsError(try solver.stepChecked(&state, dt: dt))
    }

    func testParentWrenchIncludesCentripetalReaction() throws {
        let body = SteelBody(mass: 2, inertia: F3(repeating: 1), com: F3(1, 0, 0))
        let hinge = SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1), armature: 0)
        let art = SteelArticulation(bodies: [body], joints: [hinge])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.qd[0] = 3
        var options = SteelOptions.newtonSteel
        options.velocityIterations = 0
        options.observables = [.bodyParentForce]
        for (_, parents) in try forceOutputs(model: model, initial: state, options: options) {
            let parent = try XCTUnwrap(parents.first)
            XCTAssertEqual(parent.force.x, -18, accuracy: 1e-4)
            XCTAssertEqual(parent.force.y, 0, accuracy: 1e-4)
            XCTAssertEqual(parent.force.z, 0, accuracy: 1e-4)
            XCTAssertLessThan(simd_length(parent.torque), 1e-4)
        }
    }

    func testMaskedResidentResetClearsOnlyTheSelectedObservations() throws {
        let body = SteelBody(mass: 2, inertia: F3(repeating: 1))
        let fixed = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .fixed, parent: -1, child: 0)])
        let free = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        var model = SteelModel(articulations: [fixed, free], worlds: 2, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        var options = SteelOptions.newtonSteel
        options.observables = [.contactForce, .bodyParentForce]
        let solver = try SteelResidentSolver(model: model, initialState: SteelState(model: model), options: options)
        XCTAssertTrue(try solver.contactForces().isEmpty)
        XCTAssertEqual(try solver.bodyParentForces().map(\.force), [.zero, .zero, .zero, .zero])
        try solver.run(steps: 1, dt: dt)
        let solved = try solver.bodyParentForces()
        XCTAssertEqual(solved[0].force.z, 20, accuracy: 5e-5)
        XCTAssertEqual(solved[2].force.z, 20, accuracy: 5e-5)
        try solver.reset(worlds: [0])
        let reset = try solver.bodyParentForces()
        XCTAssertEqual(reset[0], .init())
        XCTAssertEqual(reset[1], .init())
        XCTAssertEqual(reset[2], solved[2])
        XCTAssertEqual(reset[3], solved[3])
    }

    /// A branched tree whose deepest link rests on the ground, with a free sphere on one branch
    /// and that branch pinned to the world: every source of a parent wrench at once (the levels of
    /// the tree, contact rows on links, a closure). The expected wrenches are the ones the
    /// single-thread capture computed before it ran over the threadgroup, which sums the same
    /// terms in another order (recorded at 035f800; they agree to 4e-9 N here).
    func testColoredParentForcesOfABranchedTreeWithContactsAndAClosure() throws {
        func translation(_ x: Float, _ z: Float = 0) -> Transform {
            Transform(position: F3(x, 0, z), rotation: Quat(real: 1, imag: .zero))
        }
        let y = F3(0, 1, 0)
        let tree = SteelArticulation(bodies: [
            SteelBody(mass: 3, inertia: F3(repeating: 0.02), shape: .box(F3(repeating: 0.1)), friction: 0.5),
            SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.08), friction: 0.5),
            SteelBody(mass: 1.5, inertia: F3(repeating: 0.01), shape: .box(F3(0.1, 0.1, 0.05)), friction: 0.5),
            SteelBody(mass: 0.5, inertia: F3(repeating: 0.005), shape: .sphere(radius: 0.1), friction: 0.5),
        ], joints: [
            SteelJoint(type: .fixed, parent: -1, child: 0, parentAnchor: translation(0, 0.6)),
            SteelJoint(type: .revolute, parent: 0, child: 1, parentAnchor: translation(0.25), axis: y),
            SteelJoint(type: .revolute, parent: 0, child: 2, parentAnchor: translation(-0.3), axis: y),
            SteelJoint(type: .revolute, parent: 1, child: 3, parentAnchor: translation(0.25), axis: y),
        ])
        let ball = SteelArticulation(bodies: [SteelBody(mass: 0.2, inertia: F3(repeating: 0.001),
                                                        shape: .sphere(radius: 0.05), friction: 0.5)],
                                     joints: [SteelJoint(type: .free, parent: -1, child: 0,
                                                         parentAnchor: translation(-0.3, 0.71), armature: 0)])
        var model = SteelModel(articulations: [tree, ball], worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = true
        var options = SteelOptions.newtonSteel
        options.observables = [.bodyParentForce]
        var input = try ColoredSceneInput(name: "branched tree", model: model, state: SteelState(model: model),
                                          options: options, frameDuration: Double(dt), substeps: 2)
        input.closures = [ColoredSceneInput.Closure(bodyA: -1, bodyB: 2, anchorA: SIMD3(-0.4, 0, 0.6),
                                                    anchorB: SIMD3(-0.1, 0, 0))]
        let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input),
                                       device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        var observed: [[Float]] = []
        for frame in 1...40 {
            let command = try solver.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            if [1, 10, 40].contains(frame) {
                observed.append(solver.bodyParentForces().prefix(4).flatMap { [$0.force.x, $0.force.y, $0.force.z,
                                                                               $0.torque.x, $0.torque.y, $0.torque.z] })
            }
        }
        try solver.checkCapacity()
        let expected: [[Float]] = [
            [-85.834656, 0.0, 56.212124, 0.0, 1.6969693, 0.0, -0.0039859246, 0.0, 11.212123, 0.0, 0.0, 0.0, -85.83067, 0.0, 15.0, 0.0, 0.0, 0.0, -0.0039859246, 0.0, 1.2121233, 0.0, -2.861024e-08, 0.0],
            [-86.92118, 0.0, 58.321457, 0.0, 2.269636, 0.0, -1.0905105, 0.0, 11.321456, 0.0, -4.172325e-07, 0.0, -85.83067, 0.0, 17.0, 0.0, 0.0, 0.0, -1.0905105, 0.0, 1.3214557, 0.0, 9.83823e-09, 0.0],
            [-86.32158, 0.0, 69.54885, 0.0, -0.53721476, 0.0, -0.49090314, 0.0, 22.548853, 0.0, -2.047047e-06, 0.0, -85.83067, 0.0, 17.0, 0.0, 0.0, 0.0, -0.49090314, 0.0, 12.548853, 0.0, 2.198663e-09, 0.0],
        ]
        XCTAssertEqual(observed.count, expected.count)
        for (frame, (got, want)) in zip(observed, expected).enumerated() {
            for (k, (g, w)) in zip(got, want).enumerated() {
                XCTAssertEqual(g, w, accuracy: 1e-4 + 1e-5 * abs(w), "sample \(frame), component \(k)")
            }
        }
        // The deepest link rests on the ground and the closure holds the other branch: both load the tree.
        XCTAssertGreaterThan(abs(expected[2][6 * 3 + 2]), 0.1)
    }

    func testColoredForceObservationsAreWorldLocalAndResetWithThePlane() throws {
        let bodies = [SteelBody(mass: 2, inertia: F3(repeating: 1)),
                      SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.025))]
        let fixed = SteelArticulation(bodies: [bodies[0]], joints: [SteelJoint(type: .fixed, parent: -1, child: 0)])
        let free = SteelArticulation(bodies: [bodies[1]], joints: [
            SteelJoint(type: .free, parent: -1, child: 0,
                parentAnchor: Transform(position: F3(0, 0, 0.025), rotation: Quat(real: 1, imag: .zero)),
                armature: 0)
        ])
        let model = SteelModel(articulations: [fixed, free], worlds: 1, gravity: F3(0, 0, -10))
        var options = SteelOptions.newtonSteel
        options.observables = [.contactForce, .bodyParentForce]
        let input = try ColoredSceneInput(
            name: "Independent observations", model: model, state: SteelState(model: model), options: options,
            frameDuration: Double(dt), substeps: 1)
        let scene = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(
            scene: scene, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false, batchWorlds: 2)
        XCTAssertTrue(solver.contactForces().isEmpty)
        let command = try solver.step()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        XCTAssertEqual(solver.contactForces().map(\.world), [0, 1])
        XCTAssertEqual(solver.bodyParentForces()[2].force.z, 20, accuracy: 5e-5)
        try solver.reset(worlds: [0: scene])
        XCTAssertEqual(solver.contactForces().map(\.world), [1])
        XCTAssertEqual(solver.bodyParentForces()[0], .init())
        XCTAssertEqual(solver.bodyParentForces()[2].force.z, 20, accuracy: 5e-5)
    }

    func testSleepingParentReactionSurvivesUnobservedSubstepsAndMaskedReset() throws {
        let radius: Float = 0.25
        let body = SteelBody(mass: 2, inertia: F3(repeating: 1), com: F3(0.125, 0, 0),
                             shape: .sphere(radius: radius), friction: 0)
        let slide = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0, 0, radius), rotation: Quat(real: 1, imag: .zero)),
            axis: F3(0, 0, 1), armature: 0)
        let mechanism = SteelArticulation(bodies: [body], joints: [slide])
        let gravity = F3(0, 0, -10)
        let parallel = SteelModel(articulations: [mechanism], worlds: 2, gravity: gravity)
        let single = SteelModel(articulations: [mechanism], worlds: 1, gravity: gravity)
        var options = SteelOptions.newtonSteel
        options.observables = [.contactForce, .bodyParentForce]
        options.frictionAnchorBeta = 0
        options.sleepEnabled = true
        options.sleepSteps = 1
        options.velocityIterations = 0

        func supported(_ force: SteelSpatialForce) {
            XCTAssertEqual(force.force.z, 0, accuracy: 1e-3)
            XCTAssertEqual(force.torque.y, -2.5, accuracy: 1e-3)
        }
        func lifted(_ force: SteelSpatialForce) {
            XCTAssertEqual(force.force.z, 30, accuracy: 1e-3)
            XCTAssertEqual(force.torque.y, 0, accuracy: 1e-3)
        }

        var initial = SteelState(model: parallel)
        let serial = try SteelResidentSolver(model: parallel, initialState: initial, options: options)
        XCTAssertEqual(try serial.bodyAwake(), [true, true])
        XCTAssertEqual(try serial.bodyParentForces(), [SteelSpatialForce(), SteelSpatialForce()])
        try serial.run(steps: 1, dt: dt)
        XCTAssertEqual(try serial.bodyAwake(), [false, false])
        try serial.bodyParentForces().forEach(supported)
        try serial.reset(worlds: [0, 1])
        try serial.run(steps: 3, dt: dt, waitUntilCompleted: false)
        let serialSleeping = try serial.bodyParentForces()
        XCTAssertEqual(try serial.bodyAwake(), [false, false])
        XCTAssertTrue(try serial.contactForces().isEmpty)
        serialSleeping.forEach(supported)
        initial.appliedTau[0] = 30
        try serial.uploadControls(initial)
        try serial.run(steps: 1, dt: dt)
        XCTAssertEqual(try serial.bodyAwake(), [true, false])
        lifted(try serial.bodyParentForces()[0])
        supported(try serial.bodyParentForces()[1])
        try serial.reset(worlds: [0])
        XCTAssertEqual(try serial.bodyParentForces(), [SteelSpatialForce(), serialSleeping[1]])

        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var input = try ColoredSceneInput(
            name: "Sleeping parent reaction", model: single, state: SteelState(model: single), options: options,
            frameDuration: Double(dt) * 3, substeps: 3)
        for sequenced in [false, true] {
            input.options.sequenced = sequenced
            let scene = try ColoredScenePacker.pack(input)
            let colored = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false, batchWorlds: 2)
            XCTAssertEqual(colored.bodyAwake(world: 0), [true])
            XCTAssertEqual(colored.bodyAwake(world: 1), [true])
            XCTAssertTrue(colored.bodyParentForces().allSatisfy { $0 == .init() })
            colored.substeps = 1
            colored.frameDuration = Double(dt)
            let transition = try colored.step()
            let firstReaction = colored.bodyParentForces()
            if let error = transition.error { throw error }
            XCTAssertEqual(colored.bodyAwake(world: 0), [false])
            XCTAssertEqual(colored.bodyAwake(world: 1), [false])
            firstReaction.forEach(supported)
            colored.reset()
            colored.substeps = 3
            colored.frameDuration = Double(dt) * 3
            let command = try colored.step()
            let coloredSleeping = colored.bodyParentForces()
            if let error = command.error { throw error }
            XCTAssertEqual(colored.bodyAwake(world: 0), [false])
            XCTAssertEqual(colored.bodyAwake(world: 1), [false])
            XCTAssertTrue(colored.contactForces().isEmpty)
            coloredSleeping.forEach(supported)
            colored.setJointForces([Float(30)][...], world: 0)
            let wake = try colored.step()
            let observed = colored.bodyParentForces()
            if let error = wake.error { throw error }
            XCTAssertEqual(colored.bodyAwake(world: 0), [true])
            XCTAssertEqual(colored.bodyAwake(world: 1), [false])
            try colored.checkCapacity()
            lifted(observed[0])
            supported(observed[1])
            try colored.reset(worlds: [0: scene])
            XCTAssertEqual(colored.bodyParentForces(), [SteelSpatialForce(), coloredSleeping[1]])
        }
    }

}
