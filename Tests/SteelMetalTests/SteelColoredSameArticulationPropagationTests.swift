import Metal
import SteelCore
import simd
import XCTest
@testable import SteelMetal

final class SteelColoredSameArticulationPropagationTests: XCTestCase {
    private let dt: Float = 0.01
    private let x = F3(1, 0, 0), y = F3(0, 1, 0), z = F3(0, 0, 1)

    private func fixture(otherBody: Bool, friction: Bool) -> (SteelModel, SteelState) {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.1), friction: friction ? 0.6 : 0)
        let identity = Quat(real: 1, imag: .zero)
        let root = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: x, armature: 0)
        let child = SteelJoint(
            type: friction ? .d6 : .prismatic, parent: 0, child: 1,
            parentAnchor: Transform(position: F3(0.114, 0.152, 0), rotation: identity), axis: y, armature: 0,
            d6Axes: friction ? [y, z] : [], d6LinearDofCount: friction ? 2 : 0)
        var articulations = [SteelArticulation(bodies: [body, body], joints: [root, child])]
        if otherBody {
            let fixed = SteelJoint(type: .fixed, parent: -1, child: 0,
                parentAnchor: Transform(position: F3(-0.19, 0, 0), rotation: identity))
            articulations.append(SteelArticulation(bodies: [body], joints: [fixed]))
        }
        var model = SteelModel(articulations: articulations, worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.qd = friction ? [0.3, -1, 0.5] : [otherBody ? -0.3 : 0.3, -1]
        return (model, state)
    }

    private func solve(
        _ model: SteelModel, initial: SteelState, propagation: Bool, wide: Bool,
        iterations: Int, worlds: Int = 1, frictionModel: SteelFrictionModel = .newtonFixedNormal
    ) throws -> (ColoredSolver, [Float]) {
        var options = SteelOptions.newtonSteel
        options.iterations = iterations
        options.beta = 0
        options.cfm = 0
        options.omega = 1
        options.contactWarmStart = false
        options.frictionAnchorBeta = 0
        options.frictionModel = frictionModel
        options.observables = [.contactForce, .bodyParentForce]
        options.propagationSameArticulationRows = propagation
        var input = try ColoredSceneInput(
            name: "articulated sphere contacts", model: model, state: initial, options: options,
            frameDuration: Double(dt), substeps: 1)
        input.options.sequenced = wide
        let packed = try ColoredScenePacker.pack(input)
        XCTAssertEqual(packed.constants["WIDE"], wide ? 1 : 0)
        XCTAssertEqual(packed.constants["SAME_ART_PROPAGATION"], propagation ? 1 : 0)
        let solver = try ColoredSolver(
            scene: packed, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false, batchWorlds: worlds)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        try solver.checkCapacity()
        var rates: [Float] = []
        for world in 0..<worlds {
            var q = initial.q, qd = initial.qd
            solver.readJointState(coordinates: &q, rates: &qd, world: world)
            XCTAssertTrue(q.allSatisfy(\.isFinite) && qd.allSatisfy(\.isFinite))
            rates += qd
        }
        return (solver, rates)
    }

    func testContactOrderUsesActiveBlockLengthsAndRotatesEachSubstep() throws {
        let box = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .box(F3(repeating: 0.5)))
        let art = SteelArticulation(bodies: [box], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        let model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        var initial = SteelState(model: model)
        initial.q[2] = 0.5
        for mode in [SteelPropagationColorOrder.contact, .longestFirst, .rotating] {
            var options = SteelOptions.newtonSteel
            options.propagationColorOrder = mode
            options.observables = [.contactForce]
            let input = try ColoredSceneInput(name: "four corners", model: model, state: initial, options: options,
                                              frameDuration: 0.01, substeps: 1)
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input),
                                            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
            try solver.advance(frames: 1, substeps: 1, dt: 0.01)
            let first = solver.propagationContactColors()
            XCTAssertEqual(first.map(\.count), [1, 1, 1, 1])
            let colors = first.flatMap { $0 }
            switch mode {
            case .contact:
                XCTAssertEqual(colors, [0, 1, 2, 3])
            case .longestFirst:
                // The square's lexicographically first corner and its opposite carry tangents.
                let points = solver.contactForces().map(\.point)
                let anchors = points.indices.filter { points[$0].x * points[$0].y > 0 }
                XCTAssertEqual(anchors.count, 2)
                XCTAssertEqual(colors, anchors + points.indices.filter { !anchors.contains($0) })
            case .rotating:
                XCTAssertEqual(colors, [0, 3, 2, 1])
                try solver.advance(frames: 1, substeps: 1, dt: 0.01)
                XCTAssertEqual(solver.propagationContactColors().flatMap { $0 }, [1, 2, 3, 0])
                solver.reset()
                try solver.advance(frames: 1, substeps: 1, dt: 0.01)
                XCTAssertEqual(solver.propagationContactColors(), first)
            case .native: break
            }
        }
    }

    func testSameArticulationContactHasExactCombinedResponseAndReaction() throws {
        let (model, state) = fixture(otherBody: false, friction: false)
        for wide in [false, true] {
            let (solver, rates) = try solve(model, initial: state, propagation: true, wide: wide, iterations: 1, worlds: 2)
            for world in 0..<2 {
                XCTAssertEqual(rates[2 * world], 0.3, accuracy: 2e-5)
                XCTAssertEqual(rates[2 * world + 1], 0, accuracy: 2e-5)
                XCTAssertEqual(solver.statistics(world: world).peakDenseRows, 0)
            }
            let forces = solver.contactForces()
            XCTAssertEqual(forces.count, 2)
            for contact in forces {
                // J = [0, 0.8] and H = diag(2, 1), so the impulse is 0.8 / 0.64 = 1.25 N s.
                XCTAssertEqual(-simd_dot(contact.wrench.force, contact.normal), 125, accuracy: 0.01)
            }
            let parentForces = solver.bodyParentForces()
            XCTAssertEqual(parentForces.count, 4)
            for world in 0..<2 {
                XCTAssertEqual(abs(parentForces[2 * world + 1].force.x), 75, accuracy: 0.01)
            }
        }
        let (dense, rates) = try solve(model, initial: state, propagation: false, wide: false, iterations: 1)
        XCTAssertEqual(dense.statistics.peakDenseRows, 1)
        XCTAssertEqual(rates[1], 0, accuracy: 2e-5)
    }

    func testColoredSelfContactTangentsAndNeighboringContact() throws {
        let (frictionModel, frictionState) = fixture(otherBody: false, friction: true)
        let (tangentSolver, tangentRates) = try solve(
            frictionModel, initial: frictionState, propagation: true, wide: false, iterations: 1)
        XCTAssertEqual(tangentRates[0], 0.3, accuracy: 2e-5)
        XCTAssertEqual(tangentRates[1], 0, accuracy: 2e-5)
        XCTAssertEqual(tangentRates[2], 0, accuracy: 2e-5)
        let tangent = try XCTUnwrap(tangentSolver.contactForces().first)
        XCTAssertEqual(abs(tangent.wrench.force.z), 50, accuracy: 0.02)

        let (model, state) = fixture(otherBody: true, friction: false)
        let (compact, compactRates) = try solve(model, initial: state, propagation: true, wide: false, iterations: 20)
        let (wide, wideRates) = try solve(model, initial: state, propagation: true, wide: true, iterations: 20)
        XCTAssertEqual(compact.statistics.peakBodyPairs, 2)
        XCTAssertEqual(wide.statistics.peakBodyPairs, 2)
        for (a, b) in zip(compactRates, wideRates) {
            XCTAssertEqual(a, b, accuracy: 2e-5)
            XCTAssertEqual(a, 0, accuracy: 2e-5)
        }
        XCTAssertEqual(compact.contactForces().count, 2)
        XCTAssertEqual(wide.contactForces().count, 2)
    }

    func testCoupledLawsUseThePairedNormalAndTangentialResponses() throws {
        let (model, initial) = fixture(otherBody: false, friction: true)
        for law in [SteelFrictionModel.newtonBisection, .newtonBisectionDeSaxce, .newtonCoulombNewton] {
            let (solver, rates) = try solve(
                model, initial: initial, propagation: true, wide: false, iterations: 8, frictionModel: law)
            XCTAssertEqual(rates[0], 0.3, accuracy: 2e-5)
            XCTAssertLessThan(abs(rates[1]), 0.01)
            XCTAssertLessThan(abs(rates[2]), 0.01)
            let contact = try XCTUnwrap(solver.contactForces().first)
            let normal = -simd_dot(contact.wrench.force, contact.normal)
            let tangent = simd_length(contact.wrench.force + normal * contact.normal)
            XCTAssertGreaterThan(normal, 0)
            XCTAssertLessThanOrEqual(tangent, 0.6 * normal + 0.01)
        }
    }

    func testSharedRevoluteJointReceivesTheCombinedImpulse() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.1), friction: 0)
        let identity = Quat(real: 1, imag: .zero)
        let joints = [
            SteelJoint(type: .revolute, parent: -1, child: 0, axis: z, armature: 0),
            SteelJoint(type: .prismatic, parent: 0, child: 1,
                parentAnchor: Transform(position: F3(0.114, 0.152, 0), rotation: identity), axis: y, armature: 0),
        ]
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: [body, body], joints: joints)], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.qd = [0, -1]
        let (solver, rates) = try solve(model, initial: initial, propagation: true, wide: false, iterations: 1)
        // J = [0, 0.8]. The off-diagonal H[0,1] couples the slider impulse to the shared hinge.
        let h00: Float = 2 + 0.19 * 0.19
        let h01: Float = 0.114
        XCTAssertEqual(rates[0], -h01 / h00, accuracy: 2e-5)
        XCTAssertEqual(rates[1], 0, accuracy: 2e-5)
        let contact = try XCTUnwrap(solver.contactForces().first)
        let expectedForce = (1 - h01 * h01 / h00) / (0.8 * dt)
        XCTAssertEqual(-simd_dot(contact.wrench.force, contact.normal), expectedForce, accuracy: 0.02)
    }

    func testSameArticulationContactsBeyondThePaletteKeepTheirExactResponse() throws {
        let children = 70
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.1), friction: 0)
        let root = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: x, armature: 0)
        let anchor = Transform(position: F3(0.114, 0.152, 0), rotation: Quat(real: 1, imag: .zero))
        let joints = [root] + (1...children).map { i in
            SteelJoint(type: .prismatic, parent: 0, child: Int32(i), parentAnchor: anchor, axis: y, armature: 0)
        }
        var model = SteelModel(articulations: [SteelArticulation(
            bodies: Array(repeating: body, count: joints.count), joints: joints)], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        for a in 1..<children {
            for b in (a + 1)...children { model.collisionExcluded.insert(UInt64(a) << 32 | UInt64(b)) }
        }
        var state = SteelState(model: model)
        state.qd = [0.3] + Array(repeating: -1, count: children)
        for wide in [false, true] {
            let (solver, rates) = try solve(model, initial: state, propagation: true, wide: wide, iterations: 1)
            XCTAssertEqual(solver.statistics.colors, 64)
            XCTAssertEqual(solver.statistics.peakDenseRows, 0)
            XCTAssertEqual(solver.contactForces().count, children)
            XCTAssertEqual(rates[0], 0.3, accuracy: 2e-5)
            XCTAssertLessThan(rates.dropFirst().map(abs).max() ?? .infinity, 2e-5)
        }
    }

    func testSameArticulationPropagationRejectsMomentumAndReleasedClosure() throws {
        var scene = ColoredSceneInput(name: "unsupported same-articulation options")
        scene.options.propagationSameArticulationRows = true
        scene.options.momentum = true
        XCTAssertThrowsError(try ColoredScenePacker.pack(scene)) { error in
            XCTAssertTrue(String(describing: error).contains("Nesterov"))
        }
        scene.options.momentum = false
        var pin = ColoredSceneInput.Closure(bodyA: -1, bodyB: 0, anchorA: .zero, anchorB: .zero)
        pin.enabled = false
        scene.closures = [pin]
        XCTAssertThrowsError(try ColoredScenePacker.pack(scene)) { error in
            XCTAssertTrue(String(describing: error).contains("loop closure"))
        }

        let (model, initial) = fixture(otherBody: false, friction: false)
        scene = try ColoredSceneInput(name: "unsupported warm torsion", model: model, state: initial,
            options: .newtonSteel, frameDuration: Double(dt), substeps: 1)
        scene.shapes[0].torsionRadius = 0.01
        scene.options.warmStart = true
        scene.options.propagationSameArticulationRows = true
        XCTAssertThrowsError(try ColoredScenePacker.pack(scene)) { error in
            XCTAssertTrue(String(describing: error).contains("contact_warmstart=false"))
        }
    }
}
