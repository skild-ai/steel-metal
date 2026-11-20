import Metal
import SteelCore
import XCTest
import simd
@testable import SteelMetal

/// Live edits made after a serial solver was specialised for its authored model.
final class SteelLiveEditRegressionTests: XCTestCase {
    private let dt: Float = 1 / 120
    private let identity = Quat(real: 1, imag: .zero)

    private func free(_ body: SteelBody, at position: F3) -> SteelArticulation {
        SteelArticulation(bodies: [body], joints: [
            SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: position, rotation: identity))
        ])
    }

    func testLivePrescribedPlatformCarriesARestingBoxLikeTheCPU() throws {
        let platform = SteelBody(mass: 10, inertia: F3(repeating: 1), shape: .box(F3(1, 1, 0.05)), friction: 0.5)
        let box = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .box(F3(0.1, 0.1, 0.1)), friction: 0.5)
        var model = SteelModel(articulations: [free(platform, at: F3(0, 0, 0.05)), free(box, at: F3(0, 0, 0.2))],
                               worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = true
        model.groundFriction = 0
        var trees = SteelOptions()
        trees.integrator = .semiImplicitEuler
        for options in [SteelOptions.newtonSteel, trees] {
            let gpu = try SteelMetalSolver(model: model, options: options)
            // Both bodies were free when the solver was built, so its rows use the factored layout
            // (Newton friction) or the contact-tree accelerator (Steel friction).
            XCTAssertTrue(options.frictionModel == .steelMetal ? gpu.contactTrees != nil : gpu.factorRows)
            let cpu = SteelCPUSolver(model: model, options: options)
            try gpu.setBodyPrescribed([0], prescribed: true)
            try cpu.setBodyPrescribed([0], prescribed: true)
            var expected = SteelState(model: model)
            expected.qd[0] = 1
            gpu.upload(expected)
            var actual = expected
            for _ in 0..<60 { try cpu.stepChecked(&expected, dt: dt) }
            try gpu.run(steps: 60, dt: dt)
            gpu.download(into: &actual)
            XCTAssertEqual(expected.qd[0], 1, accuracy: 1e-6)
            XCTAssertEqual(actual.qd[0], 1, accuracy: 1e-6)
            // Friction (0.5 g) brings the box up to the platform's speed within 0.2 s.
            XCTAssertEqual(expected.qd[6], 1, accuracy: 0.02)
            XCTAssertEqual(actual.qd[6], expected.qd[6], accuracy: 0.02)
            XCTAssertEqual(actual.q[7], expected.q[7], accuracy: 0.005)
        }
    }

    func testCPUMatchingUnderSteelFrictionKeepsNoWarmNormals() throws {
        let body = SteelBody(mass: 1, inertia: F3(1, 2, 3), friction: 0.5)
        var model = SteelModel(articulations: [free(body, at: .zero)], worlds: 1, gravity: .zero)
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions()
        XCTAssertEqual(options.frictionModel, .steelMetal)
        options.contactMatching = .latest
        options.contactWarmStart = true
        let cpu = SteelCPUSolver(model: model, options: options, contactStorage: .externalOnly)
        var state = SteelState(model: model)
        var stream = RigidContactStream(capacity: 1)
        stream.append(RigidContactRecord(
            shapeA: 0, shapeB: 1, worldIndex: 0, feature: 0,
            pointA: .zero, thicknessA: 0, pointB: .zero, thicknessB: 0,
            normal: F3(0, 0, -1), friction: 0.5),
            material: RigidContactMaterial(restitution: 0, staticFriction: 0.5))
        for _ in 0..<2 { try cpu.step(&state, contacts: stream, dt: dt) }
        XCTAssertEqual(try cpu.contactMatchReport().current.map(\.previousIndex), [0])
    }

    func testInfiniteLiveDepenetrationSpeedRemovesTheGlobalCap() throws {
        let ball = SteelBody(mass: 1, inertia: F3(repeating: 0.004), shape: .sphere(radius: 0.1))
        var model = SteelModel(articulations: [free(ball, at: F3(0, 0, 0.08))], worlds: 2, gravity: .zero)
        model.groundEnabled = true
        var options = SteelOptions.newtonSteel
        options.maxDepenetrationVelocity = 0.1
        let initial = SteelState(model: model)
        let gpu = try SteelMetalSolver(model: model, options: options)
        let cpu = SteelCPUSolver(model: model, options: options)
        for edit: Float in [.infinity, 0] {
            try gpu.updateBodyMotion([1], SteelBodyMotionUpdate(maxDepenetrationSpeed: edit))
            try cpu.updateBodyMotion([1], SteelBodyMotionUpdate(maxDepenetrationSpeed: edit))
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: dt)
            var actual = initial, expected = initial
            gpu.download(into: &actual)
            try cpu.stepChecked(&expected, dt: dt)
            for state in [expected, actual] {
                // World 0 keeps the global 0.1 m/s cap; world 1 recovers its 2 cm at the bias rate.
                XCTAssertEqual(state.qd[2], 0.1, accuracy: 1e-4, "edit \(edit)")
                XCTAssertGreaterThan(state.qd[8], 0.15, "edit \(edit)")
            }
        }
    }
}
