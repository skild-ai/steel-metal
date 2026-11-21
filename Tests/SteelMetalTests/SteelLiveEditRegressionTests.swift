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

}
