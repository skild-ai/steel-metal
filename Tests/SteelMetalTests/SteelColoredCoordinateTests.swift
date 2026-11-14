import XCTest
import simd
import SteelCore
@testable import SteelMetal

final class SteelColoredCoordinateTests: XCTestCase {
    // One contact unit fixes sweep order, so an offset anisotropic body
    // isolates rounding introduced by converting through COM coordinates.
    func testRotatedOffsetBodyUsesSerialResponseCoordinates() throws {
        let moving = SteelArticulation(bodies: [SteelBody(mass: 0.7,
            inertia: F3(0.03, 0.05, 0.07), com: F3(0.07, -0.03, 0.05))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0,
                parentAnchor: Transform(position: F3(0, 0, 0.1),
                    rotation: Quat(angle: 0.55, axis: normalize(F3(1, 2, 3)))))])
        let fixed = SteelArticulation(bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .fixed, parent: -1, child: 0)])
        var model = SteelModel(articulations: [moving, fixed], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var contacts = RigidContactStream(capacity: 1)
        contacts.append(RigidContactRecord(shapeA: 0, shapeB: 1, worldIndex: 0,
            pointA: F3(0.04, -0.02, -0.1), thicknessA: 0,
            pointB: F3(0.04, -0.02, 0), thicknessB: 0,
            normal: F3(0, 0, -1), friction: 0.6),
            material: RigidContactMaterial(restitution: 0))
        var options = SteelOptions()
        options.iterations = 4
        options.angularDamping = 0
        options.contactRegularization = 0
        options.patchWrenchContacts = false
        let serial = try SteelMetalSolver(model: model, options: options, solveMode: .serial)
        let colored = try SteelMetalSolver(model: model, options: options, solveMode: .colored)
        var initial = SteelState(model: model)
        initial.qd = [0.3, -0.4, -1, 0.6, 0.2, -0.1]
        serial.upload(initial)
        colored.upload(initial)
        for step in 0..<3 {
            try serial.run(steps: 1, dt: 0.004, contacts: contacts)
            try colored.run(steps: 1, dt: 0.004, contacts: contacts)
            var a = initial, b = initial
            serial.download(into: &a)
            colored.download(into: &b)
            for d in a.qd.indices {
                XCTAssertEqual(a.qd[d].bitPattern, b.qd[d].bitPattern,
                    "response coordinates differ at step \(step), DOF \(d)")
            }
        }
    }
}
