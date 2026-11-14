import XCTest
import Metal
import simd
import SteelCore
@testable import SteelCollision

final class SmokeTests: XCTestCase {
    func testBoxOnGround() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal") }
        var scene = PhysicsScene(name: "smoke")
        _ = scene.addBody(size: F3(4, 4, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(0, 0, 0.099))
        let gpu = try RigidContactGPUProducer(scene: scene)
        let cpu = try RigidContactCPUProducer(scene: scene)
        let g = try gpu.detectRigidContacts(capacity: 64)
        let poses = BodyPoseStream(records: [BodyPoseRecord(body: 1, position: F3(0, 0, 0.099), rotation: Quat(real: 1, imag: .zero))])
        let c = try cpu.detect(poses: poses, capacity: 64)
        print("gpu", g.count, g.records.prefix(g.count).map { ($0.pointA, $0.pointB, $0.normal) })
        print("cpu", c.count, c.records.prefix(c.count).map { ($0.pointA, $0.pointB, $0.normal) })
        XCTAssertEqual(g.count, 4)
        XCTAssertEqual(c.count, 4)
    }
}
