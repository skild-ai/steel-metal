import Foundation
import simd
import SteelAssets
import SteelControl
import SteelScene
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// URDF and MJCF content through the loaders `steel-viewer urdf|mjcf` use, and a description
/// scripted by hand.
final class ImportedContentTests: XCTestCase {
    static let assetFixtures = Fixtures.repository.appendingPathComponent("Tests/SteelAssetsTests/Fixtures")
    static let arm = Fixtures.repository.appendingPathComponent("Viewer/Examples/ArmPushBox/arm.urdf")

    func testURDFLoaderReplicatesWorldsAndDrawsVisuals() throws {
        var request = ContentLoadRequest(url: Self.assetFixtures.appendingPathComponent("two_link_arm.urdf"))
        request.worlds = 3
        let content = try XCTUnwrap(ContentLoaders.entry("urdf")).loader(request)
        XCTAssertEqual(content.worlds, 3)
        XCTAssertNotNil(content.contacts)
        XCTAssertTrue(content.visuals.showsGround)
        // Two links have visuals (box, cylinder); the forearm is drawn by its capsule collider.
        let capsules = content.visuals.shapes.filter {
            if case .capsule = $0.geometry { return true } else { return false }
        }
        XCTAssertEqual(capsules.count, 1)
        XCTAssertTrue(content.notes.contains { $0.contains("ignored") && $0.contains("transmission") })
        let session = try SimulationSession(content: content, backend: .metal)
        try session.step(frames: 10)
        XCTAssertTrue(session.state.q.allSatisfy(\.isFinite))
    }

    func testMJCFLoaderDrawsMeshFeet() throws {
        let request = ContentLoadRequest(url: Self.assetFixtures.appendingPathComponent("hopper.xml"))
        let content = try XCTUnwrap(ContentLoaders.entry("mjcf")).loader(request)
        let meshes = content.visuals.shapes.filter { if case .mesh = $0.geometry { return true } else { return false } }
        XCTAssertEqual(meshes.count, 2)
        let session = try SimulationSession(content: content, backend: .cpu)
        try session.step(frames: 20)
        XCTAssertTrue(session.state.q.allSatisfy(\.isFinite))
    }

    /// The arm-push-box example in a few lines: a keyframed sweep moves the box sideways.
    func testScriptedArmPushesTheBox() throws {
        var asset = try URDFImporter().load(Self.arm)
        let box = asset.scene.bodies.count
        asset.scene.bodies.append(.box(name: "box", mass: 0.5, halfExtents: SIMD3(repeating: 0.07)))
        asset.scene.joints.append(.free("box", child: box, pose: .translation(0.45, -0.3, 0.07)))
        asset.scene.shapes.append(.init(name: "box", body: box, geometry: .box(halfExtents: SIMD3(repeating: 0.07))))
        let content = try SimulationContent.asset(asset, name: "arm-push-box") { compiled in
            try KeyframeController(
                dofs: ["yaw", "shoulder", "elbow"].compactMap { compiled.dof(ofJoint: $0) },
                keyframes: [
                    JointKeyframe(time: 0.0, positions: [0.0, 0.0, 0.0]),
                    JointKeyframe(time: 1.0, positions: [0.3, 0.6, 1.2]),
                    JointKeyframe(time: 2.0, positions: [0.3, 1.0, 1.5]),
                    JointKeyframe(time: 4.0, positions: [-1.0, 1.0, 1.5]),
                    JointKeyframe(time: 5.0, positions: [-1.0, 0.3, 0.6]),
                ])
        }
        let session = try SimulationSession(content: content, backend: .metal)
        let boxBody = try XCTUnwrap(content.model.bodyCount > 0 ? Optional(content.model.bodyCount - 1) : nil)
        let start = session.bodyPoses()[boxBody].position
        try session.step(frames: 300)
        let end = session.bodyPoses()[boxBody].position
        XCTAssertTrue(session.state.q.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(
            simd_length(SIMD2(end.x - start.x, end.y - start.y)), 0.05, "the paddle moved the box (\(start) -> \(end))")
    }
}
