import Metal
import SteelCore
import SteelDemos
import SteelScene
import SteelSceneIO
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// Demo scenes and scene folders mapped to visuals and to the renderer's pose scene.
final class VisualMappingTests: XCTestCase {
    func testPyramidDrawsEveryCubeAndReplacesTheGroundSlab() throws {
        let content = try SimulationContent.demo(named: "pyramid", configuration: Fixtures.configuration())
        let visuals = content.visuals
        XCTAssertEqual(visuals.bodiesPerWorld, 36)
        XCTAssertEqual(visuals.shapes.count, 36, "one cube per body; the ground slab is the renderer's plane")
        XCTAssertTrue((0..<36).allSatisfy { visuals.shapeCount(attachedTo: $0) == 1 })
        XCTAssertTrue(visuals.showsGround)
        XCTAssertNil(visuals.camera, "pyramid authors no camera: the view is fitted to its bounds")
        let arm = try SimulationContent.demo(named: "armsweep", configuration: Fixtures.configuration())
        XCTAssertEqual(arm.visuals.camera, VisualCamera(target: SIMD3(0, 0, 0.6), distance: 5.5))
    }

    func testDemoCollidersMapToShapes() throws {
        let scene = Demos.robotDrop()
        let content = try SimulationContent.demo(named: "robotdrop", configuration: Fixtures.configuration())
        let rendered = scene.colliders.filter { $0.isRendered && !VisualScene.isGroundSlab(scene.bodies[$0.body]) }
        XCTAssertEqual(content.visuals.shapes.count, rendered.count)
        let staticShapes = content.visuals.shapes.filter { $0.attachment == .world }.count
        let staticColliders = rendered.filter { !scene.bodies[$0.body].isDynamic }.count
        XCTAssertEqual(staticShapes, staticColliders)
    }

    func testSceneFolderShapesFallBackToCollisionGeometry() throws {
        // floating_base: a ground plane, a box hull torso and two capsule legs; no visuals.
        let content = try SimulationContent.sceneFolder(at: Fixtures.golden("floating_base"))
        let visuals = content.visuals
        XCTAssertTrue(visuals.showsGround)
        XCTAssertEqual(visuals.shapes.count, 3)
        let capsules = visuals.shapes.filter { if case .capsule = $0.geometry { return true } else { return false } }
        XCTAssertEqual(capsules.count, 2)
        for capsule in capsules {
            guard case .capsule(let length, let radius) = capsule.geometry else { continue }
            XCTAssertEqual(length, 0.16, accuracy: 1e-6)
            XCTAssertEqual(radius, 0.025, accuracy: 1e-6)
        }
        let meshes = visuals.shapes.filter { if case .mesh = $0.geometry { return true } else { return false } }
        XCTAssertEqual(meshes.count, 1, "the torso box is drawn as its hull")
    }

    func testBodiesWithoutGeometryGetInertiaBoxes() throws {
        let content = try SimulationContent.sceneFolder(at: Fixtures.golden("chain_limits_drive"))
        XCTAssertEqual(content.visuals.shapes.count, content.visuals.bodiesPerWorld)
        XCTAssertFalse(content.visuals.showsGround)
        for shape in content.visuals.shapes {
            guard case .box(let size) = shape.geometry else { return XCTFail("expected an inertia box") }
            XCTAssertTrue(size.x > 0 && size.y > 0 && size.z > 0)
        }
    }

    func testSceneVisualsAndCamera() throws {
        // synthetic_driven: mesh visuals on both bodies and a world hull, a camera in info.
        let content = try SimulationContent.sceneFolder(at: Fixtures.sceneIO("synthetic_driven"))
        let visuals = content.visuals
        XCTAssertEqual(visuals.shapes.count, 3, "two body meshes and the world hull; colliders of drawn bodies are not")
        XCTAssertEqual(visuals.shapes.filter { $0.attachment == .world }.count, 1)
        let camera = try XCTUnwrap(visuals.camera)
        XCTAssertEqual(camera.eye.x, 1, accuracy: 1e-5)
        XCTAssertEqual(camera.eye.y, -2, accuracy: 1e-5)
        XCTAssertEqual(camera.eye.z, 1, accuracy: 1e-5)
    }

    func testInertiaBoxRecoversABoxsExtents() {
        let (m, a, b, c): (Float, Float, Float, Float) = (2, 0.4, 0.2, 0.1)
        let inertia = SIMD3(m * (b * b + c * c), m * (a * a + c * c), m * (a * a + b * b)) / 12
        guard case .box(let size) = VisualGeometry.inertiaBox(mass: m, inertia: inertia) else { return XCTFail() }
        XCTAssertEqual(size.x, a, accuracy: 1e-5)
        XCTAssertEqual(size.y, b, accuracy: 1e-5)
        XCTAssertEqual(size.z, c, accuracy: 1e-5)
    }

    @MainActor
    func testRenderSceneCountsAnchorAndGrid() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let folder = try SimulationContent.sceneFolder(at: Fixtures.sceneIO("synthetic_driven"))
        let session = try SimulationSession(content: folder, backend: .cpu)
        let scene = try RenderScene(device: device, visuals: folder.visuals, worlds: 1, poses: session.bodyPoses())
        XCTAssertEqual(scene.anchorBody, folder.visuals.bodiesPerWorld, "the world hull hangs off an anchor body")
        XCTAssertEqual(scene.scene.meshCount, 3)
        XCTAssertEqual(scene.scene.primitiveCount, 0)
        XCTAssertEqual(scene.scene.bodiesPerWorld, folder.visuals.bodiesPerWorld + 1)

        let demo = try SimulationContent.demo(named: "pyramid", configuration: Fixtures.configuration(worlds: 4))
        let demoSession = try SimulationSession(content: demo, backend: .metal(.serial))
        let grid = try RenderScene(device: device, visuals: demo.visuals, worlds: 4, poses: demoSession.bodyPoses())
        XCTAssertNil(grid.anchorBody)
        XCTAssertEqual(grid.scene.primitiveCount, 36)
        XCTAssertEqual(grid.scene.worldCount, 4)
        XCTAssertEqual(Set(grid.scene.worldOffsets).count, 4, "worlds are laid out apart")
        XCTAssertGreaterThan(grid.camera.distance, demo.visuals.camera?.distance ?? 0)
    }

    func testWorldGridIsCentred() {
        let offsets = WorldGrid.offsets(worlds: 4, spacing: 2)
        XCTAssertEqual(offsets, [SIMD3(-1, -1, 0), SIMD3(1, -1, 0), SIMD3(-1, 1, 0), SIMD3(1, 1, 0)])
        XCTAssertEqual(WorldGrid.offsets(worlds: 1, spacing: 5), [.zero])
        XCTAssertEqual(WorldGrid.offsets(worlds: 3, spacing: 1).count, 3)
    }
}
