import Metal
import SteelCore
import SteelDemos
import SteelScene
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




    func testInertiaBoxRecoversABoxsExtents() {
        let (m, a, b, c): (Float, Float, Float, Float) = (2, 0.4, 0.2, 0.1)
        let inertia = SIMD3(m * (b * b + c * c), m * (a * a + c * c), m * (a * a + b * b)) / 12
        guard case .box(let size) = VisualGeometry.inertiaBox(mass: m, inertia: inertia) else { return XCTFail() }
        XCTAssertEqual(size.x, a, accuracy: 1e-5)
        XCTAssertEqual(size.y, b, accuracy: 1e-5)
        XCTAssertEqual(size.z, c, accuracy: 1e-5)
    }


    func testWorldGridIsCentred() {
        let offsets = WorldGrid.offsets(worlds: 4, spacing: 2)
        XCTAssertEqual(offsets, [SIMD3(-1, -1, 0), SIMD3(1, -1, 0), SIMD3(-1, 1, 0), SIMD3(1, 1, 0)])
        XCTAssertEqual(WorldGrid.offsets(worlds: 1, spacing: 5), [.zero])
        XCTAssertEqual(WorldGrid.offsets(worlds: 3, spacing: 1).count, 3)
    }
}
