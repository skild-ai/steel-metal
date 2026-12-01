// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import SteelCore
import SteelScene
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// Imported scenes mapped to visuals and to the renderer's pose scene.
final class VisualMappingTests: XCTestCase {
    /// box_turn's box: thin label plates as visuals, and the box itself a collision shape marked
    /// visible. Both must be drawn (drawing only the plates made the box look see-through), while
    /// a shape the importer hid under visuals stays hidden.
    func testVisibleShapesOfBodiesWithVisualsAreDrawn() throws {
        var d = SceneDescription(name: "labelled box")
        d.bodies = [
            .box(name: "box", mass: 1, halfExtents: SIMD3(repeating: 0.1)),
            .box(name: "hidden", mass: 1, halfExtents: SIMD3(repeating: 0.1)),
        ]
        d.joints = [
            .free("box", child: 0, pose: .translation(0, 0, 0.5)),
            .free("hidden", child: 1, pose: .translation(1, 0, 0.5)),
        ]
        d.shapes = [
            .ground(), .init(body: 0, geometry: .box(halfExtents: SIMD3(0.09, 0.075, 0.12))),
            .init(body: 1, geometry: .sphere(radius: 0.1)),
        ]
        d.visuals = [
            .init(
                body: 0, pose: .translation(0, 0, 0.12), geometry: .shape(.box(halfExtents: SIMD3(0.03, 0.07, 0.0003)))),
            .init(body: 1, geometry: .shape(.box(halfExtents: SIMD3(repeating: 0.1)))),
        ]
        d.shapes[2].visible = false
        let compiled = try SceneCompiler.compile(d, options: SceneCompileOptions(lenient: true))
        let visuals = VisualScene(description: d, compiled: compiled)
        let box = compiled.steelBodyOfSceneBody[0], hidden = compiled.steelBodyOfSceneBody[1]
        func boxes(on body: Int) -> [SIMD3<Float>] {
            visuals.shapes.compactMap { shape in
                guard shape.attachment == .body(body), case .box(let size) = shape.geometry else { return nil }
                return size
            }
        }
        let onBox = boxes(on: box)
        XCTAssertTrue(onBox.contains { simd_distance($0, SIMD3(0.18, 0.15, 0.24)) < 1e-5 }, "the box itself is drawn")
        XCTAssertTrue(onBox.contains { simd_distance($0, SIMD3(0.06, 0.14, 0.0006)) < 1e-5 }, "and its label plate")
        XCTAssertFalse(
            visuals.shapes.contains { shape in
                guard shape.attachment == .body(hidden), case .sphere = shape.geometry else { return false }
                return true
            }, "a shape hidden by its importer stays hidden")

        // Importers hide collision geometry under visuals themselves.
        var imported = d
        imported.shapes[1].visible = true
        imported.hideShapesUnderVisuals()
        XCTAssertFalse(imported.shapes[1].visible)
        XCTAssertTrue(imported.shapes[0].visible, "static shapes are untouched")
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
