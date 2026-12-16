// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import Scene
import simd

struct SceneEntity: Identifiable {
    enum Kind: String, Codable { case table, robot, object }

    var id = UUID()
    let kind: Kind
    let name: String
    var halfFootprint: SIMD2<Double>
    var model: SceneDescription
    var position: SIMD3<Double>
    var support: UUID?
    var rotationDegrees = SIMD3<Double>.zero
    var importReport: AssetImportReport?
    var fixedBase: Bool?
    var boxSize: SIMD3<Double>?
    var catalogSource: URL?

    var rotation: simd_quatd {
        let angles = rotationDegrees * (.pi / 180)
        return simd_quatd(angle: angles.z, axis: SIMD3(0, 0, 1))
            * simd_quatd(angle: angles.y, axis: SIMD3(0, 1, 0))
            * simd_quatd(angle: angles.x, axis: SIMD3(1, 0, 0))
    }

    var boxHalfBounds: SIMD3<Double>? {
        guard let half = boxSize.map({ $0 / 2 }) else { return nil }
        return abs(rotation.act(SIMD3(half.x, 0, 0))) + abs(rotation.act(SIMD3(0, half.y, 0)))
            + abs(rotation.act(SIMD3(0, 0, half.z)))
    }

    var placement: ScenePose {
        var origin = position
        if let size = boxSize, let bounds = boxHalfBounds {
            // Keep the placement origin at the bottom of the oriented box.
            origin += SIMD3(0, 0, bounds.z) - rotation.act(SIMD3(0, 0, size.z / 2))
        }
        return ScenePose(position: origin, rotation: rotation)
    }
}

extension SceneDescription {
    static let topThickness = 0.024
    static let legHalfWidth = 0.014
    static let legCenters = [-0.34, 0.34].flatMap { x in [-0.22, 0.22].map { SIMD2(x, $0) } }

    static var worktable: Self {
        var scene = Self(name: "Worktable")
        let top = SIMD3(EditorScene.halfWidth, EditorScene.halfDepth, topThickness / 2)
        scene.bodies.append(.box(name: "Worktable", mass: 10, halfExtents: top))
        scene.joints.append(
            .fixed(
                "Worktable mount", parent: nil, child: 0, parentFrame: .translation(0, 0, EditorScene.tableHeight))
        )
        func addBox(_ name: String, _ center: SIMD3<Double>, _ half: SIMD3<Double>, _ color: SIMD3<Double>) {
            var shape = SceneDescription.Shape(
                name: name, body: 0, pose: .init(position: center),
                geometry: .box(halfExtents: half))
            shape.color = color
            scene.shapes.append(shape)
        }
        addBox("Tabletop", SIMD3(0, 0, -top.z), top, SIMD3(0.65, 0.45, 0.29))
        for center in legCenters {
            addBox(
                "Leg", SIMD3(center.x, center.y, -0.162), SIMD3(legHalfWidth, legHalfWidth, 0.138),
                SIMD3(0.30, 0.32, 0.35))
        }
        return scene
    }

    static func editorBox(half: SIMD3<Double>) -> Self {
        var scene = Self(name: "Cube")
        scene.bodies.append(.box(name: "Cube", mass: 0.02, halfExtents: half))
        scene.joints.append(.free("Cube root", child: 0, pose: .translation(0, 0, half.z)))
        var shape = SceneDescription.Shape(name: "Cube", body: 0, geometry: .box(halfExtents: half))
        shape.color = SIMD3(0.95, 0.18, 0.08)
        scene.shapes.append(shape)
        return scene
    }
}
