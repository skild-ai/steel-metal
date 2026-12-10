// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

/// A scene folder's rendering-only content as description visuals: visual meshes (from `scene.bin`
/// or the shared mesh files) and visual hulls, with their colors.
enum NewtonSceneVisuals {
    static func visuals(of scene: SteelScene) throws -> [SceneDescription.Visual] {
        let rendering = scene.rendering
        var out: [SceneDescription.Visual] = []
        for (index, visual) in rendering.document.visuals.enumerated() {
            let pose = ScenePose(
                position: visual.xf.position,
                rotation: simd_quatd(
                    ix: visual.xf.rotation.x, iy: visual.xf.rotation.y,
                    iz: visual.xf.rotation.z, r: visual.xf.rotation.w))
            let geometry: SceneDescription.Visual.Geometry
            if let mesh = try rendering.mesh(ofVisual: index) {
                let count = mesh.positions.count / 3
                guard mesh.positions.count % 3 == 0, mesh.indices.count % 3 == 0,
                    mesh.indices.allSatisfy({ Int($0) < count })
                else {
                    throw SteelSceneError(
                        .invalidValue, file: "scene.json", field: "visuals[\(index)].mesh",
                        "positions or indices are not whole vertices and triangles in range")
                }
                geometry = .mesh(
                    TriangleMesh(
                        positions: (0..<count).map {
                            SIMD3(mesh.positions[3 * $0], mesh.positions[3 * $0 + 1], mesh.positions[3 * $0 + 2])
                        },
                        triangles: stride(from: 0, to: mesh.indices.count, by: 3).map {
                            SIMD3(mesh.indices[$0], mesh.indices[$0 + 1], mesh.indices[$0 + 2])
                        },
                        flatShaded: mesh.crease))
            } else if let hull = try rendering.hull(ofVisual: index) {
                geometry = .shape(
                    .convexHull(
                        ConvexHull(
                            vertices: hull.vertices, facePlanes: hull.facePlanes,
                            faceStart: hull.faceStart, faceVertices: hull.faceVertices)))
            } else {
                continue
            }
            out.append(
                SceneDescription.Visual(
                    name: visual.label ?? "visual\(index)", body: visual.body >= 0 ? visual.body : nil, pose: pose,
                    geometry: geometry, color: visual.color.simd, object: visual.object))
        }
        return out
    }
}
