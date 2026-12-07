// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import XCTest
import simd
import Utils
import Geometry
import Scene
@testable import Collision

final class MeshContactOwnershipTests: XCTestCase {
    private func boxMesh(_ h: F3) -> SurfaceMesh {
        let corners = (0..<8).map { i in F3(i & 1 == 0 ? -h.x : h.x, i & 2 == 0 ? -h.y : h.y, i & 4 == 0 ? -h.z : h.z) }
        let quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        return SurfaceMesh(vertices: corners, normals: [],
                           triangles: quads.flatMap { [($0.0, $0.1, $0.2), ($0.0, $0.2, $0.3)] })
    }

    /// An endpoint winner belongs to the edge that owns that corner. Rest a cube on the owning edge of a
    /// corner p, tilted so its other end r is lower: the owner's winner is r, while an edge that owns no
    /// corner still finds p as its deepest point. p must not be reported.
    func testAnEdgeOwningNoCornerDoesNotEmitASharedCorner() throws {
        try CollisionTestSupport.requireMetal()
        let half: Float = 0.02
        let slab = try MeshSDF(mesh: boxMesh(F3(0.1, 0.1, 0.01)), resolution: 64, padding: 0.004)
        let cube = try MeshSDF(mesh: boxMesh(F3(repeating: half)), resolution: 32, padding: 0.004)
        let edges = cube.contactEdges
        let orphan = try XCTUnwrap(edges.first { $0.owned == 0 }, "a box has more edges than corners")
        let p = orphan.v0
        let owner = try XCTUnwrap(edges.first { ($0.v0 == p && $0.owned & 1 != 0) || ($0.v1 == p && $0.owned & 2 != 0) })
        let r = owner.v0 == p ? owner.v1 : owner.v0
        // Edge-down pose on p-r: the edge along +x, the bisector of its two faces pointing down.
        let along = simd_normalize(r - p)
        var down = F3(0, 0, 0)
        for axis in 0..<3 where abs(along[axis]) < 0.5 { down[axis] = p[axis] > 0 ? 1 : -1 }
        down = simd_normalize(down)
        let third = simd_cross(along, down)
        let source = simd_float3x3(columns: (along, third, down))
        let target = simd_float3x3(columns: (F3(1, 0, 0), F3(0, 1, 0), F3(0, 0, -1)))
        let pose = Quat(target * source.transpose)
        // Tilt about y so r (on +x) sits 0.3 mm below p.
        let tilt = Quat(angle: asin(0.0003 / (2 * half)), axis: F3(0, 1, 0))
        let rotation = (tilt * pose).normalized
        let lowR = rotation.act(r), lowP = rotation.act(p)
        // r 1 mm into the slab's top face (z = 0).
        let position = F3(0, 0, -0.001 - lowR.z)
        var scene = PhysicsScene(name: "edge resting on a face")
        scene.settings.collisionMargin = 0.0005
        let s = scene.addBody(size: slab.size, density: 0, friction: 0, position: F3(0, 0, -0.01), collisionEnabled: false)
        let c = scene.addBody(size: cube.size, density: 1, friction: 0, position: position, rotation: rotation,
                              collisionEnabled: false)
        scene.colliders.append(.init(body: s, meshSDF: slab, friction: 0))
        scene.colliders.append(.init(body: c, meshSDF: cube, friction: 0))
        let contacts = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
        func near(_ point: F3) -> Int {
            contacts.filter { min(simd_distance($0.pointA, point), simd_distance($0.pointB, point)) < 1e-4 }.count
        }
        XCTAssertLessThan(position.z + lowP.z, 0, "p is in contact too")
        XCTAssertEqual(near(position + lowR), 1, "the owner reports its deeper end")
        XCTAssertEqual(near(position + lowP), 0, "no edge that owns p finds it deepest")
    }

    /// A face lying flat keeps its corners when it is tilted by a few microradians and the shapes
    /// have no surface margin: an owned endpoint ties its edge's winner within a floor that does
    /// not depend on the margins.
    func testANearlyFlatFaceKeepsItsCornersWithoutMargins() throws {
        try CollisionTestSupport.requireMetal()
        let half: Float = 0.02
        let slab = try MeshSDF(mesh: boxMesh(F3(0.1, 0.1, 0.01)), resolution: 64, padding: 0.004)
        let cube = try MeshSDF(mesh: boxMesh(F3(repeating: half)), resolution: 32, padding: 0.004)
        // 2 µrad about an axis along no edge, so no bottom edge is level.
        let rotation = Quat(angle: 2e-6, axis: simd_normalize(F3(1, 2, 0)))
        let bottom = (0..<4).map { i in rotation.act(F3(i & 1 == 0 ? -half : half, i & 2 == 0 ? -half : half, -half)) }
        // The lowest corner 1 mm into the slab's top face (z = 0).
        let position = F3(0, 0, -0.001 - bottom.map(\.z).min()!)
        var scene = PhysicsScene(name: "face resting on a face")
        scene.settings.collisionMargin = 0.0005
        let s = scene.addBody(size: slab.size, density: 0, friction: 0, position: F3(0, 0, -0.01), collisionEnabled: false)
        let c = scene.addBody(size: cube.size, density: 1, friction: 0, position: position, rotation: rotation,
                              collisionEnabled: false)
        scene.colliders.append(.init(body: s, meshSDF: slab, friction: 0))
        scene.colliders.append(.init(body: c, meshSDF: cube, friction: 0))
        for (name, stream) in [("GPU", try CollisionTestSupport.gpuContacts(scene)),
                               ("CPU", try CollisionTestSupport.cpuContacts(scene))] {
            let contacts = CollisionTestSupport.world(stream, scene: scene)
            for corner in bottom {
                let reported = contacts.filter {
                    min(simd_distance($0.pointA, position + corner), simd_distance($0.pointB, position + corner)) < 1e-4
                }
                XCTAssertEqual(reported.count, 1, "\(name): corner \(corner)")
            }
        }
    }
}
