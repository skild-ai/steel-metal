// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SteelCollision
import SteelCore
import XCTest
import simd
@testable import SteelMetal

/// GPU time of mesh-vs-convex detection: a pile of boxes, hulls, a peg, a bolt and a ball resting
/// on a tessellated mesh plate. Opt in with STEEL_MESH_BENCH=1; prints medians in milliseconds.
final class MeshNarrowPhaseBenchmarkTests: XCTestCase {
    /// A box mesh of half extents `h`, every face an n x n grid of quads, wound outward.
    static func gridBox(_ h: F3, n: Int) throws -> MeshSDF {
        var vertices: [F3] = [], index: [SIMD3<Int32>: Int] = [:], triangles: [(Int, Int, Int)] = []
        func vertex(_ p: F3) -> Int {
            let key = SIMD3<Int32>((p * 1e6).rounded(.toNearestOrEven))
            if let i = index[key] { return i }
            index[key] = vertices.count
            vertices.append(p)
            return vertices.count - 1
        }
        let axes: [(F3, F3, F3)] = [
            (F3(1, 0, 0), F3(0, 1, 0), F3(0, 0, 1)), (F3(0, 1, 0), F3(1, 0, 0), F3(0, 0, -1)),
            (F3(0, 1, 0), F3(0, 0, 1), F3(1, 0, 0)), (F3(0, 0, 1), F3(0, 1, 0), F3(-1, 0, 0)),
            (F3(0, 0, 1), F3(1, 0, 0), F3(0, 1, 0)), (F3(1, 0, 0), F3(0, 0, 1), F3(0, -1, 0)),
        ]
        for (u, v, normal) in axes {
            func point(_ i: Int, _ j: Int) -> F3 {
                let s = 2 * Float(i) / Float(n) - 1, t = 2 * Float(j) / Float(n) - 1
                return h * (normal + s * u + t * v)
            }
            for i in 0..<n {
                for j in 0..<n {
                    let a = vertex(point(i, j)), b = vertex(point(i + 1, j))
                    let c = vertex(point(i + 1, j + 1)), d = vertex(point(i, j + 1))
                    triangles += [(a, b, c), (a, c, d)]
                }
            }
        }
        return try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: triangles), resolution: 64)
    }

    static func prism(sides: Int, radius: Float, halfHeight: Float) -> [F3] {
        (0..<sides).flatMap { i -> [F3] in
            let a = (Float(i) + 0.25) / Float(sides) * 2 * .pi
            return [F3(radius * cos(a), radius * sin(a), -halfHeight), F3(radius * cos(a), radius * sin(a), halfHeight)]
        }
    }

    /// The pile on a plate whose top face is z = 0.02; `mesh` false makes the plate an analytic box.
    static func scene(mesh: Bool, plate: MeshSDF) -> PhysicsScene {
        var scene = PhysicsScene(name: "mesh bench")
        scene.settings.gravity = 0
        scene.settings.collisionMargin = 0.004
        if mesh {
            let body = scene.addBody(size: plate.size, density: 0, friction: 0.5, position: .zero, collisionEnabled: false)
            scene.colliders.append(SceneCollider(body: body, meshSDF: plate, friction: 0.5))
        } else {
            scene.addBody(size: F3(0.4, 0.4, 0.04), density: 0, friction: 0.5, position: .zero)
        }
        let top: Float = 0.02 - 0.001
        for i in 0..<3 {
            for j in 0..<3 {
                let x = -0.15 + 0.1 * Float(i), y = -0.15 + 0.1 * Float(j)
                let turn = Quat(angle: 0.3 * Float(i + j), axis: F3(0, 0, 1))
                scene.addBody(size: F3(0.05, 0.04, 0.03), density: 500, friction: 0.5, position: F3(x, y, top + 0.015),
                              rotation: turn)
                let hull = scene.addBody(size: F3(repeating: 0.05), density: 500, friction: 0.5,
                                         position: F3(x + 0.05, y + 0.05, top + 0.02), rotation: turn, collisionEnabled: false)
                scene.addConvexCollider(body: hull, vertices: prism(sides: 8, radius: 0.02, halfHeight: 0.02))
            }
        }
        // A peg lying down, a bolt standing and a ball.
        scene.addBody(size: F3(0.08, 0.01, 0.01), density: 500, friction: 0.5, position: F3(0.17, -0.17, top + 0.01),
                      rotation: Quat(angle: .pi / 2, axis: F3(0, 1, 0)), shape: .capsule)
        scene.addBody(size: F3(0.012, 0.03, 0), density: 500, friction: 0.5, position: F3(0.17, 0.17, top + 0.03),
                      shape: .cylinder)
        scene.addBody(size: F3(repeating: 0.04), density: 500, friction: 0.5, position: F3(-0.17, 0.17, top + 0.02),
                      shape: .sphere)
        return scene
    }

    static func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] * 1000 }

    func serialDetection(_ scene: PhysicsScene, device: MTLDevice) throws -> (ms: Double, contacts: Int) {
        let producer = try RigidContactGPUProducer(scene: scene, device: device, maxPairsPerBody: 32)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        var contacts = 0
        for _ in 0..<3 { contacts = try producer.detectRigidContacts(capacity: 4096).count }
        var times: [Double] = []
        for _ in 0..<20 {
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            _ = try producer.encodeRigidContacts(into: command)
            command.commit()
            command.waitUntilCompleted()
            times.append(command.gpuEndTime - command.gpuStartTime)
        }
        return (Self.median(times), contacts)
    }

    func coloredMeshStage(_ scene: PhysicsScene, device: MTLDevice) throws -> (ms: Double, all: Double) {
        var input = ColoredSceneInput(name: "mesh bench")
        input.gravity = .zero
        let hulls = try scene.collisionHulls { vertices, planes, starts, corners in
            _ = input.addHull(vertices: vertices, facePlanes: planes, faceStart: starts, faceVertices: corners)
        }
        func pose(_ t: Transform) -> ColoredSceneInput.Pose {
            .init(position: SIMD3<Double>(t.position), rotation: SIMD4<Double>(SIMD4<Float>(t.rotation.imag, t.rotation.real)))
        }
        for (index, collider) in scene.colliders.enumerated() {
            let sceneBody = scene.bodies[collider.body], dynamic = sceneBody.isDynamic
            let body = dynamic ? input.bodies.count : -1
            if dynamic {
                input.bodies.append(.init(mass: 1, inertia: [1e-3, 0, 0, 0, 1e-3, 0, 0, 0, 1e-3], centreOfMass: .zero,
                                          pose: pose(Transform(position: sceneBody.position, rotation: sceneBody.rotation))))
            }
            let world = Transform(position: sceneBody.position, rotation: sceneBody.rotation)
            let size = SIMD3<Double>(collider.size)
            var shape: ColoredSceneInput.Shape
            if let field = collider.meshSDF {
                let t = dynamic ? collider.sourceLocalPose : world * collider.sourceLocalPose
                shape = input.meshSDF(body: body, pose: pose(t), field: field, friction: 0.5)
            } else {
                let local = Transform(position: hulls.localPositions[index], rotation: collider.localRotation)
                let p = pose(dynamic ? local : world * local)
                if hulls.indices[index] != UInt32.max {
                    shape = .init(body: body, pose: p, geometry: .convexHull, friction: 0.5)
                    shape.hull = Int(hulls.indices[index])
                } else {
                    switch collider.shape {
                    case .box: shape = input.box(body: body, pose: p, halfExtents: size / 2, friction: 0.5)
                    case .sphere: shape = input.sphere(body: body, pose: p, radius: size.x / 2, friction: 0.5)
                    case .capsule: shape = input.capsule(body: body, pose: p, radius: size.y, halfHeight: size.x / 2, friction: 0.5)
                    default: shape = input.curved(body: body, pose: p, kind: collider.shape, size: size, friction: 0.5)
                    }
                }
            }
            shape.gap = 0.002
            shape.group = 1
            input.shapes.append(shape)
        }
        let solver = try ColoredSolver(scene: try ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
        solver.detectsContactsEverySubstep = true
        var mesh: [Double] = [], all: [Double] = []
        for frame in 0..<23 {
            let seconds = try solver.stepProfiled()
            if frame >= 3 {
                mesh.append(seconds[.meshSDFContacts] ?? 0)
                all.append(seconds.values.reduce(0, +))
            }
        }
        return (Self.median(mesh), Self.median(all))
    }

    func testMeshNarrowPhaseCost() throws {
        guard ProcessInfo.processInfo.environment["STEEL_MESH_BENCH"] == "1" else {
            throw XCTSkip("benchmark: set STEEL_MESH_BENCH=1")
        }
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let plate = try Self.gridBox(F3(0.2, 0.2, 0.02), n: 16)
        let meshScene = Self.scene(mesh: true, plate: plate), boxScene = Self.scene(mesh: false, plate: plate)
        let serialMesh = try serialDetection(meshScene, device: device)
        let serialBox = try serialDetection(boxScene, device: device)
        let colored = try coloredMeshStage(meshScene, device: device)
        print(String(format: "MESHBENCH triangles %d serial detection %.3f ms (%d contacts), analytic plate %.3f ms (%d contacts); colored mesh stage %.3f ms of %.3f ms per step",
                     plate.triangles.count, serialMesh.ms, serialMesh.contacts, serialBox.ms, serialBox.contacts,
                     colored.ms, colored.all))
    }
}
