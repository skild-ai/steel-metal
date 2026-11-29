import Metal
import XCTest
import simd
import SteelCore
@testable import SteelCollision

final class MeshSDFTests: XCTestCase {
    // Square tube. The hole is in the centre of the original mesh, so a
    // convex conversion would report contact for a peg down the middle.
    private func tube() throws -> MeshSDF {
        let rings: [[F3]] = [-0.02 as Float, 0.02].flatMap { z in
            [0.04 as Float, 0.015].map { r in
                [F3(-r, -r, z), F3(r, -r, z), F3(r, r, z), F3(-r, r, z)]
            }
        }
        var tris: [(Int, Int, Int)] = []
        func quad(_ a: Int, _ b: Int, _ c: Int, _ d: Int) {
            tris.append((a, b, c))
            tris.append((a, c, d))
        }
        for i in 0..<4 {
            let j = (i + 1) % 4
            quad(i, j, j + 8, i + 8)                 // outer wall
            quad(j + 4, i + 4, i + 12, j + 12)      // inner wall
            quad(i + 8, j + 8, j + 12, i + 12)      // top
            quad(j, i, i + 4, j + 4)                // bottom
        }
        return try MeshSDF(mesh: SurfaceMesh(vertices: rings.flatMap { $0 }, normals: [], triangles: tris),
                           resolution: 40, padding: 0.01)
    }

    func testUnusedAndDegenerateVerticesDoNotChangeTheCookedGeometry() throws {
        var vertices: [F3] = [.zero, F3(1, 0, 0), F3(0, 1, 0), F3(0, 0, 1)]
        let triangles = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
        let clean = try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: triangles), resolution: 12)
        vertices += [F3(1000, 0, 0), F3(-1000, 0, 0)]
        let padded = try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: triangles + [(0, 1, 4)]),
                                 resolution: 12)
        XCTAssertEqual(padded.size, clean.size)
        XCTAssertEqual(padded.center, clean.center)
        XCTAssertEqual(padded.voxelSize, clean.voxelSize)
        XCTAssertEqual(padded.vertices, clean.vertices)
        XCTAssertEqual(padded.distances, clean.distances)
        XCTAssertEqual(padded.surface, clean.surface)
        XCTAssertEqual(padded.topology.degenerateTriangles, 1)

        try CollisionTestSupport.requireMetal()
        func contacts(_ field: MeshSDF) throws -> [WorldContact] {
            var scene = PhysicsScene(name: "tetrahedron with unrelated input points")
            let fixed = scene.addBody(size: field.size, density: 0, friction: 0, position: .zero, collisionEnabled: false)
            scene.colliders.append(SceneCollider(body: fixed, meshSDF: field, friction: 0))
            scene.addBody(size: F3(repeating: 0.2), density: 1, friction: 0, position: F3(0.25, 0.25, -0.05),
                          shape: .sphere)
            return CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
        }
        let expected = try XCTUnwrap(contacts(clean).first)
        let actual = try XCTUnwrap(contacts(padded).first)
        XCTAssertEqual(actual.pointA, expected.pointA)
        XCTAssertEqual(actual.pointB, expected.pointB)
        XCTAssertEqual(actual.normal, expected.normal)
        XCTAssertEqual(actual.depth, expected.depth)
    }

    func testPrimitiveShaderLibraryOmitsTheMeshPipeline() throws {
        try CollisionTestSupport.requireMetal()
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let primitives = try CollisionShaderLibrary.shared(device: device, clipWorkspaceVertices: 32)
        XCTAssertNotNil(primitives.pipelines["np_collide_analytic"])
        XCTAssertNotNil(primitives.pipelines["np_collide_convex"])
        XCTAssertNil(primitives.pipelines["np_collide_mesh_sdf"])
    }

    func testThinPlateRetainsInteriorSamplesOnBothFaces() throws {
        let h: Float = 0.0025
        let vertices = [-h, h].flatMap { z in
            [F3(-0.5, -0.5, z), F3(0.5, -0.5, z), F3(0.5, 0.5, z), F3(-0.5, 0.5, z)]
        }
        var faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        for i in 0..<4 {
            let j = (i + 1) % 4
            faces += [(i, j, j + 4), (i, j + 4, i + 4)]
        }
        let field = try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: faces), resolution: 96)
        for z in [-h, h] {
            XCTAssertGreaterThan(field.surface.filter { abs($0.x) < 0.4 && abs($0.y) < 0.4 && $0.z == z }.count, 100)
        }
    }

    func testCoplanarTriangleCastMeasuresInPlaneSeparation() throws {
        try CollisionTestSupport.requireMetal()
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let reference = try meshSDFQueryMetalSource() + """
            kernel void cast(device float* result [[buffer(0)]]) {
                const MeshCastTriangle a = {{float3(0, 0, 0), float3(1, 0, 0), float3(0, 1, 0)}};
                const MeshCastTriangle hit = {{float3(3, 0, 0), float3(4, 0, 0), float3(3, 1, 0)}};
                const MeshCastTriangle miss = {{float3(3, 2, 0), float3(4, 2, 0), float3(3, 3, 0)}};
                result[0] = meshTriangleCast(a, hit, float3(4, 0, 0), float3(1, 0, 0), 1.f, 1.e-6f);
                result[1] = meshTriangleCast(a, miss, float3(4, 0, 0), float3(1, 0, 0), 1.f, 1.e-6f);
            }
            """
        let library = try device.makeLibrary(source: reference, options: nil)
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "cast")))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        let result = try XCTUnwrap(device.makeBuffer(length: 2 * MemoryLayout<Float>.stride, options: .storageModeShared))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(result, offset: 0, index: 0)
        let single = MTLSize(width: 1, height: 1, depth: 1)
        encoder.dispatchThreadgroups(single, threadsPerThreadgroup: single)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        let times = result.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(times[0], 0.5, accuracy: 1e-6)
        XCTAssertEqual(times[1], .greatestFiniteMagnitude)
    }

    func testConvexPointDistanceMatchesInteriorAndExteriorWitnesses() throws {
        let vertices = [-1 as Float, 1].flatMap { z in
            [F3(-1, -1, z), F3(1, -1, z), F3(1, 1, z), F3(-1, 1, z)]
        }
        for shape: ConvexNarrowPhase.Shape in [.convexHull(vertices: vertices), .cylinder(radius: 2, halfHeight: 1),
                                               .cone(radius: 2, halfHeight: 1), .ellipsoid(radii: F3(1, 1, 1))] {
            let distance = try XCTUnwrap(ConvexNarrowPhase.pointDistance(to: shape))
            let exterior = try XCTUnwrap(distance(F3(0, 0, 1.02)))
            XCTAssertEqual(exterior.distance, 0.02, accuracy: 0.0002)
            XCTAssertGreaterThan(exterior.gradient.z, 0.99)
            XCTAssertLessThan(try XCTUnwrap(distance(F3(0, 0, -0.05))).distance, -0.1)
        }
    }

    func testCPUMeshSamplesFindTheMiddleOfAConvexHullFace() throws {
        let hull = [-0.1 as Float, 0.1].flatMap { z in
            [F3(-1, -1, z), F3(1, -1, z), F3(1, 1, z), F3(-1, 1, z)]
        }
        let mesh = try tube()
        var scene = PhysicsScene(name: "small mesh on a large hull")
        let support = scene.addBody(size: F3(2, 2, 0.2), density: 0, friction: 0.5,
                                     position: .zero, collisionEnabled: false)
        let part = scene.addBody(size: mesh.size, density: 1, friction: 0.5,
                                  position: F3(0, 0, 0.118), collisionEnabled: false)
        scene.colliders = [
            SceneCollider(body: support, size: F3(2, 2, 0.2), friction: 0.5, convexHullVertices: hull),
            SceneCollider(body: part, meshSDF: mesh, friction: 0.5)
        ]
        let rows = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene), scene: scene)
        let deepest = try XCTUnwrap(rows.max { $0.depth < $1.depth })
        XCTAssertEqual(deepest.depth, 0.002, accuracy: 0.0001)
        XCTAssertGreaterThan(deepest.normal.z, 0.99)
    }

    func testReplicatedSingleMeshDoesNotAllocateWideManifolds() throws {
        try CollisionTestSupport.requireMetal()
        let field = try tube()
        var scene = PhysicsScene(name: "one mesh per world")
        let mesh = scene.addBody(size: field.size, density: 1, friction: 0.5,
                                 position: F3(0, 0, 0.02), collisionEnabled: false)
        scene.colliders.append(SceneCollider(body: mesh, meshSDF: field, friction: 0.5))
        let binding = try RigidContactBinding(template: scene, bodyOfSolverBody: [mesh], worlds: 3)
        let producer = try binding.makeGPUProducer(maxPairsPerBody: 4)
        let stream = try producer.detectRigidContactsMetal()
        XCTAssertEqual(stream.contactStride, collisionConvexMaxContacts)
        XCTAssertNil(stream.overflow)
    }

    func testGridPreservesConcavityAndGradient() throws {
        let sdf = try tube()
        XCTAssertTrue(sdf.topology.isClosedManifold)
        XCTAssertEqual(try XCTUnwrap(sdf.sample(.zero)).distance, 0.015, accuracy: 1e-5)
        let inside = try XCTUnwrap(sdf.sample(F3(0.020, 0, 0)))
        XCTAssertEqual(inside.distance, -0.005, accuracy: 1e-5)
        XCTAssertEqual(inside.gradient.x, -1, accuracy: 1e-5)
        XCTAssertNil(sdf.sample(F3(1, 0, 0)))
    }

    func testUploadPreservesDistinctVerticesWithinOneWitnessBin() throws {
        let mesh = SurfaceMesh(vertices: [.zero, F3(0.0002, 0, 0), F3(0, 0.04, 0), F3(0, 0, 0.04)],
                               normals: [], triangles: [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])
        let field = try MeshSDF(mesh: mesh, resolution: 32)
        let surface = Set(field.surface)
        for index in field.supportVertexIndices { XCTAssertTrue(surface.contains(field.vertices[index])) }

        var upload = MeshSDFUpload()
        try upload.append(field: field, primitive: nil, size: field.size)
        let header = try XCTUnwrap(upload.colliders.first)
        var features = Set<Int>()
        for index in field.surface.indices {
            let sample = upload.samples[Int(header.sampleRange.x) + index]
            let feature = Int(sample.w.bitPattern)
            XCTAssertTrue(field.surface.indices.contains(feature))
            guard field.surface.indices.contains(feature) else { continue }
            let point = F3(sample.x, sample.y, sample.z)
            XCTAssertEqual(point, field.surface[feature])
            XCTAssertTrue(features.insert(feature).inserted)
            let block = Int(header.sampleBlocks.x) + 2 * (index / Int(header.sampleBlocks.z))
            let lo = upload.samples[block], hi = upload.samples[block + 1]
            for axis in 0..<3 {
                XCTAssertGreaterThanOrEqual(point[axis], lo[axis])
                XCTAssertLessThanOrEqual(point[axis], hi[axis])
            }
        }
    }

    func testFeatureEdgeUploadOmitsCoplanarFaceDiagonalsAndReusesGeometry() throws {
        let sleeve = try tube()
        var upload = MeshSDFUpload()
        try upload.append(field: sleeve, primitive: nil, size: sleeve.size)
        let range = upload.colliders[0].edgeRange
        // Each of the two square walls has four vertical and eight rim edges.
        XCTAssertEqual(range.y, 24)
        for edge in 0..<Int(range.y) {
            let first = Int(range.x) + 2 * edge
            let delta = upload.samples[first + 1] - upload.samples[first]
            XCTAssertEqual((0..<3).filter { abs(delta[$0]) > 1e-6 }.count, 1)
        }
        let count = upload.samples.count
        try upload.append(field: sleeve, primitive: nil, size: sleeve.size)
        XCTAssertEqual(upload.colliders[1].edgeRange, range)
        XCTAssertEqual(upload.samples.count, count)
    }

    func testFeatureEdgeUploadRetainsAShallowCrease() throws {
        let mesh = SurfaceMesh(
            vertices: [F3(-0.01, 0, 0), F3(0.01, 0, 0), F3(0, 0.01, 0), F3(0, -0.01, 0.00005)],
            normals: [], triangles: [(0, 1, 2), (1, 0, 3)])
        let field = try MeshSDF(mesh: mesh, resolution: 24)
        var upload = MeshSDFUpload()
        try upload.append(field: field, primitive: nil, size: field.size)
        // Four boundary edges and the common edge of the two distinct planes.
        XCTAssertEqual(upload.colliders[0].edgeRange.y, 5)
    }

    func testDistinctDistanceGridsUploadOnceAtTheirColliderOffsets() throws {
        let sleeve = try tube()
        let tetrahedron = SurfaceMesh(vertices: [.zero, F3(0.01, 0, 0), F3(0, 0.02, 0), F3(0, 0, 0.03)],
                                      normals: [], triangles: [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])
        let pin = try MeshSDF(mesh: tetrahedron, resolution: 24)
        var upload = MeshSDFUpload()
        for field in [sleeve, pin, sleeve] {
            try upload.append(field: field, primitive: nil, size: field.size)
        }
        XCTAssertEqual(upload.colliders.map { $0.dimensionsOffset.w }, [0, UInt32(sleeve.distances.count), 0])
        var copied = [Float](repeating: .nan, count: upload.distances.count)
        copied.withUnsafeMutableBytes { upload.distances.copy(to: $0) }
        XCTAssertEqual(copied, sleeve.distances + pin.distances)
    }

    func testTriangleHierarchyCoversEveryFaceAndSharesRepeatedFields() throws {
        let field = try tube()
        var upload = MeshSDFUpload()
        for _ in 0..<2 {
            try upload.append(field: field, primitive: nil, size: field.size)
        }
        let range = upload.colliders[0].triangleTree
        XCTAssertEqual(upload.colliders[1].triangleTree, range)
        let buffer = upload.samples
        let end = Int(range.y)
        var node = Int(range.x)
        XCTAssertEqual(Int(buffer[node].w.bitPattern), end)
        var triangles = [[F3]: Int]()
        for face in field.triangles {
            triangles[(0..<3).map { field.vertices[Int(face[$0])] }, default: 0] += 1
        }
        while node < end {
            let lower = buffer[node], upper = buffer[node + 1]
            let skip = Int(lower.w.bitPattern), count = Int(upper.w.bitPattern)
            guard skip <= end, skip > node + 1, count <= 8 else { return XCTFail("Invalid subtree") }
            node += 2
            if count == 0 { continue }
            XCTAssertEqual(node + 3 * count, skip)
            for _ in 0..<count {
                let points = buffer[node..<node + 3].map { F3($0.x, $0.y, $0.z) }
                for point in points {
                    for axis in 0..<3 {
                        XCTAssertGreaterThanOrEqual(point[axis], lower[axis])
                        XCTAssertLessThanOrEqual(point[axis], upper[axis])
                    }
                }
                triangles[points, default: 0] -= 1
                node += 3
            }
        }
        XCTAssertEqual(node, end)
        XCTAssertTrue(triangles.values.allSatisfy { $0 == 0 })
    }

    func testTaperedShaftFindsEdgeMinimaInBothColliderOrders() throws {
        try CollisionTestSupport.requireMetal()
        let sleeve = try tube()
        // The widest ring meets all four walls in the interior of the guide.
        // The two ends have 2 mm clearance from those walls.
        let ends: [(Float, Float)] = [(-0.06, 0.013), (0, 0.0153), (0.06, 0.013)]
        let vertices = ends.flatMap { z, r in
            [F3(-r, -r, z), F3(r, -r, z), F3(r, r, z), F3(-r, r, z)]
        }
        var faces = [(0, 2, 1), (0, 3, 2), (8, 9, 10), (8, 10, 11)]
        for start in [0, 4] {
            for i in 0..<4 {
                let a = start + i, b = start + (i + 1) % 4
                faces += [(a, b, b + 4), (a, b + 4, a + 4)]
            }
        }
        let pin = try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: faces),
                              resolution: 96, padding: 0.002)
        var scene = PhysicsScene(name: "waisted guide contact")
        scene.settings.collisionMargin = 0.0005
        let s = scene.addBody(size: sleeve.size, density: 0, friction: 0, position: .zero, collisionEnabled: false)
        let p = scene.addBody(size: pin.size, density: 1, friction: 0, position: .zero, collisionEnabled: false)
        scene.colliders.append(.init(body: s, meshSDF: sleeve, friction: 0))
        scene.colliders.append(.init(body: p, meshSDF: pin, friction: 0))
        for _ in 0..<2 {
            let contacts = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
            XCTAssertTrue((1...collisionMaxContacts).contains(contacts.count))
            XCTAssertEqual(Set(contacts.map(\.feature)).count, contacts.count)
            for axis in 0..<2 {
                for sign: Float in [-1, 1] {
                    let wall = contacts.filter { sign * $0.normal[axis] > 0.90 }
                    let deepest = try XCTUnwrap(wall.max { $0.depth < $1.depth })
                    XCTAssertGreaterThan(deepest.depth, 0.00010)
                    XCTAssertLessThan(abs(deepest.pointA.z), 0.008)
                }
            }
            scene.colliders.reverse()
        }

        // Move the widest ring to the sleeve lip. Here the signed-distance
        // gradient varies between adjacent voxels. Each interior edge minimum
        // must use the derivative of the cell that supplied its distance.
        scene.bodies[p].position = F3(0.00021, -0.00013, 0.0203)
        scene.bodies[p].rotation = Quat(angle: 0.033, axis: simd_normalize(F3(0.3, -0.1, 1)))
        for _ in 0..<2 {
            let contacts = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
            var checked = 0
            for hit in contacts {
                let feature = UInt32(bitPattern: hit.feature)
                guard feature & (1 << 30) != 0 else { continue }
                let fromB = feature & (1 << 29) != 0
                let target = scene.colliders[Int(fromB ? hit.shapeA : hit.shapeB)]
                let field = try XCTUnwrap(target.meshSDF)
                let body = scene.bodies[target.body]
                let source = fromB ? hit.pointB : hit.pointA
                let local = target.localRotation.inverse.act(body.rotation.inverse.act(source - body.position)
                                                             - target.localPosition)
                let cell = (local - field.origin) / field.voxelSize
                guard simd_abs(cell - cell.rounded(.toNearestOrEven)).min() > 0.002 else { continue }
                let derivative = try XCTUnwrap(field.sample(local)).gradient
                let outward = body.rotation.act(target.localRotation.act(simd_normalize(derivative)))
                XCTAssertGreaterThan(dot(outward, fromB ? hit.normal : -hit.normal), 0.9999)
                checked += 1
            }
            XCTAssertGreaterThan(checked, 0)
            scene.colliders.reverse()
        }
    }

    func testMeshSphereExportAgreesAndLeavesHoleClear() throws {
        try CollisionTestSupport.requireMetal()
        let sdf = try tube()
        func scene(_ x: Float) -> PhysicsScene {
            var scene = PhysicsScene(name: "mesh SDF square socket")
            scene.settings.collisionMargin = 0.001
            let socket = scene.addBody(size: sdf.size, density: 0, friction: 0.5,
                position: .zero, collisionEnabled: false)
            scene.colliders.append(SceneCollider(body: socket, meshSDF: sdf, friction: 0.5))
            scene.addBody(size: F3(repeating: 0.016), density: 1, friction: 0.5,
                position: F3(x, 0, 0), shape: .sphere)
            return scene
        }

        let clear = scene(0)
        XCTAssertEqual(try CollisionTestSupport.cpuContacts(clear).count, 0)
        XCTAssertEqual(try CollisionTestSupport.gpuContacts(clear).count, 0)
        let touching = scene(0.009)
        let cpu = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(touching), scene: touching)
        let gpu = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(touching), scene: touching)
        let deepestCPU = try XCTUnwrap(cpu.max { $0.depth < $1.depth })
        let deepestGPU = try XCTUnwrap(gpu.max { $0.depth < $1.depth })
        XCTAssertEqual(deepestCPU.depth, 0.002, accuracy: 0.0001)
        XCTAssertEqual(deepestCPU.depth, deepestGPU.depth, accuracy: 0.0001)
        XCTAssertLessThan(deepestGPU.normal.x, -0.999)
    }

    func testPlaneKeepsSpreadOfCoplanarMeshSupport() throws {
        try CollisionTestSupport.requireMetal()
        let sdf = try tube()
        var scene = PhysicsScene(name: "mesh SDF planar support")
        scene.settings.collisionMargin = 0.001
        scene.addBody(size: F3(1, 1, 0), density: 0, friction: 0.5, position: .zero)
        scene.colliders[0].isInfinitePlane = true
        let body = scene.addBody(size: sdf.size, density: 1, friction: 0.5,
            position: F3(0, 0, 0.019), collisionEnabled: false)
        scene.colliders.append(SceneCollider(body: body, meshSDF: sdf, friction: 0.5))
        let cpu = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene), scene: scene)
        let gpu = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
        for contacts in [cpu, gpu] {
            XCTAssertEqual(contacts.count, 4)
            XCTAssertEqual(contacts.map { $0.pointB.x }.min() ?? 0, -0.04, accuracy: 1e-6)
            XCTAssertEqual(contacts.map { $0.pointB.x }.max() ?? 0, 0.04, accuracy: 1e-6)
            XCTAssertEqual(contacts.map { $0.depth }.min() ?? 0, 0.001, accuracy: 1e-6)
        }
    }

    func testPlaneSupportIncludesTheMaterialCenterOfASmallFootprint() throws {
        try CollisionTestSupport.requireMetal()
        let foot = [F3(-0.00023, -0.00026, -0.006), F3(0.00031, -0.00025, -0.006),
                    F3(0.00020, 0.00029, -0.006), F3(-0.00025, 0.00024, -0.006)]
        let top = [F3(-0.003, -0.003, 0.006), F3(0.003, -0.003, 0.006),
                   F3(0.003, 0.003, 0.006), F3(-0.003, 0.003, 0.006)]
        var faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        for i in foot.indices {
            let j = (i + 1) % foot.count
            faces += [(i, j, j + 4), (i, j + 4, i + 4)]
        }
        let mesh = try MeshSDF(mesh: SurfaceMesh(vertices: foot + top, normals: [], triangles: faces), resolution: 24)
        var scene = PhysicsScene(name: "Small asymmetric support face")
        scene.settings.collisionMargin = 0.001
        scene.addBody(size: F3(1, 1, 0), density: 0, friction: 0, position: .zero)
        scene.colliders[0].isInfinitePlane = true
        let position = F3(0, 0, 0.0059)
        let body = scene.addBody(size: mesh.size, density: 1, friction: 0, position: position, collisionEnabled: false)
        scene.colliders.append(SceneCollider(body: body, meshSDF: mesh, friction: 0))
        let rows = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
        let center = foot.reduce(F3.zero, +) / Float(foot.count)
        for materialPoint in foot + [center] {
            let nearest = try XCTUnwrap(rows.map { simd_distance($0.pointB, materialPoint + position) }.min())
            XCTAssertLessThan(nearest, 0.0000002)
        }
    }

    func testPlaneKeepsTheRidgeThatBecomesLowestDuringContactResolution() throws {
        try CollisionTestSupport.requireMetal()
        // The original bottom edge and both outer edges bracket a shallow
        // ridge. A three-degree tip makes that intermediate ridge the support.
        let profile: [SIMD2<Float>] = [SIMD2(-0.022, 0.0018), SIMD2(-0.012, 0.00025), .zero,
                                       SIMD2(0.012, 0.00025), SIMD2(0.022, 0.0018),
                                       SIMD2(0.022, 0.010), SIMD2(-0.022, 0.010)]
        let vertices = [-0.004 as Float, 0.004].flatMap { y in profile.map { F3($0.x, y, $0.y - 0.005) } }
        let n = profile.count
        var triangles: [(Int, Int, Int)] = []
        for i in 1..<(n - 1) { triangles += [(0, i, i + 1), (n, n + i + 1, n + i)] }
        for i in 0..<n {
            let j = (i + 1) % n
            triangles += [(i, i + n, j + n), (i, j + n, j)]
        }
        let field = try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: triangles), resolution: 48)
        let height = -field.vertices.map(\.z).min()!
        var scene = PhysicsScene(name: "Shallow support ridge")
        scene.settings.collisionMargin = 0.002
        scene.addBody(size: F3(1, 1, 0), density: 0, friction: 0, position: .zero)
        scene.colliders[0].isInfinitePlane = true
        let body = scene.addBody(size: field.size, density: 1, friction: 0,
                                 position: F3(0, 0, height), collisionEnabled: false)
        scene.colliders.append(SceneCollider(body: body, meshSDF: field, friction: 0))
        let rows = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
        for angle in [-0.05236 as Float, 0.05236] {
            let tip = simd_quatf(angle: angle, axis: F3(0, 1, 0))
            let expected = field.vertices.map { tip.act($0).z + height }.min()!
            let actual = try XCTUnwrap(rows.map { tip.act($0.pointB - F3(0, 0, height)).z + height }.min())
            XCTAssertEqual(actual, expected, accuracy: 2e-7)
        }
    }

    func testTiltedMeshKeepsTheOppositeFloorEdgeWithinTheContactGap() throws {
        try CollisionTestSupport.requireMetal()
        let field = try tube()
        let axis = F3(0, 1, 0)
        let start = simd_quatf(angle: 0.05, axis: axis)
        let tipped = simd_quatf(angle: -0.20, axis: axis)
        let height = -field.vertices.map { start.act($0).z }.min()!
        var scene = PhysicsScene(name: "tipping mesh on a plane")
        scene.settings.collisionMargin = 0.005
        scene.addBody(size: F3(1, 1, 0), density: 0, friction: 0.5, position: .zero)
        scene.colliders[0].isInfinitePlane = true
        let body = scene.addBody(size: field.size, density: 1, friction: 0.5,
                                       position: F3(0, 0, height), collisionEnabled: false)
        scene.bodies[body].rotation = start
        var shape = SceneCollider(body: body, meshSDF: field, friction: 0.5)
        shape.contactGap = 0.005
        scene.colliders.append(shape)
        let rows = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
        let nextHeight = field.vertices.map { height + tipped.act($0).z }.min()!
        XCTAssertLessThan(nextHeight, -0.005)
        // An external load can reverse the tilt after collision detection. The
        // currently separated edge must already have a genuine unilateral row.
        let rotation = tipped * start.inverse
        for sign: Float in [-1, 1] {
            let points = rows.map(\.pointB).filter { sign * $0.y > 0.035 }
            let lowest = try XCTUnwrap(points.map { height + rotation.act($0 - F3(0, 0, height)).z }.min())
            XCTAssertEqual(lowest, nextHeight, accuracy: 0.00001)
        }
    }

    func testTwoEnabledMeshCollidersReserveOneWideManifold() throws {
        try CollisionTestSupport.requireMetal()
        let field = try tube()
        var scene = PhysicsScene(name: "one wide pair")
        for density: Float in [0, 1] {
            let body = scene.addBody(size: field.size, density: density, friction: 0.5,
                                     position: .zero, collisionEnabled: false)
            scene.colliders.append(SceneCollider(body: body, meshSDF: field, friction: 0.5))
        }
        let producer = try RigidContactGPUProducer(scene: scene)
        XCTAssertEqual(producer.contactPairCapacity, 1)
        let stream = try producer.detectRigidContactsMetal()
        XCTAssertEqual(stream.pairCount, 1)
        XCTAssertEqual(stream.pairCapacity, 1)
        XCTAssertEqual(stream.contactStride, collisionConvexMaxContacts)
        XCTAssertEqual(stream.overflow?.rowCapacity, collisionMaxContacts - collisionConvexMaxContacts)
    }

    func testOneMeshPairLeavesOrdinarySerialPairsInline() throws {
        try CollisionTestSupport.requireMetal()
        let field = try tube()
        var scene = PhysicsScene(name: "one mesh pair and sixteen ordinary pairs")
        for density: Float in [0, 1] {
            let body = scene.addBody(size: field.size, density: density, friction: 0, position: .zero, collisionEnabled: false)
            scene.colliders.append(SceneCollider(body: body, meshSDF: field, friction: 0, collisionGroup: 2))
        }
        for i in 1...16 {
            scene.addBody(size: F3(repeating: 0.1), density: 0, friction: 0, position: F3(Float(i), 0, 0),
                          collisionGroup: 1)
            scene.addBody(size: F3(repeating: 0.1), density: 1, friction: 0, position: F3(Float(i), 0, 0.09),
                          collisionGroup: 1)
        }
        let producer = try RigidContactGPUProducer(scene: scene)
        let stream = try producer.detectRigidContactsMetal()
        let overflow = try XCTUnwrap(stream.overflow)
        XCTAssertEqual(stream.contactStride, 8)
        XCTAssertEqual(overflow.rowCapacity, collisionMaxContacts - 8)
        XCTAssertEqual(stream.records.length / MemoryLayout<RigidContactRecord>.stride,
                       stream.pairCapacity * 8 + overflow.rowCapacity)
        XCTAssertEqual(stream.pairCount, 17)
        let shapes = stream.pairShapes.contents().assumingMemoryBound(to: SIMD2<Int32>.self)
        let counts = stream.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        let rows = stream.records.contents().assumingMemoryBound(to: RigidContactRecord.self)
        for pair in 0..<stream.pairCount where shapes[pair].x > 1 {
            XCTAssertEqual(counts[pair], 4)
            XCTAssertEqual(rows[pair * 8].shapeA, shapes[pair].x)
            XCTAssertEqual(rows[pair * 8].shapeB, shapes[pair].y)
        }
    }

    func testMeshPairExportsOpposingNormals() throws {
        try CollisionTestSupport.requireMetal()
        let sdf = try tube()
        // Two identical tubes overlap slightly after a quarter turn around Y,
        // engaging both sides of the central opening in the same pair.
        var scene = PhysicsScene(name: "interlocking mesh SDF sockets")
        let moving = scene.addBody(size: sdf.size, density: 1, friction: 0.5,
            position: .zero, rotation: Quat(angle: .pi / 2, axis: F3(0, 1, 0)), collisionEnabled: false)
        let fixed = scene.addBody(size: sdf.size, density: 0, friction: 0.5,
            position: .zero, collisionEnabled: false)
        for body in [moving, fixed] {
            scene.colliders.append(SceneCollider(body: body, meshSDF: sdf, friction: 0.5))
        }
        let cpu = try CollisionTestSupport.cpuContacts(scene)
        let gpu = try CollisionTestSupport.gpuContacts(scene)
        for stream in [cpu, gpu] {
            let normals = stream.records.prefix(stream.count).map(\.normal)
            XCTAssertGreaterThanOrEqual(normals.count, 2)
            XCTAssertTrue(normals.contains { a in normals.contains { dot(a, $0) < -0.7 } })
        }
    }

    private func plates(_ heights: [Float], half: F3) throws -> MeshSDF {
        var vertices: [F3] = []
        var triangles: [(Int, Int, Int)] = []
        let faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                     (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                     (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
        for height in heights {
            let base = vertices.count
            for z in [height - half.z, height + half.z] {
                vertices += [F3(-half.x, -half.y, z), F3(half.x, -half.y, z),
                             F3(half.x, half.y, z), F3(-half.x, half.y, z)]
            }
            triangles += faces.map { (base + $0.0, base + $0.1, base + $0.2) }
        }
        return try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: triangles),
                           resolution: 64, padding: 0.006)
    }

    func testTranslatingInsertFindsTheInteriorBearingFaceInBothOrders() throws {
        try CollisionTestSupport.requireMetal()
        let guide = try plates([-0.001, 0.013], half: F3(0.009, 0.007, 0.001))
        let insert = try plates([0], half: F3(0.006, 0.003, 0.001))
        var scene = PhysicsScene(name: "Translating insert between shelves")
        scene.settings.dt = 0.01
        scene.settings.collisionMargin = 0.004
        let fixed = scene.addBody(size: guide.size, density: 0, friction: 0, position: .zero, collisionEnabled: false)
        let moving = scene.addBody(size: insert.size, density: 1, friction: 0,
            position: F3(0.0004, -0.0002, 0.004), rotation: CollisionTestSupport.rotation(0.31, F3(0, 0, 1)),
            collisionEnabled: false)
        scene.bodies[moving].velocity = F3(0, 0, -0.5)
        let bottom = SceneCollider(body: fixed, meshSDF: guide, friction: 0)
        let top = SceneCollider(body: moving, meshSDF: insert, friction: 0)
        for reverse in [false, true] {
            scene.colliders = reverse ? [top, bottom] : [bottom, top]
            let rows = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
            XCTAssertGreaterThanOrEqual(rows.count, 3)
            var columns: [[Double]] = []
            for row in rows {
                let support = reverse ? row.pointB : row.pointA
                let part = reverse ? row.pointA : row.pointB
                XCTAssertEqual(support.z, 0, accuracy: 0.000002)
                XCTAssertEqual(part.z, 0.003, accuracy: 0.000002)
                XCTAssertGreaterThan((reverse ? -row.normal : row.normal).z, 0.9999)
                columns.append([1, Double(support.x / 0.006), Double(support.y / 0.003)])
            }
            XCTAssertTrue(supports([1, 0, 0], using: columns))
            XCTAssertEqual(Set(rows.map(\.feature)).count, rows.count)
        }
    }

    func testBoxOnMeshFaceRetainsBothMomentArms() throws {
        try CollisionTestSupport.requireMetal()
        let half = F3(0.0105, 0.017, 0.004)
        let mesh = try plates([0], half: half)
        let pad = F3(0.0175, 0.0165, 0.0152)
        for boxFirst in [false, true] {
            var scene = PhysicsScene(name: "Box against plate")
            scene.settings.collisionMargin = 0.001
            if boxFirst { scene.addBody(size: pad, density: 0, friction: 0.5, position: F3(0.003, 0, 0.0115)) }
            let body = scene.addBody(size: 2 * half, density: 1, friction: 0.5, position: .zero, collisionEnabled: false)
            scene.colliders.append(SceneCollider(body: body, meshSDF: mesh, friction: 0.5))
            if !boxFirst { scene.addBody(size: pad, density: 0, friction: 0.5, position: F3(0.003, 0, 0.0115)) }
            let contacts = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
            let points = contacts.map { 0.5 * ($0.pointA + $0.pointB) }
            for sx in [-1, 1] as [Float] {
                for sy in [-1, 1] as [Float] {
                    XCTAssertTrue(points.contains { sx * ($0.x - 0.002) > 0.005 && sy * $0.y > 0.006 },
                                  "Missing face support in quadrant \(sx), \(sy)")
                }
            }
        }
    }

    func testFiniteBoxFaceClipsCrossingMeshEdgesInBothOrders() throws {
        try CollisionTestSupport.requireMetal()
        let half = F3(0.015, 0.011, 0.018)
        let field = try plates([0], half: half)
        let pad = F3(0.008, 0.024, 0.020)
        let center = F3(0.018995, 0.0014, 0.003)
        for boxFirst in [false, true] {
            var scene = PhysicsScene(name: "Partially overlapping faces")
            scene.settings.collisionMargin = 0.001
            scene.addBody(size: pad, density: 0, friction: 0.5, position: center)
            let block = scene.addBody(size: 2 * half, density: 1, friction: 0.5, position: .zero, collisionEnabled: false)
            scene.colliders.append(.init(body: block, meshSDF: field, friction: 0.5))
            if !boxFirst { scene.colliders.reverse() }
            let contacts = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
            let points = contacts.map { 0.5 * ($0.pointA + $0.pointB) }
            // One y bound comes from each body. Both z bounds come from the pad.
            for y in [center.y - pad.y / 2, half.y] {
                for z in [center.z - pad.z / 2, center.z + pad.z / 2] {
                    let corner = F3(half.x - 0.0000025, y, z)
                    XCTAssertTrue(points.contains { simd_distance($0, corner) < 0.00002 },
                                  "Missing material corner at \(corner), contacts \(points)")
                }
            }
        }
    }

    func testShallowBoxContactRetainsLoadedEdgeOfTiltedRidge() throws {
        try CollisionTestSupport.requireMetal()
        // A narrow ridge approaching a pad. Only the lower long edge has
        // reached the face. The opposite edge is still within detection range.
        let footprint = [F3(-0.003, -0.001, 0.00009), F3(0.003, -0.001, 0.00005),
                         F3(0.003, 0.001, -0.00008), F3(-0.003, 0.001, -0.00005)]
        let vertices = footprint + footprint.map { $0 + F3(0, 0, 0.012) }
        var faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        for i in 0..<4 {
            let j = (i + 1) % 4
            faces += [(i, j, j + 4), (i, j + 4, i + 4)]
        }
        let ridge = try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: faces),
                                resolution: 32, padding: 0.004)
        let rotation = CollisionTestSupport.rotation(0.31, F3(0, 0, 1))
        for boxFirst in [false, true] {
            var scene = PhysicsScene(name: "Approaching ridge")
            scene.settings.collisionMargin = 0.004
            scene.addBody(size: F3(0.0175, 0.0152, 0.0165), density: 0, friction: 0,
                          position: F3(0, 0, -0.00825))
            let body = scene.addBody(size: ridge.size, density: 1, friction: 0,
                                     position: .zero, rotation: rotation, collisionEnabled: false)
            scene.colliders.append(.init(body: body, meshSDF: ridge, friction: 0))
            if !boxFirst { scene.colliders.reverse() }
            let contacts = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
            let engaged = contacts.filter { $0.depth > 1e-7 }
            let points = engaged.map { rotation.inverse.act(0.5 * ($0.pointA + $0.pointB)) }
            XCTAssertTrue(points.contains { $0.x < -0.002 && $0.y > 0 }, "Missing left end of loaded edge")
            XCTAssertTrue(points.contains { $0.x > 0.002 && $0.y > 0 }, "Missing right end of loaded edge")
            var area: Float = 0
            for a in points {
                for b in points {
                    for c in points { area = max(area, 0.5 * abs(cross(b - a, c - a).z)) }
                }
            }
            XCTAssertGreaterThan(area, 0.000001, "The touching patch requires three noncollinear supports")
            XCTAssertGreaterThanOrEqual(engaged.map(\.depth).max() ?? 0, 0.000075)
            XCTAssertLessThanOrEqual(contacts.count, collisionMaxContacts)
        }
    }

    func testClosedSocketKeepsEndStopAndSideWallsInOnePair() throws {
        try CollisionTestSupport.requireMetal()
        // A square pocket whose walls and end stop are one closed mesh.
        // Each wall interferes by 0.10 mm. The end face has 0.20 mm clearance.
        let rings: [(Float, Float)] = [(0.04, -0.02), (0.04, 0.02), (0.015, 0.02), (0.015, -0.015)]
        let vertices = rings.flatMap { r, z in
            [F3(-r, -r, z), F3(r, -r, z), F3(r, r, z), F3(-r, r, z)]
        }
        var faces = [(0, 2, 1), (0, 3, 2), (12, 13, 14), (12, 14, 15)]
        for ring in 0..<3 {
            for i in 0..<4 {
                let a = 4 * ring + i, b = 4 * ring + (i + 1) % 4
                faces += [(a, b, b + 4), (a, b + 4, a + 4)]
            }
        }
        let socket = try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: faces),
                                 resolution: 96, padding: 0.003)
        let solid = try plates([0], half: F3(0.0151, 0.0151, 0.025))
        try assertPocketContacts(socket: socket, slider: solid)
        // The same end stop must support a shell whose centre lies in a hole.
        let sleeve = try tube()
        let scale = F3(0.0151 / 0.04, 0.0151 / 0.04, 0.025 / 0.02)
        let hollow = try MeshSDF(mesh: .init(vertices: sleeve.vertices.map { $0 * scale }, normals: [],
            triangles: sleeve.triangles.map { (Int($0.x), Int($0.y), Int($0.z)) }), resolution: 96, padding: 0.003)
        try assertPocketContacts(socket: socket, slider: hollow)
    }

    private func assertPocketContacts(socket: MeshSDF, slider: MeshSDF) throws {
        var scene = PhysicsScene(name: "Mesh pocket with an end stop")
        scene.settings.collisionMargin = 0.0006
        let fixed = scene.addBody(size: socket.size, density: 0, friction: 0, position: .zero, collisionEnabled: false)
        let moving = scene.addBody(size: slider.size, density: 1, friction: 0, position: F3(0, 0, 0.0102), collisionEnabled: false)
        let fixedShape = SceneCollider(body: fixed, meshSDF: socket, friction: 0)
        let movingShape = SceneCollider(body: moving, meshSDF: slider, friction: 0)
        for reversed in [false, true] {
            scene.colliders = reversed ? [movingShape, fixedShape] : [fixedShape, movingShape]
            for rotation in [CollisionTestSupport.identity, CollisionTestSupport.rotation(0.71, F3(1, 2, 3))] {
                for body in [fixed, moving] { scene.bodies[body].rotation = rotation }
                for height: Float in [0.00995, 0.0102, 0.013] {
                    scene.bodies[moving].position = rotation.act(F3(0, 0, height))
                    let rows = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
                    let normals = rows.map { rotation.inverse.act(reversed ? -$0.normal : $0.normal) }
                    let end = rows.indices.filter { normals[$0].z > 0.9 }
                    if height <= 0.0102 {
                        XCTAssertFalse(end.isEmpty, "The end stop disappeared between four touching walls")
                        for row in end {
                            let point = reversed ? rows[row].pointB : rows[row].pointA
                            XCTAssertEqual(rotation.inverse.act(point).z, -0.015, accuracy: 0.00005)
                        }
                    } else {
                        XCTAssertTrue(end.isEmpty, "The end stop is outside the detection margin")
                    }
                    if height < 0.010 {
                        // The bottom is touching. It must carry an axial load over
                        // a finite area with zero wall friction.
                        let columns = end.map { row -> [Double] in
                            let position = rotation.inverse.act(reversed ? rows[row].pointB : rows[row].pointA)
                            return [1, Double(position.y / 0.015), Double(-position.x / 0.015)]
                        }
                        for moment in [[0.25, 0.0], [-0.25, 0.0], [0.0, 0.25], [0.0, -0.25]] {
                            XCTAssertTrue(supports([1] + moment, using: columns), "end stop lost its support polygon")
                        }
                    }
                    for axis in 0..<2 {
                        // In the straight section away from the stop, two corner
                        // reactions can also carry a side load.
                        let minimumAlignment: Float = height <= 0.0102 ? 0.9 : 0.65
                        XCTAssertTrue(normals.contains { $0[axis] > minimumAlignment })
                        XCTAssertTrue(normals.contains { $0[axis] < -minimumAlignment })
                    }
                }
            }
        }
    }

    func testMeshPairRetainsSeparatedOpposingFlank() throws {
        try CollisionTestSupport.requireMetal()
        let fixture = try plates([-0.003, 0.024], half: F3(0.05, 0.05, 0.003))
        let slider = try plates([0], half: F3(0.04, 0.04, 0.01))
        var scene = PhysicsScene(name: "loaded mesh slider between two flanks")
        scene.settings.collisionMargin = 0.004
        let fixed = scene.addBody(size: fixture.size, density: 0, friction: 0.5,
            position: .zero, collisionEnabled: false)
        let moving = scene.addBody(size: slider.size, density: 1, friction: 0.5,
            position: F3(0, 0, 0.009), collisionEnabled: false)
        scene.colliders.append(SceneCollider(body: fixed, meshSDF: fixture, friction: 0.5))
        scene.colliders.append(SceneCollider(body: moving, meshSDF: slider, friction: 0.5))

        for offset: Float in [0, 0.07] {
            // At partial overlap neither centre lies within the opposite local box.
            for rotation in [CollisionTestSupport.identity, CollisionTestSupport.rotation(1.17, F3(1, 2, 3))] {
                var entering = scene
                entering.bodies[moving].position.x += offset
                for body in [fixed, moving] {
                    entering.bodies[body].position = rotation.act(entering.bodies[body].position)
                    entering.bodies[body].rotation = rotation
                }
                let stream = try CollisionTestSupport.gpuContacts(entering)
                let contacts = CollisionTestSupport.world(stream, scene: entering)
                let axis = rotation.act(F3(0, 0, 1))
                let tangent = rotation.act(F3(0, 1, 0))
                for sign: Float in [-1, 1] {
                    let support = contacts.filter { sign * simd_dot($0.normal, axis) > 0.99 }
                        .map { simd_dot($0.pointA, tangent) }
                    XCTAssertLessThan(support.min() ?? 0, -0.015, "missing negative moment arm for flank \(sign), offset \(offset)")
                    XCTAssertGreaterThan(support.max() ?? 0, 0.015, "missing positive moment arm for flank \(sign), offset \(offset)")
                }
            }
        }
    }

    func testTightShaftKeepsOpposingWallForcesAndTiltingMomentsInEightContacts() throws {
        try CollisionTestSupport.requireMetal()
        let sleeve = try tube()
        let radius: Float = 0.0151
        let vertices: [F3] = [-0.06 as Float, 0.06].flatMap { z in
            [F3(-radius, -radius, z), F3(radius, -radius, z),
             F3(radius, radius, z), F3(-radius, radius, z)]
        }
        var faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        for i in 0..<4 {
            let j = (i + 1) % 4
            faces += [(i, j, j + 4), (i, j + 4, i + 4)]
        }
        let shaft = try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: faces),
                                resolution: 96, padding: 0.003)
        var scene = PhysicsScene(name: "four-sided guide")
        scene.settings.collisionMargin = 0.0004
        let fixed = scene.addBody(size: sleeve.size, density: 0, friction: 0, position: .zero, collisionEnabled: false)
        let moving = scene.addBody(size: shaft.size, density: 1, friction: 0, position: .zero, collisionEnabled: false)
        scene.colliders.append(.init(body: fixed, meshSDF: sleeve, friction: 0))
        scene.colliders.append(.init(body: moving, meshSDF: shaft, friction: 0))
        let colliders = scene.colliders
        for order in [colliders, Array(colliders.reversed())] {
            scene.colliders = order
            var baseline: Set<Int32>?
            // A common rotation preserves the relative pose and the identity of each support.
            for rotation in [CollisionTestSupport.identity, CollisionTestSupport.rotation(0.71, F3(1, 2, 3))] {
                scene.bodies[fixed].rotation = rotation
                scene.bodies[moving].rotation = rotation
                let contacts = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
                let features = Set(contacts.map(\.feature))
                if let baseline {
                    XCTAssertEqual(features, baseline)
                } else {
                    baseline = features
                }
                XCTAssertLessThanOrEqual(contacts.count, 8)
                XCTAssertEqual(features.count, contacts.count)
                let columns = contacts.map { c -> [Double] in
                    let n = rotation.inverse.act(c.normal)
                    let m = rotation.inverse.act(cross(c.pointA, c.normal)) / 0.02
                    XCTAssertEqual(n.z, 0, accuracy: 1e-4, "axial translation must remain free")
                    return [n.x, n.y, m.x, m.y, m.z].map(Double.init)
                }
                for component in 0..<5 {
                    for sign in [-1.0, 1.0] {
                        var load = [Double](repeating: 0, count: 5)
                        load[component] = sign
                        XCTAssertTrue(supports(load, using: columns), "unsupported guide load \(load)")
                    }
                }
            }
        }
    }

    private func threadedShell(collar: Bool, radius: Float, pitch: Float, clearance: Float) throws -> MeshSDF {
        let angles = 32, layers = collar ? 24 : 48
        var vertices: [F3] = [], triangles: [(Int, Int, Int)] = []
        func quad(_ a: Int, _ b: Int, _ c: Int, _ d: Int) {
            triangles += [(a, b, c), (a, c, d)]
        }
        for layer in 0...layers {
            let z = Float(layer - layers / 2) * pitch / 10
            for side in 0..<2 {
                for i in 0..<angles {
                    let angle = Float(i) * 2 * .pi / Float(angles)
                    let phase = z / pitch - angle / (2 * .pi)
                    let thread = radius + 0.0015 * (abs(phase - round(phase)) * 4 - 1)
                    let r = collar ? (side == 0 ? 0.016 : thread + clearance)
                                   : (side == 0 ? thread : 0.005)
                    vertices.append(F3(r * cos(angle), r * sin(angle), z))
                }
            }
        }
        for layer in 0...layers {
            for i in 0..<angles {
                let a = 2 * layer * angles + i, b = 2 * layer * angles + (i + 1) % angles
                if layer < layers {
                    quad(a, b, b + 2 * angles, a + 2 * angles)
                    quad(b + angles, a + angles, a + 3 * angles, b + 3 * angles)
                }
                if layer == 0 { quad(b, a, a + angles, b + angles) }
                if layer == layers { quad(a, b, b + angles, a + angles) }
            }
        }
        return try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: triangles),
                           resolution: 80, padding: 0.001)
    }

    func testMaterialEdgeGapUsesTheFiniteFaceWhenTheGridDeterminesItsSide() throws {
        try CollisionTestSupport.requireMetal()
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // One recorded field cell and the two incident faces at the closest
        // point on the nut, in target material axes relative to the bolt endpoint.
        let cell: [Float] = [111.25439, 39.06246, 122.96726, 40.82448, 123.53717, 57.92062, 134.18212, 63.90760]
        let edgeA = F3(37.97982, -314.66141, -5.97381), edgeB = F3(213.49780, 1164.63589, -5.97381)
        let points = [edgeA, edgeB, F3(4622.48597, -4959.06324, -5.97381),
                      F3(176.77296, -313.86862, 69.74830), edgeB, edgeA].map { $0 * 1e-6 }
        let lower = points.reduce(points[0], simd_min), upper = points.reduce(points[0], simd_max)
        let samples = [SIMD4(lower, Float(bitPattern: 8)), SIMD4(upper, Float(bitPattern: 2))]
            + points.map { SIMD4($0, 0) }
        let source = try meshSDFQueryMetalSource() + """
            kernel void material_gap(device const float4* faces [[buffer(0)]], device const float* values [[buffer(1)]],
                                     device float4* result [[buffer(2)]]) {
                MeshSDFCollider field = {};
                field.originVoxel = float4(-33.25084f, -30.87037f, -45.03634f, 105.46875f) * 1.e-6f;
                field.dimensionsOffset = uint4(2, 2, 2, 0);
                field.triangleTree = uint2(0, 8);
                float gap;
                float3 normal;
                sampleMeshSDF(float3(0), field, values, gap, normal);
                result[0] = float4(normal, gap);
                for (uint i = 0; i < 3; ++i) {
                    float signedGap = i == 0u ? gap : (i == 1u ? -gap : 0.f);
                    float3 direction = 0.f;
                    refineMeshEdgeGap(float3(0), field, faces, signedGap, direction);
                    result[1u + i] = float4(direction, signedGap);
                }
            }
            """
        let library = try device.makeLibrary(source: source, options: nil)
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "material_gap")))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        let result = try XCTUnwrap(device.makeBuffer(length: 4 * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared))
        encoder.setComputePipelineState(pipeline)
        samples.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        cell.map { $0 * 1e-6 }.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        encoder.setBuffer(result, offset: 0, index: 2)
        let single = MTLSize(width: 1, height: 1, depth: 1)
        encoder.dispatchThreadgroups(single, threadsPerThreadgroup: single)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        let rows = result.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        XCTAssertEqual(rows[0].w, 97.20989e-6, accuracy: 0.05e-6)
        for index in 1...2 {
            let sign: Float = index == 1 ? 1 : -1
            XCTAssertEqual(rows[index].w, sign * 75.02787e-6, accuracy: 0.05e-6)
            XCTAssertLessThan(simd_distance(F3(rows[index].x, rows[index].y, rows[index].z) * sign, F3(-0.989882, 0.117449, 0.079621)), 0.0001)
        }
        XCTAssertEqual(rows[3], .zero)
    }

    func testFittedEdgeReductionPreservesMomentArmsAndSharedSpatialCells() throws {
        try CollisionTestSupport.requireMetal()
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let source = try meshSDFQueryMetalSource() + """
            kernel void test_edge_support(device uint* result [[buffer(0)]], uint lane [[thread_index_in_simdgroup]],
                                          uint width [[threads_per_simdgroup]], uint group [[threadgroup_position_in_grid]]) {
                threadgroup atomic_uint bins[meshEdgeSlots];
                clearMeshEdgeBins(bins, lane, width);
                MeshSDFPair pair = {};
                pair.a.rotation = pair.b.rotation = float4(0, 0, 0, 1);
                pair.a.dimensions = pair.b.dimensions = float4(1);
                if (group == 1) {
                    pair.b.center.x = .2f;
                    pair.b.dimensions.xyz = float3(.5f);
                }
                const MeshEdgeGrid grid(pair, .001f);
                if (group == 5) {
                    MeshEdgeSupports edges;
                    edges.clear();
                    for (uint side = 0; side < 2; ++side) {
                        for (uint block = 0; block < 2; ++block) {
                            clearMeshEdgeBins(bins, lane, width);
                            const uint first = (side << 29u) | (block * meshEdgeBlockSize);
                            // Equal scores use the full edge index first, then the sampling side.
                            if (lane == 3) offerMeshEdge(bins[0], 42u, first + lane);
                            // A higher score on an earlier block beats a later edge and side.
                            if (lane == 1) offerMeshEdge(bins[1], side == 0 && block == 0 ? 43u : 42u, first + lane);
                            edges.mergeBlock(bins, first, lane, width);
                        }
                    }
                    if (lane < 2) result[2 * meshEdgeTiles * width + MESH_MANIFOLD_CAPACITY + 2 + lane] = edges.keys[0];
                    return;
                }
                if (group == 4) {
                    if (lane < 2) {
                        const float gap = lane == 0 ? .002f : .020f;
                        const float3 n = float3(0, 0, 1);
                        const float3 material = float3(lane == 0 ? -.2f : .2f, 0, 0);
                        binMeshEdge(bins, {material + .5f * gap * n, n, gap, lane}, lane,
                                    pair, 0, grid, .001f, .003f);
                    }
                    MeshEdgeSupports edges;
                    edges.clear();
                    edges.mergeBlock(bins, 0u, lane, width);
                    uint found = 0;
                    for (uint slot = lane; slot < meshEdgeSlots; slot += width) {
                        const uint key = edges.keys[slot / width];
                        if (slot >= meshMaterialSlots && key < 2) found |= 1u << key;
                    }
                    const uint allFound = simd_or(found);
                    if (!lane) result[2 * meshEdgeTiles * width + MESH_MANIFOLD_CAPACITY + 1] = allFound;
                    return;
                }
                if (group == 3) {
                    // An outer point loses to either inner point. The two inner
                    // projections have the same deterministic score, so their
                    // material edge identities decide the winner across lanes.
                    if (lane < 3) {
                        const float3 n = meshEdgeNormalFaces[0];
                        const float3 axis = normalize(float3(0, 1, 0) - n * n.y);
                        const float gap = lane == 2 ? .001f : 0.f;
                        const float arm = lane == 2 ? 1.f : .001f + (lane == 0 ? 1.e-8f : 0.f);
                        binMeshEdge(bins, {arm * axis + .5f * gap * n, n, gap, lane}, lane, pair, 0, grid, .001f);
                    }
                    MeshEdgeSupports edges;
                    edges.clear();
                    edges.mergeBlock(bins, 0u, lane, width);
                    if (!lane) result[2 * meshEdgeTiles * width + MESH_MANIFOLD_CAPACITY] = edges.keys[0];
                    return;
                }
                // A unit load along a pole can only be reproduced by that
                // cone. Its two extremal moments require opposite endpoints.
                for (uint id = lane; group != 1 && id < 3 * meshEdgeNormalBins; id += width) {
                    const float3 n = meshEdgeNormalFaces[id / 3];
                    const float3 tangent = normalize(cross(n, float3(0, 1, 0)));
                    const float3 material = .25f * (float(id % 3) - 1.f) * tangent;
                    const MeshSDFWitness w = {material, n, 0.f, id};
                    binMeshEdge(bins, w, id, pair, 0, grid, .001f);
                }
                // Both material points are at the center of their own mesh, but
                // they occupy distinct locations in the overlap between the meshes.
                if (group == 1 && lane < 2) {
                    const float3 point = lane == 0 ? pair.a.center : pair.b.center;
                    binMeshEdge(bins, {point, float3(0, 0, 1), 0.f, lane}, lane, pair, lane, grid, .001f);
                }
                MeshEdgeSupports edges;
                edges.clear();
                edges.mergeBlock(bins, 0u, lane, width);
                if (group == 2) {
                    threadgroup MeshContactRow rows[MESH_MANIFOLD_CAPACITY];
                    MeshContactOutput contacts{rows, 0u, float3(0)};
                    for (uint tile = 0; tile < meshEdgeTiles; ++tile) {
                        const uint id = edges.uniqueKey(tile, lane, width);
                        MeshSDFWitness w = {float3(0), float3(0), FLT_MAX, UINT_MAX};
                        if (id != UINT_MAX) w = {float3(0), meshEdgeNormalFaces[id / 3], 0.f, id};
                        contacts.appendBatch(w, pair.a);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (!lane)
                        for (uint i = 0; i < MESH_MANIFOLD_CAPACITY; ++i)
                            result[2 * meshEdgeTiles * width + i] = i < contacts.count ? rows[i].feature : UINT_MAX;
                    return;
                }
                for (uint tile = 0; tile < meshEdgeTiles; ++tile)
                    result[(group * meshEdgeTiles + tile) * width + lane] =
                        group == 0 ? edges.uniqueKey(tile, lane, width) : edges.keys[tile];
            }
            """
        let library = try device.makeLibrary(source: source, options: nil)
        let function = try XCTUnwrap(library.makeFunction(name: "test_edge_support"))
        let pipeline = try device.makeComputePipelineState(function: function)
        let width = pipeline.threadExecutionWidth
        let count = ((20 * 7 + 3 * 100 + width - 1) / width) * width
        let buffer = try XCTUnwrap(device.makeBuffer(length: (2 * count + collisionMaxContacts + 4) * MemoryLayout<UInt32>.stride, options: .storageModeShared))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        let group = MTLSize(width: width, height: 1, depth: 1)
        encoder.dispatchThreadgroups(MTLSize(width: 6, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        let slots = UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: UInt32.self), count: 2 * count + collisionMaxContacts + 4)
        let checks = 2 * count + collisionMaxContacts
        XCTAssertEqual(slots[checks], 1, "The larger material edge key wins a same-score inner-shell tie")
        XCTAssertEqual(slots[checks + 1], 1, "Only the 2 mm gap lies within 3 mm of swept travel")
        XCTAssertEqual(slots[checks + 2], (1 << 29) + 1027)
        XCTAssertEqual(slots[checks + 3], 1)
        let emitted = slots[(2 * count)..<(2 * count + collisionMaxContacts)].filter { $0 != UInt32.max }
        XCTAssertEqual(Set(emitted).count, emitted.count)
        let spatial = slots[(count + 20 * 7 + 100)..<(count + 20 * 7 + 3 * 100)].filter { $0 != UInt32.max }
        XCTAssertEqual(Set(spatial), Set([0, 1]))
        let actual = slots[..<count].filter { $0 != UInt32.max }
        XCTAssertEqual(Set(actual).count, actual.count)
        for cone: UInt32 in 0..<20 {
            XCTAssertTrue(actual.contains(3 * cone))
            XCTAssertTrue(actual.contains(3 * cone + 2))
            XCTAssertTrue(emitted.contains(3 * cone))
            XCTAssertTrue(emitted.contains(3 * cone + 2))
        }
    }

    func testReducedMaterialEdgesCarryTheRecordedFlankLoadWithinItsClearance() throws {
        struct Pose: Decodable {
            let phase: String
            let surfaceCount: Int
            let requiredFeatures: [Int]?
            let materialSlots: [Int]?
            let closingDisplacement: [Double]?
            let sweptReach: Float?
            let maxLoadedGap, radius: Double
            let origin, target: [Double]
            let field, loaded, rows: [[Double]]
        }
        struct Capture: Decodable { let poses: [Pose] }
        try CollisionTestSupport.requireMetal()
        let capture = try JSONDecoder().decode(Capture.self, from: CollisionTestSupport.fixture("fitted-flank-support"))
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let shader = try meshSDFQueryMetalSource() + """
            kernel void recorded_support(constant float4* data [[buffer(0)]], device uint* result [[buffer(1)]],
                                         constant uint2& counts [[buffer(2)]], constant float4* field [[buffer(3)]],
                                         constant float& sweptReach [[buffer(4)]],
                                         uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
                MeshSDFPair pair = {};
                pair.a.dimensions = field[0]; pair.b.dimensions = field[1];
                pair.a.rotation = field[2]; pair.b.rotation = field[3]; pair.b.center = field[4].xyz;
                const MeshEdgeGrid grid(pair, min(field[0].w, field[1].w));
                threadgroup atomic_uint bins[meshEdgeSlots];
                MeshEdgeSupports winners;
                winners.clear();
                for (uint start = 0; start < counts.y; start += meshEdgeBlockSize) {
                    clearMeshEdgeBins(bins, lane, width);
                    for (uint i = start + lane; i < min(start + meshEdgeBlockSize, counts.y); i += width) {
                        const int side = int(data[2*i+1].w);
                        if (side < 0) continue;
                        const MeshSDFWitness w = {data[2*i].xyz - field[5].xyz, data[2*i+1].xyz, data[2*i].w, i};
                        binMeshEdge(bins, w, i, pair, uint(side), grid, .8660254f * field[1-side].w, sweptReach);
                    }
                    winners.mergeBlock(bins, start, lane, width);
                }
                threadgroup MeshContactRow rows[MESH_MANIFOLD_CAPACITY];
                MeshContactOutput patch{rows, counts.x, float3(0)};
                for (uint i = lane; i < counts.x; i += width) rows[i].feature = i;
                for (uint tile = 0; tile < meshEdgeTiles; ++tile) {
                    const uint i = winners.uniqueKey(tile, lane, width);
                    MeshSDFWitness w = {float3(0), float3(0), FLT_MAX, UINT_MAX};
                    if (i != UINT_MAX && i >= counts.x)
                        w = {data[2*i].xyz - field[5].xyz, data[2*i+1].xyz, data[2*i].w, i};
                    patch.appendBatch(w, pair.a);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (!lane)
                    for (uint i = 0; i < MESH_MANIFOLD_CAPACITY; ++i)
                        result[i] = i < patch.count ? rows[i].feature : UINT_MAX;
                for (uint slot = lane; slot < meshMaterialSlots; slot += width)
                    result[MESH_MANIFOLD_CAPACITY + slot] = winners.keys[slot / width];
            }
            """
        let library = try device.makeLibrary(source: shader, options: nil)
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "recorded_support")))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let materialSlotCount = 20 * 7 + 100
        for pose in capture.poses {
            let packed = pose.rows.flatMap { r -> [SIMD4<Float>] in
                let normal = SIMD3(Float(r[3]), Float(r[4]), Float(r[5]))
                let gap = Float(r[6]), side = Float(r[7])
                var midpoint = SIMD3(Float(r[0]), Float(r[1]), Float(r[2]))
                // Newton publishes the point sampled on the source edge as the contact
                // center. Steel reconstructs that material point from its two witnesses.
                if pose.requiredFeatures != nil { midpoint -= (side - 0.5) * gap * normal }
                return [SIMD4(midpoint, gap), SIMD4(normal, side)]
            }
            let input = try packed.withUnsafeBytes { try XCTUnwrap(device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)) }
            let result = try XCTUnwrap(device.makeBuffer(length: (collisionMaxContacts + materialSlotCount) * 4,
                                                         options: .storageModeShared))
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(command.makeComputeCommandEncoder())
            enc.setComputePipelineState(pipeline)
            enc.setBuffer(input, offset: 0, index: 0)
            enc.setBuffer(result, offset: 0, index: 1)
            var counts = SIMD2(UInt32(pose.surfaceCount), UInt32(pose.rows.count))
            enc.setBytes(&counts, length: MemoryLayout.size(ofValue: counts), index: 2)
            let field = pose.field.map { SIMD4<Float>(Float($0[0]), Float($0[1]), Float($0[2]), Float($0[3])) }
            field.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 3) }
            var sweptReach = pose.sweptReach ?? 0
            enc.setBytes(&sweptReach, length: MemoryLayout<Float>.stride, index: 4)
            let group = MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1)
            enc.dispatchThreads(group, threadsPerThreadgroup: group)
            enc.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed, String(describing: command.error))

            let ids = UnsafeBufferPointer(start: result.contents().assumingMemoryBound(to: UInt32.self), count: collisionMaxContacts)
            let kept = ids.filter { $0 != UInt32.max }.map(Int.init)
            let features = Set(kept)
            XCTAssertEqual(kept.count, features.count, pose.phase)
            if let required = pose.requiredFeatures {
                XCTAssertTrue(Set(required).isSubset(of: features), "Missing recorded material edges in " + pose.phase)
            }
            if let expected = pose.materialSlots {
                let slots = UnsafeBufferPointer(start: result.contents().assumingMemoryBound(to: UInt32.self)
                    .advanced(by: collisionMaxContacts), count: materialSlotCount)
                XCTAssertEqual(slots.map { $0 == UInt32.max ? -1 : Int($0) }, expected, pose.phase)
            }
            guard kept.allSatisfy(pose.rows.indices.contains) else { return XCTFail("Invalid material feature in " + pose.phase) }
            if let displacement = pose.closingDisplacement {
                let linear = SIMD3(displacement[0], displacement[1], displacement[2])
                let angular = SIMD3(displacement[3], displacement[4], displacement[5])
                let center = SIMD3(pose.origin[0], pose.origin[1], pose.origin[2])
                let gaps = pose.rows.map { row in
                    let arm = SIMD3(row[0], row[1], row[2]) - center
                    let normal = SIMD3(row[3], row[4], row[5])
                    return row[6] + simd_dot(linear + simd_cross(angular, arm), normal)
                }
                let rawGap = try XCTUnwrap(gaps.min())
                XCTAssertLessThan(rawGap, -0.00005, pose.phase)
                XCTAssertEqual(try XCTUnwrap(kept.map { gaps[$0] }.min()), rawGap, accuracy: 0.0000005, pose.phase)
            }
            let origin = SIMD3(pose.origin[0], pose.origin[1], pose.origin[2])
            func withinLoadGap(_ indices: [Int]) -> [[Double]] {
                indices.map { pose.rows[$0] }.filter { $0[6] <= pose.maxLoadedGap + 1e-8 }
            }
            func carriesLoad(_ rows: [[Double]]) -> Bool {
                let columns = rows.map { r in
                    let p = SIMD3(r[0], r[1], r[2]), n = SIMD3(r[3], r[4], r[5])
                    let m = simd_cross(p - origin, n) / pose.radius
                    return [n.x, n.y, n.z, m.x, m.y, m.z, 1]
                }
                return supports(pose.target, using: columns)
            }
            let retained = withinLoadGap(kept)
            XCTAssertFalse(carriesLoad(withinLoadGap(Array(0..<pose.surfaceCount))), pose.phase)
            XCTAssertTrue(carriesLoad(retained), pose.phase)
            for site in pose.loaded {
                let point = SIMD3(site[0], site[1], site[2]), normal = SIMD3(site[3], site[4], site[5])
                let nearest = retained.compactMap { r -> Double? in
                    guard simd_dot(normal, SIMD3(r[3], r[4], r[5])) >= cos(15 * .pi / 180) else { return nil }
                    return simd_distance(point, SIMD3(r[0], r[1], r[2]))
                }.min() ?? .infinity
                XCTAssertLessThanOrEqual(nearest, 0.00021, pose.phase)
            }
        }
    }

    // Contact normals on a threaded surface must sustain either sign of
    // axial load with the corresponding moment about the axis. Opposite
    // normal directions alone cannot certify this.
    func testFittedMeshPairBalancesAxialLoadAndMoment() throws {
        try CollisionTestSupport.requireMetal()
        let radius: Float = 0.01, pitch: Float = 0.003

        let pin = try threadedShell(collar: false, radius: radius, pitch: pitch, clearance: 0)
        let ring = try threadedShell(collar: true, radius: radius, pitch: pitch, clearance: -0.0001)
        var scene = PhysicsScene(name: "opposed helical flanks")
        scene.settings.collisionMargin = 0.0005
        let axle = scene.addBody(size: pin.size, density: 0, friction: 0, position: .zero, collisionEnabled: false)
        let slider = scene.addBody(size: ring.size, density: 1, friction: 0, position: .zero, collisionEnabled: false)
        scene.colliders.append(.init(body: axle, meshSDF: pin, friction: 0))
        scene.colliders.append(.init(body: slider, meshSDF: ring, friction: 0))
        for phase: Float in [0, 0.87, 2.19] {
            let rotation = CollisionTestSupport.rotation(phase, F3(1, 2, 3))
            let center = F3(0.31, -0.25, 0.17)
            scene.bodies[axle].position = center
            scene.bodies[axle].rotation = rotation
            scene.bodies[slider].rotation = rotation * Quat(angle: phase, axis: F3(0, 0, 1))
            scene.bodies[slider].position = center + rotation.act(F3(0, 0, pitch * phase / (2 * .pi)))
            let stream = try CollisionTestSupport.gpuContacts(scene)
            let contacts = CollisionTestSupport.world(stream, scene: scene).filter { $0.depth >= -0.0001 }
            let columns = contacts.map { c -> [Double] in
                let n = rotation.inverse.act(c.normal)
                let m = cross(rotation.inverse.act(c.pointA - center), n) / radius
                return [n.x, n.y, n.z, m.x, m.y, m.z].map(Double.init)
            }
            for sign: Double in [-1, 1] {
                let load = [0, 0, sign, 0, 0, -sign * Double(pitch / (2 * .pi * radius))]
                XCTAssertTrue(supports(load, using: columns), "missing balanced load \(sign) at phase \(phase)")
            }
        }
    }

    /// A collar with backlash can be driven across its clearance by another
    /// contact after narrow phase. Test the current manifold against the
    /// original field for translations in either direction while it turns.
    func testThreadFlanksResistOffAxisMotionAcrossClearance() throws {
        try CollisionTestSupport.requireMetal()
        let pitch: Float = 0.003, radius: Float = 0.01
        let pin = try threadedShell(collar: false, radius: radius, pitch: pitch, clearance: 0)
        let ring = try threadedShell(collar: true, radius: radius, pitch: pitch, clearance: 0.00025)
        var scene = PhysicsScene(name: "Threaded collar with radial play")
        scene.settings.dt = 0.01
        scene.settings.collisionMargin = 0.001
        let axle = scene.addBody(size: pin.size, density: 0, friction: 0, position: .zero, collisionEnabled: false)
        let collar = scene.addBody(size: ring.size, density: 1, friction: 0, position: .zero, collisionEnabled: false)
        scene.colliders = [.init(body: axle, meshSDF: pin, friction: 0), .init(body: collar, meshSDF: ring, friction: 0)]
        scene.bodies[collar].velocity = F3(-0.003, 0.002, 0.0009)
        scene.bodies[collar].angularVelocity = F3(-1.6, -0.78, -9.05)
        let spin = Quat(angle: -0.12, axis: F3(0, 0, 1))
        let tolerance = max(pin.voxelSize, ring.voxelSize)
        var exercised = 0
        for phase: Float in [0.23, 0.87, 1.51, 2.19, 2.83, 3.47, 4.11, 4.75, 5.39, 6.03] {
            let turn = Quat(angle: phase, axis: F3(0, 0, 1))
            let origin = F3(0.00013, -0.00009, pitch * (1.5 + phase / (2 * .pi)))
            scene.bodies[collar].position = origin
            scene.bodies[collar].rotation = turn
            let contacts = try CollisionTestSupport.world(CollisionTestSupport.gpuContacts(scene), scene: scene)
            for i in 0..<8 {
                let angle = Float(i) * .pi / 4
                let travel = F3(0.0012 * cos(angle), 0.0012 * sin(angle), i.isMultiple(of: 2) ? 0.0008 : -0.0008)
                // Move the material samples to the proposed pose and query the
                // opposing field directly, independently of contact reduction.
                let rotation = spin * turn
                var measured: Float = 0
                for x in ring.surface {
                    let point = origin + travel + rotation.act(x + ring.center) - pin.center
                    if let field = pin.sample(point) { measured = max(measured, -field.distance) }
                }
                for x in pin.surface {
                    let point = rotation.inverse.act(x + pin.center - origin - travel) - ring.center
                    if let field = ring.sample(point) { measured = max(measured, -field.distance) }
                }
                guard measured > 2 * tolerance else { continue }
                exercised += 1
                let predicted = contacts.map { row -> Float in
                    let movingB = row.shapeB == 1
                    let arm = (movingB ? row.pointB : row.pointA) - origin
                    let displacement = travel + spin.act(arm) - arm
                    return row.depth - simd_dot(movingB ? row.normal : -row.normal, displacement)
                }.max() ?? 0
                XCTAssertGreaterThan(predicted, tolerance, "phase \(phase), motion \(i), field overlap \(measured), retained \(predicted)")
            }
        }
        XCTAssertGreaterThanOrEqual(exercised, 32)
    }

    // A feasible nonnegative load has a basic solution with at most as many
    // contacts as independent load components. Enumerate those bases and
    // require a bounded total normal load, ruling out cancellation of
    // arbitrarily large forces in an ill-conditioned manifold.
    private func supportsSmallPatch(_ load: [Double], using columns: [[Double]]) -> Bool {
        let dimension = load.count
        guard (dimension...16).contains(columns.count) else { return false }
        for mask in 0..<(1 << columns.count) where mask.nonzeroBitCount == dimension {
            let basis = columns.indices.filter { mask & (1 << $0) != 0 }
            var rows = load.indices.map { i in basis.map { columns[$0][i] } + [load[i]] }
            var singular = false
            for i in load.indices {
                let pivot = (i..<dimension).max { abs(rows[$0][i]) < abs(rows[$1][i]) }!
                if abs(rows[pivot][i]) < 1e-7 { singular = true; break }
                rows.swapAt(i, pivot)
                let diagonal = rows[i][i]
                for j in i...dimension { rows[i][j] /= diagonal }
                for k in load.indices where k != i {
                    let scale = rows[k][i]
                    for j in i...dimension { rows[k][j] -= scale * rows[i][j] }
                }
            }
            if !singular && rows.allSatisfy({ $0[dimension] >= -1e-6 }) && rows.reduce(0, { $0 + $1[dimension] }) < 20 {
                return true
            }
        }
        return false
    }

    // Phase I simplex on the force/moment equations with a bounded total
    // pressure. Only the number of load components determines the basis size.
    private func supports(_ load: [Double], using columns: [[Double]]) -> Bool {
        if columns.count <= 16 { return supportsSmallPatch(load, using: columns) }
        let dimensions = load.count
        let slack = columns.count
        let artificial = slack + 1
        let rhs = artificial + dimensions
        let tolerance = 1e-8
        var rows = Array(repeating: Array(repeating: 0.0, count: rhs + 1), count: dimensions + 1)
        var basis = Array(artificial..<rhs) + [slack]
        for axis in load.indices {
            let sign = load[axis] < 0 ? -1.0 : 1.0
            for j in columns.indices { rows[axis][j] = sign * columns[j][axis] }
            rows[axis][rhs] = abs(load[axis])
            rows[axis][basis[axis]] = 1
        }
        for j in 0...slack { rows[dimensions][j] = 1 }
        // The search includes budget-saturating vertices even when less pressure is feasible.
        rows[dimensions][rhs] = 20 - 1e-6
        while true {
            let remaining = rows.indices.filter { basis[$0] >= artificial }
            if remaining.reduce(0, { $0 + rows[$1][rhs] }) <= 1e-6 {
                let pressure = rows.indices.filter { basis[$0] < slack }
                return pressure.reduce(0, { $0 + rows[$1][rhs] }) < 20
                    && load.indices.allSatisfy { axis in
                        abs(pressure.reduce(0, { $0 + rows[$1][rhs] * columns[basis[$1]][axis] }) - load[axis]) < 1e-6
                    }
            }
            // Bland's pivot rule also handles coplanar and duplicate columns.
            guard let entering = (0..<rhs).first(where: { j in
                !basis.contains(j) && (j >= artificial ? 1.0 : 0.0) - remaining.reduce(0, { $0 + rows[$1][j] }) < -tolerance
            }) else { return false }
            let candidates = rows.indices.filter { rows[$0][entering] > tolerance }
            guard let leaving = candidates.min(by: { a, b in
                let x = rows[a][rhs] / rows[a][entering], y = rows[b][rhs] / rows[b][entering]
                return abs(x - y) <= tolerance ? basis[a] < basis[b] : x < y
            }) else { return false }
            let pivot = rows[leaving][entering]
            let normalized = rows[leaving].map { $0 / pivot }
            for i in rows.indices where i != leaving {
                let multiple = rows[i][entering]
                for j in 0...rhs { rows[i][j] -= multiple * normalized[j] }
            }
            rows[leaving] = normalized
            basis[leaving] = entering
        }
    }

    func testThinPlateContactPushesTowardsTheExposedSurface() throws {
        try CollisionTestSupport.requireMetal()
        let sheet = try plates([0], half: F3(0.010, 0.011, 0.0005))
        let foot = try plates([0], half: F3(0.005, 0.005, 0.002))
        for reversed in [false, true] {
            var scene = PhysicsScene(name: "Press against a thin sheet")
            scene.settings.collisionMargin = 0.0002
            let plate = scene.addBody(size: sheet.size, density: 0, friction: 0, position: .zero,
                                      collisionEnabled: false)
            let tool = scene.addBody(size: foot.size, density: 1, friction: 0, position: F3(0.001, 0, 0.0018),
                                     collisionEnabled: false)
            scene.colliders.append(.init(body: plate, meshSDF: sheet, friction: 0))
            scene.colliders.append(.init(body: tool, meshSDF: foot, friction: 0))
            if reversed { scene.colliders.reverse() }
            let hits = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
            let entering = hits.filter { $0.depth > 0.0001 }
            let normals = entering.map { scene.colliders[Int($0.shapeB)].body == tool ? $0.normal.z : -$0.normal.z }
            XCTAssertTrue(normals.contains { $0 > 0.9 })
            XCTAssertFalse(normals.contains { $0 < -0.9 }, "An inward-facing sample reversed the contact normal: \(normals)")
        }
    }
}
