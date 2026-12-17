// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Collision
import Scene
import XCTest
import simd
@testable import Solver

/// The serial producer and the colored step run one narrow phase (PackedNarrowPhase.metal): for
/// the same shapes and poses they find the same contacts. Each case holds a static shape and a
/// dynamic one at rest without gravity, so both solvers use the same contact margin (the shapes'
/// gaps), and compares every contact's midpoint, normal and distance.
final class SharedNarrowPhaseCrossCheckTests: XCTestCase {
    enum Kind {
        case box(F3)  // full size
        case sphere(Float)  // radius
        case capsule(radius: Float, halfHeight: Float)
        case cylinder(radius: Float, halfHeight: Float)
        case cone(radius: Float, halfHeight: Float)
        case hull([F3])
        case plane
        case mesh(MeshSDF)  // static only
    }

    struct Placed {
        var kind: Kind
        var position: F3
        var rotation = Quat(real: 1, imag: .zero)
    }

    /// A contact as both solvers can state it: the point midway between the surfaces, the normal
    /// from the static shape to the dynamic one, and the signed distance along it.
    struct Contact {
        var point: F3, normal: F3, distance: Float
    }

    static let gap: Float = 0.005

    static func prism(sides: Int, radius: Float, halfHeight: Float) -> [F3] {
        (0..<sides).flatMap { i -> [F3] in
            let a = (Float(i) + 0.25) / Float(sides) * 2 * .pi
            return [F3(radius * cos(a), radius * sin(a), -halfHeight), F3(radius * cos(a), radius * sin(a), halfHeight)]
        }
    }

    static func rotation(_ angle: Float, _ axis: F3) -> Quat { Quat(angle: angle, axis: normalize(axis)) }

    /// The serial scene: collider 0 is static, collider 1 dynamic.
    static func physicsScene(_ fixed: Placed, _ moving: Placed) -> PhysicsScene {
        var scene = PhysicsScene(name: "cross-check")
        scene.settings.gravity = 0
        scene.settings.collisionMargin = 2 * gap
        for (index, placed) in [fixed, moving].enumerated() {
            let density: Float = index == 0 ? 0 : 500
            switch placed.kind {
            case .box(let size):
                scene.addBody(size: size, density: density, friction: 0.5, position: placed.position, rotation: placed.rotation)
            case .sphere(let r):
                scene.addBody(size: F3(repeating: 2 * r), density: density, friction: 0.5, position: placed.position,
                              rotation: placed.rotation, shape: .sphere)
            case .capsule(let r, let h):
                scene.addBody(size: F3(2 * h, r, r), density: density, friction: 0.5, position: placed.position,
                              rotation: placed.rotation, shape: .capsule)
            case .cylinder(let r, let h):
                scene.addBody(size: F3(r, h, 0), density: density, friction: 0.5, position: placed.position,
                              rotation: placed.rotation, shape: .cylinder)
            case .cone(let r, let h):
                scene.addBody(size: F3(r, h, 0), density: density, friction: 0.5, position: placed.position,
                              rotation: placed.rotation, shape: .cone)
            case .hull(let vertices):
                let body = scene.addBody(
                    size: F3(repeating: 0.4), density: density, friction: 0.5, position: placed.position,
                    rotation: placed.rotation, collisionEnabled: false)
                scene.addConvexCollider(body: body, vertices: vertices)
            case .plane:
                scene.addBody(size: F3(8, 8, 0.1), density: 0, friction: 0.5, position: placed.position, rotation: placed.rotation)
                scene.colliders[scene.colliders.count - 1].isInfinitePlane = true
            case .mesh(let field):
                let body = scene.addBody(size: field.size, density: 0, friction: 0.5, position: placed.position,
                                         rotation: placed.rotation, collisionEnabled: false)
                scene.colliders.append(SceneCollider(body: body, meshSDF: field, friction: 0.5))
            }
            scene.colliders[scene.colliders.count - 1].contactGap = gap
        }
        return scene
    }

    func serialContacts(_ scene: PhysicsScene) throws -> [Contact] {
        let producer = try RigidContactGPUProducer(scene: scene)
        let stream = try producer.detectRigidContacts(capacity: 64)
        return (0..<stream.count).map { index in
            let r = stream.records[index]
            func point(_ local: F3, shape: Int32) -> F3 {
                let b = scene.bodies[scene.colliders[Int(shape)].body]
                return b.isDynamic ? b.position + b.rotation.act(local) : local
            }
            var a = point(r.pointA, shape: r.shapeA) + r.normal * r.thicknessA
            var b = point(r.pointB, shape: r.shapeB) - r.normal * r.thicknessB
            var n = r.normal
            if r.shapeA != 0 { (a, b, n) = (b, a, -n) }
            return Contact(point: 0.5 * (a + b), normal: n, distance: dot(b - a, n))
        }
    }

    func coloredContacts(_ scene: PhysicsScene) throws -> [Contact] {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var input = ColoredSceneInput(name: "cross-check")
        input.gravity = .zero
        // The colored step collides the serial producer's hulls, in the same centred frame.
        let hullBase = 0
        let hulls = try scene.collisionHulls { vertices, planes, starts, corners in
            _ = input.addHull(vertices: vertices, facePlanes: planes, faceStart: starts, faceVertices: corners)
        }
        for (index, collider) in scene.colliders.enumerated() {
            let sceneBody = scene.bodies[collider.body]
            let dynamic = sceneBody.isDynamic
            let body = dynamic ? input.bodies.count : -1
            if dynamic {
                input.bodies.append(.init(
                    mass: 1, inertia: [1, 0, 0, 0, 1, 0, 0, 0, 1], centreOfMass: .zero,
                    pose: .init(position: SIMD3<Double>(sceneBody.position),
                                rotation: SIMD4<Double>(SIMD4<Float>(sceneBody.rotation.imag, sceneBody.rotation.real)))))
            }
            let local = Transform(position: hulls.localPositions[index], rotation: collider.localRotation)
            let frame = dynamic ? local : Transform(position: sceneBody.position, rotation: sceneBody.rotation) * local
            let pose = ColoredSceneInput.Pose(
                position: SIMD3<Double>(frame.position),
                rotation: SIMD4<Double>(SIMD4<Float>(frame.rotation.imag, frame.rotation.real)))
            let size = SIMD3<Double>(collider.size)
            var shape: ColoredSceneInput.Shape
            if let field = collider.meshSDF {
                let sourcePose = Transform(position: sceneBody.position, rotation: sceneBody.rotation) * collider.sourceLocalPose
                shape = input.meshSDF(
                    body: body,
                    pose: .init(position: SIMD3<Double>(sourcePose.position),
                                rotation: SIMD4<Double>(SIMD4<Float>(sourcePose.rotation.imag, sourcePose.rotation.real))),
                    field: field, friction: 0.5)
            } else if hulls.indices[index] != UInt32.max {
                shape = .init(body: body, pose: pose, geometry: .convexHull, friction: 0.5)
                shape.hull = hullBase + Int(hulls.indices[index])
            } else if collider.isInfinitePlane {
                shape = ColoredSceneInput.plane(pose: pose, friction: 0.5)
                shape.body = body
            } else {
                switch collider.shape {
                case .box: shape = input.box(body: body, pose: pose, halfExtents: size / 2, friction: 0.5)
                case .sphere: shape = input.sphere(body: body, pose: pose, radius: size.x / 2, friction: 0.5)
                case .capsule:
                    shape = input.capsule(body: body, pose: pose, radius: size.y, halfHeight: size.x / 2, friction: 0.5)
                case .cylinder, .cone, .ellipsoid:
                    shape = input.curved(body: body, pose: pose, kind: collider.shape, size: size, friction: 0.5)
                }
            }
            shape.gap = Double(Self.gap)
            shape.group = 1
            input.shapes.append(shape)
        }
        let packed = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        let command = try solver.step()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        try solver.checkCapacity()
        let maxc = Int(packed.constants["MAXC"]!)
        let raw = solver.buffers[.rawContacts]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        // The step's solve clears the contact count; the fresh buffer holds the one detection's
        // contacts, then zeros.
        let count = (0..<maxc).first { simd_length_squared(raw[$0 * 5 + 1]) == 0 } ?? maxc
        // Raw contacts: point and distance, then the normal from the lower body (the static
        // shape's -1) to the higher.
        return (0..<count).map { k in
            let p = raw[k * 5], n = raw[k * 5 + 1]
            return Contact(point: F3(p.x, p.y, p.z), normal: F3(n.x, n.y, n.z), distance: p.w)
        }
    }

    func check(_ name: String, _ fixed: Placed, _ moving: Placed, expect expected: ClosedRange<Int>,
               file: StaticString = #filePath, line: UInt = #line) throws {
        let scene = Self.physicsScene(fixed, moving)
        let serial = try serialContacts(scene), colored = try coloredContacts(scene)
        XCTAssertTrue(expected.contains(colored.count), "\(name): \(colored.count) colored contacts", file: file, line: line)
        XCTAssertEqual(serial.count, colored.count, "\(name): serial \(serial) colored \(colored)", file: file, line: line)
        var unmatched = serial
        for c in colored {
            let match = unmatched.firstIndex {
                simd_length($0.point - c.point) < 2e-5 && simd_length($0.normal - c.normal) < 2e-5
                    && abs($0.distance - c.distance) < 2e-5
            }
            guard let match else {
                XCTFail("\(name): colored contact \(c) has no serial match in \(unmatched)", file: file, line: line)
                continue
            }
            unmatched.remove(at: match)
        }
    }

    func testBoxPairs() throws {
        let tilt = Self.rotation(0.3, F3(0, 0, 1)) * Self.rotation(0.02, F3(1, 0, 0))
        try check("box on box", Placed(kind: .box(F3(0.6, 0.6, 0.2)), position: .zero),
                  Placed(kind: .box(F3(0.2, 0.3, 0.1)), position: F3(0.03, -0.02, 0.149), rotation: tilt), expect: 2...5)
        try check("box edge on box", Placed(kind: .box(F3(0.6, 0.6, 0.2)), position: .zero),
                  Placed(kind: .box(F3(0.2, 0.2, 0.2)), position: F3(0.01, 0.02, 0.239),
                         rotation: Self.rotation(.pi / 4, F3(1, 0.1, 0))), expect: 1...5)
        try check("sphere on box", Placed(kind: .box(F3(0.6, 0.6, 0.2)), position: .zero),
                  Placed(kind: .sphere(0.05), position: F3(0.1, 0.05, 0.149)), expect: 1...1)
        try check("capsule on box", Placed(kind: .box(F3(0.6, 0.6, 0.2)), position: .zero),
                  Placed(kind: .capsule(radius: 0.03, halfHeight: 0.1), position: F3(0.05, 0, 0.129),
                         rotation: Self.rotation(.pi / 2, F3(0, 1, 0.05))), expect: 1...2)
    }

    func testRoundPairs() throws {
        let lying = Self.rotation(.pi / 2, F3(0, 1, 0))
        try check("capsule along capsule", Placed(kind: .capsule(radius: 0.03, halfHeight: 0.1), position: .zero, rotation: lying),
                  Placed(kind: .capsule(radius: 0.02, halfHeight: 0.06), position: F3(0.04, 0.001, 0.049), rotation: lying),
                  expect: 1...2)
        try check("capsule across capsule", Placed(kind: .capsule(radius: 0.03, halfHeight: 0.1), position: .zero, rotation: lying),
                  Placed(kind: .capsule(radius: 0.02, halfHeight: 0.06), position: F3(0.01, 0.02, 0.049),
                         rotation: Self.rotation(.pi / 2, F3(1, 0, 0))), expect: 1...1)
        try check("sphere on sphere", Placed(kind: .sphere(0.05), position: .zero),
                  Placed(kind: .sphere(0.03), position: F3(0.01, 0.02, 0.0785)), expect: 1...1)
    }

    func testHullPairs() throws {
        let small = Self.prism(sides: 6, radius: 0.1, halfHeight: 0.08)
        let large = Self.prism(sides: 24, radius: 0.12, halfHeight: 0.06)
        let tilt = Self.rotation(0.4, F3(0, 0, 1)) * Self.rotation(0.03, F3(0, 1, 0))
        try check("hull on box", Placed(kind: .box(F3(0.6, 0.6, 0.2)), position: .zero),
                  Placed(kind: .hull(small), position: F3(0.02, 0.01, 0.179), rotation: tilt), expect: 1...5)
        try check("large hull on hull", Placed(kind: .hull(small), position: .zero),
                  Placed(kind: .hull(large), position: F3(0.03, -0.01, 0.139), rotation: tilt), expect: 1...5)
        let largeWithInteriorV0 = [F3.zero] + large
        try check("large hull with interior vertex 0 on hull", Placed(kind: .hull(small), position: .zero),
                  Placed(kind: .hull(largeWithInteriorV0), position: F3(0.03, -0.01, 0.139), rotation: tilt), expect: 1...5)
        try check("sphere on hull", Placed(kind: .hull(small), position: .zero),
                  Placed(kind: .sphere(0.04), position: F3(0.02, 0.01, 0.119)), expect: 1...1)
        try check("capsule on hull", Placed(kind: .hull(large), position: .zero),
                  Placed(kind: .capsule(radius: 0.02, halfHeight: 0.05), position: F3(0.01, 0, 0.079),
                         rotation: Self.rotation(.pi / 2, F3(1, 0.2, 0))), expect: 1...2)

        // Dynamic-dynamic large-hull pair exercises the shallow non-fixed MPR fast path.
        var dynScene = PhysicsScene(name: "dynamic large hull pair")
        dynScene.settings.collisionMargin = 0.004
        dynScene.settings.speculativeContactGapMax = nil
        let bodyA = dynScene.addBody(size: F3(repeating: 0.24), density: 100, friction: 0.5, position: .zero)
        dynScene.colliders[0].collisionEnabled = false
        dynScene.addConvexCollider(body: bodyA, vertices: large, friction: 0.5)
        let bodyB = dynScene.addBody(size: F3(repeating: 0.24), density: 100, friction: 0.5,
                                     position: F3(0.02, -0.01, 0.119), rotation: tilt)
        dynScene.colliders[dynScene.colliders.count - 1].collisionEnabled = false
        dynScene.addConvexCollider(body: bodyB, vertices: largeWithInteriorV0, friction: 0.5)
        let dynSerial = try serialContacts(dynScene)
        XCTAssertTrue((1...5).contains(dynSerial.count), "dynamic large hull pair: \(dynSerial.count) serial contacts")
        for c in dynSerial { XCTAssertGreaterThan(abs(c.normal.z), 0.99, "dynamic large hull normal \(c.normal)") }

        // Shallow dynamic elongated slabs: 10 mm overlap along x, 5 mm overlap along z.
        // The centre ray leaves the Minkowski box through +x, so MPR returns +x; face queries must
        // still win with +z (5 mm) rather than publishing a sideways normal.
        let h = F3(0.5, 0.125, 0.05)
        let corners = [-1, 1].flatMap { x in [-1, 1].flatMap { y in [-1, 1].map { z in F3(Float(x), Float(y), Float(z)) * h } } }
        let slab = corners + [
            F3(0.25, 0, 0), F3(-0.25, 0, 0), F3(0, 0.06, 0), F3(0, -0.06, 0), F3(0, 0, 0.025),
            F3(0, 0, -0.025), F3(0.1, 0.03, 0.01), F3(-0.1, -0.03, -0.01), F3(0.1, -0.03, 0.01),
            F3(-0.1, 0.03, -0.01),
        ]
        var slabs = PhysicsScene(name: "shallow dynamic slabs")
        slabs.settings.collisionMargin = Self.gap
        slabs.settings.speculativeContactGapMax = nil
        for position in [F3.zero, F3(0.99, 0.005, 0.095)] {
            let body = slabs.addBody(size: 2 * h, density: 100, friction: 0.5, position: position)
            slabs.colliders[slabs.colliders.count - 1].collisionEnabled = false
            slabs.addConvexCollider(body: body, vertices: slab, friction: 0.5)
        }
        let slabContacts = try serialContacts(slabs)
        XCTAssertFalse(slabContacts.isEmpty)
        for c in slabContacts { XCTAssertGreaterThan(abs(c.normal.z), 0.99, "slab normal \(c.normal)") }

        // Edge-splitting midpoint at vertex 0 of a 16-sided prism (33 vertices): both top and side
        // loops pass through vertex 0, whose only neighbours are the two top-edge endpoints.
        // Seeding hill-climbing from a true extreme corner must match the linear-scan colored path.
        let sides = 16
        let r: Float = 0.12, hh: Float = 0.06
        let ring: [F3] = (0..<sides).map { i in
            let a = Float(i) * (2 * .pi / Float(sides))
            return F3(r * cos(a), r * sin(a), 0)
        }
        let mid01 = 0.5 * (ring[0] + ring[1]) + F3(0, 0, hh)
        var splitVerts: [F3] = [mid01]
        for p in ring { splitVerts.append(p + F3(0, 0, hh)) }  // 1...sides (top)
        for p in ring { splitVerts.append(p - F3(0, 0, hh)) }  // sides+1...2*sides (bottom)
        var loopPlanes: [SIMD4<Float>] = []
        var loopStarts: [UInt32] = [0]
        var loopIndices: [UInt32] = []
        // Top face: [1, 0, 2, 3, ..., sides]
        loopPlanes.append(SIMD4(0, 0, 1, hh))
        loopIndices.append(1)
        loopIndices.append(0)
        for i in 2...sides { loopIndices.append(UInt32(i)) }
        loopStarts.append(UInt32(loopIndices.count))
        // Bottom face (CW from +z = CCW from -z)
        loopPlanes.append(SIMD4(0, 0, -1, hh))
        for i in stride(from: sides - 1, through: 0, by: -1) { loopIndices.append(UInt32(sides + 1 + i)) }
        loopStarts.append(UInt32(loopIndices.count))
        // Side faces
        for i in 0..<sides {
            let j = (i + 1) % sides
            let mid = 0.5 * (ring[i] + ring[j])
            let n = simd_normalize(mid)
            loopPlanes.append(SIMD4(n.x, n.y, 0, dot(n, ring[i])))
            let ti = UInt32(1 + i), tj = UInt32(1 + j)
            let bi = UInt32(sides + 1 + i), bj = UInt32(sides + 1 + j)
            if i == 0 {
                loopIndices += [ti, bi, bj, tj, 0]
            } else {
                loopIndices += [ti, bi, bj, tj]
            }
            loopStarts.append(UInt32(loopIndices.count))
        }
        let splitLoops = ConvexFaceLoops(planes: loopPlanes, starts: loopStarts, indices: loopIndices)
        var splitScene = PhysicsScene(name: "edge-splitting midpoint v0")
        splitScene.settings.collisionMargin = Self.gap
        splitScene.settings.speculativeContactGapMax = nil
        _ = splitScene.addBody(size: F3(0.6, 0.6, 0.2), density: 0, friction: 0.5, position: .zero)
        let splitBody = splitScene.addBody(size: F3(0.24, 0.24, 0.12), density: 100, friction: 0.5,
                                           position: F3(0.01, -0.01, 0.159))
        splitScene.colliders.removeLast()
        splitScene.addConvexCollider(body: splitBody, vertices: splitVerts, friction: 0.5)
        splitScene.colliders[splitScene.colliders.count - 1].convexFaceLoops = splitLoops
        let splitSerial = try serialContacts(splitScene)
        let splitColored = try coloredContacts(splitScene)
        XCTAssertEqual(splitSerial.count, 4, "edge-splitting midpoint v0 must find 4 bottom contacts")
        XCTAssertEqual(splitSerial.count, splitColored.count, "serial \(splitSerial) vs colored \(splitColored)")
        for c in splitSerial {
            XCTAssertGreaterThan(c.normal.z, 0.99, "edge-splitting midpoint v0 normal \(c.normal)")
            XCTAssertEqual(c.distance, -0.001, accuracy: 5e-5)
        }
    }

    /// A mesh plate (two triangles a face) under every convex kind: each triangle runs the shared
    /// narrow phase in both solvers' mesh passes.
    func testMeshTrianglePairs() throws {
        let h = F3(0.15, 0.12, 0.02)
        let corners = [-h.z, h.z].flatMap { z in [F3(-h.x, -h.y, z), F3(h.x, -h.y, z), F3(h.x, h.y, z), F3(-h.x, h.y, z)] }
        var faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        for i in 0..<4 {
            let j = (i + 1) % 4
            faces += [(i, j, j + 4), (i, j + 4, i + 4)]
        }
        let plate = try MeshSDF(mesh: .init(vertices: corners, normals: [], triangles: faces), resolution: 48)
        let small = Self.prism(sides: 6, radius: 0.05, halfHeight: 0.04)
        let top = h.z - 0.001
        let tilt = Self.rotation(0.3, F3(0, 0, 1)) * Self.rotation(0.02, F3(1, 0, 0))
        // The deepest point of each shape: 1 mm into the face, plus what its tilt lowers it.
        let cases: [(String, Placed, ClosedRange<Int>, Float)] = [
            ("sphere on mesh", Placed(kind: .sphere(0.04), position: F3(0.02, 0.01, top + 0.04)), 1...2, -0.001),
            ("box on mesh", Placed(kind: .box(F3(0.1, 0.08, 0.06)), position: F3(0.01, -0.02, top + 0.03), rotation: tilt),
             3...16, -0.001 - 0.04 * sin(0.02) + 0.03 * (1 - cos(0.02))),
            ("hull on mesh", Placed(kind: .hull(small), position: F3(-0.01, 0.02, top + 0.04), rotation: tilt), 3...16, -0.00196),
            ("capsule on mesh", Placed(kind: .capsule(radius: 0.02, halfHeight: 0.05), position: F3(0.01, 0, top + 0.02),
                                       rotation: Self.rotation(.pi / 2, F3(0, 1, 0.05))), 1...8, -0.00122),
            ("cylinder on mesh", Placed(kind: .cylinder(radius: 0.04, halfHeight: 0.03), position: F3(0.02, 0.01, top + 0.03),
                                        rotation: Self.rotation(0.05, F3(1, 0, 0))), 1...16,
             -0.001 - 0.04 * sin(0.05) + 0.03 * (1 - cos(0.05))),
            ("cone on mesh", Placed(kind: .cone(radius: 0.04, halfHeight: 0.03), position: F3(-0.02, 0.01, top + 0.03)), 1...16, -0.001),
        ]
        for (name, moving, expected, depth) in cases {
            let scene = Self.physicsScene(Placed(kind: .mesh(plate), position: .zero), moving)
            let serial = try serialContacts(scene), colored = try coloredContacts(scene)
            XCTAssertTrue(expected.contains(serial.count), "\(name): \(serial.count) serial contacts")
            XCTAssertEqual(serial.count, colored.count, "\(name): serial \(serial) colored \(colored)")
            // Every contact pushes the shape up off the plate's top face.
            for c in serial { XCTAssertGreaterThan(c.normal.z, 0.99, "\(name): \(c)") }
            XCTAssertEqual(serial.map(\.distance).min() ?? 0, depth, accuracy: 5e-5, "\(name) depth")
            for c in colored {
                XCTAssertTrue(serial.contains {
                    simd_length($0.point - c.point) < 1e-4 && simd_length($0.normal - c.normal) < 1e-4
                        && abs($0.distance - c.distance) < 1e-4
                }, "\(name): colored contact \(c) has no serial match in \(serial)")
            }
        }
    }

    func testCurvedAndPlanePairs() throws {
        let small = Self.prism(sides: 6, radius: 0.1, halfHeight: 0.08)
        try check("cylinder on box", Placed(kind: .box(F3(0.6, 0.6, 0.2)), position: .zero),
                  Placed(kind: .cylinder(radius: 0.05, halfHeight: 0.04), position: F3(0.02, 0, 0.139),
                         rotation: Self.rotation(0.05, F3(1, 0, 0))), expect: 1...5)
        try check("cone on hull", Placed(kind: .hull(small), position: .zero),
                  Placed(kind: .cone(radius: 0.05, halfHeight: 0.04), position: F3(0.01, 0.02, 0.119),
                         rotation: Self.rotation(.pi, F3(1, 0, 0.1))), expect: 1...5)
        try check("hull on plane", Placed(kind: .plane, position: .zero),
                  Placed(kind: .hull(small), position: F3(0, 0, 0.079), rotation: Self.rotation(0.04, F3(1, 1, 0))),
                  expect: 1...4)
        try check("box on plane", Placed(kind: .plane, position: .zero),
                  Placed(kind: .box(F3(0.2, 0.3, 0.1)), position: F3(0, 0, 0.049), rotation: Self.rotation(0.3, F3(0, 0, 1))),
                  expect: 4...4)
        try check("cylinder on plane", Placed(kind: .plane, position: .zero),
                  Placed(kind: .cylinder(radius: 0.05, halfHeight: 0.04), position: F3(0, 0, 0.039)), expect: 1...4)
    }
}
