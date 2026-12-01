// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Assets
import Scene
import Solver
import XCTest

final class USDAImporterTests: XCTestCase {
    func testImportsAdhesiveCollisionShape() throws {
        let source = """
            #usda 1.0
            def Cube "magnet" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            ) {
                float newton:steel:adhesion = 6.25
            }
            def Cube "plain" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            ) {}
            """
        let scene = try USDAImporter().load(text: source).scene
        let geoms = scene.shapes.filter { ["/magnet", "/plain"].contains($0.name) }
        XCTAssertEqual(geoms.map(\.adhesion), [6.25, 0])
    }

    func testMeshCanOptIntoSignedDistanceCollision() throws {
        let source = """
            #usda 1.0
            (
                metersPerUnit = 1
                upAxis = "Z"
            )
            def Mesh "tetrahedron" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            ) {
                point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
                int[] faceVertexCounts = [3, 3, 3, 3]
                int[] faceVertexIndices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]
                custom int steel:sdfResolution = 16
                custom float steel:sdfPadding = 0.2
            }
            """
        let shape = try XCTUnwrap(USDAImporter().load(text: source).scene.shapes.first { $0.name == "/tetrahedron" })
        guard case let .meshSDF(field) = shape.geometry else { return XCTFail("expected mesh SDF geometry") }
        XCTAssertEqual(field.voxelSize, 1.0 / 16)
        XCTAssertTrue(field.topology.isClosedManifold)
        XCTAssertLessThan(try XCTUnwrap(field.sample(SIMD3(repeating: -0.25))).distance, 0)
    }

    func testDisabledMeshCollisionSkipsCookingAndKeepsTheVisual() throws {
        let source = """
            #usda 1.0
            def Mesh "sheet" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
                bool physics:collisionEnabled = false
                point3f[] points = [(0, 0, 0), (0.0001, 0, 0), (0, 0.0001, 0)]
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                custom int steel:sdfResolution = 256
            }
            """
        let scene = try USDAImporter().load(text: source).scene
        XCTAssertFalse(scene.shapes.contains { $0.name == "/sheet" })
        XCTAssertEqual(scene.visuals.count, 1)
        guard case let .mesh(mesh) = scene.visuals[0].geometry else { return XCTFail("expected the mesh visual") }
        XCTAssertEqual(mesh.positions.count, 3)
    }

    func testMeshSDFRejectsNonnumericAuthoredProperties() {
        for (authored, attribute) in [
            (#"custom string steel:sdfResolution = "16""#, "steel:sdfResolution"),
            (#"custom int steel:sdfResolution = 16 custom token steel:sdfPadding = "true""#, "steel:sdfPadding"),
        ] {
            let source = """
                #usda 1.0
                def Mesh "sheet" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
                    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                    \(authored)
                }
                """
            XCTAssertThrowsError(try USDAImporter().load(text: source)) { error in
                XCTAssertTrue(String(describing: error).contains(attribute), "\(error)")
            }
        }
    }

    func testOpenSDFSheetRequiresInertiaOnlyForADynamicBody() throws {
        func sheet(schemas: String, mass: String = "") -> String {
            """
            #usda 1.0
            (
                metersPerUnit = 1
                upAxis = "Z"
            )
            def Mesh "sheet" (prepend apiSchemas = [\(schemas)]) {
                point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                custom int steel:sdfResolution = 16
                \(mass)
            }
            """
        }
        let fixed = #""PhysicsCollisionAPI""#
        let dynamic = #""PhysicsCollisionAPI", "PhysicsRigidBodyAPI", "PhysicsMassAPI""#
        let fixedScene = try USDAImporter().load(text: sheet(schemas: fixed)).scene
        let fixedShape = try XCTUnwrap(fixedScene.shapes.first { $0.name == "/sheet" })
        guard case .meshSDF = fixedShape.geometry else { return XCTFail("expected the static SDF collider") }
        let massOnly = sheet(schemas: dynamic, mass: "float physics:mass = 2")
        XCTAssertThrowsError(try USDAImporter().load(text: massOnly))
        var options = USDAImporter.Options()
        options.missingInertia = .computeOrPlaceholder()
        let fallback = try USDAImporter(options: options).load(text: massOnly)
        let body = try XCTUnwrap(fallback.scene.bodies.first)
        XCTAssertEqual(body.mass, 2)
        XCTAssertGreaterThan(body.inertia[0], 0)
        let authored = try USDAImporter().load(text: sheet(schemas: dynamic, mass: """
            float physics:mass = 2
            float3 physics:diagonalInertia = (3, 3, 3)
            """))
        XCTAssertEqual(authored.scene.bodies.first?.inertia[0], 3)
    }

    func testPhysicsSchemaSubset() throws {
        let asset = try USDAImporter().load(fixtures.appendingPathComponent("pendulum_and_cube.usda"))
        let d = asset.scene
        XCTAssertEqual(d.bodies.map(\.name), ["base", "link", "box"])
        XCTAssertEqual(d.gravity.z, -9.81, accuracy: 1e-6)
        XCTAssertEqual(d.bodies[0].mass, 5)
        XCTAssertEqual(d.bodies[1].inertia[8], 0.001, accuracy: 1e-9)
        // The box takes its mass from its scaled volume at 1000 kg/m^3.
        XCTAssertEqual(d.bodies[2].mass, 1000 * 0.1 * 0.2 * 0.1, accuracy: 1e-6)
        let hinge = try XCTUnwrap(d.joint(named: "hinge"))
        let dof = d.joints[hinge].dofs[0]
        XCTAssertEqual(dof.axis, SIMD3(0, 1, 0))
        XCTAssertEqual(dof.upper, .pi / 2, accuracy: 1e-6)  // degrees to radians
        XCTAssertEqual(dof.drive?.stiffness ?? 0, 180 / .pi, accuracy: 1e-6)  // per degree to per radian
        XCTAssertEqual(dof.drive?.targetPosition ?? 0, .pi / 6, accuracy: 1e-6)
        XCTAssertEqual(d.joints[hinge].position?[0] ?? 1, 0, accuracy: 1e-9)  // authored poses agree with q = 0
        XCTAssertEqual(d.joints.map(\.kind), [.fixed, .revolute, .free])  // the box floats
        let box = try XCTUnwrap(d.shapes.first { $0.body == 2 })
        XCTAssertEqual(box.material.friction, 0.9)
        XCTAssertEqual(box.geometry, .box(halfExtents: SIMD3(0.05, 0.1, 0.05)))
        XCTAssertTrue(asset.report.ignored.contains { $0.attribute == "physics:breakForce" })
        XCTAssertTrue(asset.report.ignored.contains { $0.attribute == "physics:staticFriction" })

        let c = try SceneCompiler.compile(d, options: SceneCompileOptions(lenient: true))
        XCTAssertEqual(c.dof(ofJoint: "hinge"), 0)
        let out = try c.run(frames: 120, on: .cpu)
        XCTAssertTrue(out.finite)
        // The drive pulls the link towards 30 degrees against gravity; the box lands on the plane.
        XCTAssertGreaterThan(out.state.q[0], 0.05)
        let boxZ = out.state.q[3]
        XCTAssertEqual(boxZ, 0.05, accuracy: 0.01)
    }

    func testErrorsNameFileAndPrim() {
        XCTAssertThrowsError(
            try USDAImporter().load(
                text: "#usda 1.0\ndef Xform \"a\" {\n  double3 xformOp:translate = (0, 0\n}", file: "s.usda")
        ) {
            guard case .malformed(file: "s.usda", _, _, _) = $0 as? AssetImportError else { return XCTFail("\($0)") }
        }
        XCTAssertThrowsError(try USDAImporter().load(text: "not usd", file: "s.usda"))
        let joint = """
            #usda 1.0
            def PhysicsRevoluteJoint "j" { rel physics:body1 = </missing> }
            """
        XCTAssertThrowsError(try USDAImporter().load(text: joint, file: "s.usda")) {
            guard case .structure(file: "s.usda", element: "/j", reason: _) = $0 as? AssetImportError else {
                return XCTFail("\($0)")
            }
        }
        XCTAssertThrowsError(try USDAImporter().load(URL(fileURLWithPath: "/tmp/robot.usdc")))
    }
}
