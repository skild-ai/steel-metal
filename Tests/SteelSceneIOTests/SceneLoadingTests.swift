// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import XCTest
@testable import SteelSceneIO

// Expected values were read from the same files with Python's json and struct modules
// (scene.bin is little-endian float32/uint32 at byte offsets given by {off, n}).

final class SceneLoadingTests: XCTestCase {
    func testD6CountsLayoutAndOlderExportDefaults() throws {
        let scene = try Fixtures.load("d6")
        let d = scene.document
        XCTAssertEqual(d.demo, "d6")
        XCTAssertEqual(d.fps, 60)
        XCTAssertEqual(d.substeps, 4)
        XCTAssertEqual(d.iterations, 12)
        XCTAssertEqual(d.gravity, SceneVec3(0, 0, -9.81))
        XCTAssertEqual(scene.substepDuration, 1.0 / 240.0, accuracy: 1e-15)

        XCTAssertEqual(scene.bodies.count, 4)
        XCTAssertEqual(scene.bodies.mass[1], 0.3272492587566376)
        XCTAssertEqual(
            scene.bodies.inertia[1].diagonal,
            SIMD3(0.0030914831440895796, 0.0030914831440895796, 0.00010022008791565895))
        XCTAssertTrue(scene.bodies.inertia[1].isDiagonal)
        XCTAssertEqual(scene.bodies.q[2].position, SIMD3(0.24089597165584564, 0.33310768008232117, 0.6279540061950684))
        XCTAssertEqual(scene.bodies.q[2].rotation.w, 0.9638482332229614)
        // This older export has no kinematic/no_gravity arrays: none kinematic, all with gravity.
        XCTAssertNil(scene.bodies.kinematic)
        XCTAssertFalse(scene.bodies.isKinematic(0))
        XCTAssertTrue(scene.bodies.hasGravity(3))
        XCTAssertNil(d.mimics)

        let j = scene.joints
        XCTAssertEqual(j.count, 4)
        XCTAssertEqual((0..<4).map(j.kind), [.d6, .ball, .d6, .d6])
        XCTAssertEqual(j.coordCount, 12)
        XCTAssertEqual(j.dofCount, 11)
        XCTAssertEqual(j.dofDim?[0], SceneDofDim(linear: 2, angular: 1))
        XCTAssertEqual(j.coordRange(1), 3..<7)  // ball: a quaternion
        XCTAssertEqual(j.dofRange(1), 3..<6)
        XCTAssertEqual(Array(j.q[3..<7]), [0, 0, 0, 1])
        XCTAssertEqual(j.lower[6], -0.15000000596046448)
        XCTAssertTrue(j.isLimited(dof: 6))
        XCTAssertFalse(j.isLimited(dof: 3))  // ball dofs carry +-1e10
        XCTAssertNil(j.velocityLimit(dof: 0))  // 1e6 is unlimited
        XCTAssertEqual(j.targetQ?[0], 0.25)  // coordinate layout
        XCTAssertEqual(j.targetMode?[0..<4], [1, 1, 1, 0])
        XCTAssertEqual(j.xP[3].position, SIMD3(0.30000001192092896, -0.25, 0.800000011920929))
        XCTAssertEqual(j.articulationGroups().articulations, [[0, 1], [2], [3]])

        XCTAssertEqual(scene.shapes.count, 6)
        XCTAssertTrue(scene.shapes[0].isPlane)
        XCTAssertEqual(scene.shapes[0].geoType, .plane)
        XCTAssertNil(scene.shapes[0].group)  // older export: no group key on the plane
        XCTAssertEqual(scene.shapes[0].resolvedGroup, -1)
        XCTAssertEqual(scene.shapes[0].resolvedCondim, 3)
        XCTAssertEqual(scene.shapes[1].geoType, .box)
        XCTAssertEqual(scene.shapes[2].prim, ScenePrimitive(kind: 2, r: 0.02500000037252903, h: 0.15000000596046448))
        XCTAssertEqual(d.filters, [SceneShapePair(1, 2)])
        XCTAssertTrue(scene.targets.isEmpty)
        XCTAssertEqual(scene.solver.enableJointLimits, true)
        XCTAssertEqual(scene.solver.enableJointFriction, false)
    }

    func testD6Hulls() throws {
        let scene = try Fixtures.load("d6")
        XCTAssertEqual(scene.hulls.count, 5)
        XCTAssertNil(scene.hull(ofShape: 0))
        let box = try XCTUnwrap(scene.hull(ofShape: 1))
        XCTAssertEqual(box.vertices.count, 8)
        XCTAssertEqual(box.faceCount, 6)
        XCTAssertEqual(box.vertices[0], SIMD3(-0.08, -0.08, -0.03))
        XCTAssertEqual(box.facePlanes[0], SIMD4(0, 0, -1, 0.03))
        XCTAssertEqual(box.faceStart, [0, 4, 8, 12, 16, 20, 24])
        XCTAssertEqual(Array(box.face(0)), [4, 0, 2, 6])
        // Every vertex lies on or behind every face plane.
        for plane in box.facePlanes {
            for v in box.vertices {
                XCTAssertLessThanOrEqual(plane.x * v.x + plane.y * v.y + plane.z * v.z - plane.w, 1e-6)
            }
        }
        let capsule = try XCTUnwrap(scene.hull(ofShape: 2))
        XCTAssertEqual(capsule.vertices.count, 74)
        XCTAssertEqual(capsule.faceCount, 84)
        XCTAssertEqual(capsule.vertices.map(\.z).max()!, 0.175, accuracy: 1e-6, "half height 0.15 + radius 0.025")
    }

    func testLinkagesMimicsAndLoopClosure() throws {
        let scene = try Fixtures.load("linkages")
        let j = scene.joints
        XCTAssertEqual(scene.bodies.count, 6)
        XCTAssertEqual(j.count, 7)
        XCTAssertTrue((0..<7).allSatisfy { j.kind($0) == .revolute })
        XCTAssertEqual(j.mimic(of: 1)?.leader, 0)
        XCTAssertEqual(j.mimic(of: 1)?.coefficients, SceneMimicCoefficients(c0: 0, c1: -1))
        XCTAssertEqual(j.mimic(of: 2)?.coefficients, SceneMimicCoefficients(c0: 0, c1: 0.5))
        XCTAssertNil(j.mimic(of: 0))
        let groups = j.articulationGroups()
        XCTAssertEqual(groups.articulations, [[0, 1, 2], [3, 4, 5]])
        XCTAssertEqual(groups.loopJoints, [6])
        XCTAssertEqual(j.articulationStart, [0, 3, 7])
        // The crank: a velocity drive at 2 rad/s with kd 5.
        XCTAssertEqual(j.targetQd(dof: 3), 2)
        XCTAssertEqual(j.kd[3], 5)
        XCTAssertEqual(j.ke[3], 0)
        XCTAssertEqual(scene.document.filters, [SceneShapePair(7, 8), SceneShapePair(8, 9)])
        XCTAssertEqual(scene.shapes.count, 10)
        XCTAssertEqual(scene.hulls.count, 5)
    }

    func testRagdollFloatingBaseAndTwist() throws {
        let scene = try Fixtures.load("ragdoll")
        let j = scene.joints
        XCTAssertEqual(scene.bodies.count, 10)
        XCTAssertEqual(j.count, 10)
        XCTAssertEqual(j.kind(0), .free)
        XCTAssertEqual(j.parent[0], -1)
        XCTAssertEqual(j.coordCount, 26)
        XCTAssertEqual(j.dofCount, 25)
        XCTAssertEqual(j.kind(1), .d6)
        XCTAssertEqual(j.dofDim?[1], SceneDofDim(linear: 0, angular: 3))
        XCTAssertEqual(j.kind(3), .revolute)
        // Free joint coordinates: the torso origin's world pose (px py pz qx qy qz qw).
        XCTAssertEqual(
            Array(j.q[0..<7]),
            [
                -0.05000000074505806, 0, 0.949999988079071, 0.19249318540096283,
                0.24247236549854279, -0.04915158078074455, 0.9495987296104431,
            ])
        XCTAssertEqual(scene.bodies.mass[0], 5.13126802444458)
        XCTAssertEqual(scene.bodies.initialTwist(0), SceneTwist(linear: SIMD3(2, 0, 0.3), angular: SIMD3(0, 4, 0)))
        XCTAssertEqual(scene.document.filters.count, 9)
        XCTAssertEqual(scene.document.targetsHeld, false)
        XCTAssertEqual(j.articulationGroups().articulations.count, 1)
        XCTAssertEqual(scene.hulls.count, 10)
        XCTAssertEqual(scene.bodies.label?[0], "body_0")
    }

    func testKinematicBodiesAndGravityFlags() throws {
        let scene = try Fixtures.load("kinematic")
        let b = scene.bodies
        XCTAssertEqual(b.count, 12)
        XCTAssertTrue(b.isKinematic(0))
        XCTAssertFalse(b.isKinematic(1))
        XCTAssertFalse(b.hasGravity(11))
        XCTAssertTrue(b.hasGravity(0))
        XCTAssertEqual(b.initialTwist(0).angular, SIMD3(0, 0, 1.2))
        XCTAssertEqual(b.mass[0], 1.0079998970031738)
        XCTAssertTrue((0..<12).allSatisfy { scene.joints.kind($0) == .free })
        XCTAssertEqual(scene.joints.coordCount, 84)
        XCTAssertEqual(scene.shapes[1].ke, 2500)
        XCTAssertEqual(scene.shapes[1].resolvedWorld, -1)
        XCTAssertEqual(scene.shapes.count, 13)
        XCTAssertEqual(scene.hulls.count, 3)
    }

    func testLoadFrictionSteelArraysAndSolver() throws {
        let scene = try Fixtures.load("load_friction")
        XCTAssertEqual(scene.joints.frictionLoadCoefficient(dof: 1), 0.4000000059604645)
        XCTAssertEqual(scene.joints.frictionLoadCoefficient(dof: 0), 0)
        XCTAssertEqual(scene.bodies.angularDamping?.compactMap { $0 }, [0.05000000074505806, 0.05000000074505806])
        XCTAssertEqual(scene.bodies.maxLinearVelocity?.count, 2)
        XCTAssertEqual(scene.bodies.maxLinearVelocity?[0], .some(nil), "null means unbounded")
        XCTAssertEqual(scene.solver.enableJointFriction, true)
        XCTAssertNil(scene.joints.springStiffness)
        XCTAssertEqual(scene.joints.springStiffness(dof: 0), 0)
    }

    func testSyntheticTargetsAndSolverOptions() throws {
        let scene = try Fixtures.load("synthetic_driven")
        let t = scene.targets
        XCTAssertEqual(t.frames, 3)
        XCTAssertEqual(t.driven, 2)
        XCTAssertEqual(t.integralCount, 1)
        XCTAssertFalse(t.held)
        XCTAssertEqual(t.values, [0, 0, 0.5, -0.25, 1, -0.5])
        XCTAssertEqual(t.value(frame: 2, dof: 1), -0.5)
        XCTAssertEqual(t.sample(atFrame: 1.5), [0.75, -0.375])
        XCTAssertEqual(t.sample(atFrame: -3), [0, 0])
        XCTAssertEqual(t.sample(atFrame: 99), [1, -0.5])
        var held = t
        held.held = true
        XCTAssertEqual(held.sample(atFrame: 1.5), [0.5, -0.25])

        XCTAssertEqual(scene.document.substeps, 8)
        XCTAssertEqual(scene.solver.driveMode, "rows")
        XCTAssertEqual(scene.solver.contactRegularization, 0.005)
        XCTAssertEqual(scene.document.control?["type"], .string("fader"))
        XCTAssertEqual(scene.joints.springRef(dof: 1), 0.25)
        XCTAssertEqual(scene.joints.passiveDamping(dof: 1), 0.1)
        XCTAssertFalse(scene.bodies.hasGravity(1))
        // Both links share one hull reference.
        XCTAssertEqual(scene.hulls.count, 1)
        XCTAssertEqual(scene.shapeHull, [nil, 0, 0])
    }

    func testRenderingIsSeparateAndReadable() throws {
        let scene = try Fixtures.load("synthetic_driven")
        let r = scene.rendering
        XCTAssertEqual(r.document.visuals.count, 3)
        XCTAssertEqual(r.document.mouseDrag, .all)
        XCTAssertEqual(r.document.camera, SceneCamera(eye: SceneVec3(1, -2, 1), target: SceneVec3(0, 0, 0.5)))
        XCTAssertEqual(r.document.shapeStyles.count, 3)
        XCTAssertEqual(r.document.shapeStyles[2].visible, false)
        XCTAssertEqual(r.document.shapeStyles[1].color, SceneVec3(0.9, 0.6, 0.2))

        let inline = try XCTUnwrap(r.mesh(ofVisual: 0))
        XCTAssertEqual(inline.positions, [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1])
        XCTAssertEqual(inline.indices, [0, 1, 2, 0, 2, 3])
        XCTAssertEqual(inline.uvs, [0, 0, 1, 0, 0, 1, 1, 1])

        let shared = try XCTUnwrap(r.mesh(ofVisual: 1))
        XCTAssertEqual(shared.positions, [0, 0, 0, 2, 0, 0, 0, 2, 0])
        XCTAssertEqual(shared.indices, [0, 1, 2])
        XCTAssertEqual(shared.uvs, [0, 0, 1, 0, 0, 1], "UVs start at the 4-byte boundary after 6 bytes of u16 indices")
        XCTAssertTrue(shared.crease)

        XCTAssertNil(try r.mesh(ofVisual: 2))
        let hull = try XCTUnwrap(r.hull(ofVisual: 2))
        XCTAssertEqual(hull.vertices.count, 8)
        XCTAssertTrue(hull.facePlanes.isEmpty, "visual hulls carry no face planes")

        // Scenes without visuals still expose shape colors.
        let d6 = try Fixtures.load("d6")
        XCTAssertTrue(d6.rendering.document.visuals.isEmpty)
        XCTAssertEqual(d6.rendering.document.camera?.eye, SceneVec3(0.9, -2.0, 1.3))
    }

    func testLoadAcceptsTheJSONFileURL() throws {
        let scene = try SteelScene.load(from: Fixtures.url("d6").appendingPathComponent("scene.json"))
        XCTAssertEqual(scene.bodies.count, 4)
    }

    func testJointTypeCodesMatchTheFile() throws {
        let scene = try Fixtures.load("d6")
        for (name, code) in scene.document.jointTypeNames ?? [:] {
            XCTAssertEqual(SceneJointType(rawValue: code)?.newtonName, name)
        }
        for (name, code) in scene.document.geoTypeNames ?? [:] {
            XCTAssertEqual(SceneGeoType(rawValue: code)?.newtonName, name)
        }
    }

    /// Loads every scene of a steel-webgpu checkout when STEEL_WEBGPU_SCENES points at its
    /// assets/scenes folder (not run by default; the corpus includes third-party models).
    func testExternalCorpusWhenConfigured() throws {
        guard let path = ProcessInfo.processInfo.environment["STEEL_WEBGPU_SCENES"] else {
            throw XCTSkip("set STEEL_WEBGPU_SCENES to a steel-webgpu assets/scenes folder")
        }
        let root = URL(fileURLWithPath: path)
        let names = try FileManager.default.contentsOfDirectory(atPath: path).sorted()
        var loaded = 0
        for name in names
        where FileManager.default.fileExists(
            atPath: root.appendingPathComponent(name).appendingPathComponent("scene.json").path)
        {
            let scene = try SteelScene.load(from: root.appendingPathComponent(name))
            for i in scene.rendering.document.visuals.indices {
                _ = try scene.rendering.mesh(ofVisual: i)
                _ = try scene.rendering.hull(ofVisual: i)
            }
            loaded += 1
        }
        XCTAssertGreaterThan(loaded, 0)
    }
}
