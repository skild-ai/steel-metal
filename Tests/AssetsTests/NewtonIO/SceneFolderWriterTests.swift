// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import Metal
import Scene
import Solver
import XCTest

final class SceneFolderWriterTests: XCTestCase {
    func testMovedFolderReopensAfterRemovingMJCFAndMesh() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let source = root.appendingPathComponent("source")
        let elsewhere = root.appendingPathComponent("elsewhere")
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        try fm.createDirectory(at: elsewhere, withIntermediateDirectories: false)
        let obj = """
            v 0 0 0
            v .1 0 0
            v 0 .2 0
            v 0 0 .3
            f 1 3 2
            f 1 2 4
            f 1 4 3
            f 2 3 4
            """
        try Data(obj.utf8).write(to: source.appendingPathComponent("tip.obj"))
        let model = source.appendingPathComponent("arm.xml")
        let xml = """
            <mujoco model="desk"><asset><mesh name="tip" file="tip.obj"/></asset><worldbody>
              <body name="base" pos=".2 0 1"><geom name="table" type="box" size=".2 .1 .05"/>
                <body name="arm" pos=".05 0 .1"><joint name="hinge" type="hinge" axis="0 1 0"/>
                  <geom name="link" type="mesh" mesh="tip" rgba=".2 .3 .4 1"/>
                </body>
              </body>
            </worldbody></mujoco>
            """
        try Data(xml.utf8).write(to: model)
        var original = try MJCFImporter().load(model).scene
        let hinge = try XCTUnwrap(original.joints.firstIndex { $0.name == "hinge" })
        original.joints[hinge].position = [0.35]
        original.joints[hinge].velocity = [-0.2]
        original.joints[hinge].dofs[0].drive = .init(
            stiffness: 10, damping: 2, targetPosition: 0.6, targetVelocity: 0.1)
        original.joints[hinge].dofs[0].upper = 1.25
        original.actuators = [.init(name: "servo", joint: hinge, kind: .position, controlRange: -0.8...0.8)]
        original.camera = .init(eye: SIMD3(2, 3, 4), target: SIMD3(0, 0, 1))
        for i in original.shapes.indices where original.shapes[i].body != nil { original.shapes[i].object = "desk" }
        for i in original.visuals.indices { original.visuals[i].object = "desk" }
        let saved = root.appendingPathComponent("saved")
        try SceneFolderWriter.write(original, to: saved)
        let moved = elsewhere.appendingPathComponent("renamed")
        try fm.moveItem(at: saved, to: moved)
        try fm.removeItem(at: source)
        XCTAssertEqual(Set(try fm.contentsOfDirectory(atPath: moved.path)), ["scene.json", "scene.bin"])
        let folder = try SteelScene.load(from: moved)
        let restored = try NewtonSceneConversion.description(of: folder).description
        XCTAssertEqual(restored.name, original.name)
        XCTAssertEqual(restored.actuators, original.actuators)
        XCTAssertEqual(restored.camera, original.camera)
        XCTAssertEqual(restored.bodies.count, 2)
        XCTAssertEqual(restored.bodies.map(\.name), original.bodies.map(\.name))
        XCTAssertEqual(restored.bodies.map(\.mass), original.bodies.map(\.mass))
        XCTAssertEqual(restored.bodies.map(\.inertia), original.bodies.map(\.inertia))
        XCTAssertEqual(restored.joints.map(\.name), original.joints.map(\.name))
        XCTAssertEqual(restored.joints.map(\.kind), original.joints.map(\.kind))
        XCTAssertEqual(restored.joints.map(\.parentFrame), original.joints.map(\.parentFrame))
        XCTAssertEqual(restored.joints[hinge].position, [0.35])
        XCTAssertEqual(restored.joints[hinge].velocity, [-0.2])
        XCTAssertEqual(restored.shapes.count, 3)  // Table, mesh and the ground plane added by the importer.
        XCTAssertEqual(restored.shapes.map(\.name), original.shapes.map(\.name))
        XCTAssertEqual(restored.shapes.map(\.pose), original.shapes.map(\.pose))
        XCTAssertEqual(restored.shapes.map(\.geometry), original.shapes.map(\.geometry))
        XCTAssertEqual(restored.shapes.map(\.body), original.shapes.map(\.body))
        XCTAssertEqual(restored.shapes.map(\.visible), original.shapes.map(\.visible))
        XCTAssertEqual(restored.shapes.map(\.object), original.shapes.map(\.object))
        XCTAssertEqual(restored.visuals.map(\.object), original.visuals.map(\.object))
        XCTAssertEqual(restored.visuals.map(\.name), original.visuals.map(\.name))
        XCTAssertEqual(restored.visuals.map(\.color), original.visuals.map(\.color))
        func mesh(_ scene: SceneDescription) throws -> TriangleMesh {
            try XCTUnwrap(
                scene.visuals.compactMap { visual -> TriangleMesh? in
                    if case .mesh(let mesh) = visual.geometry { return mesh }
                    return nil
                }.first)
        }
        XCTAssertEqual(try mesh(restored), try mesh(original))
        let before = try SceneCompiler.compile(original)
        let after = try SceneCompiler.compile(folder)
        XCTAssertEqual(before.initialState.q, after.initialState.q)
        XCTAssertEqual(before.initialState.qd, after.initialState.qd)
        XCTAssertEqual(before.initialState.targetPos, after.initialState.targetPos)
        XCTAssertEqual(before.initialState.targetVel, after.initialState.targetVel)
        XCTAssertEqual(restored.joints[hinge].dofs[0].upper, 1.25)
        let cpu = SteelCPUSolver(model: before.model)
        let states = before.bodyStates(cpu.worldBodyStates(before.initialState))
        XCTAssertEqual(folder.bodies.q.map(\.position), states.map { SIMD3<Double>($0.position) })
        XCTAssertEqual(folder.bodies.twist?.map(\.angular), states.map { SIMD3<Double>($0.angularVelocity) })
    }

    func testCompiledAngularFrictionPreservesImplicitAndExplicitDimensions() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        var scene = SceneDescription(name: "Angular friction")
        for (i, dimension) in ([nil, nil, 3, 4] as [Int?]).enumerated() {
            scene.bodies.append(.box(name: "body", mass: 1, halfExtents: .one))
            scene.joints.append(.free("joint", child: i, pose: .translation(Double(i) * 3, 0, 0)))
            var shape = SceneDescription.Shape(body: i, geometry: .box(halfExtents: .one))
            shape.material.torsionalFriction = 0.04
            shape.material.rollingFriction = i == 0 ? 0 : 0.02
            shape.material.contactDimension = dimension
            scene.shapes.append(shape)
        }
        let before = try SceneCompiler.compile(scene).model.bodyAngularFriction
        XCTAssertEqual(before, [SIMD2(0.04, 0), SIMD2(0.04, 0.02), .zero, SIMD2(0.04, 0)])
        try SceneFolderWriter.write(scene, to: folder)
        let saved = try SteelScene.load(from: folder)
        XCTAssertEqual(saved.shapes.map(\.resolvedCondim), [4, 6, 3, 4])
        XCTAssertEqual(try SceneCompiler.compile(saved).model.bodyAngularFriction, before)
    }

    func testJointAndAdditionalMimicsPreserveCompiledRowOrderAcrossFollowers() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        var scene = SceneDescription(name: "Ordered mimic rows")
        for i in 0..<5 {
            scene.bodies.append(.box(name: "link", mass: 1, halfExtents: .one))
            scene.joints.append(
                .revolute(
                    "hinge", parent: i == 0 ? nil : i - 1, child: i,
                    parentFrame: .translation(0, 0, 1), axis: SIMD3(1, 0, 0)))
        }
        // Keep authored order different from the solver's parent-before-child layout.
        scene.joints.swapAt(0, 3)
        scene.joints[1].mimic = .init(leader: 0, offset: 0.125, scale: 0.5)
        scene.joints[2].mimic = .init(leader: 1, offset: 0.25, scale: 1.5)
        scene.joints[4].mimic = .init(leader: 0, offset: 0.375, scale: -0.5)
        scene.mimicConstraints = [
            .init(follower: 2, leader: 4, offset: 0.5, scale: -1, enabled: false),
            .init(follower: 3, leader: 1, offset: 0.625, scale: 2),
            .init(follower: 2, leader: 0, offset: 0.75, scale: 0.25),
        ]
        let before = try SceneCompiler.compile(scene).model.mimicConstraints
        XCTAssertEqual(before.map(\.enabled), [true, true, true, false, true, true])
        try SceneFolderWriter.write(scene, to: folder)
        let after = try SceneCompiler.compile(SteelScene.load(from: folder)).model.mimicConstraints
        XCTAssertEqual(after.map(\.followerDof), before.map(\.followerDof))
        XCTAssertEqual(after.map(\.leaderDof), before.map(\.leaderDof))
        XCTAssertEqual(after.map(\.followerCoordinate), before.map(\.followerCoordinate))
        XCTAssertEqual(after.map(\.leaderCoordinate), before.map(\.leaderCoordinate))
        XCTAssertEqual(after.map(\.offset), before.map(\.offset))
        XCTAssertEqual(after.map(\.scale), before.map(\.scale))
        XCTAssertEqual(after.map(\.enabled), before.map(\.enabled))

        // Joint-owned D6 mimics are valid in the native solver, but a folder cannot put
        // a D6 row after other explicit rows while retaining the native row order.
        scene.joints[4].kind = .d6(linear: 0, angular: 1)
        XCTAssertNoThrow(try SceneCompiler.compile(scene))
        let unsupported = folder.appendingPathComponent("unrepresentable")
        XCTAssertThrowsError(try SceneFolderWriter.write(scene, to: unsupported)) { error in
            XCTAssertTrue(String(describing: error).contains("ordered folder rows"))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: unsupported.path))
    }

    func testCurvedCollidersKeepAnalyticDimensions() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        var scene = SceneDescription(name: "Primitives")
        scene.bodies = [.box(name: "body", mass: 1, halfExtents: .one)]
        scene.joints = [.fixed("root", parent: nil, child: 0, parentFrame: .identity)]
        let geometry: [SceneDescription.Geometry] = [
            .sphere(radius: 0.03), .capsule(radius: 0.02, halfLength: 0.08), .cylinder(radius: 0.05, halfLength: 0.02),
        ]
        scene.shapes = geometry.map { .init(body: 0, geometry: $0) }
        try SceneFolderWriter.write(scene, to: folder)
        let restored = try NewtonSceneConversion.description(of: SteelScene.load(from: folder)).description
        XCTAssertEqual(restored.shapes.map(\.geometry), geometry)
    }

    func testUnsupportedColliderLeavesNoPartialExport() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: root) }
        var scene = SceneDescription(name: "unsupported")
        scene.bodies = [.box(name: "body", mass: 1, halfExtents: .one)]
        scene.joints = [.free("root", child: 0, pose: .identity)]
        scene.shapes = [.init(name: "cone", body: 0, geometry: .cone(radius: 1, halfLength: 1))]
        XCTAssertThrowsError(try SceneFolderWriter.write(scene, to: root.appendingPathComponent("saved"))) { error in
            XCTAssertTrue(String(describing: error).contains("cone"))
        }
        XCTAssertTrue(try fm.contentsOfDirectory(atPath: root.path).isEmpty)
    }

    func testExistingDestinationRemainsIntact() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let destination = root.appendingPathComponent("scene")
        try fm.createDirectory(at: destination, withIntermediateDirectories: true)
        let marker = destination.appendingPathComponent("scene.json")
        try Data("existing".utf8).write(to: marker)
        var scene = SceneDescription(name: "box")
        scene.bodies = [.box(name: "cube", mass: 1, halfExtents: .one)]
        scene.joints = [.free("root", child: 0, pose: .identity)]
        XCTAssertThrowsError(try SceneFolderWriter.write(scene, to: destination))
        XCTAssertEqual(try Data(contentsOf: marker), Data("existing".utf8))
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: root.path), ["scene"])
    }

    func testShapeContactStiffnessAndDampingSurviveSceneFolderRoundTripAndColoredSolve() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        try fm.createDirectory(at: root, withIntermediateDirectories: true)

        func settleZ(label: String, ke: Double, kd: Double, compliance: Bool) throws -> Float {
            var scene = SceneDescription(name: label)
            scene.gravity = SIMD3(0, 0, -9.81)
            scene.timing = .init(frameDuration: 1.0 / 120.0, substeps: 1)
            scene.solver.options.iterations = 8
            scene.solver.options.velocityIterations = 0
            scene.solver.options.contactWarmStart = false
            scene.solver.options.frictionModel = .point
            scene.bodies = [.box(name: "cube", mass: 1.0, halfExtents: SIMD3(repeating: 0.1))]
            scene.joints = [.free("root", child: 0, pose: .init(position: SIMD3(0, 0, 0.1)))]
            var ground = SceneDescription.Shape.ground(friction: 0.5)
            ground.material.contactStiffness = ke
            ground.material.contactDamping = kd
            var box = SceneDescription.Shape(
                name: "cube_shape", body: 0, geometry: .box(halfExtents: SIMD3(repeating: 0.1)),
                material: .init(friction: 0.5, restitution: 0))
            box.material.contactStiffness = ke
            box.material.contactDamping = kd
            scene.shapes = [ground, box]

            let dir = root.appendingPathComponent(label)
            try SceneFolderWriter.write(scene, to: dir)
            let loaded = try SteelScene.load(from: dir)
            var restored = try NewtonSceneConversion.description(of: loaded, acceptsColoredSolveMode: true).description
            restored.solver.options.contactCompliance = compliance
            XCTAssertEqual(restored.shapes.count, 2)
            for s in restored.shapes {
                XCTAssertEqual(s.material.contactStiffness, ke)
                XCTAssertEqual(s.material.contactDamping, kd)
            }

            let coloredInput = try SceneCompiler.coloredInput(restored)
            XCTAssertEqual(coloredInput.shapes.count, 2)
            for s in coloredInput.shapes {
                XCTAssertEqual(s.stiffness, ke)
                XCTAssertEqual(s.damping, kd)
            }

            let packed = try ColoredScenePacker.pack(coloredInput)
            let solver = try ColoredSolver(scene: packed, device: device)
            for _ in 0..<80 {
                try solver.step()
            }
            solver.waitUntilIdle()
            return solver.bodyPoses(world: 0)[2]
        }

        let rigidZ = try settleZ(label: "rigid", ke: 0, kd: 0, compliance: false)
        let compliantZ = try settleZ(label: "compliant", ke: 1000, kd: 40, compliance: true)
        XCTAssertTrue(rigidZ.isFinite && compliantZ.isFinite)
        // Series stiffness 500 N/m under 9.81 N weight (~0.0196 m) must settle noticeably below rigid z = 0.1.
        XCTAssertLessThan(compliantZ, rigidZ - 0.01, "expected compliant indentation from scene.json ke/kd")
    }

    func testWriterEmitsScaledDriveModeWhenScaleSaturatedDrivesIsTrue() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: dir) }
        var scene = SceneDescription(name: "Scaled drive export")
        scene.bodies = [.box(name: "base", mass: 1, halfExtents: SIMD3(repeating: 0.1))]
        scene.joints = [.free("root", child: 0, pose: .identity)]
        scene.solver.options.scaleSaturatedDrives = true
        try SceneFolderWriter.write(scene, to: dir)
        let loaded = try SteelScene.load(from: dir)
        XCTAssertEqual(loaded.solver.raw["drive_mode"]?.stringValue, "scaled")
    }
}
