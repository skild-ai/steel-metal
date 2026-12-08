// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import Scene
import Solver
import XCTest
import simd

final class SceneFolderKinematicsTests: XCTestCase {
    func testAdhesiveBoxPreservesPoseAndCOMVelocityThroughRoundTrip() throws {
        var scene = SceneDescription(name: "Adhesive box")
        var box = SceneDescription.Body.box(name: "Box", mass: 1, halfExtents: .one)
        box.centerOfMass = SIMD3(0.25, 0, 0)
        scene.bodies = [box]
        var root = SceneDescription.Joint.free("Root", child: 0, pose: .translation(1, 0, 0))
        root.parentFrame = ScenePose(
            position: SIMD3(2, 3, 4), rotation: simd_quatd(angle: .pi / 2, axis: SIMD3(0, 0, 1)))
        root.velocity = [1, 0, 0, 0, 0, 2]
        scene.joints = [root]
        scene.shapes = [.ground(), .init(body: 0, geometry: .box(halfExtents: .one))]
        scene.shapes[0].adhesion = 2
        scene.shapes[1].adhesion = 3

        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        try SceneFolderWriter.write(scene, to: folder)
        let saved = try SteelScene.load(from: folder)
        let pose = try XCTUnwrap(saved.bodies.q.first)
        let twist = try XCTUnwrap(saved.bodies.twist?.first)
        XCTAssertLessThan(simd_distance(pose.position, SIMD3(2, 4, 4)), 1e-5)
        XCTAssertLessThan(simd_distance(simd_quatd(vector: pose.rotation).act(SIMD3(1, 0, 0)), SIMD3(0, 1, 0)), 1e-5)
        XCTAssertLessThan(simd_distance(twist.linear, SIMD3(0, 1, 0)), 1e-5)
        XCTAssertLessThan(simd_distance(twist.angular, SIMD3(0, 0, 2)), 1e-5)
        let restored = try NewtonSceneConversion.description(of: saved).description
        XCTAssertEqual(restored.shapes.map(\.adhesion), [2, 3])
        XCTAssertEqual(restored.joints.first?.position, root.position)
        XCTAssertEqual(restored.joints.first?.velocity, root.velocity)
    }

    func testArticulatedBodyOrderAndD6TwistsMatchEachIntegrator() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        var scene = SceneDescription(name: "Offset D6")
        // Authored body order differs from the solver's parent-first order.
        scene.bodies = ["Tip", "Base"].map { .box(name: $0, mass: 1, halfExtents: .one) }
        scene.bodies[0].centerOfMass = SIMD3(0.25, -0.5, 0.75)
        var joint = SceneDescription.Joint(
            name: "Swing", kind: .d6(linear: 1, angular: 2), parent: 1, child: 0,
            parentFrame: .translation(0.5, 0, 0), childFrame: .translation(0, 0.25, 0))
        joint.dofs[2].axis = simd_normalize(SIMD3(1, 1, 0))
        joint.position = [0.5, 0.3, 0.8]
        joint.velocity = [-1, 0.25, 2]
        scene.joints = [.fixed("Mount", parent: nil, child: 1, parentFrame: .translation(0, 2, 3)), joint]
        var angularVelocities = [SIMD3<Double>]()
        for integrator in [SteelIntegrator.kineticFlows, .semiImplicitEuler] {
            scene.solver.options.integrator = integrator
            let compiled = try SceneCompiler.compile(scene)
            let solver = try SteelCPUSolver(
                model: compiled.model, options: compiled.options, configuration: compiled.configuration,
                capacity: compiled.capacity)
            let expected = compiled.bodyStates(solver.worldBodyStates(compiled.initialState))
            let destination = folder.appendingPathComponent(integrator.rawValue)
            try SceneFolderWriter.write(scene, to: destination)
            let bodies = try SteelScene.load(from: destination).bodies
            let twists = try XCTUnwrap(bodies.twist)
            for index in expected.indices {
                XCTAssertLessThan(
                    simd_distance(bodies.q[index].position, SIMD3<Double>(expected[index].position)), 1e-5)
                XCTAssertLessThan(
                    simd_distance(bodies.q[index].rotation, SIMD4<Double>(expected[index].rotation.vector)), 1e-5)
                XCTAssertLessThan(
                    simd_distance(twists[index].linear, SIMD3<Double>(expected[index].linearVelocity)), 1e-5)
                XCTAssertLessThan(
                    simd_distance(twists[index].angular, SIMD3<Double>(expected[index].angularVelocity)), 1e-5)
            }
            angularVelocities.append(twists[0].angular)
        }
        XCTAssertGreaterThan(simd_distance(angularVelocities[0], angularVelocities[1]), 0.1)
    }
}
