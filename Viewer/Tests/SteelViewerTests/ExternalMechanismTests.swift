// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import SteelCore
import SteelSceneIO
import SteelViewer
import XCTest

final class ExternalMechanismTests: XCTestCase {
    private func catalog() throws -> SceneIndex {
        guard let path = ProcessInfo.processInfo.environment["STEEL_MECHANISM_SCENES"] else {
            throw XCTSkip("Set STEEL_MECHANISM_SCENES to the exported mechanism catalog to run this check")
        }
        return try SceneIndex(directory: URL(fileURLWithPath: path, isDirectory: true))
    }

    private func session(_ name: String) throws -> SimulationSession {
        let index = try catalog()
        let entry = try XCTUnwrap(index.entries.first { $0.name == name })
        let loader = try XCTUnwrap(ContentLoaders.entry("scene"))
        let content = try loader.content(ContentLoadRequest(url: index.folder(of: entry)), mode: entry.solveMode)
        return try SimulationSession(content: content, backend: .metal)
    }

    func testLeadScrewReversesAndRepeats() throws {
        let sim = try session("skild-basic-mimic-joint")
        for travel in [Float(0.45), -0.45, 0.45] {
            try sim.step(frames: sim.frame == 0 ? 90 : 180)
            XCTAssertEqual(sim.state.q[1], travel, accuracy: 0.01)
            XCTAssertEqual(sim.state.q[1], sim.state.q[0] * 1.2 / (2 * .pi), accuracy: 1e-5)
        }
    }

    func testLoadedArmShowsTheDifferenceBetweenDriveModes() throws {
        let rows = try session("skild-drives"), augmented = try session("skild-drives-augmented")
        try rows.step(frames: 30)
        try augmented.step(frames: 30)
        XCTAssertEqual(rows.state.q[1], 0.85, accuracy: 0.02)
        XCTAssertEqual(augmented.state.q[1], 0.23, accuracy: 0.02)
    }

    func testClosedMechanismsFollowShelfReference() throws {
        // Tracked positions at frame 75 in each shelf example’s independent reference.json.
        let gripper = try session("skild-loop-parallel-gripper"), delta = try session("skild-loop-delta-robot")
        try gripper.step(frames: 75)
        try delta.step(frames: 75)
        let jaws = gripper.bodyPoses()
        XCTAssertLessThan(simd_distance(jaws[4].position, SIMD3(-0.091007, 0, 0.4575983)), 0.001)
        XCTAssertLessThan(simd_distance(jaws[8].position, SIMD3(0.091007, 0, 0.4575983)), 0.001)
        XCTAssertLessThan(simd_distance(delta.bodyPoses()[4].position, SIMD3(0.0115544, -0.0379573, 0.5029944)), 0.001)
    }

    func testFloatingFourbarLandsWithItsClosingHingeIntact() throws {
        let sim = try session("skild-loop-fourbar")
        let scene = try catalog()
        let entry = try XCTUnwrap(scene.entries.first { $0.name == "skild-loop-fourbar" })
        let folder = try SteelScene.load(from: scene.folder(of: entry))
        let hinge = try XCTUnwrap(folder.joints.articulation.firstIndex(of: -1))
        let parent = folder.joints.parent[hinge], child = folder.joints.child[hinge]
        func anchor(_ pose: Transform, _ local: SceneTransform) -> SIMD3<Float> {
            pose.position + pose.rotation.act(SIMD3<Float>(local.position))
        }
        for _ in 0..<10 {
            try sim.step(frames: 10)
            let poses = sim.bodyPoses()
            XCTAssertLessThan(simd_distance(anchor(poses[parent], folder.joints.xP[hinge]),
                anchor(poses[child], folder.joints.xC[hinge])), 0.001)
        }
        XCTAssertLessThan(sim.bodyPoses()[0].position.z, 0.06)
    }

    func testLegsLandAndRemainStanding() throws {
        let legs = try session("skild-loop-dr-legs")
        XCTAssertEqual(legs.bodyPoses()[0].position.z, 0.4, accuracy: 1e-5)
        for frames in [50, 150] {
            try legs.step(frames: frames)
            XCTAssertEqual(legs.bodyPoses()[0].position.z, 0.27727, accuracy: 0.001)
        }
    }
}
