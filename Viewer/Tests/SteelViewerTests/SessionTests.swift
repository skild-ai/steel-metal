// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SteelControl
import SteelCore
import SteelMetal
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// The simulation session, headless: stepping, reset, controllers, errors.
final class SessionTests: XCTestCase {
    func testStepsFramesAndResets() throws {
        let content = Fixtures.probe()
        let session = try SimulationSession(content: content, backend: .metal)
        let start = session.bodyPoses()
        XCTAssertEqual(start.count, 1)
        try session.step(frames: 3)
        XCTAssertEqual(session.frame, 3)
        XCTAssertEqual(session.time, 3 * Double(content.frameDt), accuracy: 1e-6)
        XCTAssertEqual(session.statistics.frames, 3)
        XCTAssertTrue(session.statistics.millisecondsPerStep.isFinite)
        XCTAssertNotEqual(session.bodyPoses().map(\.position), start.map(\.position), "the body falls")
        try session.reset()
        XCTAssertEqual(session.frame, 0)
        XCTAssertEqual(session.time, 0)
        XCTAssertEqual(session.bodyPoses().map(\.position), start.map(\.position))
    }

    func testBackendsAgreeOnFreeFall() throws {
        var heights: [Float] = []
        for backend in SteelBackend.allCases {
            let session = try SimulationSession(content: Fixtures.probe(), backend: backend)
            try session.step(frames: 30)
            heights.append(session.bodyPoses()[0].position.z)
        }
        // Half a second of free fall from 1 m: 1 - g t^2 / 2 with a semi-implicit integrator.
        for height in heights { XCTAssertEqual(height, 1 - 9.81 * 0.125, accuracy: 0.05) }
    }

    func testBatchedWorldsHaveOnePosePerBodyAndWorld() throws {
        let content = try Fixtures.folder(Fixtures.sceneIO("ragdoll"), worlds: 3)
        let session = try SimulationSession(content: content, backend: .metal)
        try session.step()
        let poses = session.bodyPoses()
        XCTAssertEqual(poses.count, 3 * session.bodiesPerWorld)
        // Batched copies stay identical.
        let perWorld = session.bodiesPerWorld
        XCTAssertEqual(poses[0..<perWorld].map(\.position), poses[perWorld..<2 * perWorld].map(\.position))
    }

    func testControllerThatCannotDriveTheModelIsRejected() throws {
        var content = Fixtures.probe()
        content.controller = TestRampController(dof: 10, target: 0)
        XCTAssertThrowsError(try SimulationSession(content: content, backend: .cpu)) { error in
            guard case .simulation = error as? ViewerError else { return XCTFail("\(error)") }
        }
    }
}
