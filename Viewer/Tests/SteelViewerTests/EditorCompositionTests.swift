// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
@testable import SteelViewerEditor
import XCTest

final class EditorCompositionTests: XCTestCase {
    func testRepeatedMechanismRemapsConstraintsFiltersVisualsAndActuators() throws {
        var arm = SceneDescription(name: "Arm")
        arm.bodies = (0..<3).map { .box(name: "Link \($0)", mass: 1, halfExtents: .init(repeating: 0.1)) }
        arm.joints = [
            .fixed("Mount", parent: nil, child: 0, parentFrame: .identity),
            .revolute("Drive", parent: 0, child: 1, parentFrame: .identity, axis: SIMD3(0, 1, 0)),
            .revolute("Follower", parent: 1, child: 2, parentFrame: .identity, axis: SIMD3(0, 1, 0)),
        ]
        arm.joints[2].mimic = .init(leader: 1)
        arm.mimicConstraints = [.init(follower: 2, leader: 1, scale: -1)]
        arm.importedEqualities = [.init(hasProjection: true, enabled: false)]
        arm.actuators = [.init(name: "Motor", joint: 1, kind: .force)]
        arm.shapes = [
            .ground(), .init(body: 0, geometry: .sphere(radius: 0.1)),
            .init(body: 2, geometry: .sphere(radius: 0.05)),
        ]
        arm.excludedShapePairs = [.init(1, 2)]
        arm.visuals = [.init(body: 2, geometry: .shape(.sphere(radius: 0.05)))]

        var table = EditorScene()
        let first = table.addRobot(arm)
        let second = table.addRobot(arm)
        let scene = table.description
        XCTAssertEqual(scene.bodies.count, 6)
        XCTAssertEqual(scene.shapes.count, 5)
        XCTAssertEqual(scene.joints[4].parent, 3)
        XCTAssertEqual(scene.joints[4].child, 4)
        XCTAssertEqual(scene.joints[5].mimic?.leader, 4)
        XCTAssertEqual(scene.mimicConstraints.map(\.follower), [2, 5])
        XCTAssertEqual(scene.mimicConstraints.map(\.relationship.leader), [1, 4])
        XCTAssertEqual(scene.actuators.map(\.joint), [1, 4])
        XCTAssertEqual(scene.importedEqualities.map(\.enabled), [false, false])
        XCTAssertEqual(scene.excludedShapePairs, [.init(1, 2), .init(3, 4)])
        XCTAssertEqual(scene.shapes[4].body, 5)
        XCTAssertEqual(scene.visuals[1].body, 5)
        XCTAssertEqual(table.entity(forBody: 5)?.id, second)
        XCTAssertEqual(scene.joints[3].parentFrame.position, try XCTUnwrap(table.entity(second)).position)
        table.remove(first)
        XCTAssertEqual(table.entity(forBody: 2)?.id, second)
        XCTAssertEqual(table.description.actuators.map(\.joint), [1])
        XCTAssertEqual(table.entity(second)?.name, "Arm 2")
        let third = table.addRobot(arm)
        XCTAssertEqual(table.entity(third)?.name, "Arm 3")
    }
}
