// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import SteelCore
@testable import SteelMetal

final class SteelBackwardTapeTests: XCTestCase {
    func testTapeRejectsHeterogeneousJointKindsWithEqualDOFCounts() throws {
        let slider = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.1))],
            joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])
        var model = SteelModel(articulations: [slider], worlds: 2, gravity: .zero)
        model.groundEnabled = false
        model.jointType[1] = SteelJointType.revolute.rawValue
        let resident = try SteelResidentSolver(
            model: model, initialState: SteelState(model: model), options: .newtonSteel)
        try resident.run(steps: 1, dt: 0.02)
        XCTAssertThrowsError(try SteelBackwardTape(resident: resident)) { error in
            XCTAssertEqual(
                error as? SteelConfigurationError,
                .unsupported("serial backward tape: batch worlds must have matching body, joint, and DOF topology"))
        }
    }
}
