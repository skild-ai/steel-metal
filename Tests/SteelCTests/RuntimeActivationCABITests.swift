// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
@testable import SteelC
import XCTest

final class RuntimeActivationCABITests: XCTestCase {
    private func requireOK(_ status: steel_status, file: StaticString = #filePath, line: UInt = #line) {
        let msg = steel_last_error_message().map { String(cString: $0) } ?? ""
        XCTAssertEqual(status, steel_status(STEEL_OK), msg, file: file, line: line)
    }

    func testSetArticulationActivityRejectsNull() {
        var active: [UInt8] = [1]
        XCTAssertNotEqual(steel_set_articulation_activity(nil, &active, 1), steel_status(STEEL_OK))
        XCTAssertNotEqual(steel_set_body_active(nil, 0, 1), steel_status(STEEL_OK))
    }

    func testSetArticulationActivitySerialAndColoredCABI() throws {
        var model: OpaquePointer?
        requireOK(steel_model_create(&model))
        let handle = model!
        defer { steel_model_destroy(handle) }

        var b0: Int32 = -1
        var b1: Int32 = -1
        for (idx, x) in [(0, Float(0.0)), (1, Float(2.0))] {
            requireOK(steel_model_begin_articulation(handle))
            var link = steel_link_desc()
            steel_link_desc_init(&link)
            link.parent = -1
            link.joint_type = steel_joint_type(STEEL_JOINT_FREE)
            link.parent_anchor.position = (x, 0, 1.5)
            link.mass = 1.0
            link.inertia = (0.05, 0.05, 0.05)
            link.shape_type = steel_shape_type(STEEL_SHAPE_BOX)
            link.shape_size = (0.2, 0.2, 0.2)
            if idx == 0 {
                requireOK(steel_model_add_link(handle, &link, &b0))
            } else {
                requireOK(steel_model_add_link(handle, &link, &b1))
            }
        }

        for mode in [steel_solve_mode(STEEL_SOLVE_SERIAL), steel_solve_mode(STEEL_SOLVE_COLORED)] {
            var desc = steel_sim_desc()
            steel_sim_desc_init(&desc)
            desc.worlds = 1
            desc.dt = 1.0 / 120.0
            desc.iterations = 8
            desc.solve_mode = mode

            var sim: OpaquePointer?
            requireOK(steel_sim_create(handle, &desc, &sim))
            defer { steel_sim_destroy(sim) }

            // Deactivate articulation 0, keep articulation 1 active.
            var mask: [UInt8] = [0, 1]
            requireOK(steel_set_articulation_activity(sim, &mask, 2))
            for _ in 0..<20 {
                requireOK(steel_sim_step(sim, 1))
            }

            // Reactivate body 0 via steel_set_body_active.
            requireOK(steel_set_body_active(sim, UInt32(b0), 1))
            requireOK(steel_sim_step(sim, 1))
        }
    }
}
