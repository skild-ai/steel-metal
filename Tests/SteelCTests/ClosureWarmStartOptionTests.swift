// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
@testable import SteelC
import XCTest

final class ClosureWarmStartOptionTests: XCTestCase {
    func testIndependentOptionsAndTopologyDefaults() throws {
        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        XCTAssertEqual(desc.struct_size, 184)  // ABI 13 on 64-bit Apple platforms
        for contact: Int32 in [0, 1] {
            desc.contact_warmstart = contact
            let (coldResponse, cold) = try desc.solverSettings(scene: nil, mode: .colored, builderHasClosures: true)
            XCTAssertEqual(coldResponse, .propagation)
            XCTAssertFalse(cold.closureWarmStart)
            let (warmResponse, warm) = try desc.solverSettings(
                scene: nil, mode: .colored, closureWarmStart: 1, builderHasClosures: true)
            XCTAssertEqual(warmResponse, .immediate)
            XCTAssertTrue(warm.closureWarmStart)
            XCTAssertEqual(warm.contactWarmStart, contact == 1)
            let (noLoops, _) = try desc.solverSettings(scene: nil, mode: .colored, closureWarmStart: 1)
            XCTAssertEqual(noLoops, .propagation)
        }
    }

    func testExtensionRejectsInvalidOverridesBeforeDeviceSetup() {
        var model: OpaquePointer?
        XCTAssertEqual(steel_model_create(&model), steel_status(STEEL_OK))
        defer { steel_model_destroy(model) }
        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        for value: Int32 in [-2, 2] {
            var sim: OpaquePointer?
            XCTAssertEqual(
                steel_sim_create_with_closure_warmstart(model, &desc, value, &sim),
                steel_status(STEEL_ERROR_INVALID_ARGUMENT))
            XCTAssertNil(sim)
            XCTAssertTrue(String(cString: steel_last_error_message()).contains("closure_warmstart"))
        }
    }
}
