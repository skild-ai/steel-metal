// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Scene
import Solver
@testable import SteelC
import XCTest

final class PinchBlocksOptionTests: XCTestCase {
    func testSimDescInitDefaultsPinchBlocksToInherit() {
        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        XCTAssertEqual(desc.pinch_blocks, -1)
    }

    func testPinchBlocksParsedAndPassedThrough() throws {
        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)

        // -1 inherits default (false)
        let (_, inherited) = try desc.solverSettings(scene: nil, mode: .serial)
        XCTAssertFalse(inherited.pinchBlocks)

        // 1 enables pinchBlocks
        desc.pinch_blocks = 1
        let (_, enabledSerial) = try desc.solverSettings(scene: nil, mode: .serial)
        XCTAssertTrue(enabledSerial.pinchBlocks)

        let (_, enabledColored) = try desc.solverSettings(scene: nil, mode: .colored)
        XCTAssertTrue(enabledColored.pinchBlocks)

        // 0 explicitly disables pinchBlocks
        desc.pinch_blocks = 0
        let (_, disabled) = try desc.solverSettings(scene: nil, mode: .serial)
        XCTAssertFalse(disabled.pinchBlocks)
    }

    func testPinchBlocksRejectsInvalidValues() {
        for invalid: Int32 in [-2, 2, 99] {
            var desc = steel_sim_desc()
            steel_sim_desc_init(&desc)
            desc.pinch_blocks = invalid
            XCTAssertThrowsError(try desc.solverSettings(scene: nil, mode: .serial)) { error in
                guard let err = error as? SteelCError else {
                    return XCTFail("Expected SteelCError for pinch_blocks=\(invalid), got \(error)")
                }
                XCTAssertTrue("\(err)".contains("pinch_blocks"), "Unexpected error: \(err)")
            }
        }
    }
}
