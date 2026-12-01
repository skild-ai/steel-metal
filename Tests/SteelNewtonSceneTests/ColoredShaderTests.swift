// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
@testable import SteelMetal
import SteelNewtonScene
import SteelSceneIO
import XCTest

/// Scene folders of the repository's fixtures, for tests that need a packed scene.
enum ColoredFixtures {
    static let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent()
    static func scene(_ name: String) -> URL {
        repository.appendingPathComponent("Tests/SteelSceneIOTests/Fixtures/\(name)")
    }
    static func golden(_ name: String) throws -> URL {
        guard let root = ProcessInfo.processInfo.environment["STEEL_GOLDEN_ROOT"] else {
            throw XCTSkip("Set STEEL_GOLDEN_ROOT to the exported Newton fixtures for this test.")
        }
        return URL(fileURLWithPath: root).appendingPathComponent(name)
    }
}

final class ColoredShaderTests: XCTestCase {
    func testEveryStageCompilesToAPipelineForScenesWithAndWithoutArticulations() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for folder in [
            ColoredFixtures.scene("ragdoll"), ColoredFixtures.scene("kinematic"),
        ] {
            // As a small scene, as one too large for threadgroup memory, and as one of thousands of bodies.
            var constants = try ColoredScenePacker.pack(sceneFolder: folder).constants
            for (big, wide) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)] {
                constants["BIG"] = big
                constants["WIDE"] = wide
                let shaders = ColoredShaders(constants: constants)
                for stage in ColoredStage.stages(constants: constants).compiled {
                    let function = try shaders.function(stage, device: device)
                    XCTAssertNoThrow(
                        try device.makeComputePipelineState(function: function),
                        "\(folder.lastPathComponent), BIG \(big), WIDE \(wide): \(stage.rawValue)")
                }
            }
        }
    }

    func testAMissingConstantIsACompileErrorNamingTheStage() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var incomplete = try ColoredScenePacker.pack(sceneFolder: ColoredFixtures.scene("kinematic")).constants
        incomplete["NS"] = nil
        XCTAssertThrowsError(try ColoredShaders(constants: incomplete).function(.broadPhase, device: device)) { error in
            guard case ColoredShaderError.compile(let stage, _) = error else { return XCTFail("\(error)") }
            XCTAssertEqual(stage, .broadPhase)
        }
    }
}
