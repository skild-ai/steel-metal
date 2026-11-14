import Metal
import SteelColored
import XCTest

/// Scene folders of the repository's fixtures, for tests that need a packed scene.
enum ColoredFixtures {
    static let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    static func scene(_ name: String) -> URL { repository.appendingPathComponent("Tests/SteelSceneIOTests/Fixtures/\(name)") }
    static func golden(_ name: String) -> URL { repository.appendingPathComponent("Conformance/golden/\(name)") }
}

final class ColoredShaderTests: XCTestCase {
    func testEveryStageCompilesToAPipelineForScenesWithAndWithoutArticulations() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for folder in [ColoredFixtures.scene("ragdoll"), ColoredFixtures.scene("kinematic"), ColoredFixtures.golden("box_drop")] {
            let shaders = ColoredShaders(constants: try ColoredScenePacker.pack(sceneFolder: folder).constants)
            for stage in ColoredStage.allCases {
                let function = try shaders.function(stage, device: device)
                XCTAssertNoThrow(try device.makeComputePipelineState(function: function), "\(folder.lastPathComponent): \(stage.rawValue)")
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
