import Metal
import SteelColored
import XCTest

final class ColoredShaderTests: XCTestCase {
    /// The constants of a 480-body scene, as the scene packer will supply them.
    private func constants() throws -> [String: Double] {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "dominoes_constants", withExtension: "json", subdirectory: "Fixtures"))
        let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
        return try XCTUnwrap(object as? [String: NSNumber]).mapValues(\.doubleValue)
    }

    func testEveryWrittenStageCompilesToAPipeline() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let shaders = ColoredShaders(constants: try constants())
        for stage in ColoredStage.allCases {
            let function = try shaders.function(stage, device: device)
            XCTAssertNoThrow(try device.makeComputePipelineState(function: function), stage.rawValue)
        }
    }

    func testAMissingConstantIsACompileErrorNamingTheStage() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var incomplete = try constants()
        incomplete["NS"] = nil
        XCTAssertThrowsError(try ColoredShaders(constants: incomplete).function(.broadPhase, device: device)) { error in
            guard case ColoredShaderError.compile(let stage, _) = error else { return XCTFail("\(error)") }
            XCTAssertEqual(stage, .broadPhase)
        }
    }
}
