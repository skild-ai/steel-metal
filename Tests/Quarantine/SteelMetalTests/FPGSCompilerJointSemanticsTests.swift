import XCTest
import Metal
import SteelCore
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSCompilerJointSemanticsTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSCompilerJointSemanticsTests {
    func testRobotDropPreservesBothAuthoredWristsOnMetal() throws {
        let compiled = try FPGSSceneCompiler.compile(from: Demos.robotDrop(), budget: .metal)
        for hand in [9, 15] {
            let body = try XCTUnwrap(compiled.bodyMap.fpgsBodyOfSceneBody[hand])
            let joint = try XCTUnwrap(compiled.model.jointChild.firstIndex(of: Int32(body)))
            XCTAssertEqual(compiled.model.jointType[joint], FPGSJointType.ball.rawValue)
            let ds = Int(compiled.model.jointQdStart[joint])
            XCTAssertEqual(Array(compiled.model.armature[ds..<ds+3]), [0.02, 0.02, 0.02])
        }
    }

    func testMetalKeepsTheWreckingChainIntact() throws {
        let compiled = try FPGSSceneCompiler.compile(from: Demos.wreckingball(), budget: .metal)
        XCTAssertEqual(compiled.model.articulationDofCount.max(), 39)
        XCTAssertTrue(compiled.model.closureBodyA.isEmpty)
    }
}
