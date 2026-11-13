import XCTest
import Metal
import simd
import SteelCore
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSInputValidationTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSInputValidationTests {
    func testDemoCatalogAuthorsUnitBodyRotations() throws {
        for name in Demos.all {
            let scene = try XCTUnwrap(Demos.make(name, scale: 1, params: [:]))
            for (index, body) in scene.bodies.enumerated() {
                let q = body.rotation.vector
                XCTAssertEqual(simd_length_squared(q), 1, accuracy: 1e-5,
                               "\(name) body \(index): nonunit authored rotation")
            }
        }
    }
}
