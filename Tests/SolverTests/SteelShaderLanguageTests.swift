// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import XCTest
@testable import Solver

final class SteelShaderLanguageTests: XCTestCase {
    /// A host linked against an older SDK (python.org's Python: macOS 12.1) gets an older default
    /// shader language, Metal 2.4, where `nextafter` (used by the serial contact kernels and the
    /// collision manifold writer) does not exist; one linked against a newer SDK gets a newer
    /// language. The solver's libraries compile with exactly Metal 3.1 whatever the default.
    func testLibrariesCompileWithMetal31() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let source = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void step_up(device float* x [[buffer(0)]]) { x[0] = nextafter(x[0], INFINITY); }
            """
        let old = MTLCompileOptions()
        old.languageVersion = .version3_0
        XCTAssertThrowsError(try device.makeLibrary(source: source, options: old))
        let options = MTLCompileOptions()
        options.languageVersion = .version3_0
        let library = try SteelShaderResources.library(device: device, source: source, options: options)
        XCTAssertNotNil(library.makeFunction(name: "step_up"))
        XCTAssertEqual(options.languageVersion, .version3_1)

        if #available(macOS 15.0, iOS 18.0, *) {
            let newer = MTLCompileOptions()
            newer.languageVersion = .version3_2
            XCTAssertNotNil(try SteelShaderResources.library(device: device, source: source, options: newer)
                .makeFunction(name: "step_up"))
            XCTAssertEqual(newer.languageVersion, .version3_1)
        }
    }
}
