// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import XCTest
@testable import SteelSceneIO

/// Fixture scenes copied from steel-webgpu's assets/scenes (Apache-2.0, see Fixtures/LICENSE.md),
/// plus `synthetic_driven`, written by Fixtures/make_synthetic.py.
enum Fixtures {
    static var root: URL {
        Bundle.module.url(forResource: "Fixtures", withExtension: nil)!
    }

    static func url(_ name: String) -> URL { root.appendingPathComponent(name) }

    static func load(_ name: String) throws -> SteelScene { try SteelScene.load(from: url(name)) }

    static func json(_ name: String) throws -> Data {
        try Data(contentsOf: url(name).appendingPathComponent("scene.json"))
    }
    static func bin(_ name: String) throws -> Data {
        try Data(contentsOf: url(name).appendingPathComponent("scene.bin"))
    }

    /// The fixture's scene.json as a mutable JSON object.
    static func object(_ name: String) throws -> [String: Any] {
        try JSONSerialization.jsonObject(with: json(name)) as! [String: Any]
    }

    static func data(_ object: [String: Any]) throws -> Data { try JSONSerialization.data(withJSONObject: object) }
}

/// Asserts that `body` throws a `SteelSceneError` of `kind` whose file and field are as given.
func assertSceneError(
    _ kind: SteelSceneError.Kind, file: String, field: String,
    _ body: () throws -> Void, line: UInt = #line
) {
    do {
        try body()
        XCTFail("expected a \(kind) error at \(file): \(field)", line: line)
    } catch let error as SteelSceneError {
        XCTAssertEqual(error.kind, kind, "\(error)", line: line)
        XCTAssertEqual(error.file, file, "\(error)", line: line)
        XCTAssertEqual(error.field, field, "\(error)", line: line)
    } catch {
        XCTFail("unexpected error \(error)", line: line)
    }
}
