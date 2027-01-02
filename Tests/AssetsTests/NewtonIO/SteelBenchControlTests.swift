// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import XCTest

/// `steel-bench` on scene folders whose controller it does not run.
final class SteelBenchControlTests: XCTestCase {
    /// The `steel-bench` executable SwiftPM builds next to the test bundle.
    private func bench() throws -> URL {
        let products = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        let url = products.appendingPathComponent("steel-bench")
        guard FileManager.default.isExecutableFile(atPath: url.path) else {
            throw XCTSkip("steel-bench is not built next to the tests")
        }
        return url
    }

    /// Two copies of the linkages fixture whose motor a `drive_cycle` commands in opposite
    /// directions. The bench has no sampler for the cycle, so every driver must say so instead of
    /// stepping both folders undriven and reporting one result for two different motions.
    func testRefusesADriveCycleItWouldIgnore() throws {
        let bench = try bench()
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let undriven = try Fixtures.url("linkages").path
        for (name, velocity) in [("plus", 2.0), ("minus", -2.0)] {
            let folder = directory.appendingPathComponent(name)
            try FileManager.default.copyItem(at: Fixtures.url("linkages"), to: folder)
            var scene = try Fixtures.object("linkages")
            let track: [String: Any] = ["dof": 3, "position": [0, 0], "velocity": [velocity, velocity]]
            scene["control"] = ["type": "drive_cycle", "rate": 240, "repeat_from": 0, "tracks": [track]]
            try Fixtures.data(scene).write(to: folder.appendingPathComponent("scene.json"))

            let colored = ["--mode", "colored", "--response", "propagation"]
            let invocations = [
                [folder.path, "--repeats", "1", "--contacts-every-substep", "--json"],
                colored + [folder.path],
                colored + [undriven, folder.path],
                ["--heterogeneous", "\(undriven):1", "\(folder.path):1", "--repeats", "1", "--no-baseline"],
            ]
            for invocation in invocations {
                let (status, printed, message) = try run(
                    bench, invocation + ["--warmup", "0", "--frames", "2"])
                let command = invocation.joined(separator: " ")
                XCTAssertNotEqual(status, 0, "timed the folder without its drive_cycle: \(command)\n\(printed)")
                XCTAssertTrue(message.contains("drive_cycle"), "\(command)\n\(message)")
            }
        }
    }

    private func run(_ executable: URL, _ arguments: [String]) throws -> (Int32, String, String) {
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        let output = Pipe(), errors = Pipe()
        process.standardOutput = output
        process.standardError = errors
        try process.run()
        let printed = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        process.waitUntilExit()
        return (process.terminationStatus, printed, message)
    }
}
