// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest

/// Two-tier test split so the per-change loop stays seconds.
///
/// Fast tier (default): analytic system tests, CPU/Metal parity, compiler,
/// closures, chains, and the app-rate canary — `make test-steel`.
/// Heavy tier (STEEL_HEAVY=1): long-horizon demo gauntlets, stack stress
/// surfaces, jitter measurement, throughput — `make test-steel-heavy`.
/// Both targets build RELEASE: the solver is ~15-20x slower at -Onone and
/// the gauntlet gates were calibrated on -O floating point.
func skipUnlessHeavy(
    file: StaticString = #filePath,
    line: UInt = #line
) throws {
    try XCTSkipUnless(
        ProcessInfo.processInfo.environment["STEEL_HEAVY"] == "1",
        "heavy tier: STEEL_HEAVY=1 (make test-steel-heavy)",
        file: file, line: line)
}

/// Every throughput test checks the live machine, including when invoked
/// directly through SwiftPM rather than the load-gated Python runner.
func skipUnlessPerformanceReady(
    file: StaticString = #filePath,
    line: UInt = #line
) throws {
    try skipUnlessHeavy(file: file, line: line)
    #if os(macOS)
    let threshold =
        Int(
            ProcessInfo.processInfo.environment[
                "STEEL_PERF_MAX_GPU_LOAD"] ?? "20") ?? -1
    try XCTSkipUnless(
        (0...100).contains(threshold),
        "invalid STEEL_PERF_MAX_GPU_LOAD; use an integer from 0 to 100",
        file: file, line: line)
    func capture(_ path: String, _ arguments: [String]) throws -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = arguments
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        try XCTSkipUnless(
            process.terminationStatus == 0,
            "performance deferred: machine load is unavailable",
            file: file, line: line)
        return String(decoding: data, as: UTF8.self)
    }
    let regex = try NSRegularExpression(pattern: #""Device Utilization %"\s*=\s*(\d+)"#)
    var samples: [Int] = []
    for sample in 0..<3 {
        let text = try capture("/usr/sbin/ioreg", ["-r", "-c", "IOAccelerator", "-l"])
        let string = text as NSString
        let values = regex.matches(in: text, range: NSRange(location: 0, length: string.length))
            .compactMap { Int(string.substring(with: $0.range(at: 1))) }
        try XCTSkipUnless(
            !values.isEmpty, "performance deferred: GPU load is unavailable",
            file: file, line: line)
        samples.append(values.max()!)
        if sample < 2 { Thread.sleep(forTimeInterval: 1) }
    }
    let processes = try capture("/bin/ps", ["-axo", "pid,pcpu,comm"])
    print("Steel performance preflight GPU utilization: \(samples)%, allowed \(threshold)%")
    let rows = processes.split(separator: "\n").dropFirst().sorted {
        (Double($0.split(maxSplits: 2, whereSeparator: \.isWhitespace)[1]) ?? 0)
            > (Double($1.split(maxSplits: 2, whereSeparator: \.isWhitespace)[1]) ?? 0)
    }
    print(rows.prefix(8).joined(separator: "\n"))
    try XCTSkipUnless(
        samples.allSatisfy { $0 <= threshold },
        "performance deferred: competing GPU load exceeds \(threshold)%; do correctness work",
        file: file, line: line)
    #else
    throw XCTSkip("performance preflight currently requires macOS GPU load telemetry")
    #endif
}
