// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Scene

final class SteelRowCapacityUsageTests: XCTestCase {
    func testNonpositiveListingLimitStillReportsLargestDemand() {
        let usage = [
            SteelRowCapacityUsage(capacity: 4, demanded: 5, emitted: 4),
            SteelRowCapacityUsage(capacity: 4, demanded: 9, emitted: 4),
        ]
        for limit in [Int.min, -1, 0] {
            let summary = SteelRowCapacityUsage.overflowSummary(usage, listed: limit)
            XCTAssertTrue(summary.contains("2 of 2 worlds; the largest demand is 9 rows"))
            XCTAssertFalse(summary.contains("world 0"))
        }
        let limited = SteelRowCapacityUsage.overflowSummary(usage, listed: 1)
        XCTAssertTrue(limited.contains("world 0: 4/5 rows, and 1 more"))
        XCTAssertTrue(limited.contains("largest demand is 9 rows"))
    }
}
