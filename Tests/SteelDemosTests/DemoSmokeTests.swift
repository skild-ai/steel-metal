import SteelDemos
import SteelMetal
import XCTest

final class DemoSmokeTests: XCTestCase {
    func testRowGrowthPreservesIndependentContactCapacity() {
        for pairs in [24, 128] {
            let initial = SteelCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: pairs)
            let grown = DemoSetup.grown(initial, demanded: 65)
            XCTAssertEqual(grown, SteelCapacity(maxRowsPerWorld: 96, maxContactPairsPerWorld: pairs))
            XCTAssertEqual(
                DemoSetup.grown(grown, demanded: 200),
                SteelCapacity(maxRowsPerWorld: 200, maxContactPairsPerWorld: pairs))
        }
        let coupled = DemoSetup.grown(SteelCapacity(maxRowsPerWorld: 64), demanded: 65)
        XCTAssertEqual(coupled, SteelCapacity(maxRowsPerWorld: 96))
        XCTAssertEqual(DemoSetup.grown(coupled, demanded: 200), SteelCapacity(maxRowsPerWorld: 200))
    }

    func testBackendNamesRoundTrip() {
        XCTAssertEqual(DemoBackend.all, [.cpu, .metal])
        XCTAssertNil(DemoBackend(name: "colored"), "colored is a solve mode, not a backend")
        for backend in DemoBackend.all {
            XCTAssertEqual(DemoBackend(name: backend.description), backend)
        }
        XCTAssertNil(DemoBackend(name: "metal-nonsense"))
    }
}
