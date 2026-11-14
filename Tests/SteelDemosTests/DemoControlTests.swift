import SteelControl
import SteelCore
import SteelMetal
import XCTest
@testable import SteelDemos

/// Default demo controllers: which demos have one, and that they drive the run.
final class DemoControlTests: XCTestCase {
    func testOnlyActuatedDemosHaveADefaultController() throws {
        for entry in DemoCatalog.entries {
            let scene = entry.makeScene()
            let compiled = try SteelSceneCompiler.compile(from: scene, budget: .cpu)
            let controller = try entry.makeDefaultController(scene: scene, compiled: compiled)
            XCTAssertEqual(controller != nil, ["actuatorload", "armsweep"].contains(entry.name), entry.name)
            try controller?.prepare(for: ControlLayout(model: compiled.model))
        }
    }

    func run(_ name: String, frames: Int, controlled: Bool) throws -> DemoStateSummary {
        var config = DemoRunConfiguration()
        config.backend = .cpu
        config.frames = frames
        config.usesDefaultController = controlled
        let entry = try XCTUnwrap(DemoCatalog.entry(named: name))
        let result = try DemoRunner.run(entry, configuration: config)
        XCTAssertNil(result.error, name)
        return try XCTUnwrap(result.summary)
    }

    /// actuatorload's set-points are the authored motor targets: the run is unchanged, bit for bit.
    func testActuatorLoadControllerHoldsTheAuthoredTargets() throws {
        let controlled = try run("actuatorload", frames: 30, controlled: true)
        let authored = try run("actuatorload", frames: 30, controlled: false)
        XCTAssertEqual(controlled.meanPosition, authored.meanPosition)
        XCTAssertEqual(controlled.maxAngularSpeed, authored.maxAngularSpeed)
    }

    /// Without its keyframes the arm stands still; with them it is lowered after two seconds.
    func testArmSweepKeyframesMoveTheArm() throws {
        let controlled = try run("armsweep", frames: 120, controlled: true)
        let idle = try run("armsweep", frames: 120, controlled: false)
        XCTAssertLessThan(idle.maxLinearSpeed, 0.05)
        XCTAssertLessThan(controlled.highestZ, idle.highestZ - 0.2)
    }
}
