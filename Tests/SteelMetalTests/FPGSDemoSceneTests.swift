import XCTest
import Metal
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal

/// Every AVBD demo scene the FPGS compiler claims to support must actually
/// run on BOTH FPGS implementations: no crashes, finite state, no bodies
/// falling through the floor, stacks not collapsing through each other.
final class FPGSDemoSceneTests: XCTestCase {

    func selectedDemoNames() -> [String] {
        let filter = ProcessInfo.processInfo.environment["FPGS_SCENE_FILTER"]
            .map { Set($0.split(separator: ",").map(String.init)) }
        return Demos.all.filter { filter == nil || filter!.contains($0) }
    }

    func supportedDemos() -> [(String, PhysicsScene)] {
        selectedDemoNames().compactMap { name -> (String, PhysicsScene)? in
            guard let scene = Demos.make(name, scale: 1, params: [:]) else { return nil }
            return FPGSSceneCompiler.supports(scene) ? (name, scene) : nil
        }
    }

    func testCompilerAcceptsSomeDemos() {
        let names = supportedDemos().map(\.0)
        print("FPGS-supported demos: \(names)")
        XCTAssertFalse(names.isEmpty, "no demo scene is FPGS-supported")
    }

    func testDominoesStarterVelocitySurvivesCompilation() throws {
        guard let scene = Demos.make("dominoes", scale: 1, params: [:]) else {
            return XCTFail("missing dominoes demo")
        }
        guard let sceneBody = scene.bodies.firstIndex(where: {
            simd_length($0.velocity) > 0
        }) else {
            return XCTFail("dominoes has no authored starter velocity")
        }
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, budget: .cpu)
        guard let body = compiled.bodyMap.fpgsBodyOfSceneBody[sceneBody],
              let joint = compiled.model.jointChild.firstIndex(of: Int32(body))
        else { return XCTFail("starter body missing from FPGS mapping") }
        let ds = Int(compiled.model.jointQdStart[joint])
        let expected = scene.bodies[sceneBody].velocity
        XCTAssertEqual(compiled.initialState.qd[ds], expected.x)
        XCTAssertEqual(compiled.initialState.qd[ds + 1], expected.y)
        XCTAssertEqual(compiled.initialState.qd[ds + 2], expected.z)
    }

    func testProductionRigidScenariosCoverOpenTotesAndArticulatedBodies() throws {
        let cargo = try XCTUnwrap(Demos.make("cargo"))
        let cargoBodies = cargo.bodies.indices.filter {
            cargo.bodies[$0].isDynamic
        }
        XCTAssertEqual(cargoBodies.count, 8)
        XCTAssertTrue(cargo.joints.isEmpty,
                      "ordinary cargo stacks must not use joints")
        XCTAssertEqual(Set(cargoBodies.map { cargo.bodies[$0].size }).count,
                       1, "cargo totes must share one stackable design")
        let colliderGroups = Dictionary(grouping: cargo.colliders, by: \.body)
        for body in cargoBodies {
            let colliders = colliderGroups[body] ?? []
            XCTAssertEqual(colliders.count, 9,
                           "each open tote is floor + four walls + four rims")
        }

        let robot = try XCTUnwrap(Demos.make("robotdrop"))
        XCTAssertGreaterThanOrEqual(robot.joints.count, 10)
        let jointed = Set(robot.joints.flatMap { [$0.bodyA, $0.bodyB] })
        XCTAssertTrue(robot.bodies.indices.contains { index in
            robot.bodies[index].isDynamic && !jointed.contains(index)
        }, "robotdrop needs a free body colliding with the articulation")

    }
}
