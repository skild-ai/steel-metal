import XCTest
import simd
import SteelCore
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSPairedHingeTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSPairedHingeTests {
    func testTreadmillStartsWithCoincidentHingeWitnesses() throws {
        let scene = Demos.treadmill()
        for joint in scene.joints {
            let a = scene.bodies[joint.bodyA], b = scene.bodies[joint.bodyB]
            XCTAssertLessThan(length(a.position+a.rotation.act(joint.rA)
                - b.position-b.rotation.act(joint.rB)), 2e-6)
        }
        let c = try FPGSSceneCompiler.compile(from: scene)
        let poses = FPGSCPUSolver(model: c.model).worldPoses(c.initialState)
        for k in c.model.closureBodyA.indices {
            let a = Int(c.model.closureBodyA[k]), b = Int(c.model.closureBodyB[k])
            XCTAssertLessThan(length(poses[a].point(c.model.closureRA[k])
                - poses[b].point(c.model.closureRB[k])), 2e-5)
        }
    }

    func testBridgeStartsWithCoincidentJointWitnesses() throws {
        for scale in [1,4] {
            try assertInitialWitnesses(Demos.bridge(planks: 14*scale, drops: 4*scale), label: "bridge scale=\(scale)")
        }
    }

    func testGaudiStartsWithCoincidentJointWitnesses() throws {
        try assertInitialWitnesses(Demos.gaudiFunicular(), label: "gaudifunicular")
    }

    func testTreadmillUsesTreeHingesAndPreservesClosingPoints() throws {
        let c = try FPGSSceneCompiler.compile(from: Demos.treadmill())
        XCTAssertEqual(c.model.jointType.filter { $0 == FPGSJointType.revolute.rawValue }.count, 25)
        XCTAssertEqual(c.model.closureBodyA.count, 2)
        XCTAssertEqual(c.model.closureArmature, [0,0])
        print("PAIRED_HINGE treadmill dofs=\(c.model.dofCount), articulations=\(c.model.articulationCount), closures=\(c.model.closureBodyA.count)")
    }
}
