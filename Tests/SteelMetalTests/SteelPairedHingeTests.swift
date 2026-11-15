import XCTest
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal

final class SteelPairedHingeTests: XCTestCase {
    func scene(explicit: Bool = false, reverseSecond: Bool = false) -> PhysicsScene {
        var s = PhysicsScene(name: "equivalent point-pair hinge")
        let qA = Quat(angle: 0.3, axis: F3(0, 0, 1))
        let qB = Quat(angle: 0.4, axis: F3(1, 0, 0)) * qA
        let pA = F3(0, 0, 1), pB = F3(1, 0, 1), center = F3(0.5, 0, 1)
        _ = s.addBody(
            size: F3(0.2, 0.3, 0.4), density: 10, friction: 0,
            position: pA, rotation: qA)
        _ = s.addBody(
            size: F3(0.3, 0.4, 0.5), density: 10, friction: 0,
            position: pB, rotation: qB)
        let axis = normalize(F3(1, 2, 3))
        let a0 = qA.inverse.act(center - 0.3 * axis - pA)
        let b0 = qB.inverse.act(center - 0.3 * axis - pB)
        let a1 = qA.inverse.act(center + 0.3 * axis - pA)
        let b1 = qB.inverse.act(center + 0.3 * axis - pB)
        if explicit {
            s.addJoint(
                SceneJoint(
                    bodyA: 0, bodyB: 1, rA: a0, rB: b0,
                    stiffnessAng: .infinity, hingeAxis: normalize(b1 - b0), armature: 0.5))
        } else {
            s.addJoint(SceneJoint(bodyA: 0, bodyB: 1, rA: a0, rB: b0, armature: 0.2))
            s.addJoint(
                SceneJoint(
                    bodyA: reverseSecond ? 1 : 0, bodyB: reverseSecond ? 0 : 1,
                    rA: reverseSecond ? b1 : a1, rB: reverseSecond ? a1 : b1, armature: 0.3))
        }
        return s
    }

    func testPairedPointsMatchExplicitHingeAndSumRotorInertia() throws {
        let reference = try SteelSceneCompiler.compile(from: scene(explicit: true), gravity: .zero)
        for reversed in [false, true] {
            let compiled = try SteelSceneCompiler.compile(from: scene(reverseSecond: reversed), gravity: .zero)
            XCTAssertEqual(compiled.model.jointType, reference.model.jointType)
            XCTAssertEqual(compiled.model.dofCount, 7)
            XCTAssertEqual(compiled.model.closureBodyA.count, 0)
            XCTAssertEqual(compiled.model.armature.last!, 0.5)
            var options = SteelOptions()
            options.iterations = 0
            options.velocityIterations = 0
            let contacts = RigidContactStream(capacity: 0)
            for backend in ["cpu", "serial"] {
                func run(_ m: SteelModel) throws -> SteelState {
                    var state = SteelState(model: m)
                    state.appliedTau[6] = 0.2
                    if backend == "cpu" {
                        let cpu = SteelCPUSolver(model: m, options: options)
                        for _ in 0..<60 { try cpu.step(&state, contacts: contacts, dt: 1 / 240) }
                    } else {
                        let gpu = try SteelMetalSolver(model: m, options: options)
                        gpu.upload(state)
                        for _ in 0..<60 { try gpu.run(steps: 1, dt: 1 / 240, contacts: contacts) }
                        gpu.download(into: &state)
                    }
                    return state
                }
                let expected = try run(reference.model), actual = try run(compiled.model)
                for (a, b) in zip(actual.q + actual.qd, expected.q + expected.qd) {
                    XCTAssertEqual(a, b, accuracy: 1e-6, backend)
                }
            }
        }
    }

    func testIncompatibleAndBreakablePairsKeepPointSemantics() throws {
        for variant in 0..<3 {
            var s = scene()
            switch variant {
            case 0: s.joints[1].rB.x += 0.001
            case 1: s.joints[1].fracture = 1
            default:
                s.joints[1].rA = s.joints[0].rA
                s.joints[1].rB = s.joints[0].rB
            }
            let compiled = try SteelSceneCompiler.compile(from: s)
            XCTAssertFalse(compiled.model.jointType.contains(SteelJointType.revolute.rawValue))
            XCTAssertEqual(compiled.model.closureBodyA.count, 1)
        }
        let limited = SteelSceneCompiler.TreeBudget(jointDofs: 0, joints: 28)
        let compiled = try SteelSceneCompiler.compile(from: scene(), budget: limited)
        XCTAssertEqual(compiled.model.closureBodyA.count, 2)
        XCTAssertEqual(compiled.model.closureArmature.reduce(0, +), 0.5)
    }

    private func assertInitialWitnesses(_ scene: PhysicsScene, label: String) throws {
        var peak: Float = 0, worst = -1
        for (i, joint) in scene.joints.enumerated() where joint.stiffnessLin > 0 {
            let b = scene.bodies[joint.bodyB]
            let a =
                joint.bodyA < 0
                ? joint.rA
                : scene.bodies[joint.bodyA].position
                    + scene.bodies[joint.bodyA].rotation.act(joint.rA)
            let gap = length(a - b.position - b.rotation.act(joint.rB))
            if gap > peak {
                peak = gap
                worst = i
            }
        }
        print("JOINT_INITIAL \(label) joint=\(worst) gap=\(peak)")
        XCTAssertLessThan(peak, 1e-4, "authored \(label)")
        let c = try SteelSceneCompiler.compile(from: scene)
        let poses = SteelCPUSolver(
            model: c.model,
            capacity: SteelCapacity(maxRowsPerWorld: 8), contactStorage: .externalOnly
        )
        .worldPoses(c.initialState)
        var compiledGap: Float = 0
        for k in c.model.closureBodyA.indices {
            let a = Int(c.model.closureBodyA[k]), b = Int(c.model.closureBodyB[k])
            let pA = a < 0 ? c.model.closureRA[k] : poses[a].point(c.model.closureRA[k])
            compiledGap = max(compiledGap, length(pA - poses[b].point(c.model.closureRB[k])))
        }
        print("JOINT_COMPILED \(label) gap=\(compiledGap)")
        XCTAssertLessThan(compiledGap, 5e-4, "compiled \(label)")
    }

    func testTreadmillStartsWithCoincidentHingeWitnesses() throws {
        let scene = Demos.treadmill()
        for joint in scene.joints {
            let a = scene.bodies[joint.bodyA], b = scene.bodies[joint.bodyB]
            XCTAssertLessThan(
                length(
                    a.position + a.rotation.act(joint.rA)
                        - b.position - b.rotation.act(joint.rB)), 2e-6)
        }
        let c = try SteelSceneCompiler.compile(from: scene)
        let poses = SteelCPUSolver(model: c.model).worldPoses(c.initialState)
        for k in c.model.closureBodyA.indices {
            let a = Int(c.model.closureBodyA[k]), b = Int(c.model.closureBodyB[k])
            XCTAssertLessThan(
                length(
                    poses[a].point(c.model.closureRA[k])
                        - poses[b].point(c.model.closureRB[k])), 2e-5)
        }
    }

    func testBridgeStartsWithCoincidentJointWitnesses() throws {
        for scale in [1, 4] {
            try assertInitialWitnesses(
                Demos.bridge(planks: 14 * scale, drops: 4 * scale), label: "bridge scale=\(scale)")
        }
    }

    func testGaudiStartsWithCoincidentJointWitnesses() throws {
        try assertInitialWitnesses(Demos.gaudiFunicular(), label: "gaudifunicular")
    }

    func testTreadmillUsesTreeHingesAndPreservesClosingPoints() throws {
        let c = try SteelSceneCompiler.compile(from: Demos.treadmill())
        XCTAssertEqual(c.model.jointType.filter { $0 == SteelJointType.revolute.rawValue }.count, 25)
        XCTAssertEqual(c.model.closureBodyA.count, 2)
        XCTAssertEqual(c.model.closureArmature, [0, 0])
        print(
            "PAIRED_HINGE treadmill dofs=\(c.model.dofCount), articulations=\(c.model.articulationCount), closures=\(c.model.closureBodyA.count)"
        )
    }
}
