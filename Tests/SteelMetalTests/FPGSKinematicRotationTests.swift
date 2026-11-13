import XCTest
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal

final class FPGSKinematicRotationTests: XCTestCase {
    func fixture(omega: F3, gravity: F3 = F3(0,0,-10), articulated: Bool = false) -> FPGSModel {
        var bodies = [FPGSBody(mass: 1, inertia: F3(repeating: 0.01))]
        var joints = [FPGSJoint(type: .free, parent: -1, child: 0)]
        if articulated {
            bodies.append(FPGSBody(mass: 1, inertia: F3(repeating: 0.01)))
            joints.append(FPGSJoint(type: .ball, parent: 0, child: 1))
        }
        let art = FPGSArticulation(bodies: bodies, joints: joints)
        var m = FPGSModel(articulations: [art], worlds: 1, gravity: gravity)
        m.groundEnabled = false
        m.initialQ[0] = 1
        m.contactBodyOfShape = [articulated ? 1 : 0,-1]
        m.kinematicRotations = [FPGSKinematicRotation(sceneBody: 1,
            initialPose: .identity, angularVelocity: omega)]
        m.kinematicRotationOfShape = [-1,0]
        return m
    }

    func contacts(patch: Bool = false, reversed: Bool = false,
                  friction: Float = 0.25, staticFriction: Float = 3,
                  restitution: Float = 0) -> RigidContactStream {
        let points: [F3] = patch
            ? [F3(-0.1,-0.1,0),F3(0.1,-0.1,0),F3(0.1,0.1,0),F3(-0.1,0.1,0)] : [.zero]
        var stream = RigidContactStream(capacity: points.count)
        for (index,p) in points.enumerated() {
            stream.append(RigidContactRecord(shapeA: reversed ? 1 : 0,
                shapeB: reversed ? 0 : 1, worldIndex: 0, feature: Int32(index),
                pointA: reversed ? p+F3(1,0,0) : p, thicknessA: 0,
                pointB: reversed ? p : p+F3(1,0,0), thicknessB: 0,
                normal: F3(0,0,reversed ? 1 : -1), friction: friction),
                material: RigidContactMaterial(restitution: restitution, staticFriction: staticFriction))
        }
        return stream
    }

    func run(_ model: FPGSModel, state initial: FPGSState? = nil,
             contacts: RigidContactStream, dt: Float, backend: String) throws -> FPGSState {
        var o = FPGSOptions(); o.iterations = 8; o.velocityIterations = 2
        o.contactRegularization = 0
        var state = initial ?? FPGSState(model: model)
        if backend == "cpu" {
            try FPGSCPUSolver(model: model, options: o).step(&state, contacts: contacts, dt: dt)
        } else {
            let gpu = try FPGSMetalSolver(model: model, options: o,
                solveMode: backend == "serial" ? .serial : .colored)
            gpu.upload(state)
            try gpu.run(steps: 1, dt: dt, contacts: contacts)
            gpu.download(into: &state)
        }
        return state
    }

    func testMovingSurfaceStickSlipAndImpact() throws {
        for backend in ["cpu","serial","colored"] {
            for reversed in [false,true] {
                for speed: Float in [2,5] {
                    let m = fixture(omega: F3(0,0,speed))
                    let s = try run(m, contacts: contacts(reversed: reversed), dt: 0.1, backend: backend)
                    // Existing relative slip spends the kinetic budget even
                    // when the larger static budget could stop it sooner.
                    XCTAssertEqual(s.qd[1], 0.25, accuracy: 1e-4,
                        "\(backend) reverse=\(reversed) speed=\(speed)")
                    XCTAssertEqual(s.qd[2], 0, accuracy: 1e-4)
                    var comoving = FPGSState(model: m)
                    comoving.qd[1] = speed
                    comoving.appliedTau[1] = 5
                    let stuck = try run(m, state: comoving,
                        contacts: contacts(reversed: reversed), dt: 0.1, backend: backend)
                    XCTAssertEqual(stuck.qd[1], speed, accuracy: 1e-4,
                        "\(backend) reverse=\(reversed) comoving=\(speed)")
                }
                let m = fixture(omega: F3(0,-2,0), gravity: .zero)
                var initial = FPGSState(model: m); initial.qd[2] = -1
                let s = try run(m, state: initial,
                    contacts: contacts(reversed: reversed, friction: 0, staticFriction: 0, restitution: 0.5),
                    dt: 0.01, backend: backend)
                // v_out = wallSpeed - e*(v_in-wallSpeed) = 2 - .5*(-3).
                XCTAssertEqual(s.qd[2], 3.5, accuracy: 1e-4, backend)
            }
        }
    }

    func testPatchTracksSurfaceTranslationAndSpin() throws {
        for backend in ["cpu","serial","colored"] {
            for reversed in [false,true] {
                let m = fixture(omega: F3(0,0,2))
                let s = try run(m, contacts: contacts(patch: true, reversed: reversed,
                    friction: 50, staticFriction: 100), dt: 0.1, backend: backend)
                XCTAssertEqual(s.qd[1], 2, accuracy: 1e-4, backend)
                XCTAssertEqual(s.qd[5], 2, accuracy: 1e-4, backend)
                XCTAssertEqual(s.qd[2], 0, accuracy: 1e-4, backend)
            }
        }
    }

    func testRotatingSurfaceReboundAccountsForExternalWork() throws {
        // One edge of the moving surface arrives at 1 m/s while its center
        // stays still. A unit mass with Ixx=.01 has edge response 2/kg.
        let model = fixture(omega:F3(10,0,0),gravity:.zero)
        for restitution: Float in [0,0.5,1] {
            let impulse = (1+restitution)/2
            for backend in ["cpu","serial","colored"] {
                for reversed in [false,true] {
                    let state = try run(model,contacts:contacts(patch:true,reversed:reversed,
                        friction:0,staticFriction:0,restitution:restitution),dt:0.01,backend:backend)
                    let context = "\(backend) reverse=\(reversed) e=\(restitution)"
                    XCTAssertEqual(state.qd[2],impulse,accuracy:2e-4,context)
                    XCTAssertEqual(state.qd[3],10*impulse,accuracy:2e-3,context)
                    let v = F3(state.qd[0],state.qd[1],state.qd[2])
                    let omega = F3(state.qd[3],state.qd[4],state.qd[5])
                    let energy = 0.5*length_squared(v)+0.005*length_squared(omega)
                    let work = impulse // incoming edge surface speed is 1 m/s
                    XCTAssertEqual(energy,work-(1-restitution*restitution)/4,accuracy:2e-4,context)
                }
            }
        }
    }

    func testMovingPatchPropagatesThroughBallJoint() throws {
        // Coincident COMs isolate the translational constraint from the ball's
        // free relative rotation. Both masses translate; only the touched body spins.
        let m = fixture(omega: F3(0,0,2), articulated: true)
        let reader = FPGSCPUSolver(model: m)
        for backend in ["cpu","serial","colored"] {
            let state = try run(m, contacts: contacts(patch: true,
                friction: 50, staticFriction: 100), dt: 0.1, backend: backend)
            let bodies = reader.worldBodyStates(state)
            for b in bodies {
                XCTAssertLessThan(length(b.linearVelocity-F3(0,2,0)), 1e-4, backend)
            }
            XCTAssertLessThan(length(bodies[0].angularVelocity), 1e-4, backend)
            XCTAssertLessThan(length(bodies[1].angularVelocity-F3(0,0,2)), 1e-4, backend)
        }
    }

    func testFixedGroundSentinelInMovingModel() throws {
        let m = fixture(omega: F3(0,0,2))
        var c = contacts(friction: 3, staticFriction: 3)
        c.records[0].shapeB = -1
        var initial = FPGSState(model: m); initial.qd[1] = 2
        for backend in ["cpu","serial","colored"] {
            let state = try run(m, state: initial, contacts: c, dt: 0.1, backend: backend)
            XCTAssertEqual(state.qd[1], 0, accuracy: 1e-4, backend)
        }
    }

    func testClockPosePublicationAndReset() throws {
        let m = fixture(omega: F3(0,0,2), gravity: .zero)
        let reader = FPGSCPUSolver(model: m)
        let gpu = try FPGSMetalSolver(model: m)
        var state = FPGSState(model: m)
        state.time = 0.4
        gpu.upload(state)
        for h: Float in [0.01,0.02,0.005] {
            try gpu.run(steps: 1, dt: h, contacts: RigidContactStream(capacity: 0))
            gpu.download(into: &state)
        }
        XCTAssertEqual(state.time, 0.4 + Double(Float(0.01)) + Double(Float(0.02)) + Double(Float(0.005)), accuracy: 1e-14)
        let pose = try XCTUnwrap(reader.bodyPoseStream(state, sceneBodyOfFPGSBody: [0]).records.last)
        XCTAssertEqual(pose.body, 1)
        XCTAssertLessThan(length(pose.rotation.act(F3(1,0,0)) - F3(cos(Float(2*state.time)),sin(Float(2*state.time)),0)), 1e-6)
        gpu.upload(FPGSState(model: m), resetSolverHistory: true)
        gpu.download(into: &state)
        XCTAssertEqual(state.time, 0)
        XCTAssertThrowsError(try gpu.run(steps: 1, dt: 0.01))
        XCTAssertThrowsError(try reader.stepChecked(&state, dt: 0.01))
    }

    func testPatchAnchorAdvancesWithRotatingMaterial() throws {

        let m = fixture(omega: F3(0,0,2))
        let h: Float = 0.01
        let expected = F3(cos(2*h),sin(2*h),0)
        var options = FPGSOptions(); options.contactRegularization = 0
        let c = contacts(patch: true, friction: 50, staticFriction: 100)
        let cpu = FPGSCPUSolver(model: m, options: options)
        var state = FPGSState(model: m)
        try cpu.step(&state, contacts: c, dt: h)
        XCTAssertTrue(cpu.patchFrictionAnchors[0].hasPositionAnchor)
        XCTAssertLessThan(length(cpu.patchFrictionAnchors[0].localB - expected), 1e-6)
        for mode: FPGSGPUSolveMode in [.serial,.colored] {
            let gpu = try FPGSMetalSolver(model: m, options: options, solveMode: mode)

            gpu.upload(FPGSState(model: m))
            try gpu.run(steps: 1, dt: h, contacts: c)
            let anchor = gpu.bPatchFrictionAnchor.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            XCTAssertLessThan(length(F3(anchor[1].x,anchor[1].y,anchor[1].z) - expected), 1e-6)
        }
    }


    func testCompilerPreservesTreadmillMotionAndRejectsMovingJointAnchor() throws {
        var scene = Demos.treadmill()
        XCTAssertTrue(FPGSSceneCompiler.supports(scene))
        let compiled = try FPGSSceneCompiler.compile(from: scene)
        XCTAssertEqual(compiled.model.kinematicRotations.count, 8)
        for motion in compiled.model.kinematicRotations {
            XCTAssertEqual(motion.angularVelocity, F3(0,1.2,0))
        }
        scene.spinners[0].body = scene.bodies.firstIndex(where: \.isDynamic)!
        XCTAssertFalse(FPGSSceneCompiler.supports(scene))
    }
}
