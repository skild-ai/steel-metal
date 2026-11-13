import XCTest
import simd
import SteelCore
import GPUSimDemos
import PhysicsAVBD
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSFrictionLawTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSFrictionLawTests {
    func testNativeInclineDistinguishesRestFromIncomingSlip() throws {
        let scene = Demos.stickSlip()
        let compiled = try FPGSSceneCompiler.compile(from:scene,
            gravity:F3(0,0,scene.settings.gravity),budget:.cpu)
        let capacity = FPGSCapacity(maxRowsPerWorld:compiled.recommendedRowsPerWorld)
        let down = Quat(angle:atan(Float(0.5)),axis:F3(0,1,0)).act(F3(1,0,0))
        let acceleration = abs(scene.settings.gravity)*(0.5-0.25)/sqrt(1.25)
        var options = FPGSOptions()
        options.iterations = 12; options.velocityIterations = 1
        options.contactRegularization = 0; options.angularDamping = 0
        for backend in ["cpu","serial","colored"] {
            let cpu = FPGSCPUSolver(model:compiled.model,options:options,capacity:capacity)
            let gpu = backend=="cpu" ? nil:try FPGSMetalSolver(model:compiled.model,
                options:options,capacity:capacity,solveMode:backend=="serial" ? .serial:.colored)
            let producer = try RigidContactCPUProducer(scene:scene)
            var state = compiled.initialState
            gpu?.upload(state)
            for step in 0..<240 {
                let poses = cpu.bodyPoseStream(state,
                    sceneBodyOfFPGSBody:compiled.bodyMap.sceneBodyOfFPGSBody)
                let contacts = try producer.detect(poses:poses,capacity:capacity.maxContactPairsPerWorld*8)
                if step==0 {
                    for pad in 0..<3 {
                        XCTAssertTrue(contacts.records.prefix(contacts.count).contains {
                            $0.shapeA==pad+2 || $0.shapeB==pad+2
                        },"fixture needs initial support for pad \(pad)")
                    }
                }
                if let gpu {
                    try gpu.run(steps:1,dt:1/240,contacts:contacts);gpu.download(into:&state)
                } else { try cpu.step(&state,contacts:contacts,dt:1/240) }
            }
            let poses = cpu.bodyPoseStream(state,
                sceneBodyOfFPGSBody:compiled.bodyMap.sceneBodyOfFPGSBody)
            for pad in 0..<3 {
                let body = pad+2
                let pose = try XCTUnwrap(poses.records.first { $0.body==body })
                let initialSpeed = dot(scene.bodies[body].velocity,down)
                let expectedSpeed = pad==0 ? 0:initialSpeed+acceleration
                let expectedDistance = pad==0 ? 0:initialSpeed+0.5*acceleration
                let speed = dot(pose.linearVelocity,down)
                let distance = dot(pose.position-scene.bodies[body].position,down)
                print("STICK_SLIP_INCLINE \(backend) pad=\(pad) speed=\(speed) distance=\(distance)")
                XCTAssertEqual(speed,expectedSpeed,accuracy:0.01,"\(backend) pad=\(pad)")
                XCTAssertEqual(distance,expectedDistance,accuracy:0.01,"\(backend) pad=\(pad)")
            }
        }
    }
}
