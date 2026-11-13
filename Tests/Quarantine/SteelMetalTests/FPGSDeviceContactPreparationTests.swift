import XCTest
import Metal
import SteelCore
@testable import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSDeviceContactPreparationTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSDeviceContactPreparationTests {
    func testCollisionAndSolveShareOneCommand() throws {
        var scene=PhysicsScene(name:"resident-collision-solve")
        _ = scene.addBody(size:F3(2,2,0.2),density:0,friction:0.5,position:F3(0,0,-0.1))
        _ = scene.addBody(size:F3(repeating:0.2),density:100,friction:0.5,position:F3(0,0,0.099))
        let compiled=try FPGSSceneCompiler.compile(from:scene)
        let reference=try FPGSMetalSolver(model:compiled.model,contactStorage:.externalOnly)
        reference.upload(compiled.initialState)
        let producer=try GPUSolver(scene:scene), referenceProducer=try GPUSolver(scene:scene)
        let reader=FPGSCPUSolver(model:compiled.model)
        var referenceState=compiled.initialState
        for _ in 0..<48 {
            referenceProducer.setDrivenBodyStates(reader.bodyPoseStream(referenceState,
                sceneBodyOfFPGSBody:compiled.bodyMap.sceneBodyOfFPGSBody).records)
            try reference.run(steps:1,dt:1/240,metalContacts:referenceProducer.detectRigidContactsMetal())
            reference.download(into:&referenceState)
        }
        let resident=try FPGSResidentSolver(model:compiled.model,initialState:compiled.initialState,
            producer:producer,bodyTargets:compiled.bodyMap.sceneBodyOfFPGSBody,worldOrigins:[.zero])
        enum Abort: Error { case test }
        XCTAssertThrowsError(try resident.run(steps:8,dt:1/240,afterStep:{ command,_,step in
            XCTAssertEqual(command.status,.notEnqueued)
            if step==5 { throw Abort.test }
        }))
        var actual=compiled.initialState
        try resident.download(into:&actual)
        XCTAssertEqual(actual.q,compiled.initialState.q)
        XCTAssertEqual(actual.qd,compiled.initialState.qd)
        for _ in 0..<2 { try resident.run(steps:24,dt:1/240,afterStep:{ command,_,_ in
            XCTAssertEqual(command.status,.notEnqueued)
            XCTAssertThrowsError(try resident.download(into:&actual))
        }) }
        try resident.download(into:&actual)
        XCTAssertEqual(actual.q,referenceState.q);XCTAssertEqual(actual.qd,referenceState.qd)
        try resident.upload(compiled.initialState)
        try resident.run(steps:48,dt:1/240)
        try resident.download(into:&actual)
        XCTAssertEqual(actual.q,referenceState.q);XCTAssertEqual(actual.qd,referenceState.qd)
    }

    func testArticulatedMotionMatchesCPUWithWorldOffsetsAndSparseMapping() throws {
        let compiled=try FPGSSceneCompiler.compile(from:Demos.robotDrop(),worlds:3,budget:.metal)
        let gpu=try FPGSMetalSolver(model:compiled.model,contactStorage:.externalOnly)
        var state=compiled.initialState
        for i in state.qd.indices { state.qd[i]=Float(i%11-5)*0.1 }
        gpu.upload(state)
        let bodyCount=compiled.model.bodyCount
        let mapping=(0..<bodyCount).map{ $0==2 ? -1 : bodyCount-$0 }
        let origins: [F3] = [.zero,F3(10,-20,0),F3(-20,10,2)]
        func output() -> MTLBuffer {
            buffer([SIMD4<Float>](repeating:SIMD4(0,0,0,17),count:bodyCount+1),device:gpu.device)
        }
        let positions=output(),rotations=output(),linear=output(),angular=output()
        let motion=try FPGSDeviceMotionPublication(solver:gpu,bodyTargets:mapping,worldOrigins:origins,
            positions:positions,rotations:rotations,linear:linear,angular:angular)
        let queue=try XCTUnwrap(gpu.device.makeCommandQueue())
        let command=try XCTUnwrap(queue.makeCommandBuffer()),encoder=try XCTUnwrap(command.makeComputeCommandEncoder())
        motion.encode(into:encoder);encoder.endEncoding();command.commit();command.waitUntilCompleted()
        XCTAssertEqual(command.status,.completed,"\(String(describing:command.error))")
        let cpu=FPGSCPUSolver(model:compiled.model)
        let expected=cpu.bodyPoseStream(state,sceneBodyOfFPGSBody:mapping).records
        for (body,record) in expected.enumerated() where record.body>=0 {
            let world=body/(bodyCount/3)
            let wanted=[SIMD4(record.position+origins[world],17),record.rotation.vector,
                        SIMD4(record.linearVelocity,0),SIMD4(record.angularVelocity,0)]
            for (index,output) in [positions,rotations,linear,angular].enumerated() {
                let actual=output.contents().assumingMemoryBound(to:SIMD4<Float>.self)[record.body]
                for k in 0..<4 { XCTAssertEqual(actual[k],wanted[index][k],accuracy:2e-5,"body \(body), output \(index)") }
            }
        }
        XCTAssertEqual(positions.contents().assumingMemoryBound(to:SIMD4<Float>.self)[0],SIMD4(0,0,0,17))
    }

    func testResidentSubsetResetPreservesOtherWorlds() throws {
        var one=PhysicsScene(name:"resident-reset")
        _ = one.addBody(size:F3(20,20,0.2),density:0,friction:0.5,position:F3(0,0,-0.1))
        _ = one.addBody(size:F3(repeating:0.2),density:100,friction:0.5,position:F3(0,0,0.099))
        let compiled=try FPGSSceneCompiler.compile(from:one,worlds:3)
        var scene=one
        _ = scene.addBody(size:F3(repeating:0.2),density:100,friction:0.5,position:F3(2,0,0.099))
        _ = scene.addBody(size:F3(repeating:0.2),density:100,friction:0.5,position:F3(4,0,0.099))
        let origins: [F3] = [.zero,F3(2,0,0),F3(4,0,0)]
        func make() throws -> FPGSResidentSolver {
            let producer=try GPUSolver(scene:scene)
            try producer.configureRigidContactExport(shapes:[.init(shape:0,world:-1),
                .init(shape:1,world:0),.init(shape:1,world:1),.init(shape:1,world:2)],worldOrigins:origins)
            return try FPGSResidentSolver(model:compiled.model,initialState:compiled.initialState,
                producer:producer,bodyTargets:[1,2,3],worldOrigins:origins)
        }
        let reset=try make(),uninterrupted=try make(),fresh=try make()
        try reset.run(steps:10,dt:1/240)
        try uninterrupted.run(steps:12,dt:1/240)
        try fresh.run(steps:1,dt:1/240)
        let mask=buffer([UInt32](repeating:0,count:3),device:reset.device)
        try reset.run(steps:2,dt:1/240,resetMask:mask,beforeStep:{ command,_,step in
            if step==0 {
                let blit=try XCTUnwrap(command.makeBlitCommandEncoder())
                blit.fill(buffer:mask,range:4..<8,value:1)
                blit.endEncoding()
            }
        })
        XCTAssertEqual(mask.contents().assumingMemoryBound(to:UInt32.self)[1],0)
        var actual=compiled.initialState,kept=compiled.initialState,restarted=compiled.initialState
        try reset.download(into:&actual);try uninterrupted.download(into:&kept);try fresh.download(into:&restarted)
        let nq=compiled.model.coordCount/3,nd=compiled.model.dofCount/3
        for world in 0..<3 {
            let expected=world==1 ? restarted : kept
            XCTAssertEqual(Array(actual.q[world*nq..<(world+1)*nq]),Array(expected.q[world*nq..<(world+1)*nq]))
            XCTAssertEqual(Array(actual.qd[world*nd..<(world+1)*nd]),Array(expected.qd[world*nd..<(world+1)*nd]))
        }
    }

    func testSubmittedContactFailureRequiresRecoveryAndDoesNotDisappear() throws {
        try checkContactFailure(submitted: true)
    }

    func testInvalidContactBufferCancelsEncodingWithoutChangingState() throws {
        try checkContactFailure(submitted: false)
    }

    private func checkContactFailure(submitted: Bool) throws {
        final class FaultProducer: RigidContactMetalProducer {
            let base: GPUSolver
            var device: MTLDevice { base.device }
            var inject=true
            let submitted: Bool
            init(_ base: GPUSolver, submitted: Bool) {self.base=base; self.submitted=submitted}
            func prepareRigidMotionTarget() throws -> RigidBodyMetalMotionTarget {try base.prepareRigidMotionTarget()}
            func reserveRigidEncoding(into command: MTLCommandBuffer) throws {try base.reserveRigidEncoding(into:command)}
            func cancelRigidEncoding(_ command: MTLCommandBuffer) throws {try base.cancelRigidEncoding(command)}
            func encodeRigidContacts(into command: MTLCommandBuffer) throws -> RigidContactMetalBatch {
                let batch=try base.encodeRigidContacts(into:command)
                if inject {
                    inject=false
                    if !submitted {
                        let shortHeader=try XCTUnwrap(device.makeBuffer(length:4,options:.storageModeShared))
                        return RigidContactMetalBatch(storage:batch.storage,header:shortHeader)
                    }
                    let blit=try XCTUnwrap(command.makeBlitCommandEncoder())
                    blit.fill(buffer:batch.header,range:8..<12,value:1)
                    blit.endEncoding()
                }
                return batch
            }
        }
        var scene=PhysicsScene(name:"resident-failure")
        _ = scene.addBody(size:F3(2,2,0.2),density:0,friction:0.5,position:F3(0,0,-0.1))
        _ = scene.addBody(size:F3(repeating:0.2),density:100,friction:0.5,position:F3(0,0,0.099))
        let compiled=try FPGSSceneCompiler.compile(from:scene)
        let bad=FaultProducer(try GPUSolver(scene:scene),submitted:submitted)
        let resident=try FPGSResidentSolver(model:compiled.model,initialState:compiled.initialState,producer:bad,
            bodyTargets:compiled.bodyMap.sceneBodyOfFPGSBody,worldOrigins:[.zero])
        XCTAssertThrowsError(try resident.run(steps:4,dt:1/240))
        var state=compiled.initialState
        if submitted {
            XCTAssertThrowsError(try resident.download(into:&state))
            XCTAssertThrowsError(try resident.run(steps:1,dt:1/240))
            try resident.upload(compiled.initialState)
        } else {
            try resident.download(into:&state)
            XCTAssertEqual(state.q,compiled.initialState.q)
            XCTAssertEqual(state.qd,compiled.initialState.qd)
        }
        try resident.run(steps:4,dt:1/240)
        try resident.download(into:&state)
        let fresh=try FPGSResidentSolver(model:compiled.model,initialState:compiled.initialState,producer:GPUSolver(scene:scene),
            bodyTargets:compiled.bodyMap.sceneBodyOfFPGSBody,worldOrigins:[.zero])
        try fresh.run(steps:4,dt:1/240)
        var expected=compiled.initialState;try fresh.download(into:&expected)
        XCTAssertEqual(state.q,expected.q);XCTAssertEqual(state.qd,expected.qd)
    }
}
