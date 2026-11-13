import XCTest
import Metal
import SteelCore
import SteelDemos
@testable import SteelMetal

final class FPGSDeviceContactPreparationTests: XCTestCase {
    private func buffer<T>(_ values: [T], device: MTLDevice) -> MTLBuffer {
        values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    }

    func testDevicePreparationPreservesSerialPhysicsThroughPairChurn() throws {
        var scene = PhysicsScene(name: "resident-contact-history")
        for i in 0..<3 {
            _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(Float(i),0,0.1))
        }
        let compiled = try FPGSSceneCompiler.compile(from: scene, worlds: 3)
        let capacity = FPGSCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: 3)
        let host = try FPGSMetalSolver(model: compiled.model, capacity: capacity, contactStorage: .externalOnly)
        let gpu = try FPGSMetalSolver(model: compiled.model, capacity: capacity, contactStorage: .externalOnly)
        host.upload(compiled.initialState); gpu.upload(compiled.initialState)
        let preparation = try FPGSDeviceContactPreparation(solver: gpu)
        let queue = try XCTUnwrap(gpu.device.makeCommandQueue())
        let frames: [[(Int32,Int32,Int32)]] = [
            [(2,0,7),(0,1,7),(2,1,9)], [(0,0,8),(2,1,9),(0,1,7)],
            [(2,1,10),(0,1,7)], [], [(0,1,7),(2,0,7)]]
        let command=try XCTUnwrap(queue.makeCommandBuffer())
        let encoder=try XCTUnwrap(command.makeComputeCommandEncoder())
        for (frameIndex, frame) in frames.enumerated() {
            let pairs = frame.isEmpty ? [(Int32(0),Int32(0),Int32(0))] : frame
            let contactCount = frameIndex == 2 ? 1 : 4
            let featureOffset: Int32 = frameIndex == 1 ? 2 : 0
            var records: [RigidContactRecord] = []
            for (w,s,f) in pairs {
                for k in 0..<8 {
                    let x=Float(k%2)*0.1-0.05, y=Float((k/2)%2)*0.1-0.05
                    records.append(RigidContactRecord(shapeA:s,shapeB:-1,worldIndex:w,
                        feature:f+Int32(k)+featureOffset,pointA:F3(x,y,-0.1),thicknessA:0,
                        pointB:F3(Float(s)+x,y,0),thicknessB:0,normal:F3(0,0,-1),friction:0.5))
                }
            }
            let device=gpu.device
            let stream = RigidContactMetalStream(records:buffer(records,device:device),
                materials:buffer(records.map{_ in RigidContactMaterial(restitution:0)},device:device),
                pairContactCounts:buffer(pairs.map{_ in UInt32(frame.isEmpty ? 0 : contactCount)},device:device),
                pairShapes:buffer(pairs.map{SIMD2($0.1,Int32(-1))},device:device),
                pairFeatures:buffer(pairs.flatMap{pair in (0..<8).map{pair.2+Int32($0)+featureOffset}},device:device),
                pairWorlds:buffer(pairs.map{$0.0},device:device),pairCount:frame.count,
                candidatePairCount:frame.count,pairCapacity:pairs.count)
            try host.run(steps:1,dt:1/240,metalContacts:stream)
            let header=buffer([UInt32(frame.count),UInt32(frame.count),0,0],device:device)
            try preparation.encode(RigidContactMetalBatch(storage:stream.storage,header:header),into:encoder)
            _ = try gpu.encodeStep(encoder,dt:1/240,externalPairCount:gpu.externalPairCapacity,
                externalRecords:stream.records,externalMaterials:stream.materials,externalPairCounts:stream.pairContactCounts,
                devicePairCount:preparation.totalPairs,devicePairDispatch:preparation.solveDispatch)
            gpu.stepCounter += 1
        }
        encoder.endEncoding()
        XCTAssertEqual(command.status,.notEnqueued)
        command.commit();command.waitUntilCompleted()
        XCTAssertEqual(command.status,.completed,"\(String(describing:command.error))")
        XCTAssertEqual(preparation.errors.contents().assumingMemoryBound(to:UInt32.self)[0],0)
        var expected=compiled.initialState,actual=compiled.initialState
        host.download(into:&expected);gpu.download(into:&actual)
        XCTAssertEqual(actual.q,expected.q)
        XCTAssertEqual(actual.qd,expected.qd)
    }
    func testResidentHistoryKeepsIdentityAcrossLargeReorderedPairSets() throws {
        var scene=PhysicsScene(name:"resident-pair-order")
        for i in 0..<128 {
            _ = scene.addBody(size:F3(repeating:0.1),density:100,friction:0.5,position:F3(Float(i),0,1))
        }
        let compiled=try FPGSSceneCompiler.compile(from:scene,worlds:2)
        let gpu=try FPGSMetalSolver(model:compiled.model,
            capacity:FPGSCapacity(maxRowsPerWorld:512,maxContactPairsPerWorld:128),contactStorage:.externalOnly)
        let preparation=try FPGSDeviceContactPreparation(solver:gpu)
        let device=gpu.device,queue=try XCTUnwrap(device.makeCommandQueue())
        var prior: [Int:Int32]=[:]
        for frame in 0..<4 {
            if frame==1 {
                let epochs=preparation.historyState.contents().assumingMemoryBound(to:SIMD2<UInt32>.self)
                for world in 0..<2 { epochs[world].x=UInt32.max-1 }
            }
            let keys=(0..<256).filter { frame != 2 || $0 % 3 != 0 }
            let ordered=frame.isMultiple(of:2) ? keys : keys.reversed().map{$0}
            let n=ordered.count
            let storage=RigidContactMetalStorage(
                records:device.makeBuffer(length:n*8*64,options:.storageModePrivate)!,
                materials:device.makeBuffer(length:n*8*8,options:.storageModePrivate)!,
                pairContactCounts:buffer([UInt32](repeating:1,count:n),device:device),
                pairShapes:buffer(ordered.map{SIMD2(Int32($0%128),Int32(-1))},device:device),
                pairFeatures:buffer(ordered.flatMap{_ in [Int32](0..<8)},device:device),
                pairWorlds:buffer(ordered.map{Int32($0/128)},device:device),pairCapacity:n)
            let command=try XCTUnwrap(queue.makeCommandBuffer())
            let encoder=try XCTUnwrap(command.makeComputeCommandEncoder())
            try preparation.encode(RigidContactMetalBatch(storage:storage,
                header:buffer([UInt32(n),UInt32(n),0,0],device:device)),into:encoder)
            encoder.endEncoding();command.commit();command.waitUntilCompleted()
            XCTAssertEqual(command.status,.completed)
            XCTAssertEqual(preparation.errors.contents().assumingMemoryBound(to:UInt32.self)[0],0)
            let source=gpu.bExternalSourcePair.contents().assumingMemoryBound(to:Int32.self)
            let identities=gpu.bExternalPairIdentity.contents().assumingMemoryBound(to:Int32.self)
            let worlds=gpu.bExternalPairWorld.contents().assumingMemoryBound(to:Int32.self)
            var next: [Int:Int32]=[:],lastSource=[-1,-1]
            for i in 0..<n {
                let src=Int(source[i]),key=ordered[src],world=key/128
                XCTAssertEqual(Int(worlds[i]),world)
                XCTAssertGreaterThan(src,lastSource[world]);lastSource[world]=src
                if let old=prior[key] { XCTAssertEqual(identities[i],old,"retained key \(key)") }
                next[key]=identities[i]
            }
            XCTAssertEqual(Set(next.values).count,n)
            prior=next
        }
    }

    func testMalformedMetadataLeavesWarmHistoryUntouchedAndFailureIsSticky() throws {
        var scene=PhysicsScene(name:"resident-contact-errors")
        _ = scene.addBody(size:F3(repeating:0.2),density:100,friction:0.5,position:F3(0,0,0.1))
        let compiled=try FPGSSceneCompiler.compile(from:scene,worlds:2)
        let gpu=try FPGSMetalSolver(model:compiled.model,
            capacity:FPGSCapacity(maxRowsPerWorld:32,maxContactPairsPerWorld:1),contactStorage:.externalOnly)
        let queue=try XCTUnwrap(gpu.device.makeCommandQueue())
        let device=gpu.device
        for kind in 0..<7 {
            let preparation=try FPGSDeviceContactPreparation(solver:gpu)
            let warm=gpu.bWarmStore.contents().assumingMemoryBound(to:Float.self)
            for i in 0..<gpu.bWarmStore.length/4 { warm[i]=Float(i+1) }
            let saved=Data(bytes:gpu.bWarmStore.contents(),count:gpu.bWarmStore.length)
            func batch(invalid:Bool) -> RigidContactMetalBatch {
                let world: Int32 = invalid && kind==0 ? 2 : 0
                let count: UInt32 = invalid && kind==1 ? 9 : (invalid && kind==2 ? 2 : 1)
                let shape: Int32 = invalid && kind==3 ? 99 : 0
                let header: [UInt32] = [invalid && kind==4 ? 2 : 1,
                    invalid && kind==5 ? 3 : (invalid && kind==4 ? 2 : 1),invalid && kind==6 ? 1 : 0,0]
                let storage=RigidContactMetalStorage(records:device.makeBuffer(length:2*8*64,options:.storageModePrivate)!,
                    materials:device.makeBuffer(length:2*8*8,options:.storageModePrivate)!,
                    pairContactCounts:buffer([count,UInt32(1)],device:device),
                    pairShapes:buffer([SIMD2(shape,Int32(-1)),SIMD2(Int32(0),Int32(-1))],device:device),
                    pairFeatures:buffer([Int32](repeating:7,count:16),device:device),
                    pairWorlds:buffer([world,Int32(0)],device:device),pairCapacity:2)
                return RigidContactMetalBatch(storage:storage,header:buffer(header,device:device))
            }
            let command=try XCTUnwrap(queue.makeCommandBuffer())
            let encoder=try XCTUnwrap(command.makeComputeCommandEncoder())
            try preparation.encode(batch(invalid:true),into:encoder)
            try preparation.encode(batch(invalid:false),into:encoder)
            encoder.endEncoding();command.commit();command.waitUntilCompleted()
            XCTAssertEqual(command.status,.completed)
            XCTAssertNotEqual(preparation.errors.contents().assumingMemoryBound(to:UInt32.self)[0],0,"case \(kind)")
            XCTAssertEqual(Data(bytes:gpu.bWarmStore.contents(),count:gpu.bWarmStore.length),saved,"case \(kind)")
        }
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
}
