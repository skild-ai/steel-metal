// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import Scene
@testable import Solver
import Collision

final class SteelDeviceContactPreparationTests: XCTestCase {
    private func buffer<T>(_ values: [T], device: MTLDevice) -> MTLBuffer {
        values.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
    }

    func testDevicePreparationPreservesSerialPhysicsThroughPairChurn() throws {
        var scene = PhysicsScene(name: "resident-contact-history")
        for i in 0..<3 {
            _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(Float(i), 0, 0.1))
        }
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 3)
        let capacity = SteelCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: 3)
        let host = try SteelMetalSolver(model: compiled.model, capacity: capacity, contactStorage: .externalOnly)
        let gpu = try SteelMetalSolver(model: compiled.model, capacity: capacity, contactStorage: .externalOnly)
        host.upload(compiled.initialState)
        gpu.upload(compiled.initialState)
        let preparation = try SteelDeviceContactPreparation(solver: gpu)
        let queue = try XCTUnwrap(gpu.device.makeCommandQueue())
        let frames: [[(Int32, Int32, Int32)]] = [
            [(2, 0, 7), (0, 1, 7), (2, 1, 9)], [(0, 0, 8), (2, 1, 9), (0, 1, 7)],
            [(2, 1, 10), (0, 1, 7)], [], [(0, 1, 7), (2, 0, 7)],
        ]
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        for (frameIndex, frame) in frames.enumerated() {
            let pairs = frame.isEmpty ? [(Int32(0), Int32(0), Int32(0))] : frame
            let contactCount = frameIndex == 2 ? 1 : 4
            let featureOffset: Int32 = frameIndex == 1 ? 2 : 0
            var records: [RigidContactRecord] = []
            for (w, s, f) in pairs {
                for k in 0..<8 {
                    let x = Float(k % 2) * 0.1 - 0.05, y = Float((k / 2) % 2) * 0.1 - 0.05
                    records.append(
                        RigidContactRecord(
                            shapeA: s, shapeB: -1, worldIndex: w,
                            feature: f + Int32(k) + featureOffset, pointA: F3(x, y, -0.1), thicknessA: 0,
                            pointB: F3(Float(s) + x, y, 0), thicknessB: 0, normal: F3(0, 0, -1), friction: 0.5))
                }
            }
            let device = gpu.device
            let stream = RigidContactMetalStream(
                records: buffer(records, device: device),
                materials: buffer(records.map { _ in RigidContactMaterial(restitution: 0) }, device: device),
                pairContactCounts: buffer(pairs.map { _ in UInt32(frame.isEmpty ? 0 : contactCount) }, device: device),
                pairShapes: buffer(pairs.map { SIMD2($0.1, Int32(-1)) }, device: device),
                pairFeatures: buffer(
                    pairs.flatMap { pair in (0..<8).map { pair.2 + Int32($0) + featureOffset } }, device: device),
                pairWorlds: buffer(pairs.map { $0.0 }, device: device), pairCount: frame.count,
                candidatePairCount: frame.count, pairCapacity: pairs.count)
            try host.run(steps: 1, dt: 1 / 240, metalContacts: stream)
            let header = buffer([UInt32(frame.count), UInt32(frame.count), 0, 0], device: device)
            let batch = RigidContactMetalBatch(storage: stream.storage, header: header)
            let contacts = try preparation.encode(batch, into: encoder)
            _ = try gpu.encodeStep(encoder, dt: 1 / 240, contacts: contacts)
            gpu.stepCounter += 1
        }
        encoder.endEncoding()
        XCTAssertEqual(command.status, .notEnqueued)
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed, "\(String(describing:command.error))")
        XCTAssertEqual(preparation.errors.contents().assumingMemoryBound(to: UInt32.self)[0], 0)
        var expected = compiled.initialState, actual = compiled.initialState
        host.download(into: &expected)
        gpu.download(into: &actual)
        XCTAssertEqual(actual.q, expected.q)
        XCTAssertEqual(actual.qd, expected.qd)
    }
    func testWideManifoldPublishesAllEightRowBlocksOnDevice() throws {
        var scene = PhysicsScene(name: "wide-contact-manifold")
        for i in 0..<2 {
            _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(Float(i), 0, 0.1))
        }
        let compiled = try SteelSceneCompiler.compile(from: scene)
        var records: [RigidContactRecord] = []
        for i in 0..<32 {
            let shape = Int32(i / 16)
            let point = F3(Float(shape), 0, 0)
            records.append(.init(shapeA: shape, shapeB: -1, worldIndex: 0, feature: Int32(i % 16),
                                 pointA: F3(0, 0, -0.1), thicknessA: 0,
                                 pointB: point, thicknessB: 0, normal: F3(0, 0, -1), friction: 0.5))
        }
        for capacity in [4, 128] {
            let gpu = try SteelMetalSolver(model: compiled.model,
                capacity: SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: capacity),
                contactStorage: .externalOnly)
            let device = gpu.device
            let stream = RigidContactMetalStream(records: buffer(records, device: device),
                materials: buffer(records.map { _ in RigidContactMaterial(restitution: 0) }, device: device),
                pairContactCounts: buffer([UInt32(13), 1], device: device),
                pairShapes: buffer([SIMD2<Int32>(0, -1), SIMD2<Int32>(1, -1)], device: device),
                pairFeatures: buffer(records.map(\.feature), device: device),
                pairWorlds: buffer([Int32(0), 0], device: device),
                pairCount: 2, candidatePairCount: 2, pairCapacity: 2, contactStride: 16)
            XCTAssertEqual(try gpu.prepareExternalContacts(stream), 3)

            let queue = try XCTUnwrap(device.makeCommandQueue())
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            let preparation = try SteelDeviceContactPreparation(solver: gpu)
            let header = buffer([UInt32(2), 2, 0, 0], device: device)
            let input = try preparation.encode(.init(storage: stream.storage, header: header), into: encoder)
            XCTAssertTrue(input.stream?.manifolds.records.points === stream.records)
            let pageCounts = try XCTUnwrap(input.stream?.manifolds.records.contactCounts)
            encoder.endEncoding()
            let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
            let counts = try XCTUnwrap(device.makeBuffer(length: 16, options: .storageModeShared))
            blit.copy(from: pageCounts, sourceOffset: 0, to: counts, destinationOffset: 0, size: 16)
            blit.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed, String(describing: command.error))
            XCTAssertEqual(preparation.errors.contents().load(as: UInt32.self), 0)
            XCTAssertEqual(preparation.totalPairs.contents().load(as: UInt32.self), 3)
            let actual = UnsafeBufferPointer(start: counts.contents().assumingMemoryBound(to: UInt32.self), count: 4)
            XCTAssertEqual(Array(actual), [8, 5, 1, 0])
            let sources = gpu.bExternalSourcePair.contents().assumingMemoryBound(to: Int32.self)
            XCTAssertEqual(Array(UnsafeBufferPointer(start: sources, count: 3)), [0, 1, 2])
        }
    }

    func testCPUContactStreamPagesAWidePair() throws {
        var scene = PhysicsScene(name: "wide CPU contact stream")
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: .zero)
        let model = try SteelSceneCompiler.compile(from: scene).model
        let solver = SteelCPUSolver(model: model)
        var stream = RigidContactStream(capacity: 13)
        for i in 0..<13 {
            stream.append(.init(shapeA: 0, shapeB: -1, worldIndex: 0, feature: Int32(i),
                                pointA: .zero, thicknessA: 0, pointB: .zero, thicknessB: 0,
                                normal: F3(0, 0, -1), friction: 0), material: .init(restitution: 0))
        }
        let runs = try solver.validatedExternalContactRuns(stream)
        XCTAssertEqual(runs.map { $0.end - $0.start }, [8, 5])
        XCTAssertEqual(runs.map { $0.key.page }, [0, 1])
    }

    func testPackedOverflowFeedsHostAndResidentPageAdapters() throws {
        var scene = PhysicsScene(name: "contact row arena")
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: .zero)
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(1, 0, 0))
        let model = try SteelSceneCompiler.compile(from: scene).model
        let gpu = try SteelMetalSolver(model: model,
            capacity: SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 32), contactStorage: .externalOnly)
        let device = gpu.device
        let records = try XCTUnwrap(device.makeBuffer(length: 32 * 64, options: .storageModeShared))
        let materials = try XCTUnwrap(device.makeBuffer(length: 32 * 8, options: .storageModeShared))
        let counts = buffer([UInt32(13), 1, 0], device: device)
        let shapes = buffer([SIMD2<Int32>(0, -1), SIMD2<Int32>(1, -1), .zero], device: device)
        let features = buffer((0..<32).map(Int32.init), device: device)
        let worlds = buffer([Int32](repeating: 0, count: 3), device: device)
        let overflow = RigidContactMetalOverflow(pairOffsets: buffer([UInt32(0), 0, 0], device: device),
                                                 rowCapacity: 8, maxContactsPerPair: 16)
        let stream = RigidContactMetalStream(records: records, materials: materials, pairContactCounts: counts,
            pairShapes: shapes, pairFeatures: features, pairWorlds: worlds, pairCount: 2, candidatePairCount: 2,
            pairCapacity: 3, overflow: overflow)
        XCTAssertEqual(try gpu.prepareExternalContacts(stream), 3)
        let sources = gpu.bExternalSourcePair.contents().assumingMemoryBound(to: Int32.self)
        XCTAssertEqual(Array(UnsafeBufferPointer(start: sources, count: 3)), [0, 1, 3])

        let preparation = try SteelDeviceContactPreparation(solver: gpu)
        let command = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        let result = try preparation.encode(.init(storage: stream.storage,
            header: buffer([UInt32(2), 2, 0, 8], device: device)), into: encoder)
        XCTAssertTrue(result.stream?.manifolds.records.points === records)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed, String(describing: command.error))
        XCTAssertEqual(preparation.errors.contents().load(as: UInt32.self), 0)
        XCTAssertEqual(preparation.totalPairs.contents().load(as: UInt32.self), 3)
        XCTAssertEqual(Array(UnsafeBufferPointer(start: sources, count: 3)), [0, 1, 3])
    }

    func testWideFeatureValidationAcrossPartialTiles() throws {
        var scene = PhysicsScene(name: "feature validation")
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: .zero)
        let model = try SteelSceneCompiler.compile(from: scene).model
        let gpu = try SteelMetalSolver(model: model,
            capacity: SteelCapacity(maxRowsPerWorld: 1024, maxContactPairsPerWorld: 64), contactStorage: .externalOnly)
        let device = gpu.device
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let stride = 264
        for (count, repeated) in [(13, false), (13, true), (256, false), (257, false), (257, true)] {
            var features = (0..<stride).map(Int32.init)
            features[0] = -1
            if repeated { features[count - 1] = -1 }
            let preparation = try SteelDeviceContactPreparation(solver: gpu)
            let storage = RigidContactMetalStorage(
                records: try XCTUnwrap(device.makeBuffer(length: stride * 64, options: .storageModeShared)),
                materials: try XCTUnwrap(device.makeBuffer(length: stride * 8, options: .storageModeShared)),
                pairContactCounts: buffer([UInt32(count)], device: device),
                pairShapes: buffer([SIMD2<Int32>(0, -1)], device: device),
                pairFeatures: buffer(features, device: device), pairWorlds: buffer([Int32(0)], device: device),
                pairCapacity: 1, contactStride: stride)
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            _ = try preparation.encode(.init(storage: storage, header: buffer([UInt32(1), 1, 0, 0], device: device)), into: encoder)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed, String(describing: command.error))
            XCTAssertEqual(preparation.errors.contents().load(as: UInt32.self), repeated ? 8 : 0)
        }
    }

    func testResidentHistoryKeepsIdentityAcrossLargeReorderedPairSets() throws {
        var scene = PhysicsScene(name: "resident-pair-order")
        for i in 0..<128 {
            _ = scene.addBody(size: F3(repeating: 0.1), density: 100, friction: 0.5, position: F3(Float(i), 0, 1))
        }
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 2)
        let gpu = try SteelMetalSolver(
            model: compiled.model,
            capacity: SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 128), contactStorage: .externalOnly)
        let preparation = try SteelDeviceContactPreparation(solver: gpu)
        let device = gpu.device, queue = try XCTUnwrap(device.makeCommandQueue())
        var prior: [Int: Int32] = [:]
        for frame in 0..<4 {
            if frame == 1 {
                let epochs = preparation.historyState.contents().assumingMemoryBound(to: SIMD2<UInt32>.self)
                for world in 0..<2 { epochs[world].x = UInt32.max - 1 }
            }
            let keys = (0..<256).filter { frame != 2 || $0 % 3 != 0 }
            let ordered = frame.isMultiple(of: 2) ? keys : keys.reversed().map { $0 }
            let n = ordered.count
            let storage = RigidContactMetalStorage(
                records: device.makeBuffer(length: n * 8 * 64, options: .storageModePrivate)!,
                materials: device.makeBuffer(length: n * 8 * 8, options: .storageModePrivate)!,
                pairContactCounts: buffer([UInt32](repeating: 1, count: n), device: device),
                pairShapes: buffer(ordered.map { SIMD2(Int32($0 % 128), Int32(-1)) }, device: device),
                pairFeatures: buffer(ordered.flatMap { _ in [Int32](0..<8) }, device: device),
                pairWorlds: buffer(ordered.map { Int32($0 / 128) }, device: device), pairCapacity: n)
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            try preparation.encode(
                RigidContactMetalBatch(
                    storage: storage,
                    header: buffer([UInt32(n), UInt32(n), 0, 0], device: device)), into: encoder)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            XCTAssertEqual(preparation.errors.contents().assumingMemoryBound(to: UInt32.self)[0], 0)
            let source = gpu.bExternalSourcePair.contents().assumingMemoryBound(to: Int32.self)
            let identities = gpu.bExternalPairIdentity.contents().assumingMemoryBound(to: Int32.self)
            let worlds = gpu.bExternalPairWorld.contents().assumingMemoryBound(to: Int32.self)
            var next: [Int: Int32] = [:], lastSource = [-1, -1]
            for i in 0..<n {
                let src = Int(source[i]), key = ordered[src], world = key / 128
                XCTAssertEqual(Int(worlds[i]), world)
                XCTAssertGreaterThan(src, lastSource[world])
                lastSource[world] = src
                if let old = prior[key] { XCTAssertEqual(identities[i], old, "retained key \(key)") }
                next[key] = identities[i]
            }
            XCTAssertEqual(Set(next.values).count, n)
            prior = next
        }
    }

    func testLiveMaterialClearsOnlyItsResidentImpulseAndKeepsTheWitness() throws {
        var scene = PhysicsScene(name: "two independent supports")
        _ = scene.addBody(size: F3(6, 2, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
        for x: Float in [-1, 1] {
            _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(x, 0, 0.099))
        }
        let compiled = try SteelSceneCompiler.compile(from: scene)
        let producer = try RigidContactGPUProducer(scene: scene)
        var options = SteelOptions()
        options.contactWarmStart = true
        let resident = try SteelResidentSolver(
            model: compiled.model, initialState: compiled.initialState,
            producer: producer, bodyTargets: compiled.bodyMap.sceneBodyOfSteelBody, worldOrigins: [.zero],
            options: options)
        try resident.run(steps: 3, dt: 1 / 240)
        let preparation = try XCTUnwrap(resident.preparation)
        let live = preparation.occupied.contents().assumingMemoryBound(to: UInt32.self)
        let keys = preparation.keys.contents().assumingMemoryBound(to: SIMD2<Int32>.self)
        let slots = (0..<resident.solver.externalPairCapacity).filter { live[$0] != 0 }
        XCTAssertEqual(slots.count, 2)
        let shape = Int32(try compiled.model.editedCollider(body: 0, slot: 0).source)
        let edited = try XCTUnwrap(slots.first { keys[$0].x == shape || keys[$0].y == shape })
        let other = try XCTUnwrap(slots.first { $0 != edited })
        func readBuffer(_ buf: MTLBuffer, offset: Int, count: Int) throws -> Data {
            if buf.storageMode != .private {
                return Data(bytes: buf.contents() + offset, count: count)
            }
            let staging = try XCTUnwrap(resident.device.makeBuffer(length: count, options: .storageModeShared))
            let cmd = try XCTUnwrap(resident.commandQueue.makeCommandBuffer())
            resident.solver.syncSparseMappings(to: cmd)
            let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
            blit.copy(from: buf, sourceOffset: offset, to: staging, destinationOffset: 0, size: count)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            return Data(bytes: staging.contents(), count: count)
        }
        func writeBuffer(_ buf: MTLBuffer, offset: Int, data: Data) throws {
            if buf.storageMode != .private {
                data.withUnsafeBytes { buf.contents().advanced(by: offset).copyMemory(from: $0.baseAddress!, byteCount: data.count) }
                return
            }
            let staging = try XCTUnwrap(data.withUnsafeBytes {
                resident.device.makeBuffer(bytes: $0.baseAddress!, length: data.count, options: .storageModeShared)
            })
            let cmd = try XCTUnwrap(resident.commandQueue.makeCommandBuffer())
            resident.solver.syncSparseMappings(to: cmd)
            let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
            blit.copy(from: staging, sourceOffset: 0, to: buf, destinationOffset: offset, size: data.count)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        // Seed every component so this detects a stale tangent even when the bodies are at rest.
        for slot in slots {
            var impulse: Float = 9
            try writeBuffer(resident.solver.bWarmStore, offset: slot * SteelWarmLayout.rowsPerPair * 4,
                            data: Data(bytes: &impulse, count: 4))
            var v = SIMD4<Float>(1, 2, 3, 4)
            let base = slot * SteelMetalSolver.frictionPatchPairStride + 96
            for i in 1...3 {
                try writeBuffer(resident.solver.bFrictionPatches, offset: base + i * 16,
                                data: Data(bytes: &v, count: 16))
            }
        }
        try resident.updateShapeMaterial(body: 0, friction: 0.2)
        XCTAssertNotEqual(live[edited], 0)
        let editedImpulse = try readBuffer(resident.solver.bWarmStore, offset: edited * SteelWarmLayout.rowsPerPair * 4, count: 4)
            .withUnsafeBytes { $0.load(as: Float.self) }
        let otherImpulse = try readBuffer(resident.solver.bWarmStore, offset: other * SteelWarmLayout.rowsPerPair * 4, count: 4)
            .withUnsafeBytes { $0.load(as: Float.self) }
        XCTAssertEqual(editedImpulse, 0)
        XCTAssertEqual(otherImpulse, 9)
        for i in 1...3 {
            let ea = try readBuffer(resident.solver.bFrictionPatches,
                                    offset: edited * SteelMetalSolver.frictionPatchPairStride + 96 + i * 16, count: 16)
                .withUnsafeBytes { $0.load(as: SIMD4<Float>.self) }
            let oa = try readBuffer(resident.solver.bFrictionPatches,
                                    offset: other * SteelMetalSolver.frictionPatchPairStride + 96 + i * 16, count: 16)
                .withUnsafeBytes { $0.load(as: SIMD4<Float>.self) }
            XCTAssertEqual(ea, SIMD4(1, 2, 3, 0))
            XCTAssertEqual(oa, SIMD4(1, 2, 3, 4))
        }
    }

    func testMalformedMetadataLeavesWarmHistoryUntouchedAndFailureIsSticky() throws {
        var scene = PhysicsScene(name: "resident-contact-errors")
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(0, 0, 0.1))
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 2)
        let gpu = try SteelMetalSolver(
            model: compiled.model,
            capacity: SteelCapacity(maxRowsPerWorld: 32, maxContactPairsPerWorld: 1), contactStorage: .externalOnly)
        let queue = try XCTUnwrap(gpu.device.makeCommandQueue())
        let device = gpu.device
        let warmBytes = gpu.usesSparseWarmStore
            ? compiled.model.worldCount * gpu.mappedPairSlots * SteelWarmLayout.rowsPerPair * 4
            : gpu.bWarmStore.length
        func readWarm() throws -> Data {
            if gpu.bWarmStore.storageMode != .private {
                return Data(bytes: gpu.bWarmStore.contents(), count: warmBytes)
            }
            let staging = try XCTUnwrap(device.makeBuffer(length: warmBytes, options: .storageModeShared))
            let cmd = try XCTUnwrap(gpu.queue.makeCommandBuffer())
            gpu.syncSparseMappings(to: cmd)
            let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
            blit.copy(from: gpu.bWarmStore, sourceOffset: 0, to: staging, destinationOffset: 0, size: warmBytes)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            return Data(bytes: staging.contents(), count: warmBytes)
        }
        for kind in 0..<7 {
            let preparation = try SteelDeviceContactPreparation(solver: gpu)
            let seed = (0..<(warmBytes / 4)).map { Float($0 + 1) }
            let saved = seed.withUnsafeBytes { Data($0) }
            if gpu.bWarmStore.storageMode != .private {
                saved.withUnsafeBytes { gpu.bWarmStore.contents().copyMemory(from: $0.baseAddress!, byteCount: warmBytes) }
            } else {
                let staging = try XCTUnwrap(saved.withUnsafeBytes {
                    device.makeBuffer(bytes: $0.baseAddress!, length: warmBytes, options: .storageModeShared)
                })
                let cmd = try XCTUnwrap(gpu.queue.makeCommandBuffer())
                gpu.syncSparseMappings(to: cmd)
                let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
                blit.copy(from: staging, sourceOffset: 0, to: gpu.bWarmStore, destinationOffset: 0, size: warmBytes)
                blit.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
            }
            func batch(invalid: Bool) -> RigidContactMetalBatch {
                let world: Int32 = invalid && kind == 0 ? 2 : 0
                let count: UInt32 = invalid && kind == 1 ? 9 : (invalid && kind == 2 ? 2 : 1)
                let shape: Int32 = invalid && kind == 3 ? 99 : 0
                let header: [UInt32] = [
                    invalid && kind == 4 ? 2 : 1,
                    invalid && kind == 5 ? 3 : (invalid && kind == 4 ? 2 : 1), invalid && kind == 6 ? 1 : 0, 0,
                ]
                let storage = RigidContactMetalStorage(
                    records: device.makeBuffer(length: 2 * 8 * 64, options: .storageModePrivate)!,
                    materials: device.makeBuffer(length: 2 * 8 * 8, options: .storageModePrivate)!,
                    pairContactCounts: buffer([count, UInt32(1)], device: device),
                    pairShapes: buffer([SIMD2(shape, Int32(-1)), SIMD2(Int32(0), Int32(-1))], device: device),
                    pairFeatures: buffer([Int32](repeating: 7, count: 16), device: device),
                    pairWorlds: buffer([world, Int32(0)], device: device), pairCapacity: 2)
                return RigidContactMetalBatch(storage: storage, header: buffer(header, device: device))
            }
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            gpu.syncSparseMappings(to: command)
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            gpu.useSparseResources(on: encoder)
            try preparation.encode(batch(invalid: true), into: encoder)
            try preparation.encode(batch(invalid: false), into: encoder)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            XCTAssertNotEqual(preparation.errors.contents().assumingMemoryBound(to: UInt32.self)[0], 0, "case \(kind)")
            XCTAssertEqual(try readWarm(), saved, "case \(kind)")
        }
    }

    func testArticulatedMotionMatchesCPUWithWorldOffsetsAndSparseMapping() throws {
        let compiled = try SteelSceneCompiler.compile(from: SteelPassivePendulumTests.pendulum(links: 3), worlds: 3, budget: .metal)
        let gpu = try SteelMetalSolver(model: compiled.model, contactStorage: .externalOnly)
        var state = compiled.initialState
        for i in state.qd.indices { state.qd[i] = Float(i % 11 - 5) * 0.1 }
        gpu.upload(state)
        let bodyCount = compiled.model.bodyCount
        let mapping = (0..<bodyCount).map { $0 == 2 ? -1 : bodyCount - $0 }
        let origins: [F3] = [.zero, F3(10, -20, 0), F3(-20, 10, 2)]
        func output() -> MTLBuffer {
            buffer([SIMD4<Float>](repeating: SIMD4(0, 0, 0, 17), count: bodyCount + 1), device: gpu.device)
        }
        let positions = output(), rotations = output(), linear = output(), angular = output()
        let motion = try SteelDeviceMotionPublication(
            solver: gpu, bodyTargets: mapping, worldOrigins: origins,
            positions: positions, rotations: rotations, linear: linear, angular: angular)
        let queue = try XCTUnwrap(gpu.device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer()),
            encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        motion.encode(into: encoder)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed, "\(String(describing:command.error))")
        let cpu = SteelCPUSolver(model: compiled.model)
        let expected = cpu.bodyPoseStream(state, sceneBodyOfSteelBody: mapping).records
        for (body, record) in expected.enumerated() where record.body >= 0 {
            let world = body / (bodyCount / 3)
            let wanted = [
                SIMD4(record.position + origins[world], 17), record.rotation.vector,
                SIMD4(record.linearVelocity, 0), SIMD4(record.angularVelocity, 0),
            ]
            for (index, output) in [positions, rotations, linear, angular].enumerated() {
                let actual = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)[record.body]
                for k in 0..<4 {
                    XCTAssertEqual(actual[k], wanted[index][k], accuracy: 2e-5, "body \(body), output \(index)")
                }
            }
        }
        XCTAssertEqual(positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)[0], SIMD4(0, 0, 0, 17))
    }

    func testCollisionAndSolveShareOneCommand() throws {
        var scene = PhysicsScene(name: "resident-collision-solve")
        _ = scene.addBody(size: F3(2, 2, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(0, 0, 0.099))
        let compiled = try SteelSceneCompiler.compile(from: scene)
        let reference = try SteelMetalSolver(model: compiled.model, contactStorage: .externalOnly)
        reference.upload(compiled.initialState)
        let producer = try RigidContactGPUProducer(scene: scene),
            referenceProducer = try RigidContactGPUProducer(scene: scene)
        let reader = SteelCPUSolver(model: compiled.model)
        var referenceState = compiled.initialState
        for _ in 0..<48 {
            referenceProducer.setDrivenBodyStates(
                reader.bodyPoseStream(
                    referenceState,
                    sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody
                ).records)
            try reference.run(steps: 1, dt: 1 / 240, metalContacts: referenceProducer.detectRigidContactsMetal())
            reference.download(into: &referenceState)
        }
        let resident = try SteelResidentSolver(
            model: compiled.model, initialState: compiled.initialState,
            producer: producer, bodyTargets: compiled.bodyMap.sceneBodyOfSteelBody, worldOrigins: [.zero])
        // The reference detects contacts every substep. Newton re-derives reused witnesses from
        // body-local points, which differ from fresh detection by rounding, so match its cadence.
        resident.contactCadence = .everySubstep
        enum Abort: Error { case test }
        XCTAssertThrowsError(
            try resident.run(
                steps: 8, dt: 1 / 240,
                afterStep: { command, _, step in
                    XCTAssertEqual(command.status, .notEnqueued)
                    if step == 5 { throw Abort.test }
                }))
        var actual = compiled.initialState
        try resident.download(into: &actual)
        XCTAssertEqual(actual.q, compiled.initialState.q)
        XCTAssertEqual(actual.qd, compiled.initialState.qd)
        for _ in 0..<2 {
            try resident.run(
                steps: 24, dt: 1 / 240,
                afterStep: { command, _, _ in
                    XCTAssertEqual(command.status, .notEnqueued)
                    XCTAssertThrowsError(try resident.download(into: &actual))
                })
        }
        try resident.download(into: &actual)
        XCTAssertEqual(actual.q, referenceState.q)
        assertRates(actual.qd, referenceState.qd)
        try resident.upload(compiled.initialState)
        try resident.run(steps: 48, dt: 1 / 240)
        try resident.download(into: &actual)
        XCTAssertEqual(actual.q, referenceState.q)
        assertRates(actual.qd, referenceState.qd)
    }

    func testResidentSubsetResetPreservesOtherWorlds() throws {
        var one = PhysicsScene(name: "resident-reset")
        _ = one.addBody(size: F3(20, 20, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
        _ = one.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(0, 0, 0.099))
        let compiled = try SteelSceneCompiler.compile(from: one, worlds: 3)
        var scene = one
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(2, 0, 0.099))
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(4, 0, 0.099))
        let origins: [F3] = [.zero, F3(2, 0, 0), F3(4, 0, 0)]
        func make() throws -> SteelResidentSolver {
            let producer = try RigidContactGPUProducer(scene: scene)
            try producer.configureRigidContactExport(
                shapes: [
                    .init(shape: 0, world: -1),
                    .init(shape: 1, world: 0), .init(shape: 1, world: 1), .init(shape: 1, world: 2),
                ], worldOrigins: origins)
            let solver = try SteelResidentSolver(
                model: compiled.model, initialState: compiled.initialState,
                producer: producer, bodyTargets: [1, 2, 3], worldOrigins: origins)
            // A reset run collides every substep; the others must too to agree bitwise, since
            // Newton's reused witnesses differ from fresh detection by rounding.
            solver.contactCadence = .everySubstep
            return solver
        }
        let reset = try make(), uninterrupted = try make(), fresh = try make()
        try reset.run(steps: 10, dt: 1 / 240)
        try uninterrupted.run(steps: 12, dt: 1 / 240)
        try fresh.run(steps: 1, dt: 1 / 240)
        let mask = buffer([UInt32](repeating: 0, count: 3), device: reset.device)
        try reset.run(
            steps: 2, dt: 1 / 240, resetMask: mask,
            beforeStep: { command, _, step in
                if step == 0 {
                    let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
                    blit.fill(buffer: mask, range: 4..<8, value: 1)
                    blit.endEncoding()
                }
            })
        XCTAssertEqual(mask.contents().assumingMemoryBound(to: UInt32.self)[1], 0)
        var actual = compiled.initialState, kept = compiled.initialState, restarted = compiled.initialState
        try reset.download(into: &actual)
        try uninterrupted.download(into: &kept)
        try fresh.download(into: &restarted)
        let nq = compiled.model.coordCount / 3, nd = compiled.model.dofCount / 3
        for world in 0..<3 {
            let expected = world == 1 ? restarted : kept
            XCTAssertEqual(
                Array(actual.q[world * nq..<(world + 1) * nq]), Array(expected.q[world * nq..<(world + 1) * nq]))
            assertRates(Array(actual.qd[world * nd..<(world + 1) * nd]), Array(expected.qd[world * nd..<(world + 1) * nd]))
        }
    }

    func testNewtonReusesRotatingMaterialPointsWithTheirNormalThicknesses() throws {
        final class FixedPair: RigidContactMetalProducer {
            let base: RigidContactGPUProducer, batch: RigidContactMetalBatch
            init(base: RigidContactGPUProducer, batch: RigidContactMetalBatch) {
                self.base = base
                self.batch = batch
            }
            var device: MTLDevice { base.device }
            func prepareRigidMotionTarget() throws -> RigidBodyMetalMotionTarget { try base.prepareRigidMotionTarget() }
            func reserveRigidEncoding(into command: MTLCommandBuffer) throws { try base.reserveRigidEncoding(into: command) }
            func cancelRigidEncoding(_ command: MTLCommandBuffer) throws { try base.cancelRigidEncoding(command) }
            func encodeRigidContacts(into command: MTLCommandBuffer) throws -> RigidContactMetalBatch { batch }
        }
        var scene = PhysicsScene(name: "off-center rotating witnesses")
        for z: Float in [0, 0.18] {
            _ = scene.addBody(size: F3(repeating: 0.2), density: 125, friction: 0, position: F3(0, 0, z))
        }
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 1)
        var initial = compiled.initialState
        initial.qd[4] = -16
        initial.qd[10] = 12
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let point = RigidContactRecord(shapeA: 0, shapeB: 1, worldIndex: 0, feature: 1,
            pointA: F3(0.08, 0, 0.07), thicknessA: 0.025, pointB: F3(0.08, 0, -0.06),
            thicknessB: 0.025, normal: F3(0, 0, 1), friction: 0)
        let storage = RigidContactMetalStorage(
            records: buffer(Array(repeating: point, count: 8), device: device),
            materials: buffer(Array(repeating: RigidContactMaterial(restitution: 0), count: 8), device: device),
            pairContactCounts: buffer([UInt32(1)], device: device),
            pairShapes: buffer([SIMD2<Int32>(0, 1)], device: device),
            pairFeatures: buffer([Int32](repeating: 1, count: 8), device: device),
            pairWorlds: buffer([Int32(0)], device: device), pairCapacity: 1)
        let batch = RigidContactMetalBatch(storage: storage, header: buffer([UInt32(1), 1, 0, 0], device: device))
        func run(_ cadence: SteelContactCadence) throws -> SteelState {
            let producer = FixedPair(base: try RigidContactGPUProducer(scene: scene, device: device), batch: batch)
            let solver = try SteelResidentSolver(model: compiled.model, initialState: initial, producer: producer,
                bodyTargets: compiled.bodyMap.sceneBodyOfSteelBody, worldOrigins: [.zero], options: SteelOptions())
            solver.contactCadence = cadence
            try solver.run(steps: 4, dt: 1 / 120)
            var result = initial
            try solver.download(into: &result)
            return result
        }
        let restaged = try run(.everySubstep), cached = try run(.perRun())
        XCTAssertGreaterThan(abs(restaged.qd[2] - restaged.qd[8]), 0.5)
        for (a, b) in zip(cached.q, restaged.q) { XCTAssertEqual(a, b, accuracy: 1e-5) }
        for (a, b) in zip(cached.qd, restaged.qd) { XCTAssertEqual(a, b, accuracy: 1e-4) }
    }

    /// Newton gates each step's rows against the current poses, so a contact detected beyond the
    /// gate still stops a body that reaches it later in the reuse interval.
    func testReusedContactsApplyTheGapGateEverySubstep() throws {
        var scene = PhysicsScene(name: "gated reuse")
        _ = scene.addBody(size: F3(2, 2, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
        _ = scene.addBody(size: F3(repeating: 0.1), density: 500, friction: 0.5, position: F3(0, 0, 0.056),
                          velocity: F3(0, 0, -1))
        for i in scene.colliders.indices { scene.colliders[i].contactGap = 0.005 }
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 1)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var options = SteelOptions()
        options.contactGapGate = 0
        func run(_ cadence: SteelContactCadence) throws -> SteelState {
            let solver = try SteelResidentSolver(
                model: compiled.model, initialState: compiled.initialState,
                producer: try RigidContactGPUProducer(scene: scene, device: device),
                bodyTargets: compiled.bodyMap.sceneBodyOfSteelBody, worldOrigins: [.zero], options: options)
            solver.contactCadence = cadence
            try solver.run(steps: 8, dt: 1 / 800)
            var result = compiled.initialState
            try solver.download(into: &result)
            return result
        }
        let reused = try run(.perRun(maxSubsteps: 8)), restaged = try run(.everySubstep)
        // Detected 6 mm apart, beyond a zero gate: ungated reuse would fall about 4.5 mm into the slab.
        XCTAssertGreaterThan(reused.q[2], 0.05 - 0.001)
        XCTAssertEqual(reused.q[2], restaged.q[2], accuracy: 5e-4)
        XCTAssertEqual(reused.qd[2], restaged.qd[2], accuracy: 0.05)
    }

    func testSubmittedContactFailureRequiresRecoveryAndDoesNotDisappear() throws {
        try checkContactFailure(submitted: true)
    }

    func testInvalidContactBufferCancelsEncodingWithoutChangingState() throws {
        try checkContactFailure(submitted: false)
    }

    func testConstraintStatusReportsGlobalProducerLossAndSolvesTheValidPrefix() throws {
        try checkContactFailure(submitted: true, globalOverflow: true)
    }

    private func checkContactFailure(submitted: Bool, globalOverflow: Bool = false) throws {
        final class FaultProducer: RigidContactMetalProducer {
            let base: RigidContactGPUProducer
            var device: MTLDevice { base.device }
            var inject = true
            let submitted: Bool
            let globalOverflow: Bool
            init(_ base: RigidContactGPUProducer, submitted: Bool, globalOverflow: Bool) {
                self.base = base
                self.submitted = submitted
                self.globalOverflow = globalOverflow
            }
            func prepareRigidMotionTarget() throws -> RigidBodyMetalMotionTarget { try base.prepareRigidMotionTarget() }
            func reserveRigidEncoding(into command: MTLCommandBuffer) throws {
                try base.reserveRigidEncoding(into: command)
            }
            func cancelRigidEncoding(_ command: MTLCommandBuffer) throws { try base.cancelRigidEncoding(command) }
            func encodeRigidContacts(into command: MTLCommandBuffer) throws -> RigidContactMetalBatch {
                let batch = try base.encodeRigidContacts(into: command)
                if inject {
                    inject = false
                    if !submitted {
                        let shortHeader = try XCTUnwrap(device.makeBuffer(length: 4, options: .storageModeShared))
                        return RigidContactMetalBatch(storage: batch.storage, header: shortHeader)
                    }
                    let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
                    // The producer retained its ordinary valid contacts. Raise either the
                    // total demanded count or an unrecoverable header error after export.
                    blit.fill(buffer: batch.header, range: globalOverflow ? 4..<8 : 8..<12, value: 1)
                    blit.endEncoding()
                }
                return batch
            }
        }
        var scene = PhysicsScene(name: "resident-failure")
        _ = scene.addBody(size: F3(2, 2, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
        _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(0, 0, 0.099))
        let compiled = try SteelSceneCompiler.compile(from: scene)
        let bad = FaultProducer(try RigidContactGPUProducer(scene: scene), submitted: submitted, globalOverflow: globalOverflow)
        let resident = try SteelResidentSolver(
            model: compiled.model, initialState: compiled.initialState, producer: bad,
            bodyTargets: compiled.bodyMap.sceneBodyOfSteelBody, worldOrigins: [.zero],
            capacity: SteelCapacity(constraintFamilies: globalOverflow ? .init() : nil))
        var state = compiled.initialState
        if !globalOverflow {
            XCTAssertThrowsError(try resident.run(steps: 4, dt: 1 / 240))
            if submitted {
                XCTAssertThrowsError(try resident.download(into: &state))
                XCTAssertThrowsError(try resident.run(steps: 1, dt: 1 / 240))
                try resident.upload(compiled.initialState)
            } else {
                try resident.download(into: &state)
                XCTAssertEqual(state.q, compiled.initialState.q)
                XCTAssertEqual(state.qd, compiled.initialState.qd)
            }
        }
        try resident.run(steps: 4, dt: 1 / 240)
        try resident.download(into: &state)
        let fresh = try SteelResidentSolver(
            model: compiled.model, initialState: compiled.initialState, producer: RigidContactGPUProducer(scene: scene),
            bodyTargets: compiled.bodyMap.sceneBodyOfSteelBody, worldOrigins: [.zero])
        try fresh.run(steps: 4, dt: 1 / 240)
        var expected = compiled.initialState
        try fresh.download(into: &expected)
        XCTAssertEqual(state.q, expected.q)
        XCTAssertEqual(state.qd, expected.qd)
        if globalOverflow {
            XCTAssertEqual(try resident.constraintOverflow(), [8, 8])
            try resident.reset(worldMask: [true, false])
            XCTAssertEqual(try resident.constraintOverflow(), [0, 8])
        }
    }
}

/// Rates agree to a micrometre per second: the shared narrow phase computes witnesses in world
/// frames, so poses that differ in their last bits (read back on the CPU, or reset) move them in
/// theirs.
private func assertRates(_ a: [Float], _ b: [Float], file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertEqual(a.count, b.count, file: file, line: line)
    for (x, y) in zip(a, b) { XCTAssertEqual(x, y, accuracy: 1e-6, file: file, line: line) }
}
