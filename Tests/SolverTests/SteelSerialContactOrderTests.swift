// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import Scene
@testable import Solver
import Collision

/// The serial sweep visits a world's contacts touching an articulation with DOFs before its
/// free-body contacts, each group in producer order, as the reference solver sweeps its dense rows
/// before its free-body rows. A finger (a one-link prismatic articulation) presses a light free
/// part onto the ground: with few iterations the order decides which contact keeps the residual.
final class SteelSerialContactOrderTests: XCTestCase {
    private static let radius: Float = 0.05, partMass: Float = 0.01, fingerMass: Float = 1
    private static let gravity: Float = 9.81, dt: Float = 1 / 240, iterations = 4

    /// Body 0 is the free part resting on the ground, body 1 the finger resting on the part. The part
    /// comes first, so producer order alone would sweep the part-ground contact first.
    private static func model(worlds: Int = 1) -> SteelModel {
        let part = SteelSystemTests.freeSphere(radius: radius, mass: partMass, friction: 0, at: F3(0, 0, radius))
        let finger = SteelArticulation(
            bodies: [
                SteelBody(mass: fingerMass, inertia: F3(repeating: 0.4 * fingerMass * radius * radius),
                          shape: .sphere(radius: radius), friction: 0, restitution: 0)
            ],
            joints: [
                SteelJoint(
                    type: .prismatic, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(0, 0, 3 * radius), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 0, 1))
            ])
        var model = SteelModel(articulations: [part, finger], worlds: worlds, gravity: F3(0, 0, -gravity))
        model.groundFriction = 0
        model.contactBodyOfShape = [0, 1]
        return model
    }

    private static var options: SteelOptions {
        var options = SteelOptions()
        options.iterations = iterations
        options.velocityIterations = 0
        options.angularDamping = 0
        options.contactRegularization = 0
        options.contactWarmStart = false
        options.frictionEnabled = false
        return options
    }

    /// Both contacts start at rest and gravity closes them at -g dt. Sweeping finger-part before
    /// part-ground, each iteration pulls the pair to a common velocity, then stops the part on the
    /// ground: the part leaves at rest and the finger keeps the residual, losing the part's share of
    /// its momentum in each later iteration (-g dt r^(iterations - 1), r = m_finger / (m_finger + m_part)).
    /// The opposite order would leave both pushed into the ground at -g dt r^iterations.
    private static func expectFingerOnStoppedPart(_ qd: [Float], _ context: String) {
        let ratio = fingerMass / (fingerMass + partMass)
        let finger = -gravity * dt * pow(ratio, Float(iterations - 1))
        XCTAssertEqual(qd[2], 0, accuracy: 2e-4 * gravity * dt, "part normal velocity, \(context)")
        XCTAssertEqual(qd[6], finger, accuracy: 2e-4 * gravity * dt, "finger velocity, \(context)")
    }

    func testClassificationMatchesTheArticulatedRows() {
        let model = Self.model()
        XCTAssertFalse(model.contactSweepsWithArticulation(body: 0), "a free rigid body")
        XCTAssertTrue(model.contactSweepsWithArticulation(body: 1), "a one-link articulation that is not free")
        XCTAssertFalse(model.contactSweepsWithArticulation(body: -1), "static geometry")
        XCTAssertTrue(model.contactSweepsWithArticulation(0, 1))
        XCTAssertFalse(model.contactSweepsWithArticulation(0, -1))
        // A world-fixed body has no DOFs: its contacts stay with the free bodies.
        let fixed = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.05))],
            joints: [SteelJoint(type: .fixed, parent: -1, child: 0)])
        let withFixed = SteelModel(articulations: [fixed], worlds: 1, gravity: .zero)
        XCTAssertFalse(withFixed.contactSweepsWithArticulation(body: 0))
    }

    func testBuiltInPairsListArticulatedContactsFirst() {
        let cpu = SteelCPUSolver(model: Self.model(worlds: 2), options: Self.options)
        // Per world: finger-ground, part-finger, then part-ground (bodies 2 and 3 in world 1).
        XCTAssertEqual(cpu.pairBodyA, [1, 0, 0, 3, 2, 2])
        XCTAssertEqual(cpu.pairBodyB, [-1, 1, -1, -1, 3, -1])
    }

    func testBuiltInContactsStopThePartOnTheGround() throws {
        let model = Self.model()
        var state = SteelState(model: model)
        try SteelCPUSolver(model: model, options: Self.options).stepChecked(&state, dt: Self.dt)
        Self.expectFingerOnStoppedPart(state.qd, "cpu")
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let gpu = try SteelMetalSolver(model: model, options: Self.options, capacity: SteelCapacity(maxRowsPerWorld: 32))
        var metal = SteelState(model: model)
        gpu.upload(metal)
        try gpu.run(steps: 1, dt: Self.dt)
        gpu.download(into: &metal)
        Self.expectFingerOnStoppedPart(metal.qd, "metal")
    }

    // MARK: External contact streams

    private struct Pair { let shapeA, shapeB: Int32 }
    /// Finger-part and part-ground, both along -z through the sphere centres.
    private static let fingerPart = Pair(shapeA: 1, shapeB: 0), partGround = Pair(shapeA: 0, shapeB: -1)

    private static func record(_ pair: Pair, world: Int32) -> RigidContactRecord {
        let pointB = pair.shapeB < 0 ? F3.zero : F3(0, 0, radius)
        return RigidContactRecord(
            shapeA: pair.shapeA, shapeB: pair.shapeB, worldIndex: world, feature: 1,
            pointA: F3(0, 0, -radius), thicknessA: 0, pointB: pointB, thicknessB: 0,
            normal: F3(0, 0, -1), friction: 0)
    }

    private static func stream(_ order: [Pair], worlds: Int) -> RigidContactStream {
        var stream = RigidContactStream(capacity: order.count * worlds)
        for world in 0..<worlds {
            for pair in order { stream.append(record(pair, world: Int32(world)), material: .init(restitution: 0)) }
        }
        return stream
    }

    private func buffer<T>(_ values: [T], device: MTLDevice) -> MTLBuffer {
        values.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
    }

    /// The producer's pages: eight records per pair, pairs in `order`, every world's pairs together.
    private func metalStream(_ order: [Pair], worlds: Int, device: MTLDevice) -> RigidContactMetalStream {
        let pairs = (0..<worlds).flatMap { world in order.map { (Int32(world), $0) } }
        var records: [RigidContactRecord] = []
        for (world, pair) in pairs {
            records.append(Self.record(pair, world: world))
            records += Array(repeating: Self.record(pair, world: world), count: 7)
        }
        return RigidContactMetalStream(
            records: buffer(records, device: device),
            materials: buffer(records.map { _ in RigidContactMaterial(restitution: 0) }, device: device),
            pairContactCounts: buffer(pairs.map { _ in UInt32(1) }, device: device),
            pairShapes: buffer(pairs.map { SIMD2($0.1.shapeA, $0.1.shapeB) }, device: device),
            pairFeatures: buffer(pairs.flatMap { _ in (0..<8).map { Int32($0 + 1) } }, device: device),
            pairWorlds: buffer(pairs.map(\.0), device: device), pairCount: pairs.count,
            candidatePairCount: pairs.count, pairCapacity: pairs.count)
    }

    /// The sweep order of the pairs, (world, bodyA, bodyB): finger-part, then part-ground.
    private static func expectedRuns(worlds: Int) -> [[Int]] {
        (0..<worlds).flatMap { w in [[w, 1 + 2 * w, 2 * w], [w, 2 * w, -1]] }
    }
    private static let producerOrders = [[partGround, fingerPart], [fingerPart, partGround]]

    func testCPUStreamOrderIsIndependentOfProducerOrder() throws {
        let model = Self.model(worlds: 2), solver = SteelCPUSolver(model: model, options: Self.options)
        var results: [[Float]] = []
        for producer in Self.producerOrders {
            let stream = Self.stream(producer, worlds: 2)
            XCTAssertEqual(try solver.validatedExternalContactRuns(stream).map { [$0.world, $0.bodyA, $0.bodyB] },
                           Self.expectedRuns(worlds: 2))
            var state = SteelState(model: model)
            try SteelCPUSolver(model: model, options: Self.options).step(&state, contacts: stream, dt: Self.dt)
            Self.expectFingerOnStoppedPart(state.qd, "cpu stream")
            results.append(state.qd)
        }
        XCTAssertEqual(results[0], results[1])
    }

    /// The host adapters and both device preparations (pair-parallel for few worlds, one serial owner
    /// per world otherwise) list the finger-part pair first whatever the producer order.
    func testMetalPathsOrderArticulatedPairsFirst() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        try checkMetalPaths(device: device)
    }

    private func checkMetalPaths(device: MTLDevice) throws {
        for worlds in [1, 5] {
            let model = Self.model(worlds: worlds)
            var results: [String: [[Float]]] = [:]
            for producer in Self.producerOrders {
                let expected = Self.expectedRuns(worlds: worlds)
                func solver() throws -> SteelMetalSolver {
                    let solver = try SteelMetalSolver(
                        model: model, options: Self.options,
                        capacity: SteelCapacity(maxRowsPerWorld: 32, maxContactPairsPerWorld: 4),
                        contactStorage: .externalOnly)
                    solver.upload(SteelState(model: model))
                    return solver
                }
                func finish(_ solver: SteelMetalSolver, _ path: String) {
                    let count = 2 * worlds
                    let a = Array(UnsafeBufferPointer(
                        start: solver.bExternalPairBodyA.contents().assumingMemoryBound(to: Int32.self), count: count))
                    let b = Array(UnsafeBufferPointer(
                        start: solver.bExternalPairBodyB.contents().assumingMemoryBound(to: Int32.self), count: count))
                    let context = "\(path), \(worlds) worlds"
                    XCTAssertEqual(a, expected.map { Int32($0[1]) }, context)
                    XCTAssertEqual(b, expected.map { Int32($0[2]) }, context)
                    var state = SteelState(model: model)
                    solver.download(into: &state)
                    Self.expectFingerOnStoppedPart(state.qd, context)
                    results[path, default: []].append(state.qd)
                }
                let host = try solver()
                try host.run(steps: 1, dt: Self.dt, contacts: Self.stream(producer, worlds: worlds))
                finish(host, "host stream")

                let hostMetal = try solver()
                try hostMetal.run(steps: 1, dt: Self.dt, metalContacts: metalStream(producer, worlds: worlds, device: device))
                finish(hostMetal, "host-validated device stream")

                let gpu = try solver()
                let preparation = try SteelDeviceContactPreparation(solver: gpu)
                XCTAssertEqual(preparation.pairParallel, worlds <= 4)
                let stream = metalStream(producer, worlds: worlds, device: device)
                let header = buffer([UInt32(2 * worlds), UInt32(2 * worlds), 0, 0], device: device)
                let queue = try XCTUnwrap(device.makeCommandQueue())
                let command = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
                let contacts = try preparation.encode(
                    RigidContactMetalBatch(storage: stream.storage, header: header), into: encoder)
                _ = try gpu.encodeStep(encoder, dt: Self.dt, contacts: contacts)
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                XCTAssertEqual(command.status, .completed, "\(String(describing: command.error))")
                XCTAssertEqual(preparation.errors.contents().assumingMemoryBound(to: UInt32.self)[0], 0)
                finish(gpu, preparation.pairParallel ? "device pair-parallel" : "device serial owner")
            }
            for (path, outcomes) in results {
                XCTAssertEqual(outcomes[0], outcomes[1], "\(path), \(worlds) worlds: producer order changed the step")
            }
        }
    }
}
