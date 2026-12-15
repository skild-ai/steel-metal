// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver
import Collision

/// Long contact/dynamics qualification for a passive, anchored, heavy-payload
/// tree. A universal joint-speed cap is not physical: light links can rotate
/// quickly while the total mechanical energy remains bounded.
final class SteelPassivePendulumTests: XCTestCase {
    /// A planar heavy-tip chain initially horizontal, with one coordinate per hinge.
    static func pendulum(links: Int = 20, massRatio: Float = 100) -> PhysicsScene {
        var scene = PhysicsScene(name: "planar hinge chain")
        var parent = -1
        var pivot = F3(0, 0, Float(links) * 0.5 + 2)
        for link in 0...links {
            let tip = link == links
            let size = tip ? F3(repeating: 1) : F3(0.5, 0.1, 0.1)
            let half = F3(size.x / 2, 0, 0)
            let body = scene.addBody(size: size, density: tip ? massRatio * 0.005 : 1,
                                     friction: 0.5, position: pivot + half)
            scene.addJoint(SceneJoint(bodyA: parent, bodyB: body,
                                      rA: parent < 0 ? pivot : F3(0.25, 0, 0), rB: -half,
                                      stiffnessAng: .infinity, hingeAxis: F3(0, 1, 0)))
            parent = body
            pivot += 2 * half
        }
        return scene
    }

    private typealias D3 = SIMD3<Double>
    private struct Box {
        let center: D3
        let axes: [D3]
        let half: D3
        var extent: D3 { abs(axes[0]) * half.x + abs(axes[1]) * half.y + abs(axes[2]) * half.z }
    }

    /// Independent 15-axis OBB SAT, using completed poses and original shape
    /// dimensions. It does not reuse the collision producer's contact normal.
    private func overlap(_ a: Box, _ b: Box) -> Double {
        let delta = b.center - a.center
        let aa = a.extent + b.extent
        if abs(delta.x) >= aa.x || abs(delta.y) >= aa.y || abs(delta.z) >= aa.z { return 0 }
        var depth = Double.infinity
        var directions = a.axes + b.axes
        for x in a.axes { for y in b.axes { directions.append(cross(x, y)) } }
        for direction in directions {
            let squared = dot(direction, direction)
            if squared < 1e-16 { continue }
            let n = direction / sqrt(squared)
            let radiusA = (0..<3).reduce(0.0) { $0 + a.half[$1] * abs(dot(a.axes[$1], n)) }
            let radiusB = (0..<3).reduce(0.0) { $0 + b.half[$1] * abs(dot(b.axes[$1], n)) }
            let gap = radiusA + radiusB - abs(dot(delta, n))
            if gap <= 0 { return 0 }
            depth = min(depth, gap)
        }
        return depth
    }

    func testCompletedBoxOverlapOracle() {
        let axes = [D3(1, 0, 0), D3(0, 1, 0), D3(0, 0, 1)]
        let a = Box(center: .zero, axes: axes, half: D3(repeating: 0.5))
        XCTAssertEqual(overlap(a, Box(center: D3(0.95, 0, 0), axes: axes, half: a.half)), 0.05, accuracy: 1e-12)
        XCTAssertEqual(overlap(a, Box(center: D3(1.1, 0, 0), axes: axes, half: a.half)), 0)
        let c = sqrt(0.5)
        let rotated = Box(center: D3(1, 0, 0), axes: [D3(c, c, 0), D3(-c, c, 0), axes[2]], half: a.half)
        XCTAssertEqual(overlap(a, rotated), sqrt(0.5) - 0.5, accuracy: 1e-12)
    }

    private func penetrationSampler(
        scene: PhysicsScene, compiled: SteelCompiledScene
    )
        -> ([Transform]) -> Double
    {
        let model = compiled.model
        let shapes = scene.colliders.compactMap { c -> (body: Int, local: Transform, half: D3)? in
            guard let body = compiled.bodyMap.steelBodyOfSceneBody[c.body] else { return nil }
            return (
                body, Transform(position: c.localPosition, rotation: c.localRotation),
                D3(Double(c.size.x), Double(c.size.y), Double(c.size.z)) * 0.5
            )
        }
        return { poses in
            let boxes = shapes.map { shape -> Box in
                let pose = poses[shape.body] * shape.local
                func d(_ v: F3) -> D3 { D3(Double(v.x), Double(v.y), Double(v.z)) }
                return Box(
                    center: d(pose.position),
                    axes: [
                        d(pose.rotation.act(F3(1, 0, 0))),
                        d(pose.rotation.act(F3(0, 1, 0))), d(pose.rotation.act(F3(0, 0, 1))),
                    ], half: shape.half)
            }
            var peak = 0.0
            for a in boxes.indices {
                for b in (a + 1)..<boxes.count {
                    let lo = min(shapes[a].body, shapes[b].body), hi = max(shapes[a].body, shapes[b].body)
                    let key = UInt64(UInt32(lo)) << 32 | UInt64(UInt32(hi))
                    if lo != hi && !model.collisionExcluded.contains(key) {
                        peak = max(peak, self.overlap(boxes[a], boxes[b]))
                    }
                }
            }
            return peak
        }

    }

    /// Semi-implicit Euler (Newton's integrator) gains energy when the light
    /// links whip around the heavy tip and the step is too coarse to follow
    /// them: at 240 Hz this chain reaches 7 energy scales here and 15 in pinned
    /// Newton SolverSteel (6c9fa07, GPU). At 480 Hz both stay within 0.05.
    func testCPUProductionPendulumKeepsItsEnergyAt480Hz() throws {
        try checkCPUProductionPendulum(scale: 1)
    }

    private func checkCPUProductionPendulum(scale: Int) throws {
        let duration = 60.0
        let scene = SteelPassivePendulumTests.pendulum(links: 20 * scale)
        let compiled = try SteelSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity), budget: .cpu)
        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 1
        options.patchWrenchContacts = false
        let cpu = SteelCPUSolver(
            model: compiled.model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld), contactStorage: .externalOnly)
        let producer = try RigidContactCPUProducer(scene: scene)
        var state = compiled.initialState
        let audit = SteelIntegrationAuditTests()
        let sample = audit.measure(cpu, state)
        let initial = sample.energy
        let anchor = scene.joints[0].rA
        let energyScale = compiled.model.bodyMass.indices.reduce(0.0) { sum, b in
            let p = sample.positions[b]
            let radius = length(F3(Float(p[0]), Float(p[1]), Float(p[2])) - anchor)
            return sum + Double(compiled.model.bodyMass[b] * length(compiled.model.gravity) * radius)
        }
        let completedPenetration = penetrationSampler(scene: scene, compiled: compiled)
        var peak = initial, peakPenetration = 0.0
        var timings: [Double] = []
        let interval = Double(Float(1.0 / 480))
        var remaining = interval
        var elapsed = 0.0, nextAudit = 0.1, nextPenetration = 0.1
        var step = 0
        while elapsed < duration {
            let start = DispatchTime.now().uptimeNanoseconds
            let poses = cpu.bodyPoseStream(state, sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody)
            let maximum = min(Float(remaining), Float(duration - elapsed))
            let (contacts, h) = try producer.detect(
                poses: poses, capacity: compiled.recommendedRowsPerWorld * 8,
                maximumTimeStep: maximum)
            do { try cpu.step(&state, contacts: contacts, dt: h) } catch {
                return XCTFail("CPU pendulum scale \(scale) failed at \(elapsed) seconds: \(error)")
            }
            elapsed += Double(h)
            step += 1
            remaining -= Double(h)
            if remaining <= 0 { remaining = interval }
            timings.append(Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-6)
            if elapsed >= nextPenetration {
                peakPenetration = max(peakPenetration, completedPenetration(cpu.worldPoses(state)))
                nextPenetration += 0.1
            }
            if elapsed >= nextAudit {
                let energy = audit.measure(cpu, state).energy
                peak = max(peak, energy)
                XCTAssertTrue(energy.isFinite)
                // Measured peak gain at 480 Hz: 0.04 energy scales. A whole
                // energy scale is the step error the 240 Hz run shows.
                if !energy.isFinite || energy > initial + energyScale {
                    return XCTFail(
                        "CPU pendulum gained energy at substep \(step), \(elapsed) s: \(energy) vs \(initial), scale \(energyScale)")
                }
                nextAudit += 0.1
            }
        }
        timings.sort()
        print(
            "CPU_PENDULUM_COST_MS", scale, "mean", timings.reduce(0, +) / Double(timings.count),
            "p99", timings[Int(Double(timings.count - 1) * 0.99)], "max", timings.last!,
            "penetration", peakPenetration, "peakEnergy", peak, "initialEnergy", initial,
            "peakGainOverScale", (peak - initial) / energyScale, "steps", step, "frameMs",
            timings.reduce(0, +) / (duration * 60))
        XCTAssertLessThanOrEqual(peakPenetration, 0.01, "completed-pose self penetration")
    }

    func testTwentySecondEnergyAndContactBounds() throws {
        guard let output = ProcessInfo.processInfo.environment["STEEL_PASSIVE_PENDULUM_OUTPUT"] else {
            throw XCTSkip("opt-in twenty-second passive-articulation scene gate")
        }
        let scene = SteelPassivePendulumTests.pendulum(links: 20, massRatio: 100)
        let compiled = try SteelSceneCompiler.compile(from: scene, gravity: F3(0, 0, -10))
        let model = compiled.model
        var options = SteelOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let capacity = SteelCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        let reader = SteelCPUSolver(model: model, options: options, capacity: capacity)
        let audit = SteelIntegrationAuditTests()
        let initial = audit.measure(reader, compiled.initialState)
        let completedPenetration = penetrationSampler(scene: scene, compiled: compiled)

        // Available gravitational swing energy about the fixed anchor, not
        // absolute potential energy (which depends on the coordinate origin).
        let anchor = scene.joints[0].rA
        let energyScale =
            initial.kinetic
            + model.bodyMass.indices.reduce(0.0) { sum, b in
                let p = initial.positions[b]
                let radius = length(F3(Float(p[0]), Float(p[1]), Float(p[2])) - anchor)
                return sum + Double(model.bodyMass[b] * length(model.gravity) * radius)
            }
        let thickness = scene.colliders.map { min($0.size.x, min($0.size.y, $0.size.z)) }.min()!
        let penetrationBound = min(0.01, Double(thickness) * 0.1)
        let energyBound = energyScale * 0.02
        let rate = 240, steps = 20 * rate
        var records: [[String: Any]] = []
        let gpu = try SteelMetalSolver(
            model: model, options: options,
            capacity: capacity)
        let collision = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 48)
        var state = compiled.initialState
        gpu.upload(state)
        var peakEnergy = initial.energy
        var peakFresh: Float = 0, peakCarried: Float = 0, peakSpeed: Float = 0
        var peakCompleted = 0.0, overlapAtWorstTransport = 0.0
        var worstTransportStep = 0
        var completed = 0
        var checkpoints: [[String: Any]] = []
        for step in 1...steps {
            let before = reader.worldPoses(state)
            collision.setDrivenBodyStates(
                reader.bodyPoseStream(
                    state,
                    sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody
                ).records)
            try collision.synchronize()
            let contacts = try collision.detectRigidContactsMetal()
            try gpu.run(
                steps: 1, dt: 1 / Float(rate),
                metalContacts: SteelMetalContactStream(
                    records: contacts.records, materials: contacts.materials,
                    pairContactCounts: contacts.pairContactCounts, pairShapes: contacts.pairShapes,
                    pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds,
                    pairCount: contacts.pairCount, candidatePairCount: contacts.candidatePairCount,
                    pairCapacity: contacts.pairCapacity))
            gpu.download(into: &state)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
            let sample = audit.measure(reader, state)
            peakEnergy = max(peakEnergy, sample.energy)
            peakSpeed = max(peakSpeed, state.qd.map(abs).max() ?? 0)
            let after = reader.worldPoses(state)
            let completedDepth = completedPenetration(after)
            peakCompleted = max(peakCompleted, completedDepth)
            let priorCarried = peakCarried
            let counts = contacts.pairContactCounts.contents().assumingMemoryBound(to: Int32.self)
            let witnessBytes = max(contacts.pairCount * 8 * MemoryLayout<RigidContactRecord>.stride, 16)
            let witnessBuf: MTLBuffer
            if contacts.records.storageMode == .private {
                let dst = try XCTUnwrap(contacts.records.device.makeBuffer(length: witnessBytes, options: .storageModeShared))
                let queue = try XCTUnwrap(contacts.records.device.makeCommandQueue())
                let cmd = try XCTUnwrap(queue.makeCommandBuffer())
                collision.syncRigidSparseMappings(to: cmd)
                let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
                blit.copy(from: contacts.records, sourceOffset: 0, to: dst, destinationOffset: 0, size: witnessBytes)
                blit.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                witnessBuf = dst
            } else {
                witnessBuf = contacts.records
            }
            let witnesses = witnessBuf.contents().assumingMemoryBound(to: RigidContactRecord.self)
            func point(_ shape: Int32, _ local: F3, _ poses: [Transform]) -> F3 {
                guard shape >= 0,
                    let body = compiled.bodyMap.steelBodyOfSceneBody[scene.colliders[Int(shape)].body]
                else { return local }
                return poses[body].point(local)
            }
            for pair in 0..<contacts.pairCount {
                for slot in 0..<min(8, max(0, Int(counts[pair]))) {
                    let w = witnesses[pair * 8 + slot]
                    func depth(_ poses: [Transform]) -> Float {
                        dot(w.normal, point(w.shapeA, w.pointA, poses) - point(w.shapeB, w.pointB, poses))
                            + w.thicknessA + w.thicknessB
                    }
                    peakFresh = max(peakFresh, depth(before))
                    peakCarried = max(peakCarried, depth(after))
                }
            }
            if peakCarried > priorCarried {
                overlapAtWorstTransport = completedDepth
                worstTransportStep = step
            }
            completed = step
            if step.isMultiple(of: rate) {
                checkpoints.append([
                    "step": step, "energy": sample.energy,
                    "peakEnergy": peakEnergy, "peakFreshPenetration": peakFresh,
                    "peakCarriedPenetration": peakCarried, "peakCompletedPenetration": peakCompleted,
                ])
            }
            // Abort an obviously failed experiment without producing
            // thousands of duplicate assertions or an oversized trace.
            if peakEnergy - initial.energy > 10 * energyBound || peakFresh > thickness { break }
        }
        let record: [String: Any] = [
            "steps": completed,
            "expectedSteps": steps, "rate": rate, "iterations": options.iterations,
            "velocityIterations": options.velocityIterations,
            "contactRegularization": options.contactRegularization,
            "initialEnergy": initial.energy, "peakEnergyIncrease": peakEnergy - initial.energy,
            "energyScale": energyScale, "energyBound": energyBound,
            "peakFreshPenetration": peakFresh, "peakCarriedPenetration": peakCarried,
            "peakCompletedPenetration": peakCompleted, "overlapAtWorstTransport": overlapAtWorstTransport,
            "worstTransportStep": worstTransportStep,
            "penetrationBound": penetrationBound, "peakJointSpeed": peakSpeed,
            "checkpoints": checkpoints,
        ]
        records.append(record)
        try JSONSerialization.data(withJSONObject: records, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: output), options: .atomic)
        print("PASSIVE_PENDULUM \(record)")
        XCTAssertEqual(completed, steps)
        XCTAssertLessThanOrEqual(peakEnergy - initial.energy, energyBound, "artificial energy growth")
        XCTAssertLessThanOrEqual(Double(peakFresh), penetrationBound, "fresh contact depth")
        XCTAssertLessThanOrEqual(peakCompleted, penetrationBound, "independently measured completed overlap")
    }
}
