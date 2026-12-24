// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Metal
import SteelC
import XCTest

final class HeterogeneousCABITests: XCTestCase {
    private let ok = steel_status(STEEL_OK)

    private func makeBoxModel(mass: Float, halfExtent: Float, height: Float) throws -> OpaquePointer {
        var model: OpaquePointer?
        XCTAssertEqual(steel_model_create(&model), ok)
        let m = try XCTUnwrap(model)
        var g = steel_ground_desc()
        steel_ground_desc_init(&g)
        g.enabled = 1
        g.friction = 0.7
        XCTAssertEqual(steel_model_set_ground(m, &g), ok)
        XCTAssertEqual(steel_model_begin_articulation(m), ok)
        var link = steel_link_desc()
        steel_link_desc_init(&link)
        link.joint_type = steel_joint_type(STEEL_JOINT_FREE)
        link.parent = -1
        link.parent_anchor.position = (0, 0, height)
        link.mass = mass
        let I = mass * (2 * halfExtent) * (2 * halfExtent) / 6.0
        link.inertia = (I, I, I)
        link.shape_type = steel_shape_type(STEEL_SHAPE_BOX)
        link.shape_size = (halfExtent, halfExtent, halfExtent)
        link.friction = 0.7
        var outLink: Int32 = -1
        XCTAssertEqual(steel_model_add_link(m, &link, &outLink), ok)
        return m
    }

    private func makeChainModel(links: Int, mass: Float) throws -> OpaquePointer {
        var model: OpaquePointer?
        XCTAssertEqual(steel_model_create(&model), ok)
        let m = try XCTUnwrap(model)
        var g = steel_ground_desc()
        steel_ground_desc_init(&g)
        g.enabled = 1
        g.friction = 0.6
        XCTAssertEqual(steel_model_set_ground(m, &g), ok)
        XCTAssertEqual(steel_model_begin_articulation(m), ok)
        for i in 0..<links {
            var link = steel_link_desc()
            steel_link_desc_init(&link)
            link.joint_type = steel_joint_type(STEEL_JOINT_REVOLUTE)
            link.parent = Int32(i - 1)
            link.parent_anchor.position = i == 0 ? (0, 0, 1.2) : (0.125, 0, 0)
            link.child_anchor.position = (-0.125, 0, 0)
            link.axis = (0, 1, 0)
            link.mass = mass
            link.inertia = (0.01, 0.01, 0.01)
            link.target_ke = 15.0
            link.target_kd = 1.5
            link.shape_type = steel_shape_type(STEEL_SHAPE_BOX)
            link.shape_size = (0.125, 0.03, 0.03)
            link.friction = 0.5
            var outLink: Int32 = -1
            XCTAssertEqual(steel_model_add_link(m, &link, &outLink), ok)
        }
        return m
    }

    func testHeterogeneousCreateDualViewsStepResetAndOracleParity() throws {
        let boxModel = try makeBoxModel(mass: 1.2, halfExtent: 0.1, height: 0.35)
        let chain2Model = try makeChainModel(links: 2, mass: 1.0)
        let chain3Model = try makeChainModel(links: 3, mass: 0.8)
        defer {
            steel_model_destroy(boxModel)
            steel_model_destroy(chain2Model)
            steel_model_destroy(chain3Model)
        }

        // 24 boxes (pure bucket) + 2 two-link chains + 2 three-link chains (CSR bucket) = 28 heterogeneous worlds!
        let models: [OpaquePointer?] = [boxModel, chain2Model, chain3Model]
        let counts: [UInt32] = [24, 2, 2]
        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        desc.dt = 1.0 / 240.0
        desc.iterations = 10
        desc.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)

        var simHandle: OpaquePointer?
        let status = models.withUnsafeBufferPointer { mPtr in
            counts.withUnsafeBufferPointer { cPtr in
                steel_sim_create_heterogeneous(mPtr.baseAddress, cPtr.baseAddress, 3, &desc, &simHandle)
            }
        }
        XCTAssertEqual(status, ok, String(cString: steel_last_error_message()))
        let sim = try XCTUnwrap(simHandle)
        defer { steel_sim_destroy(sim) }

        // Metadata & heterogeneity queries
        XCTAssertEqual(steel_sim_is_homogeneous(sim), 0)
        var info = steel_sim_info()
        XCTAssertEqual(steel_sim_get_info(sim, &info), ok)
        XCTAssertEqual(info.worlds, 28)

        // World CSR offsets (length 29)
        var coordStart = [UInt32](repeating: 0, count: 29)
        var dofStart = [UInt32](repeating: 0, count: 29)
        var bodyStart = [UInt32](repeating: 0, count: 29)
        XCTAssertEqual(steel_sim_world_offsets(sim, &coordStart, &dofStart, &bodyStart, 29), ok)
        // 24 boxes * (7 coords, 6 dofs, 1 body) + 2*(2,2,2) + 2*(3,3,3) = (178, 154, 34)
        XCTAssertEqual(coordStart[24], 168)
        XCTAssertEqual(coordStart[26], 172)
        XCTAssertEqual(coordStart[28], 178)
        XCTAssertEqual(dofStart[24], 144)
        XCTAssertEqual(dofStart[28], 154)
        XCTAssertEqual(bodyStart[28], 34)

        // Unified ragged CSR buffers
        var qBuf = steel_buffer(), qdBuf = steel_buffer(), posBuf = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &qBuf), ok)
        XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &qdBuf), ok)
        XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_BODY_POSITION), &posBuf), ok)
        XCTAssertEqual(qBuf.ndim, 1)
        XCTAssertEqual(qBuf.shape.0, 178)
        XCTAssertEqual(qdBuf.ndim, 1)
        XCTAssertEqual(qdBuf.shape.0, 154)
        XCTAssertEqual(posBuf.ndim, 2)
        XCTAssertEqual(posBuf.shape.0, 34)
        XCTAssertEqual(posBuf.shape.1, 4)

        // Zero-copy per-bucket rectangular buffers (1 pure box bucket + 1 coalesced CSR chain bucket!)
        let bucketCount = steel_sim_bucket_count(sim)
        XCTAssertEqual(bucketCount, 2)
        var totalBucketWorlds: UInt32 = 0
        var sawPureBoxBucket = false
        var sawCSRBucket = false
        for b in 0..<bucketCount {
            var bInfo = steel_bucket_info()
            var wIds = [UInt32](repeating: 0, count: 28)
            XCTAssertEqual(steel_sim_bucket_info(sim, b, &bInfo, &wIds, 28), ok)
            totalBucketWorlds += bInfo.world_count
            if bInfo.world_count == 24 && bInfo.is_pure_homogeneous == 1 {
                sawPureBoxBucket = true
                XCTAssertEqual(bInfo.coords_per_world, 7)
                XCTAssertEqual(bInfo.dofs_per_world, 6)
                XCTAssertEqual(bInfo.links_per_world, 1)
                var bQ = steel_buffer()
                XCTAssertEqual(steel_sim_bucket_buffer(sim, b, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &bQ), ok)
                XCTAssertEqual(bQ.ndim, 2)
                XCTAssertEqual(bQ.shape.0, 24)
                XCTAssertEqual(bQ.shape.1, 7)
                XCTAssertNotNil(bQ.mtl_buffer)
            } else if bInfo.world_count == 4 && bInfo.is_pure_homogeneous == 0 {
                sawCSRBucket = true
            }
        }
        XCTAssertEqual(totalBucketWorlds, 28)
        XCTAssertTrue(sawPureBoxBucket, "24 box worlds should form a pure rectangular bucket")
        XCTAssertTrue(sawCSRBucket, "2+2 heterogeneous chain worlds should coalesce into 1 CSR bucket")

        // Step 24 substeps and check memory usage + exact parity against homogeneous single-model sims!
        XCTAssertEqual(steel_sim_step(sim, 24), ok)
        var mem = steel_memory_usage()
        XCTAssertEqual(steel_sim_memory_usage(sim, &mem), ok)
        XCTAssertGreaterThan(mem.allocated_bytes, 0)

        let qPtr = qBuf.data.assumingMemoryBound(to: Float.self)
        let qdPtr = qdBuf.data.assumingMemoryBound(to: Float.self)

        func runHomogeneousOracle(_ model: OpaquePointer, worlds: UInt32) throws -> ([Float], [Float]) {
            var d = desc
            d.worlds = worlds
            var h: OpaquePointer?
            XCTAssertEqual(steel_sim_create(model, &d, &h), ok)
            let s = try XCTUnwrap(h)
            defer { steel_sim_destroy(s) }
            XCTAssertEqual(steel_sim_step(s, 24), ok)
            var oq = steel_buffer(), oqd = steel_buffer()
            XCTAssertEqual(steel_sim_get_buffer(s, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &oq), ok)
            XCTAssertEqual(steel_sim_get_buffer(s, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &oqd), ok)
            let nq = Int(oq.byte_length / 4), nd = Int(oqd.byte_length / 4)
            return (
                Array(UnsafeBufferPointer(start: oq.data.assumingMemoryBound(to: Float.self), count: nq)),
                Array(UnsafeBufferPointer(start: oqd.data.assumingMemoryBound(to: Float.self), count: nd))
            )
        }

        let (boxQ, boxQd) = try runHomogeneousOracle(boxModel, worlds: 1)
        let (c2Q, c2Qd) = try runHomogeneousOracle(chain2Model, worlds: 1)
        let (c3Q, c3Qd) = try runHomogeneousOracle(chain3Model, worlds: 1)

        for w in 0..<28 {
            let expectedQ = w < 24 ? boxQ : (w < 26 ? c2Q : c3Q)
            let expectedQd = w < 24 ? boxQd : (w < 26 ? c2Qd : c3Qd)
            let qs = Int(coordStart[w]), ds = Int(dofStart[w])
            for k in expectedQ.indices {
                XCTAssertEqual(qPtr[qs + k], expectedQ[k], accuracy: 3e-4, "C ABI hetero world \(w) q[\(k)]")
            }
            for k in expectedQd.indices {
                XCTAssertEqual(qdPtr[ds + k], expectedQd[k], accuracy: 5e-4, "C ABI hetero world \(w) qd[\(k)]")
            }
        }

        // Masked reset of odd worlds: verify odd worlds return to initial height while even worlds keep stepped state!
        let savedEvenZ = qPtr[2]
        var mask = (0..<28).map { UInt8($0 % 2) }
        XCTAssertEqual(steel_sim_reset(sim, &mask, 28), ok)
        XCTAssertEqual(qPtr[2], savedEvenZ, accuracy: 1e-6, "Even world 0 must not be reset")
        XCTAssertEqual(qPtr[Int(coordStart[1]) + 2], 0.35, accuracy: 1e-5, "Odd world 1 must reset to z=0.35")
    }

    func testHeterogeneousBodyWrenchScatterAndOracleParity() throws {
        let boxModel = try makeBoxModel(mass: 1.2, halfExtent: 0.1, height: 0.55)
        let chain2Model = try makeChainModel(links: 2, mass: 1.0)
        let chain3Model = try makeChainModel(links: 3, mass: 0.8)
        defer {
            steel_model_destroy(boxModel)
            steel_model_destroy(chain2Model)
            steel_model_destroy(chain3Model)
        }

        // 24 boxes (bucket 0) + 2 chain2 + 2 chain3 (bucket 1) -> non-alias multi-bucket heterogeneous sim.
        let models: [OpaquePointer?] = [boxModel, chain2Model, chain3Model]
        let counts: [UInt32] = [24, 2, 2]
        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        desc.dt = 1.0 / 240.0
        desc.iterations = 10
        desc.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)

        var simHandle: OpaquePointer?
        let status = models.withUnsafeBufferPointer { mPtr in
            counts.withUnsafeBufferPointer { cPtr in
                steel_sim_create_heterogeneous(mPtr.baseAddress, cPtr.baseAddress, 3, &desc, &simHandle)
            }
        }
        XCTAssertEqual(status, ok, String(cString: steel_last_error_message()))
        let sim = try XCTUnwrap(simHandle)
        defer { steel_sim_destroy(sim) }

        var coordStart = [UInt32](repeating: 0, count: 29)
        var dofStart = [UInt32](repeating: 0, count: 29)
        var bodyStart = [UInt32](repeating: 0, count: 29)
        XCTAssertEqual(steel_sim_world_offsets(sim, &coordStart, &dofStart, &bodyStart, 29), ok)

        var wrenchBuf = steel_buffer(), qBuf = steel_buffer(), qdBuf = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_BODY_WRENCH), &wrenchBuf), ok)
        XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &qBuf), ok)
        XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &qdBuf), ok)
        XCTAssertEqual(wrenchBuf.ndim, 2)
        XCTAssertEqual(wrenchBuf.shape.0, 34)
        XCTAssertEqual(wrenchBuf.shape.1, 6)
        let mtlBuf = Unmanaged<AnyObject>.fromOpaque(wrenchBuf.mtl_buffer).takeUnretainedValue() as? MTLBuffer
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(mtlBuf).length, Int(wrenchBuf.byte_offset + wrenchBuf.byte_length))

        let wPtr = wrenchBuf.data.assumingMemoryBound(to: Float.self)
        // Apply lateral + upward force & torque to world 0 (box in bucket 0) and world 24 link 1 (chain2 in bucket 1).
        let boxWrench: [Float] = [18.0, -6.0, 4.0, 0.5, -0.3, 0.2]
        let chainLink1Wrench: [Float] = [0.0, 0.0, 12.0, 0.0, 1.5, 0.0]
        for k in 0..<6 {
            wPtr[Int(bodyStart[0]) * 6 + k] = boxWrench[k]
            wPtr[(Int(bodyStart[24]) + 1) * 6 + k] = chainLink1Wrench[k]
        }

        XCTAssertEqual(steel_sim_step(sim, 16), ok)

        // Compare world 0 and world 24 against isolated single-model oracles with identical wrenches.
        func runWrenchOracle(_ model: OpaquePointer, bodyIndex: Int, wrench: [Float]) throws -> ([Float], [Float]) {
            var d = desc
            d.worlds = 1
            var h: OpaquePointer?
            XCTAssertEqual(steel_sim_create(model, &d, &h), ok)
            let s = try XCTUnwrap(h)
            defer { steel_sim_destroy(s) }
            var ow = steel_buffer(), oq = steel_buffer(), oqd = steel_buffer()
            XCTAssertEqual(steel_sim_get_buffer(s, steel_buffer_id(STEEL_BUFFER_BODY_WRENCH), &ow), ok)
            let owPtr = ow.data.assumingMemoryBound(to: Float.self)
            for k in 0..<6 { owPtr[bodyIndex * 6 + k] = wrench[k] }
            XCTAssertEqual(steel_sim_step(s, 16), ok)
            XCTAssertEqual(steel_sim_get_buffer(s, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &oq), ok)
            XCTAssertEqual(steel_sim_get_buffer(s, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &oqd), ok)
            return (
                Array(UnsafeBufferPointer(start: oq.data.assumingMemoryBound(to: Float.self), count: Int(oq.byte_length / 4))),
                Array(UnsafeBufferPointer(start: oqd.data.assumingMemoryBound(to: Float.self), count: Int(oqd.byte_length / 4)))
            )
        }

        let (boxQ, boxQd) = try runWrenchOracle(boxModel, bodyIndex: 0, wrench: boxWrench)
        let (c2Q, c2Qd) = try runWrenchOracle(chain2Model, bodyIndex: 1, wrench: chainLink1Wrench)
        let qPtr = qBuf.data.assumingMemoryBound(to: Float.self)
        let qdPtr = qdBuf.data.assumingMemoryBound(to: Float.self)

        // Verify world 0 actually accelerated in +X under the 18 N wrench!
        XCTAssertGreaterThan(qPtr[0], 0.02, "World 0 box must accelerate laterally under applied body wrench")
        XCTAssertEqual(qPtr[Int(coordStart[1])], 0.0, accuracy: 1e-5, "Unforced world 1 box must stay at x=0")
        for k in boxQ.indices {
            XCTAssertEqual(qPtr[Int(coordStart[0]) + k], boxQ[k], accuracy: 3e-4, "Wrench box q[\(k)]")
        }
        for k in boxQd.indices {
            XCTAssertEqual(qdPtr[Int(dofStart[0]) + k], boxQd[k], accuracy: 5e-4, "Wrench box qd[\(k)]")
        }
        for k in c2Q.indices {
            XCTAssertEqual(qPtr[Int(coordStart[24]) + k], c2Q[k], accuracy: 3e-4, "Wrench chain2 q[\(k)]")
        }
        for k in c2Qd.indices {
            XCTAssertEqual(qdPtr[Int(dofStart[24]) + k], c2Qd[k], accuracy: 5e-4, "Wrench chain2 qd[\(k)]")
        }
    }

    func testHeterogeneousAsyncEncodedSynchronizeAndStrictDiagnostics() throws {
        let boxModel = try makeBoxModel(mass: 1.0, halfExtent: 0.1, height: 0.095)
        let chain2Model = try makeChainModel(links: 2, mass: 1.0)
        defer {
            steel_model_destroy(boxModel)
            steel_model_destroy(chain2Model)
        }

        let models: [OpaquePointer?] = [boxModel, chain2Model]
        let counts: [UInt32] = [24, 2]
        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        desc.dt = 1.0 / 240.0
        desc.iterations = 8
        desc.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)

        // 1. Async stepping + synchronize + encoded rollout callbacks match synchronous stepping.
        var syncH: OpaquePointer?, asyncH: OpaquePointer?, encH: OpaquePointer?
        models.withUnsafeBufferPointer { mPtr in
            counts.withUnsafeBufferPointer { cPtr in
                XCTAssertEqual(steel_sim_create_heterogeneous(mPtr.baseAddress, cPtr.baseAddress, 2, &desc, &syncH), ok)
                XCTAssertEqual(steel_sim_create_heterogeneous(mPtr.baseAddress, cPtr.baseAddress, 2, &desc, &asyncH), ok)
                XCTAssertEqual(steel_sim_create_heterogeneous(mPtr.baseAddress, cPtr.baseAddress, 2, &desc, &encH), ok)
            }
        }
        let syncSim = try XCTUnwrap(syncH), asyncSim = try XCTUnwrap(asyncH), encSim = try XCTUnwrap(encH)
        defer {
            steel_sim_destroy(syncSim)
            steel_sim_destroy(asyncSim)
            steel_sim_destroy(encSim)
        }

        XCTAssertEqual(steel_sim_step(syncSim, 8), ok)
        XCTAssertEqual(steel_sim_step_async(asyncSim, 8), ok)
        XCTAssertEqual(steel_sim_synchronize(asyncSim), ok)

        final class CallbackCounters {
            var before: [UInt32] = []
            var after: [UInt32] = []
        }
        let counters = CallbackCounters()
        let beforeCB: steel_metal_step_encoder = { ctx, _, step in
            Unmanaged<CallbackCounters>.fromOpaque(ctx!).takeUnretainedValue().before.append(step)
            return 0
        }
        let afterCB: steel_metal_step_encoder = { ctx, _, step in
            Unmanaged<CallbackCounters>.fromOpaque(ctx!).takeUnretainedValue().after.append(step)
            return 0
        }
        let ctxPtr = Unmanaged.passUnretained(counters).toOpaque()
        XCTAssertEqual(steel_sim_step_encoded(encSim, 8, 4, beforeCB, afterCB, ctxPtr), ok)
        XCTAssertEqual(counters.before, [0, 1, 2, 3, 4, 5, 6, 7])
        XCTAssertEqual(counters.after, [3, 7])

        var syncQ = steel_buffer(), asyncQ = steel_buffer(), encQ = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(syncSim, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &syncQ), ok)
        XCTAssertEqual(steel_sim_get_buffer(asyncSim, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &asyncQ), ok)
        XCTAssertEqual(steel_sim_get_buffer(encSim, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &encQ), ok)
        let n = Int(syncQ.byte_length / 4)
        let sq = syncQ.data.assumingMemoryBound(to: Float.self)
        let aq = asyncQ.data.assumingMemoryBound(to: Float.self)
        let eq = encQ.data.assumingMemoryBound(to: Float.self)
        for i in 0..<n {
            XCTAssertEqual(aq[i], sq[i], accuracy: 1e-4, "async q[\(i)]")
            XCTAssertEqual(eq[i], sq[i], accuracy: 1e-4, "encoded q[\(i)]")
        }

        // 2. Strict row-capacity failure must fire on BOTH encoded rollout and async+synchronize!
        var tight = desc
        tight.max_rows_per_world = 1
        tight.failure_policy = steel_failure_policy(STEEL_FAILURE_STRICT)
        var failEncH: OpaquePointer?, failAsyncH: OpaquePointer?
        models.withUnsafeBufferPointer { mPtr in
            counts.withUnsafeBufferPointer { cPtr in
                XCTAssertEqual(steel_sim_create_heterogeneous(mPtr.baseAddress, cPtr.baseAddress, 2, &tight, &failEncH), ok)
                XCTAssertEqual(steel_sim_create_heterogeneous(mPtr.baseAddress, cPtr.baseAddress, 2, &tight, &failAsyncH), ok)
            }
        }
        let failEnc = try XCTUnwrap(failEncH), failAsync = try XCTUnwrap(failAsyncH)
        defer {
            steel_sim_destroy(failEnc)
            steel_sim_destroy(failAsync)
        }
        let encStatus = steel_sim_step_encoded(failEnc, 4, 2, beforeCB, afterCB, ctxPtr)
        XCTAssertEqual(encStatus, steel_status(STEEL_ERROR_ROW_CAPACITY))

        XCTAssertEqual(steel_sim_step_async(failAsync, 4), ok)
        XCTAssertEqual(steel_sim_synchronize(failAsync), steel_status(STEEL_ERROR_ROW_CAPACITY))

        // 3. Reject unsupported per-world parameter arrays on heterogeneous creation instead of silently ignoring them.
        var badDesc = desc
        var massScales = [Float](repeating: 1.0, count: 26)
        var badH: OpaquePointer?
        let rejectStatus = massScales.withUnsafeMutableBufferPointer { msPtr in
            badDesc.link_mass_scale = UnsafePointer(msPtr.baseAddress)
            return models.withUnsafeBufferPointer { mPtr in
                counts.withUnsafeBufferPointer { cPtr in
                    steel_sim_create_heterogeneous(mPtr.baseAddress, cPtr.baseAddress, 2, &badDesc, &badH)
                }
            }
        }
        XCTAssertEqual(rejectStatus, steel_status(STEEL_ERROR_INVALID_ARGUMENT))
        XCTAssertNil(badH)
    }

    func testHeterogeneousCollisionGroupsGroundCableGravityScaleAndMixedGround() throws {
        // 1. C collision groups 0 (wildcard), 1, 2 + ground must match single-world oracle!
        func makeGroupedBoxModel(group: UInt32, height: Float, withGround: Bool = true) throws -> OpaquePointer {
            var model: OpaquePointer?
            XCTAssertEqual(steel_model_create(&model), ok)
            let m = try XCTUnwrap(model)
            var g = steel_ground_desc()
            steel_ground_desc_init(&g)
            g.enabled = withGround ? 1 : 0
            g.friction = 0.7
            XCTAssertEqual(steel_model_set_ground(m, &g), ok)
            XCTAssertEqual(steel_model_begin_articulation(m), ok)
            var link = steel_link_desc()
            steel_link_desc_init(&link)
            link.joint_type = steel_joint_type(STEEL_JOINT_FREE)
            link.parent = -1
            link.parent_anchor.position = (0, 0, height)
            link.mass = 1.0
            let I: Float = 1.0 * 0.04 / 6.0
            link.inertia = (I, I, I)
            var outLink: Int32 = -1
            XCTAssertEqual(steel_model_add_link(m, &link, &outLink), ok)
            var sd = steel_shape_desc()
            steel_shape_desc_init(&sd)
            sd.type = steel_shape_type(STEEL_SHAPE_BOX)
            sd.size = (0.1, 0.1, 0.1)
            sd.friction = 0.7
            sd.collision_group = group
            var outShape: Int32 = -1
            XCTAssertEqual(steel_model_add_shape(m, outLink, &sd, &outShape), ok)
            return m
        }

        // Single default group-0 box AND explicit group-2 box must collide with ground, matching Sim(box).
        for group: UInt32 in [0, 1, 2] {
            let box = try makeGroupedBoxModel(group: group, height: 0.095)
            defer { steel_model_destroy(box) }
            var d = steel_sim_desc()
            steel_sim_desc_init(&d)
            d.dt = 0.01
            d.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)
            d.observables = UInt32(STEEL_OBSERVE_CONTACT_FORCE)
            var singleH: OpaquePointer?, batchH: OpaquePointer?
            d.worlds = 1
            XCTAssertEqual(steel_sim_create(box, &d, &singleH), ok)
            let mArr: [OpaquePointer?] = [box]
            let cArr: [UInt32] = [1]
            mArr.withUnsafeBufferPointer { mp in
                cArr.withUnsafeBufferPointer { cp in
                    XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 1, &d, &batchH), ok)
                }
            }
            let single = try XCTUnwrap(singleH), batch = try XCTUnwrap(batchH)
            defer { steel_sim_destroy(single); steel_sim_destroy(batch) }
            for _ in 0..<20 {
                XCTAssertEqual(steel_sim_step(single, 1), ok)
                XCTAssertEqual(steel_sim_step(batch, 1), ok)
            }
            var sq = steel_buffer(), bq = steel_buffer()
            XCTAssertEqual(steel_sim_get_buffer(single, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &sq), ok)
            XCTAssertEqual(steel_sim_get_buffer(batch, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &bq), ok)
            let sz = sq.data.assumingMemoryBound(to: Float.self)[2]
            let bz = bq.data.assumingMemoryBound(to: Float.self)[2]
            XCTAssertGreaterThan(bz, 0.09, "Group \(group) box must stay on floor, not fall through")
            XCTAssertEqual(bz, sz, accuracy: 2e-4, "Group \(group) batched box must match single-world box")
            var cfCount: UInt64 = 0
            XCTAssertEqual(steel_sim_get_contact_forces(batch, nil, 0, &cfCount), ok)
            XCTAssertGreaterThan(cfCount, 0, "Group \(group) batched box must have ground contacts")
        }

        // Model with distinct groups 0 (wildcard), 1, 2: group 1 & 2 do NOT collide with each other,
        // both collide with ground AND with group 0 wildcard!
        var multiGroupPtr: OpaquePointer?
        XCTAssertEqual(steel_model_create(&multiGroupPtr), ok)
        let mgModel = try XCTUnwrap(multiGroupPtr)
        defer { steel_model_destroy(mgModel) }
        var mgGround = steel_ground_desc()
        steel_ground_desc_init(&mgGround)
        mgGround.enabled = 1
        XCTAssertEqual(steel_model_set_ground(mgModel, &mgGround), ok)
        let specs: [(Float, Float, UInt32)] = [
            (0.0, 0.12, 1),   // body 0: group 1 resting near ground
            (0.0, 0.30, 2),   // body 1: group 2 directly above body 0 -> must pass through body 0 to ground!
            (0.6, 0.12, 0),   // body 2: group 0 wildcard
            (0.6, 0.34, 2),   // body 3: group 2 directly above wildcard -> must land on body 2!
        ]
        for (bodyIdx, (x, z, grp)) in specs.enumerated() {
            XCTAssertEqual(steel_model_begin_articulation(mgModel), ok)
            var link = steel_link_desc()
            steel_link_desc_init(&link)
            link.joint_type = steel_joint_type(STEEL_JOINT_FREE)
            link.parent = -1
            link.parent_anchor.position = (x, 0, z)
            link.mass = 1.0
            link.inertia = (0.01, 0.01, 0.01)
            var out: Int32 = -1
            XCTAssertEqual(steel_model_add_link(mgModel, &link, &out), ok)
            var sd = steel_shape_desc()
            steel_shape_desc_init(&sd)
            sd.type = steel_shape_type(STEEL_SHAPE_BOX)
            sd.size = (0.1, 0.1, 0.1)
            sd.collision_group = grp
            var outShape: Int32 = -1
            XCTAssertEqual(steel_model_add_shape(mgModel, Int32(bodyIdx), &sd, &outShape), ok)
        }
        var dGroups = steel_sim_desc()
        steel_sim_desc_init(&dGroups)
        dGroups.dt = 1.0 / 240.0
        dGroups.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)
        var sGrpH: OpaquePointer?, bGrpH: OpaquePointer?
        dGroups.worlds = 1
        XCTAssertEqual(steel_sim_create(mgModel, &dGroups, &sGrpH), ok)
        let mgArr: [OpaquePointer?] = [mgModel]
        let mgCnt: [UInt32] = [1]
        mgArr.withUnsafeBufferPointer { mp in
            mgCnt.withUnsafeBufferPointer { cp in
                XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 1, &dGroups, &bGrpH), ok)
            }
        }
        let sGrp = try XCTUnwrap(sGrpH), bGrp = try XCTUnwrap(bGrpH)
        defer { steel_sim_destroy(sGrp); steel_sim_destroy(bGrp) }
        for _ in 0..<15 {
            XCTAssertEqual(steel_sim_step(sGrp, 4), ok)
            XCTAssertEqual(steel_sim_step(bGrp, 4), ok)
        }
        var sqg = steel_buffer(), bqg = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(sGrp, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &sqg), ok)
        XCTAssertEqual(steel_sim_get_buffer(bGrp, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &bqg), ok)
        let sqgP = sqg.data.assumingMemoryBound(to: Float.self)
        let bqgP = bqg.data.assumingMemoryBound(to: Float.self)
        // Body 1 (group 2) passed through body 0 (group 1) to ground z~0.1; body 3 (group 2) stayed on wildcard body 2 z~0.3!
        XCTAssertLessThan(bqgP[7 + 2], 0.15)
        XCTAssertGreaterThan(bqgP[21 + 2], 0.25)
        for i in 0..<28 {
            XCTAssertEqual(bqgP[i], sqgP[i], accuracy: 5e-4, "multi-group q[\(i)]")
        }

        // 2. Extensible cable joint parameters (stiffness, damping, rest rotation, Dahl) must match single-world!
        var cablePtr: OpaquePointer?
        XCTAssertEqual(steel_model_create(&cablePtr), ok)
        let cableModel = try XCTUnwrap(cablePtr)
        defer { steel_model_destroy(cableModel) }
        var zeroG: [Float] = [0, 0, 0]
        XCTAssertEqual(steel_model_set_gravity(cableModel, &zeroG), ok)
        XCTAssertEqual(steel_model_begin_articulation(cableModel), ok)
        var cl = steel_link_desc()
        steel_link_desc_init(&cl)
        cl.joint_type = steel_joint_type(STEEL_JOINT_CABLE)
        cl.parent = -1
        cl.d6_linear = 3
        cl.d6_angular = 3
        cl.mass = 2.0
        cl.inertia = (0.05, 0.05, 0.05)
        cl.d6_axes.0.passive_stiffness = 2000.0
        cl.d6_axes.0.passive_damping = 5.0
        cl.d6_axes.1.passive_stiffness = 2000.0
        cl.d6_axes.1.passive_damping = 5.0
        cl.d6_axes.2.passive_stiffness = 2000.0
        cl.d6_axes.2.passive_damping = 5.0
        cl.d6_axes.3.passive_stiffness = 10.0
        cl.d6_axes.3.passive_damping = 0.5
        cl.d6_axes.4.passive_stiffness = 10.0
        cl.d6_axes.4.passive_damping = 0.5
        cl.d6_axes.5.passive_stiffness = 10.0
        cl.d6_axes.5.passive_damping = 0.5
        cl.cable_rest_rotation = (0, 0, 0, 1)
        cl.dahl_eps_max = 0.01
        cl.dahl_tau = 2.0
        var cOut: Int32 = -1
        XCTAssertEqual(steel_model_add_link(cableModel, &cl, &cOut), ok)

        var dCab = steel_sim_desc()
        steel_sim_desc_init(&dCab)
        dCab.dt = 0.01
        dCab.worlds = 1
        var sCabH: OpaquePointer?, bCabH: OpaquePointer?
        XCTAssertEqual(steel_sim_create(cableModel, &dCab, &sCabH), ok)
        let cabArr: [OpaquePointer?] = [cableModel]
        let cabCnt: [UInt32] = [1]
        cabArr.withUnsafeBufferPointer { mp in
            cabCnt.withUnsafeBufferPointer { cp in
                XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 1, &dCab, &bCabH), ok)
            }
        }
        let sCab = try XCTUnwrap(sCabH), bCab = try XCTUnwrap(bCabH)
        defer { steel_sim_destroy(sCab); steel_sim_destroy(bCab) }
        var qInit: [Float] = [0.05, 0, 0, 0, 0, 0, 1]
        var qdInit: [Float] = [0, 0, 0, 0, 0, 0]
        XCTAssertEqual(steel_sim_set_state(sCab, &qInit, 7, &qdInit, 6), ok)
        XCTAssertEqual(steel_sim_set_state(bCab, &qInit, 7, &qdInit, 6), ok)
        var sTau = steel_buffer(), bTau = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(sCab, steel_buffer_id(STEEL_BUFFER_JOINT_TORQUE), &sTau), ok)
        XCTAssertEqual(steel_sim_get_buffer(bCab, steel_buffer_id(STEEL_BUFFER_JOINT_TORQUE), &bTau), ok)
        sTau.data.assumingMemoryBound(to: Float.self)[0] = 2.5
        bTau.data.assumingMemoryBound(to: Float.self)[0] = 2.5
        XCTAssertEqual(steel_sim_step(sCab, 1), ok)
        XCTAssertEqual(steel_sim_step(bCab, 1), ok)
        var sQd = steel_buffer(), bQd = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(sCab, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &sQd), ok)
        XCTAssertEqual(steel_sim_get_buffer(bCab, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &bQd), ok)
        let sV0 = sQd.data.assumingMemoryBound(to: Float.self)[0]
        let bV0 = bQd.data.assumingMemoryBound(to: Float.self)[0]
        XCTAssertLessThan(bV0, -0.3, "Cable elastic spring must pull link back strongly (got \(bV0))")
        XCTAssertEqual(bV0, sV0, accuracy: 1e-4, "Batched cable axial impulse must match single-world")

        // 3. Fractional gravity_scale = 0.25 on a vertical prismatic link must match single-world!
        var gsPtr: OpaquePointer?
        XCTAssertEqual(steel_model_create(&gsPtr), ok)
        let gsModel = try XCTUnwrap(gsPtr)
        defer { steel_model_destroy(gsModel) }
        XCTAssertEqual(steel_model_begin_articulation(gsModel), ok)
        var gl = steel_link_desc()
        steel_link_desc_init(&gl)
        gl.joint_type = steel_joint_type(STEEL_JOINT_PRISMATIC)
        gl.parent = -1
        gl.axis = (0, 0, 1)
        gl.mass = 1.0
        gl.inertia = (0.01, 0.01, 0.01)
        gl.gravity_scale = 0.25
        var gOut: Int32 = -1
        XCTAssertEqual(steel_model_add_link(gsModel, &gl, &gOut), ok)
        var dGs = steel_sim_desc()
        steel_sim_desc_init(&dGs)
        dGs.dt = 0.01
        dGs.worlds = 1
        var sGsH: OpaquePointer?, bGsH: OpaquePointer?
        XCTAssertEqual(steel_sim_create(gsModel, &dGs, &sGsH), ok)
        let gsArr: [OpaquePointer?] = [gsModel]
        let gsCnt: [UInt32] = [1]
        gsArr.withUnsafeBufferPointer { mp in
            gsCnt.withUnsafeBufferPointer { cp in
                XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 1, &dGs, &bGsH), ok)
            }
        }
        let sGs = try XCTUnwrap(sGsH), bGs = try XCTUnwrap(bGsH)
        defer { steel_sim_destroy(sGs); steel_sim_destroy(bGs) }
        XCTAssertEqual(steel_sim_step(sGs, 1), ok)
        XCTAssertEqual(steel_sim_step(bGs, 1), ok)
        var sGsQd = steel_buffer(), bGsQd = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(sGs, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &sGsQd), ok)
        XCTAssertEqual(steel_sim_get_buffer(bGs, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &bGsQd), ok)
        let bGsV = bGsQd.data.assumingMemoryBound(to: Float.self)[0]
        let sGsV = sGsQd.data.assumingMemoryBound(to: Float.self)[0]
        XCTAssertEqual(bGsV, -0.024525, accuracy: 1e-4)
        XCTAssertEqual(bGsV, sGsV, accuracy: 1e-6)

        // 4. Mixed ground coverage (world 0 with ground, world 1 without ground) under contacts=AUTO must succeed!
        let boxWithGround = try makeGroupedBoxModel(group: 1, height: 0.095, withGround: true)
        let boxNoGround = try makeGroupedBoxModel(group: 1, height: 0.095, withGround: false)
        defer { steel_model_destroy(boxWithGround); steel_model_destroy(boxNoGround) }
        var dMix = steel_sim_desc()
        steel_sim_desc_init(&dMix)
        dMix.dt = 0.01
        dMix.contacts = steel_contacts(STEEL_CONTACTS_AUTO)
        dMix.observables = UInt32(STEEL_OBSERVE_CONTACT_FORCE)
        var mixH: OpaquePointer?
        let mixArr: [OpaquePointer?] = [boxWithGround, boxNoGround]
        let mixCnt: [UInt32] = [1, 1]
        mixArr.withUnsafeBufferPointer { mp in
            mixCnt.withUnsafeBufferPointer { cp in
                XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 2, &dMix, &mixH), ok,
                               String(cString: steel_last_error_message()))
            }
        }
        let mixSim = try XCTUnwrap(mixH)
        defer { steel_sim_destroy(mixSim) }
        for _ in 0..<20 { XCTAssertEqual(steel_sim_step(mixSim, 1), ok) }
        var mixQ = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(mixSim, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &mixQ), ok)
        let mq = mixQ.data.assumingMemoryBound(to: Float.self)
        XCTAssertGreaterThan(mq[2], 0.09, "World 0 with ground must stay on floor")
        XCTAssertLessThan(mq[7 + 2], 0.0, "World 1 without ground must fall freely")
    }

    func testHeterogeneousBucketInputsContactRemapAndAtomicSetState() throws {
        // 24 two-link chains (bucket 0, worlds 0..<24, bodies 0..<48) + 1 box (bucket 1, world 24, body 48).
        let chain2 = try makeChainModel(links: 2, mass: 1.0)
        let box = try makeBoxModel(mass: 1.0, halfExtent: 0.1, height: 0.095)
        defer { steel_model_destroy(chain2); steel_model_destroy(box) }

        let models: [OpaquePointer?] = [chain2, box]
        let counts: [UInt32] = [24, 1]
        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        desc.dt = 1.0 / 240.0
        desc.iterations = 10
        desc.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)
        desc.observables = UInt32(STEEL_OBSERVE_CONTACT_FORCE)

        var simH: OpaquePointer?
        models.withUnsafeBufferPointer { mp in
            counts.withUnsafeBufferPointer { cp in
                XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 2, &desc, &simH), ok)
            }
        }
        let sim = try XCTUnwrap(simH)
        defer { steel_sim_destroy(sim) }
        XCTAssertEqual(steel_sim_bucket_count(sim), 2)

        // Find chain bucket and box bucket.
        var chainBucket: UInt32 = 0
        for b: UInt32 in 0..<2 {
            var bi = steel_bucket_info()
            XCTAssertEqual(steel_sim_bucket_info(sim, b, &bi, nil, 0), ok)
            if bi.world_count == 24 { chainBucket = b }
        }

        // 1. Default mode: separate bucket input buffer reports writable == 0; enabling bucket_inputs flips it to 1
        //    and preserves bucket torque writes across steps!
        var bTau = steel_buffer()
        XCTAssertEqual(steel_sim_bucket_buffer(sim, chainBucket, steel_buffer_id(STEEL_BUFFER_JOINT_TORQUE), &bTau), ok)
        XCTAssertEqual(bTau.writable, 0, "Non-aliased bucket input view must be read-only until bucket inputs are enabled")
        XCTAssertEqual(steel_sim_set_bucket_inputs(sim, 1), ok)
        XCTAssertEqual(steel_sim_bucket_buffer(sim, chainBucket, steel_buffer_id(STEEL_BUFFER_JOINT_TORQUE), &bTau), ok)
        XCTAssertEqual(bTau.writable, 1)
        var uTau = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_TORQUE), &uTau), ok)
        XCTAssertEqual(uTau.writable, 0, "Unified input view must be read-only while bucket inputs are enabled")

        bTau.data.assumingMemoryBound(to: Float.self)[0] = 10.0
        XCTAssertEqual(steel_sim_step(sim, 4), ok)
        XCTAssertEqual(bTau.data.assumingMemoryBound(to: Float.self)[0], 10.0, accuracy: 1e-6,
                       "Bucket torque must not be overwritten when bucket inputs are enabled")
        var qdBuf = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &qdBuf), ok)
        let qdPtr = qdBuf.data.assumingMemoryBound(to: Float.self)
        XCTAssertGreaterThan(abs(qdPtr[0] - qdPtr[2]), 0.1,
                             "Actuated chain world 0 must diverge from unactuated neighbor world 1")

        // 2. Contact forces from the box in bucket 1 must report user world 24 and user body 48 (static = -1)!
        var cfCount: UInt64 = 0
        XCTAssertEqual(steel_sim_get_contact_forces(sim, nil, 0, &cfCount), ok)
        XCTAssertGreaterThan(cfCount, 0)
        var rows = [steel_contact_force](repeating: steel_contact_force(), count: Int(cfCount))
        XCTAssertEqual(steel_sim_get_contact_forces(sim, &rows, cfCount, &cfCount), ok)
        let boxRows = rows.filter { $0.world == 24 }
        XCTAssertFalse(boxRows.isEmpty, "Box contacts must be remapped to source world 24 (got worlds: \(Set(rows.map(\.world))))")
        for r in boxRows {
            let dynamicBody = r.body_a >= 0 ? r.body_a : r.body_b
            let staticBody = r.body_a < 0 ? r.body_a : r.body_b
            XCTAssertEqual(dynamicBody, 48, "World 24 box body must be remapped to unified body 48")
            XCTAssertEqual(staticBody, -1, "Static ground side must remain -1")
        }

        // 3. Atomic full set_state: NaN in last world must NOT mutate world 0; valid set_state with qd == nil
        //    must succeed AND update reset templates!
        var qBuf = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &qBuf), ok)
        let totalQ = Int(qBuf.byte_length / 4) // 24*2 + 7 = 55
        let qPtr = qBuf.data.assumingMemoryBound(to: Float.self)
        let beforeW0 = qPtr[0]

        var badQ = [Float](repeating: 0, count: totalQ)
        badQ[0] = 0.42
        badQ[totalQ - 1] = Float.nan // invalid last coordinate
        XCTAssertEqual(steel_sim_set_state(sim, &badQ, UInt64(totalQ), nil, 0), steel_status(STEEL_ERROR_INVALID_ARGUMENT))
        XCTAssertEqual(qPtr[0], beforeW0, accuracy: 1e-6, "Failed set_state must not partially mutate world 0")

        var goodQ = [Float](repeating: 0, count: totalQ)
        goodQ[0] = 0.33
        goodQ[48 + 2] = 0.50 // box z = 0.50
        goodQ[48 + 6] = 1.0  // unit quat w = 1
        // Omitting qd (nil) must default to totalDofs zeros!
        XCTAssertEqual(steel_sim_set_state(sim, &goodQ, UInt64(totalQ), nil, 0), ok,
                       String(cString: steel_last_error_message()))
        XCTAssertEqual(qPtr[0], 0.33, accuracy: 1e-6)
        XCTAssertEqual(qPtr[48 + 2], 0.50, accuracy: 1e-6)
        XCTAssertEqual(steel_sim_step(sim, 4), ok)
        XCTAssertEqual(steel_sim_reset(sim, nil, 0), ok)
        XCTAssertEqual(qPtr[0], 0.33, accuracy: 1e-5, "Reset after full set_state must restore the new template")
        XCTAssertEqual(qPtr[48 + 2], 0.50, accuracy: 1e-5, "Reset after full set_state must restore box template")
    }

    func testHeterogeneousBodyAwakeAutoResetGravityBucketWrenchBudgetAndRemappedErrors() throws {
        // 1. P0: body_awake sizing on ragged batches (24 boxes + 1 two-link chain = 26 bodies; links_per_world == 0).
        let box095 = try makeBoxModel(mass: 1.0, halfExtent: 0.1, height: 0.095)
        let chain2 = try makeChainModel(links: 2, mass: 1.0)
        defer {
            steel_model_destroy(box095)
            steel_model_destroy(chain2)
        }
        var dAwake = steel_sim_desc()
        steel_sim_desc_init(&dAwake)
        dAwake.dt = 0.01
        dAwake.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)
        var awakeH: OpaquePointer?
        let mAwake: [OpaquePointer?] = [box095, chain2]
        let cAwake: [UInt32] = [24, 1]
        mAwake.withUnsafeBufferPointer { mp in
            cAwake.withUnsafeBufferPointer { cp in
                XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 2, &dAwake, &awakeH), ok)
            }
        }
        let awakeSim = try XCTUnwrap(awakeH)
        defer { steel_sim_destroy(awakeSim) }
        var smallBuf = [UInt8](repeating: 0xAA, count: 26)
        XCTAssertEqual(steel_sim_get_body_awake(awakeSim, &smallBuf, 0), steel_status(STEEL_ERROR_INVALID_ARGUMENT))
        XCTAssertEqual(smallBuf[0], 0xAA, "Rejected zero-length call must not write into output buffer")
        XCTAssertEqual(steel_sim_get_body_awake(awakeSim, &smallBuf, 25), steel_status(STEEL_ERROR_INVALID_ARGUMENT))
        XCTAssertEqual(smallBuf[0], 0xAA, "Rejected undersized call must not write into output buffer")
        XCTAssertEqual(steel_sim_get_body_awake(awakeSim, &smallBuf, 26), ok)
        XCTAssertTrue(smallBuf.allSatisfy { $0 == 1 })

        // 2. P1: autoReset must publish reset state to unified views after BOTH blocking and async steps.
        let mTwoBucket: [OpaquePointer?] = [chain2, box095]
        let cTwoBucket: [UInt32] = [24, 1]
        for asyncMode in [false, true] {
            var dAuto = steel_sim_desc()
            steel_sim_desc_init(&dAuto)
            dAuto.dt = 0.01
            dAuto.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)
            dAuto.max_rows_per_world = 1
            dAuto.failure_policy = steel_failure_policy(STEEL_FAILURE_AUTO_RESET)
            var h: OpaquePointer?
            mTwoBucket.withUnsafeBufferPointer { mp in
                cTwoBucket.withUnsafeBufferPointer { cp in
                    XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 2, &dAuto, &h), ok)
                }
            }
            let sim = try XCTUnwrap(h)
            defer { steel_sim_destroy(sim) }
            if asyncMode {
                XCTAssertEqual(steel_sim_step_async(sim, 1), ok)
                XCTAssertEqual(steel_sim_synchronize(sim), ok)
            } else {
                XCTAssertEqual(steel_sim_step(sim, 1), ok)
            }
            var qBuf = steel_buffer(), qdBuf = steel_buffer(), posBuf = steel_buffer()
            XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &qBuf), ok)
            XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &qdBuf), ok)
            XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_BODY_POSITION), &posBuf), ok)
            let qP = qBuf.data.assumingMemoryBound(to: Float.self)
            let qdP = qdBuf.data.assumingMemoryBound(to: Float.self)
            let posP = posBuf.data.assumingMemoryBound(to: Float.self)
            // World 24 box starts at q index 48, qd index 48, body index 48.
            XCTAssertEqual(qP[48 + 2], 0.095, accuracy: 1e-5, "autoReset (async=\(asyncMode)) must publish reset z to unified q")
            XCTAssertEqual(qdP[48 + 2], 0.0, accuracy: 1e-5, "autoReset (async=\(asyncMode)) must publish reset vz to unified qd")
            XCTAssertEqual(posP[48 * 4 + 2], 0.095, accuracy: 1e-5, "autoReset (async=\(asyncMode)) must publish reset body pose")
        }

        // 3. P1: Targeted gravity update preserves distinct initial gravities of other worlds.
        func makeGravityBox(_ gz: Float) throws -> OpaquePointer {
            let m = try makeBoxModel(mass: 1.0, halfExtent: 0.1, height: 2.0)
            var g: [Float] = [0, 0, gz]
            XCTAssertEqual(steel_model_set_gravity(m, &g), ok)
            return m
        }
        let g0 = try makeGravityBox(-9.81), g1 = try makeGravityBox(0.0), g2 = try makeGravityBox(-2.0)
        defer { steel_model_destroy(g0); steel_model_destroy(g1); steel_model_destroy(g2) }
        var dGrav = steel_sim_desc()
        steel_sim_desc_init(&dGrav)
        dGrav.dt = 0.01
        dGrav.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)
        var gravH: OpaquePointer?
        let mGrav: [OpaquePointer?] = [g0, g1, g2]
        let cGrav: [UInt32] = [1, 1, 1]
        mGrav.withUnsafeBufferPointer { mp in
            cGrav.withUnsafeBufferPointer { cp in
                XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 3, &dGrav, &gravH), ok)
            }
        }
        let gravSim = try XCTUnwrap(gravH)
        defer { steel_sim_destroy(gravSim) }
        var newG0: [Float] = [0, 0, -4.0]
        XCTAssertEqual(steel_sim_set_gravity_at_world(gravSim, 0, &newG0), ok)
        XCTAssertEqual(steel_sim_step(gravSim, 1), ok)
        var gravQd = steel_buffer()
        XCTAssertEqual(steel_sim_get_buffer(gravSim, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &gravQd), ok)
        let gqd = gravQd.data.assumingMemoryBound(to: Float.self)
        XCTAssertEqual(gqd[0 * 6 + 2], -0.04, accuracy: 1e-4)
        XCTAssertEqual(gqd[1 * 6 + 2], 0.0, accuracy: 1e-5)
        XCTAssertEqual(gqd[2 * 6 + 2], -0.02, accuracy: 1e-4)

        // 4. P1: Homogeneous imported model replicated via steel_sim_create keeps world_parameters working.
        let urdfPath = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("AssetsTests/Fixtures/two_link_arm.urdf").path
        var loadOpts = steel_load_options()
        steel_load_options_init(&loadOpts)
        loadOpts.fixed_base = 1
        var armModel: OpaquePointer?
        XCTAssertEqual(steel_model_load(urdfPath, &loadOpts, &armModel), ok, String(cString: steel_last_error_message()))
        let arm = try XCTUnwrap(armModel)
        defer { steel_model_destroy(arm) }
        let armLinks = Int(steel_model_link_count(arm))
        var dArm = steel_sim_desc()
        steel_sim_desc_init(&dArm)
        dArm.worlds = 2
        dArm.dt = 1.0 / 240.0
        let massScales = [Float](repeating: 1.5, count: 2 * armLinks)
        let frictions = [Float](repeating: 0.6, count: 2 * armLinks)
        var armSimH: OpaquePointer?
        let armStatus = massScales.withUnsafeBufferPointer { mp in
            frictions.withUnsafeBufferPointer { fp in
                dArm.link_mass_scale = mp.baseAddress
                dArm.link_friction = fp.baseAddress
                return steel_sim_create(arm, &dArm, &armSimH)
            }
        }
        XCTAssertEqual(armStatus, ok, String(cString: steel_last_error_message()))
        let armSim = try XCTUnwrap(armSimH)
        defer { steel_sim_destroy(armSim) }
        XCTAssertEqual(steel_sim_step(armSim, 2), ok)

        // 5. P1: Bucket wrench must stop applying after switching back to unified inputs (without touching unified body_wrench).
        let zeroGBox = try makeGravityBox(0.0)
        defer { steel_model_destroy(zeroGBox) }
        var dWrench = steel_sim_desc()
        steel_sim_desc_init(&dWrench)
        dWrench.dt = 0.01
        dWrench.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)
        var wrenchSimH: OpaquePointer?
        let mWrench: [OpaquePointer?] = [chain2, zeroGBox]
        mWrench.withUnsafeBufferPointer { mp in
            cTwoBucket.withUnsafeBufferPointer { cp in
                XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 2, &dWrench, &wrenchSimH), ok)
            }
        }
        let wrenchSim = try XCTUnwrap(wrenchSimH)
        defer { steel_sim_destroy(wrenchSim) }
        var boxBucket: UInt32 = 0
        for b: UInt32 in 0..<steel_sim_bucket_count(wrenchSim) {
            var bi = steel_bucket_info()
            XCTAssertEqual(steel_sim_bucket_info(wrenchSim, b, &bi, nil, 0), ok)
            if bi.world_count == 1 { boxBucket = b }
        }
        XCTAssertEqual(steel_sim_set_bucket_inputs(wrenchSim, 1), ok)
        var bWrench = steel_buffer(), uQd = steel_buffer()
        XCTAssertEqual(steel_sim_bucket_buffer(wrenchSim, boxBucket, steel_buffer_id(STEEL_BUFFER_BODY_WRENCH), &bWrench), ok)
        XCTAssertEqual(steel_sim_get_buffer(wrenchSim, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &uQd), ok)
        bWrench.data.assumingMemoryBound(to: Float.self)[0] = 10.0 // +10 N on 1 kg box
        XCTAssertEqual(steel_sim_step(wrenchSim, 1), ok)
        let vx1 = uQd.data.assumingMemoryBound(to: Float.self)[48]
        XCTAssertEqual(vx1, 0.1, accuracy: 1e-4)
        // Switch back to unified inputs WITHOUT accessing unified STEEL_BUFFER_BODY_WRENCH!
        XCTAssertEqual(steel_sim_set_bucket_inputs(wrenchSim, 0), ok)
        XCTAssertEqual(steel_sim_step(wrenchSim, 1), ok)
        let vx2 = uQd.data.assumingMemoryBound(to: Float.self)[48]
        XCTAssertEqual(vx2, 0.1, accuracy: 1e-4, "Stale bucket wrench must not keep accelerating box after switching to unified inputs")

        // 6. P2: Explicit collision_pair_budget must be rejected cleanly on batched creation.
        var dBudget = steel_sim_desc()
        steel_sim_desc_init(&dBudget)
        dBudget.dt = 0.01
        dBudget.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)
        dBudget.collision_pair_budget = 1
        var budgetH: OpaquePointer?
        let budgetStatus = mAwake.withUnsafeBufferPointer { mp in
            cAwake.withUnsafeBufferPointer { cp in
                steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 2, &dBudget, &budgetH)
            }
        }
        XCTAssertEqual(budgetStatus, steel_status(STEEL_ERROR_UNSUPPORTED))
        XCTAssertNil(budgetH)

        // 7. P2: Strict row-capacity exception message & subsequent failedWorlds exception must use user world IDs (world 24 of 25).
        for asyncMode in [false, true] {
            var dStrict = steel_sim_desc()
            steel_sim_desc_init(&dStrict)
            dStrict.dt = 0.01
            dStrict.contacts = steel_contacts(STEEL_CONTACTS_PIPELINE)
            dStrict.max_rows_per_world = 1
            dStrict.failure_policy = steel_failure_policy(STEEL_FAILURE_STRICT)
            var h: OpaquePointer?
            mTwoBucket.withUnsafeBufferPointer { mp in
                cTwoBucket.withUnsafeBufferPointer { cp in
                    XCTAssertEqual(steel_sim_create_heterogeneous(mp.baseAddress, cp.baseAddress, 2, &dStrict, &h), ok)
                }
            }
            let sim = try XCTUnwrap(h)
            defer { steel_sim_destroy(sim) }
            let st: steel_status
            if asyncMode {
                XCTAssertEqual(steel_sim_step_async(sim, 1), ok)
                st = steel_sim_synchronize(sim)
            } else {
                st = steel_sim_step(sim, 1)
            }
            XCTAssertEqual(st, steel_status(STEEL_ERROR_ROW_CAPACITY))
            let msg = String(cString: steel_last_error_message())
            XCTAssertTrue(msg.contains("1 of 25 worlds"), "Expected '1 of 25 worlds' in error (async=\(asyncMode)): \(msg)")
            XCTAssertTrue(msg.contains("world 24"), "Expected 'world 24' in error (async=\(asyncMode)): \(msg)")
            var worldFlags = [UInt8](repeating: 0, count: 25)
            XCTAssertEqual(steel_sim_get_world_status(sim, &worldFlags, 25), ok)
            for w in 0..<24 { XCTAssertEqual(worldFlags[w], 0) }
            XCTAssertNotEqual(worldFlags[24] & UInt8(STEEL_WORLD_LAST_CAPACITY), 0)
            // Stepping again without resetting must also report user world 24.
            XCTAssertEqual(steel_sim_step(sim, 1), steel_status(STEEL_ERROR_SIM_FAILED))
            let againMsg = String(cString: steel_last_error_message())
            XCTAssertTrue(againMsg.contains("24"), "Expected user world 24 in failedWorlds error: \(againMsg)")
        }
    }
}
