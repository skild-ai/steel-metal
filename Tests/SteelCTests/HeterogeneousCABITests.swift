// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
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
}
