// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Metal
import SteelC
import XCTest

final class StepEncodedTests: XCTestCase {
    private func lastErrorMessage() -> String {
        guard let ptr = steel_last_error_message() else { return "" }
        return String(cString: ptr)
    }

    private func requireOK(_ status: steel_status, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(status, steel_status(STEEL_OK), lastErrorMessage(), file: file, line: line)
    }

    /// Builds a model with both an articulated revolute link (with drive) and a free rigid sphere
    /// so tests cover articulated DOFs, free-root transforms/twists, and body poses together.
    private func makeHybridModel() -> OpaquePointer {
        var model: OpaquePointer?
        requireOK(steel_model_create(&model))
        let handle = model!

        requireOK(steel_model_begin_articulation(handle))
        var arm = steel_link_desc()
        steel_link_desc_init(&arm)
        arm.parent = -1
        arm.joint_type = steel_joint_type(STEEL_JOINT_REVOLUTE)
        arm.axis = (0, 1, 0)
        arm.parent_anchor.position = (0, 0, 1.0)
        arm.child_anchor.position = (0, 0, 0.25)
        arm.mass = 1.0
        arm.inertia = (0.02, 0.02, 0.02)
        arm.target_ke = 8.0
        arm.target_kd = 0.5
        arm.shape_type = steel_shape_type(STEEL_SHAPE_CAPSULE)
        arm.shape_size = (0.04, 0.2, 0)
        var armLink: Int32 = -1
        requireOK(steel_model_add_link(handle, &arm, &armLink))

        requireOK(steel_model_begin_articulation(handle))
        var ball = steel_link_desc()
        steel_link_desc_init(&ball)
        ball.parent = -1
        ball.joint_type = steel_joint_type(STEEL_JOINT_FREE)
        ball.parent_anchor.position = (0.5, 0, 0.6)
        ball.mass = 0.5
        ball.inertia = (0.005, 0.005, 0.005)
        ball.shape_type = steel_shape_type(STEEL_SHAPE_SPHERE)
        ball.shape_size = (0.08, 0, 0)
        var ballLink: Int32 = -1
        requireOK(steel_model_add_link(handle, &ball, &ballLink))

        return handle
    }

    private func createSim(
        model: OpaquePointer, worlds: UInt32, mode: steel_solve_mode,
        dt: Float = 1.0 / 240.0, iterations: UInt32 = 8
    ) -> OpaquePointer {
        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        desc.worlds = worlds
        desc.dt = dt
        desc.iterations = iterations
        desc.solve_mode = mode
        var sim: OpaquePointer?
        requireOK(steel_sim_create(model, &desc, &sim))
        return sim!
    }

    private func getBufferView(_ sim: OpaquePointer, _ id: steel_buffer_id) -> steel_buffer {
        var view = steel_buffer()
        requireOK(steel_sim_get_buffer(sim, id, &view))
        return view
    }

    private func mtlBuffer(_ view: steel_buffer) -> MTLBuffer {
        Unmanaged<AnyObject>.fromOpaque(view.mtl_buffer).takeUnretainedValue() as! MTLBuffer
    }

    private func readFloats(_ view: steel_buffer, count: Int) -> [Float] {
        let ptr = view.data.assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    private func writeFloats(_ view: steel_buffer, _ values: [Float]) {
        let ptr = view.data.assumingMemoryBound(to: Float.self)
        values.withUnsafeBufferPointer { src in
            if let base = src.baseAddress { ptr.update(from: base, count: src.count) }
        }
    }

    private final class TrajectoryContext {
        let targetPosSrc: MTLBuffer
        let torqueSrc: MTLBuffer
        let targetPosDst: MTLBuffer
        let targetPosDstOffset: Int
        let torqueDst: MTLBuffer
        let torqueDstOffset: Int
        let qSrc: MTLBuffer
        let qSrcOffset: Int
        let qdSrc: MTLBuffer
        let qdSrcOffset: Int
        let posSrc: MTLBuffer
        let posSrcOffset: Int
        let rotSrc: MTLBuffer
        let rotSrcOffset: Int
        let qHistory: MTLBuffer
        let qdHistory: MTLBuffer
        let posHistory: MTLBuffer
        let rotHistory: MTLBuffer
        let dofBytes: Int
        let qBytes: Int
        let poseBytes: Int
        let interval: Int
        var beforeCalls: [UInt32] = []
        var afterCalls: [UInt32] = []
        var failBeforeAt: UInt32?
        var failAfterAt: UInt32?

        init(
            device: MTLDevice, sim: OpaquePointer, info: steel_sim_info,
            targetPosPerStep: [[Float]], torquePerStep: [[Float]],
            intervals: Int, interval: Int
        ) {
            let totalDofs = Int(info.worlds * info.dofs_per_world)
            let totalCoords = Int(info.worlds * info.coords_per_world)
            let totalPoseFloats = Int(info.worlds * info.links_per_world * 4)
            let dofBytesLocal = totalDofs * MemoryLayout<Float>.stride
            dofBytes = dofBytesLocal
            qBytes = totalCoords * MemoryLayout<Float>.stride
            poseBytes = totalPoseFloats * MemoryLayout<Float>.stride
            self.interval = interval

            let tpBuf = device.makeBuffer(length: targetPosPerStep.count * dofBytesLocal, options: .storageModeShared)!
            let tqBuf = device.makeBuffer(length: torquePerStep.count * dofBytesLocal, options: .storageModeShared)!
            for (s, vals) in targetPosPerStep.enumerated() {
                vals.withUnsafeBytes {
                    (tpBuf.contents() + s * dofBytesLocal).copyMemory(from: $0.baseAddress!, byteCount: dofBytesLocal)
                }
            }
            for (s, vals) in torquePerStep.enumerated() {
                vals.withUnsafeBytes {
                    (tqBuf.contents() + s * dofBytesLocal).copyMemory(from: $0.baseAddress!, byteCount: dofBytesLocal)
                }
            }
            targetPosSrc = tpBuf
            torqueSrc = tqBuf

            var v = steel_buffer()
            XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_TARGET_POS), &v), steel_status(STEEL_OK))
            targetPosDst = Unmanaged<AnyObject>.fromOpaque(v.mtl_buffer).takeUnretainedValue() as! MTLBuffer
            targetPosDstOffset = Int(v.byte_offset)

            XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_TORQUE), &v), steel_status(STEEL_OK))
            torqueDst = Unmanaged<AnyObject>.fromOpaque(v.mtl_buffer).takeUnretainedValue() as! MTLBuffer
            torqueDstOffset = Int(v.byte_offset)

            XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_Q), &v), steel_status(STEEL_OK))
            qSrc = Unmanaged<AnyObject>.fromOpaque(v.mtl_buffer).takeUnretainedValue() as! MTLBuffer
            qSrcOffset = Int(v.byte_offset)

            XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_QD), &v), steel_status(STEEL_OK))
            qdSrc = Unmanaged<AnyObject>.fromOpaque(v.mtl_buffer).takeUnretainedValue() as! MTLBuffer
            qdSrcOffset = Int(v.byte_offset)

            XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_BODY_POSITION), &v), steel_status(STEEL_OK))
            posSrc = Unmanaged<AnyObject>.fromOpaque(v.mtl_buffer).takeUnretainedValue() as! MTLBuffer
            posSrcOffset = Int(v.byte_offset)

            XCTAssertEqual(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_BODY_ROTATION), &v), steel_status(STEEL_OK))
            rotSrc = Unmanaged<AnyObject>.fromOpaque(v.mtl_buffer).takeUnretainedValue() as! MTLBuffer
            rotSrcOffset = Int(v.byte_offset)

            qHistory = device.makeBuffer(length: intervals * qBytes, options: .storageModeShared)!
            qdHistory = device.makeBuffer(length: intervals * dofBytes, options: .storageModeShared)!
            posHistory = device.makeBuffer(length: intervals * poseBytes, options: .storageModeShared)!
            rotHistory = device.makeBuffer(length: intervals * poseBytes, options: .storageModeShared)!
        }
    }

    private func verifyStepEncodedParity(mode: steel_solve_mode, substeps: Int, interval: Int, worlds: UInt32 = 4) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let model = makeHybridModel()
        defer { steel_model_destroy(model) }

        let refSim = createSim(model: model, worlds: worlds, mode: mode)
        let encSim = createSim(model: model, worlds: worlds, mode: mode)
        defer {
            steel_sim_destroy(refSim)
            steel_sim_destroy(encSim)
        }

        var info = steel_sim_info()
        requireOK(steel_sim_get_info(refSim, &info))
        let totalDofs = Int(info.worlds * info.dofs_per_world)
        let totalCoords = Int(info.worlds * info.coords_per_world)
        let totalPoseFloats = Int(info.worlds * info.links_per_world * 4)
        let intervals = substeps / interval

        // Per-interval piecewise-constant controls (so reference can step `interval` substeps at a time).
        var targetPosPerStep: [[Float]] = []
        var torquePerStep: [[Float]] = []
        for s in 0..<substeps {
            let k = s / interval
            var tp = [Float](repeating: 0, count: totalDofs)
            var tq = [Float](repeating: 0, count: totalDofs)
            for w in 0..<Int(worlds) {
                let base = w * Int(info.dofs_per_world)
                tp[base] = 0.25 * Float(k + 1) * Float(w + 1) / Float(worlds)
                tq[base] = 0.4 * Float(w) - 0.2 * Float(k)
                // Also apply force to the free sphere (DOFs 1..6)
                tq[base + 1] = 0.15 * Float(w + 1)
            }
            targetPosPerStep.append(tp)
            torquePerStep.append(tq)
        }

        // Reference: loop `intervals` times calling `steel_sim_step(refSim, interval)`.
        let refTargetView = getBufferView(refSim, steel_buffer_id(STEEL_BUFFER_TARGET_POS))
        let refTorqueView = getBufferView(refSim, steel_buffer_id(STEEL_BUFFER_JOINT_TORQUE))
        let refQView = getBufferView(refSim, steel_buffer_id(STEEL_BUFFER_JOINT_Q))
        let refQdView = getBufferView(refSim, steel_buffer_id(STEEL_BUFFER_JOINT_QD))
        let refPosView = getBufferView(refSim, steel_buffer_id(STEEL_BUFFER_BODY_POSITION))
        let refRotView = getBufferView(refSim, steel_buffer_id(STEEL_BUFFER_BODY_ROTATION))

        var refQHist: [[Float]] = []
        var refQdHist: [[Float]] = []
        var refPosHist: [[Float]] = []
        var refRotHist: [[Float]] = []
        for k in 0..<intervals {
            writeFloats(refTargetView, targetPosPerStep[k * interval])
            writeFloats(refTorqueView, torquePerStep[k * interval])
            requireOK(steel_sim_step(refSim, UInt32(interval)))
            refQHist.append(readFloats(refQView, count: totalCoords))
            refQdHist.append(readFloats(refQdView, count: totalDofs))
            refPosHist.append(readFloats(refPosView, count: totalPoseFloats))
            refRotHist.append(readFloats(refRotView, count: totalPoseFloats))
        }

        // Encoded: single `steel_sim_step_encoded` call covering all `substeps`.
        let ctx = TrajectoryContext(
            device: device, sim: encSim, info: info,
            targetPosPerStep: targetPosPerStep, torquePerStep: torquePerStep,
            intervals: intervals, interval: interval)
        let rawCtx = Unmanaged.passUnretained(ctx).toOpaque()

        let beforeCB: steel_metal_step_encoder = { context, cmdPtr, substep in
            let c = Unmanaged<TrajectoryContext>.fromOpaque(context!).takeUnretainedValue()
            c.beforeCalls.append(substep)
            if c.failBeforeAt == substep { return 1 }
            let cmd = Unmanaged<AnyObject>.fromOpaque(cmdPtr!).takeUnretainedValue() as! MTLCommandBuffer
            guard let blit = cmd.makeBlitCommandEncoder() else { return 2 }
            blit.copy(
                from: c.targetPosSrc, sourceOffset: Int(substep) * c.dofBytes,
                to: c.targetPosDst, destinationOffset: c.targetPosDstOffset, size: c.dofBytes)
            blit.copy(
                from: c.torqueSrc, sourceOffset: Int(substep) * c.dofBytes,
                to: c.torqueDst, destinationOffset: c.torqueDstOffset, size: c.dofBytes)
            blit.endEncoding()
            return 0
        }

        let afterCB: steel_metal_step_encoder = { context, cmdPtr, substep in
            let c = Unmanaged<TrajectoryContext>.fromOpaque(context!).takeUnretainedValue()
            c.afterCalls.append(substep)
            if c.failAfterAt == substep { return 1 }
            let slot = (Int(substep) + 1) / c.interval - 1
            let cmd = Unmanaged<AnyObject>.fromOpaque(cmdPtr!).takeUnretainedValue() as! MTLCommandBuffer
            guard let blit = cmd.makeBlitCommandEncoder() else { return 2 }
            blit.copy(
                from: c.qSrc, sourceOffset: c.qSrcOffset,
                to: c.qHistory, destinationOffset: slot * c.qBytes, size: c.qBytes)
            blit.copy(
                from: c.qdSrc, sourceOffset: c.qdSrcOffset,
                to: c.qdHistory, destinationOffset: slot * c.dofBytes, size: c.dofBytes)
            blit.copy(
                from: c.posSrc, sourceOffset: c.posSrcOffset,
                to: c.posHistory, destinationOffset: slot * c.poseBytes, size: c.poseBytes)
            blit.copy(
                from: c.rotSrc, sourceOffset: c.rotSrcOffset,
                to: c.rotHistory, destinationOffset: slot * c.poseBytes, size: c.poseBytes)
            blit.endEncoding()
            return 0
        }

        requireOK(steel_sim_step_encoded(encSim, UInt32(substeps), UInt32(interval), beforeCB, afterCB, rawCtx))

        XCTAssertEqual(ctx.beforeCalls, (0..<substeps).map(UInt32.init))
        XCTAssertEqual(ctx.afterCalls, (0..<intervals).map { UInt32(($0 + 1) * interval - 1) })

        var refInfo = steel_sim_info()
        var encInfo = steel_sim_info()
        requireOK(steel_sim_get_info(refSim, &refInfo))
        requireOK(steel_sim_get_info(encSim, &encInfo))
        XCTAssertEqual(encInfo.substep_count, refInfo.substep_count)
        XCTAssertEqual(encInfo.time, refInfo.time, accuracy: 1e-6)

        // Compare every recorded interval observation against reference.
        let qHistPtr = ctx.qHistory.contents().assumingMemoryBound(to: Float.self)
        let qdHistPtr = ctx.qdHistory.contents().assumingMemoryBound(to: Float.self)
        let posHistPtr = ctx.posHistory.contents().assumingMemoryBound(to: Float.self)
        let rotHistPtr = ctx.rotHistory.contents().assumingMemoryBound(to: Float.self)
        for k in 0..<intervals {
            for i in 0..<totalCoords {
                XCTAssertEqual(qHistPtr[k * totalCoords + i], refQHist[k][i], accuracy: 1e-5, "interval \(k) q[\(i)]")
            }
            for i in 0..<totalDofs {
                XCTAssertEqual(qdHistPtr[k * totalDofs + i], refQdHist[k][i], accuracy: 1e-5, "interval \(k) qd[\(i)]")
            }
            for i in 0..<totalPoseFloats {
                XCTAssertEqual(posHistPtr[k * totalPoseFloats + i], refPosHist[k][i], accuracy: 1e-5, "interval \(k) pos[\(i)]")
                XCTAssertEqual(rotHistPtr[k * totalPoseFloats + i], refRotHist[k][i], accuracy: 1e-5, "interval \(k) rot[\(i)]")
            }
        }
    }

    func testStepEncodedMatchesStepSerial() throws {
        try verifyStepEncodedParity(mode: steel_solve_mode(STEEL_SOLVE_SERIAL), substeps: 12, interval: 4)
    }

    func testStepEncodedMatchesStepColored() throws {
        try verifyStepEncodedParity(mode: steel_solve_mode(STEEL_SOLVE_COLORED), substeps: 12, interval: 4)
    }

    func testStepEncodedColoredBeyond32Substeps() throws {
        // Exercises multi-frame rollouts (H * substeps = 40 > ColoredScenePacker.Capacity.substeps = 32)
        // in a single Metal command buffer.
        try verifyStepEncodedParity(mode: steel_solve_mode(STEEL_SOLVE_COLORED), substeps: 40, interval: 4, worlds: 2)
    }

    func testStepEncodedRollbackOnCallbackFailure() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        for mode in [steel_solve_mode(STEEL_SOLVE_SERIAL), steel_solve_mode(STEEL_SOLVE_COLORED)] {
            let model = makeHybridModel()
            defer { steel_model_destroy(model) }
            let sim = createSim(model: model, worlds: 2, mode: mode)
            defer { steel_sim_destroy(sim) }

            var infoBefore = steel_sim_info()
            requireOK(steel_sim_get_info(sim, &infoBefore))
            let totalCoords = Int(infoBefore.worlds * infoBefore.coords_per_world)
            let qBefore = readFloats(getBufferView(sim, steel_buffer_id(STEEL_BUFFER_JOINT_Q)), count: totalCoords)

            let zeros = [Float](repeating: 0, count: Int(infoBefore.worlds * infoBefore.dofs_per_world))
            let ctx = TrajectoryContext(
                device: device, sim: sim, info: infoBefore,
                targetPosPerStep: Array(repeating: zeros, count: 8),
                torquePerStep: Array(repeating: zeros, count: 8),
                intervals: 2, interval: 4)
            ctx.failBeforeAt = 3
            let rawCtx = Unmanaged.passUnretained(ctx).toOpaque()

            let failBefore: steel_metal_step_encoder = { context, _, substep in
                let c = Unmanaged<TrajectoryContext>.fromOpaque(context!).takeUnretainedValue()
                return c.failBeforeAt == substep ? -1 : 0
            }
            let status = steel_sim_step_encoded(sim, 8, 4, failBefore, nil, rawCtx)
            XCTAssertNotEqual(status, steel_status(STEEL_OK))

            var infoAfter = steel_sim_info()
            requireOK(steel_sim_get_info(sim, &infoAfter))
            XCTAssertEqual(infoAfter.substep_count, infoBefore.substep_count)
            XCTAssertEqual(infoAfter.time, infoBefore.time)
            let qAfter = readFloats(getBufferView(sim, steel_buffer_id(STEEL_BUFFER_JOINT_Q)), count: totalCoords)
            XCTAssertEqual(qAfter, qBefore)
        }
    }

    func testColoredContactResponseAndNesterovCompatibility() throws {
        let model = makeHybridModel()
        defer { steel_model_destroy(model) }

        // 1. Colored + Nesterov + auto contact_response -> succeeds.
        do {
            var desc = steel_sim_desc()
            steel_sim_desc_init(&desc)
            desc.solve_mode = steel_solve_mode(STEEL_SOLVE_COLORED)
            desc.contact_response = steel_contact_response(STEEL_RESPONSE_AUTO)
            desc.nesterov = 1
            var sim: OpaquePointer?
            requireOK(steel_sim_create(model, &desc, &sim))
            defer { steel_sim_destroy(sim) }
            requireOK(steel_sim_step(sim, 2))
        }

        // 2. Explicit immediate keeps the compiled contact response with colored scheduling.
        do {
            var desc = steel_sim_desc()
            steel_sim_desc_init(&desc)
            desc.solve_mode = steel_solve_mode(STEEL_SOLVE_COLORED)
            desc.contact_response = steel_contact_response(STEEL_RESPONSE_IMMEDIATE)
            desc.nesterov = 1
            var sim: OpaquePointer?
            requireOK(steel_sim_create(model, &desc, &sim))
            defer { steel_sim_destroy(sim) }
            requireOK(steel_sim_step(sim, 2))
            var info = steel_sim_info()
            requireOK(steel_sim_get_info(sim, &info))
            XCTAssertEqual(info.contact_response, steel_contact_response(STEEL_RESPONSE_IMMEDIATE))
        }

        // 3. Serial + propagation + Nesterov -> rejected with actionable error pointing to colored.
        do {
            var desc = steel_sim_desc()
            steel_sim_desc_init(&desc)
            desc.solve_mode = steel_solve_mode(STEEL_SOLVE_SERIAL)
            desc.contact_response = steel_contact_response(STEEL_RESPONSE_PROPAGATION)
            desc.nesterov = 1
            var sim: OpaquePointer?
            let status = steel_sim_create(model, &desc, &sim)
            XCTAssertNotEqual(status, steel_status(STEEL_OK))
            let message = lastErrorMessage()
            XCTAssertTrue(message.contains("nesterov_momentum requires articulated_contact_response='immediate'"), message)
            XCTAssertTrue(message.contains("colored"), message)
        }
    }

    func testAfterOnlyTargetBlitParity() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let model = makeHybridModel()
        defer { steel_model_destroy(model) }

        let substeps = 16
        let interval = 4
        let intervals = substeps / interval

        for mode in [steel_solve_mode(STEEL_SOLVE_SERIAL), steel_solve_mode(STEEL_SOLVE_COLORED)] {
            var desc = steel_sim_desc()
            steel_sim_desc_init(&desc)
            desc.solve_mode = mode
            desc.contact_response = mode == steel_solve_mode(STEEL_SOLVE_COLORED)
                ? steel_contact_response(STEEL_RESPONSE_PROPAGATION)
                : steel_contact_response(STEEL_RESPONSE_IMMEDIATE)
            var refSimOpt: OpaquePointer?
            var encSimOpt: OpaquePointer?
            requireOK(steel_sim_create(model, &desc, &refSimOpt))
            requireOK(steel_sim_create(model, &desc, &encSimOpt))
            let refSim = try XCTUnwrap(refSimOpt)
            let encSim = try XCTUnwrap(encSimOpt)
            defer { steel_sim_destroy(refSim); steel_sim_destroy(encSim) }

            var info = steel_sim_info()
            requireOK(steel_sim_get_info(refSim, &info))
            let totalDofs = Int(info.worlds * info.dofs_per_world)
            let totalCoords = Int(info.worlds * info.coords_per_world)

            var targetPosPerStep: [[Float]] = []
            var torquePerStep: [[Float]] = []
            for s in 0..<substeps {
                let k = s / interval
                let sign: Float = (k % 2 == 0) ? 1.0 : -1.0
                targetPosPerStep.append((0..<totalDofs).map { d in sign * (0.35 + 0.05 * Float(d % 4)) })
                torquePerStep.append([Float](repeating: 0, count: totalDofs))
            }

            // Reference: step one interval at a time writing each interval's targets.
            let refTargetView = getBufferView(refSim, steel_buffer_id(STEEL_BUFFER_TARGET_POS))
            let refQView = getBufferView(refSim, steel_buffer_id(STEEL_BUFFER_JOINT_Q))
            let refQdView = getBufferView(refSim, steel_buffer_id(STEEL_BUFFER_JOINT_QD))
            var refQHist: [[Float]] = []
            var refQdHist: [[Float]] = []
            for k in 0..<intervals {
                writeFloats(refTargetView, targetPosPerStep[k * interval])
                requireOK(steel_sim_step(refSim, UInt32(interval)))
                refQHist.append(readFloats(refQView, count: totalCoords))
                refQdHist.append(readFloats(refQdView, count: totalDofs))
            }

            // Encoded: seed interval 0 targets up front, pass before == nil, and let `after`
            // record the interval state and blit the next interval's targets.
            let encTargetView = getBufferView(encSim, steel_buffer_id(STEEL_BUFFER_TARGET_POS))
            writeFloats(encTargetView, targetPosPerStep[0])
            let ctx = TrajectoryContext(
                device: device, sim: encSim, info: info,
                targetPosPerStep: targetPosPerStep, torquePerStep: torquePerStep,
                intervals: intervals, interval: interval)
            let rawCtx = Unmanaged.passUnretained(ctx).toOpaque()

            let afterOnlyCB: steel_metal_step_encoder = { context, cmdPtr, substep in
                let c = Unmanaged<TrajectoryContext>.fromOpaque(context!).takeUnretainedValue()
                c.afterCalls.append(substep)
                let slot = (Int(substep) + 1) / c.interval - 1
                let cmd = Unmanaged<AnyObject>.fromOpaque(cmdPtr!).takeUnretainedValue() as! MTLCommandBuffer
                guard let blit = cmd.makeBlitCommandEncoder() else { return 2 }
                blit.copy(
                    from: c.qSrc, sourceOffset: c.qSrcOffset,
                    to: c.qHistory, destinationOffset: slot * c.qBytes, size: c.qBytes)
                blit.copy(
                    from: c.qdSrc, sourceOffset: c.qdSrcOffset,
                    to: c.qdHistory, destinationOffset: slot * c.dofBytes, size: c.dofBytes)
                let nextSubstep = Int(substep) + 1
                if nextSubstep * c.dofBytes < c.targetPosSrc.length {
                    blit.copy(
                        from: c.targetPosSrc, sourceOffset: nextSubstep * c.dofBytes,
                        to: c.targetPosDst, destinationOffset: c.targetPosDstOffset, size: c.dofBytes)
                }
                blit.endEncoding()
                return 0
            }

            requireOK(steel_sim_step_encoded(encSim, UInt32(substeps), UInt32(interval), nil, afterOnlyCB, rawCtx))
            XCTAssertEqual(ctx.afterCalls, (0..<intervals).map { UInt32(($0 + 1) * interval - 1) })

            let qHistPtr = ctx.qHistory.contents().assumingMemoryBound(to: Float.self)
            let qdHistPtr = ctx.qdHistory.contents().assumingMemoryBound(to: Float.self)
            for k in 0..<intervals {
                for i in 0..<totalCoords {
                    XCTAssertEqual(qHistPtr[k * totalCoords + i], refQHist[k][i], accuracy: 1e-5,
                                   "mode=\(mode) interval=\(k) q[\(i)]")
                }
                for i in 0..<totalDofs {
                    XCTAssertEqual(qdHistPtr[k * totalDofs + i], refQdHist[k][i], accuracy: 1e-4,
                                   "mode=\(mode) interval=\(k) qd[\(i)]")
                }
            }
        }
    }
}
