// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
@testable import SteelC
import XCTest

final class SteelCCompilerAndBackendTests: XCTestCase {
    private func requireOK(_ status: steel_status, file: StaticString = #filePath, line: UInt = #line) {
        let msg = steel_last_error_message().map { String(cString: $0) } ?? ""
        XCTAssertEqual(status, steel_status(STEEL_OK), msg, file: file, line: line)
    }

    private func makePendulumModel(links: Int = 3, withGroundContact: Bool = false) -> OpaquePointer {
        var model: OpaquePointer?
        requireOK(steel_model_create(&model))
        let handle = model!
        if withGroundContact {
            var ground = steel_ground_desc()
            steel_ground_desc_init(&ground)
            ground.enabled = 1
            ground.friction = 0.8
            requireOK(steel_model_set_ground(handle, &ground))
        }
        requireOK(steel_model_begin_articulation(handle))
        let half: Float = 0.25
        let mass: Float = 1.0
        let rod: Float = mass * (2 * half) * (2 * half) / 12.0
        for i in 0..<links {
            var link = steel_link_desc()
            steel_link_desc_init(&link)
            link.joint_type = steel_joint_type(STEEL_JOINT_REVOLUTE)
            link.parent = Int32(i - 1)
            link.axis = (0, 1, 0)
            link.parent_anchor.position = i == 0
                ? (0, 0, withGroundContact ? 0.35 : 0.0)
                : (half, 0, 0)
            link.child_anchor.position = (-half, 0, 0)
            link.mass = mass
            link.inertia = (1e-3, rod, rod)
            link.target_ke = 15.0
            link.target_kd = 1.5
            if withGroundContact && i == links - 1 {
                link.shape_type = steel_shape_type(STEEL_SHAPE_SPHERE)
                link.shape_size = (0.12, 0, 0)
                link.friction = 0.8
            }
            var idx: Int32 = -1
            requireOK(steel_model_add_link(handle, &link, &idx))
        }
        return handle
    }

    private func readFloats(_ sim: OpaquePointer, _ id: Int) -> [Float] {
        var buf = steel_buffer()
        requireOK(steel_sim_get_buffer(sim, steel_buffer_id(id), &buf))
        let count = Int(buf.byte_length) / MemoryLayout<Float>.stride
        guard count > 0, let data = buf.data else { return [] }
        return Array(UnsafeBufferPointer(start: data.assumingMemoryBound(to: Float.self), count: count))
    }

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        XCTAssertEqual(a.count, b.count)
        var worst: Float = 0
        for i in 0..<min(a.count, b.count) {
            worst = max(worst, abs(a[i] - b[i]))
        }
        return worst
    }

    private func maxQuatDiff(_ a: [Float], _ b: [Float]) -> Float {
        XCTAssertEqual(a.count, b.count)
        var worst: Float = 0
        let count = min(a.count, b.count) / 4
        for i in 0..<count {
            let o = i * 4
            let dot = a[o] * b[o] + a[o + 1] * b[o + 1] + a[o + 2] * b[o + 2] + a[o + 3] * b[o + 3]
            let sign: Float = dot < 0 ? -1 : 1
            for k in 0..<4 {
                worst = max(worst, abs(a[o + k] - sign * b[o + k]))
            }
        }
        return worst
    }

    func testDefaultsAndValidation() {
        XCTAssertEqual(steel_abi_version(), UInt32(STEEL_ABI_VERSION))

        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        XCTAssertEqual(desc.struct_size, UInt32(MemoryLayout<steel_sim_desc>.size))
        XCTAssertEqual(desc.backend, steel_backend(STEEL_BACKEND_AUTO))

        var opts = steel_compile_options()
        steel_compile_options_init(&opts)
        XCTAssertEqual(opts.struct_size, UInt32(MemoryLayout<steel_compile_options>.size))
        XCTAssertEqual(opts.mode, steel_compile_mode(STEEL_COMPILE_MODE_AUTO))
        XCTAssertEqual(opts.verify, 1)
        XCTAssertEqual(opts.verify_tolerance, 2e-3, accuracy: 1e-7)
        XCTAssertEqual(opts.verify_steps, 2)
        XCTAssertEqual(opts.allow_fallback, 1)
        XCTAssertEqual(opts.loop_rolled_pgs, 1)
        XCTAssertEqual(opts.schedule_live_range, 1)
        XCTAssertNil(opts.cache_dir)

        var backendOut: steel_backend = -1
        var usedOut: Int32 = -1
        XCTAssertNotEqual(steel_sim_get_backend(nil, &backendOut), steel_status(STEEL_OK))
        XCTAssertNotEqual(steel_sim_last_step_used_compiled(nil, &usedOut), steel_status(STEEL_OK))
        XCTAssertNotEqual(steel_sim_compile(nil, nil, nil), steel_status(STEEL_OK))
        XCTAssertNotEqual(steel_sim_clear_compiled(nil), steel_status(STEEL_OK))

        let model = makePendulumModel(links: 2)
        defer { steel_model_destroy(model) }

        var badDesc = steel_sim_desc()
        steel_sim_desc_init(&badDesc)
        badDesc.backend = 99
        var sim: OpaquePointer?
        XCTAssertEqual(steel_sim_create(model, &badDesc, &sim), steel_status(STEEL_ERROR_INVALID_ARGUMENT))

        var coloredCPU = steel_sim_desc()
        steel_sim_desc_init(&coloredCPU)
        coloredCPU.backend = steel_backend(STEEL_BACKEND_CPU)
        coloredCPU.solve_mode = steel_solve_mode(STEEL_SOLVE_COLORED)
        XCTAssertEqual(steel_sim_create(model, &coloredCPU, &sim), steel_status(STEEL_ERROR_UNSUPPORTED))
    }

    func testMetalCompileFullStepAndClearCompiled() {
        let model = makePendulumModel(links: 3, withGroundContact: false)
        defer { steel_model_destroy(model) }

        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        desc.worlds = 16
        desc.dt = 1.0 / 240.0
        desc.iterations = 8
        desc.backend = steel_backend(STEEL_BACKEND_METAL)

        var compiledSim: OpaquePointer?
        var refSim: OpaquePointer?
        requireOK(steel_sim_create(model, &desc, &compiledSim))
        requireOK(steel_sim_create(model, &desc, &refSim))
        defer {
            steel_sim_destroy(compiledSim)
            steel_sim_destroy(refSim)
        }

        var backend: steel_backend = -1
        requireOK(steel_sim_get_backend(compiledSim, &backend))
        XCTAssertEqual(backend, steel_backend(STEEL_BACKEND_METAL))

        var opts = steel_compile_options()
        steel_compile_options_init(&opts)
        var report = steel_compile_report()
        requireOK(steel_sim_compile(compiledSim, &opts, &report))
        XCTAssertEqual(report.struct_size, UInt32(MemoryLayout<steel_compile_report>.size))
        XCTAssertEqual(report.backend, steel_backend(STEEL_BACKEND_METAL))
        XCTAssertEqual(report.strategy, steel_compile_strategy(STEEL_COMPILE_STRATEGY_FULL_STEP))
        XCTAssertEqual(report.injected, 1)
        XCTAssertEqual(report.verification_passed, 1)
        XCTAssertEqual(report.dofs_per_world, 3)
        XCTAssertEqual(report.world_count, 16)

        // Apply distinct per-world torques.
        for sim in [compiledSim!, refSim!] {
            var tauBuf = steel_buffer()
            requireOK(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_TORQUE), &tauBuf))
            let ptr = tauBuf.data!.assumingMemoryBound(to: Float.self)
            for w in 0..<16 {
                ptr[w * 3 + 0] = Float(w) * 0.1 - 0.5
                ptr[w * 3 + 1] = -Float(w % 4) * 0.15
                ptr[w * 3 + 2] = 0.25
            }
        }

        for _ in 0..<10 {
            requireOK(steel_sim_step(compiledSim, 2))
            requireOK(steel_sim_step(refSim, 2))
        }

        var usedCompiled: Int32 = 0
        var usedRef: Int32 = 1
        requireOK(steel_sim_last_step_used_compiled(compiledSim, &usedCompiled))
        requireOK(steel_sim_last_step_used_compiled(refSim, &usedRef))
        XCTAssertEqual(usedCompiled, 1)
        XCTAssertEqual(usedRef, 0)

        XCTAssertLessThan(maxAbsDiff(readFloats(compiledSim!, STEEL_BUFFER_JOINT_Q),
                                     readFloats(refSim!, STEEL_BUFFER_JOINT_Q)), 1e-3)
        XCTAssertLessThan(maxAbsDiff(readFloats(compiledSim!, STEEL_BUFFER_JOINT_QD),
                                     readFloats(refSim!, STEEL_BUFFER_JOINT_QD)), 5e-3)
        XCTAssertLessThan(maxAbsDiff(readFloats(compiledSim!, STEEL_BUFFER_BODY_POSITION),
                                     readFloats(refSim!, STEEL_BUFFER_BODY_POSITION)), 1e-3)
        XCTAssertLessThan(maxQuatDiff(readFloats(compiledSim!, STEEL_BUFFER_BODY_ROTATION),
                                      readFloats(refSim!, STEEL_BUFFER_BODY_ROTATION)), 1e-3)

        // Clearing compiled hooks reverts to the general solver cleanly.
        requireOK(steel_sim_clear_compiled(compiledSim))
        requireOK(steel_sim_step(compiledSim, 2))
        requireOK(steel_sim_last_step_used_compiled(compiledSim, &usedCompiled))
        XCTAssertEqual(usedCompiled, 0)
    }

    func testMetalCompileDynamicsStageWithGroundContact() {
        let model = makePendulumModel(links: 2, withGroundContact: true)
        defer { steel_model_destroy(model) }

        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        desc.worlds = 16
        desc.dt = 1.0 / 240.0
        desc.iterations = 10
        desc.backend = steel_backend(STEEL_BACKEND_METAL)

        var compiledSim: OpaquePointer?
        var refSim: OpaquePointer?
        requireOK(steel_sim_create(model, &desc, &compiledSim))
        requireOK(steel_sim_create(model, &desc, &refSim))
        defer {
            steel_sim_destroy(compiledSim)
            steel_sim_destroy(refSim)
        }

        // Passing NULL options uses steel_compile_options_init defaults.
        var report = steel_compile_report()
        requireOK(steel_sim_compile(compiledSim, nil, &report))
        XCTAssertEqual(report.strategy, steel_compile_strategy(STEEL_COMPILE_STRATEGY_DYNAMICS_STAGE))
        XCTAssertEqual(report.injected, 1)
        XCTAssertEqual(report.verification_passed, 1)

        for _ in 0..<20 {
            requireOK(steel_sim_step(compiledSim, 1))
            requireOK(steel_sim_step(refSim, 1))
        }

        var used: Int32 = 0
        requireOK(steel_sim_last_step_used_compiled(compiledSim, &used))
        XCTAssertEqual(used, 1)

        XCTAssertLessThan(maxAbsDiff(readFloats(compiledSim!, STEEL_BUFFER_JOINT_Q),
                                     readFloats(refSim!, STEEL_BUFFER_JOINT_Q)), 2e-3)
        XCTAssertLessThan(maxAbsDiff(readFloats(compiledSim!, STEEL_BUFFER_BODY_POSITION),
                                     readFloats(refSim!, STEEL_BUFFER_BODY_POSITION)), 2e-3)
    }

    func testMetalLiveEditAndSetIterationsInvalidation() {
        let model = makePendulumModel(links: 3, withGroundContact: false)
        defer { steel_model_destroy(model) }

        var desc = steel_sim_desc()
        steel_sim_desc_init(&desc)
        desc.worlds = 16
        desc.dt = 1.0 / 240.0
        desc.iterations = 10
        desc.backend = steel_backend(STEEL_BACKEND_METAL)

        var compiledSim: OpaquePointer?
        var refSim: OpaquePointer?
        requireOK(steel_sim_create(model, &desc, &compiledSim))
        requireOK(steel_sim_create(model, &desc, &refSim))
        defer {
            steel_sim_destroy(compiledSim)
            steel_sim_destroy(refSim)
        }

        var report = steel_compile_report()
        requireOK(steel_sim_compile(compiledSim, nil, &report))
        XCTAssertEqual(report.injected, 1)

        requireOK(steel_sim_step(compiledSim, 2))
        requireOK(steel_sim_step(refSim, 2))
        var used: Int32 = 0
        requireOK(steel_sim_last_step_used_compiled(compiledSim, &used))
        XCTAssertEqual(used, 1)

        // Mass property live edit invalidates the compiled hook and falls back cleanly.
        var newMass: Float = 2.5
        requireOK(steel_sim_set_body_mass_properties(compiledSim, -1, 1, &newMass, nil, nil))
        requireOK(steel_sim_set_body_mass_properties(refSim, -1, 1, &newMass, nil, nil))

        requireOK(steel_sim_step(compiledSim, 2))
        requireOK(steel_sim_step(refSim, 2))
        requireOK(steel_sim_last_step_used_compiled(compiledSim, &used))
        XCTAssertEqual(used, 0)
        XCTAssertLessThan(maxAbsDiff(readFloats(compiledSim!, STEEL_BUFFER_JOINT_Q),
                                     readFloats(refSim!, STEEL_BUFFER_JOINT_Q)), 1e-3)

        // Recompiling re-specializes for the edited mass.
        requireOK(steel_sim_compile(compiledSim, nil, &report))
        XCTAssertEqual(report.injected, 1)
        requireOK(steel_sim_step(compiledSim, 2))
        requireOK(steel_sim_step(refSim, 2))
        requireOK(steel_sim_last_step_used_compiled(compiledSim, &used))
        XCTAssertEqual(used, 1)
        XCTAssertLessThan(maxAbsDiff(readFloats(compiledSim!, STEEL_BUFFER_JOINT_Q),
                                     readFloats(refSim!, STEEL_BUFFER_JOINT_Q)), 1e-3)

        // set_iterations invalidates the compiled hook too.
        requireOK(steel_sim_set_iterations(compiledSim, 6))
        requireOK(steel_sim_set_iterations(refSim, 6))
        requireOK(steel_sim_step(compiledSim, 2))
        requireOK(steel_sim_step(refSim, 2))
        requireOK(steel_sim_last_step_used_compiled(compiledSim, &used))
        XCTAssertEqual(used, 0)

        // Recompile after iteration edit.
        requireOK(steel_sim_compile(compiledSim, nil, &report))
        XCTAssertEqual(report.injected, 1)
        requireOK(steel_sim_step(compiledSim, 2))
        requireOK(steel_sim_last_step_used_compiled(compiledSim, &used))
        XCTAssertEqual(used, 1)
    }

    func testCPUBackendParityAndBakedCompilation() {
        let model = makePendulumModel(links: 3, withGroundContact: false)
        defer { steel_model_destroy(model) }

        var cpuDesc = steel_sim_desc()
        steel_sim_desc_init(&cpuDesc)
        cpuDesc.worlds = 8
        cpuDesc.dt = 1.0 / 240.0
        cpuDesc.iterations = 8
        cpuDesc.backend = steel_backend(STEEL_BACKEND_CPU)

        var metalDesc = cpuDesc
        metalDesc.backend = steel_backend(STEEL_BACKEND_METAL)

        var cpuSim: OpaquePointer?
        var cpuRef: OpaquePointer?
        var metalSim: OpaquePointer?
        requireOK(steel_sim_create(model, &cpuDesc, &cpuSim))
        requireOK(steel_sim_create(model, &cpuDesc, &cpuRef))
        requireOK(steel_sim_create(model, &metalDesc, &metalSim))
        defer {
            steel_sim_destroy(cpuSim)
            steel_sim_destroy(cpuRef)
            steel_sim_destroy(metalSim)
        }

        var backend: steel_backend = -1
        requireOK(steel_sim_get_backend(cpuSim, &backend))
        XCTAssertEqual(backend, steel_backend(STEEL_BACKEND_CPU))

        // Parity between uncompiled CPU and Metal.
        for _ in 0..<10 {
            requireOK(steel_sim_step(cpuRef, 2))
            requireOK(steel_sim_step(metalSim, 2))
        }
        XCTAssertLessThan(maxAbsDiff(readFloats(cpuRef!, STEEL_BUFFER_JOINT_Q),
                                     readFloats(metalSim!, STEEL_BUFFER_JOINT_Q)), 1e-3)
        XCTAssertLessThan(maxAbsDiff(readFloats(cpuRef!, STEEL_BUFFER_BODY_POSITION),
                                     readFloats(metalSim!, STEEL_BUFFER_BODY_POSITION)), 1e-3)
        XCTAssertLessThan(maxQuatDiff(readFloats(cpuRef!, STEEL_BUFFER_BODY_ROTATION),
                                      readFloats(metalSim!, STEEL_BUFFER_BODY_ROTATION)), 1e-3)

        // Compile CPU baked hooks and verify parity against uncompiled CPU.
        var report = steel_compile_report()
        requireOK(steel_sim_compile(cpuSim, nil, &report))
        XCTAssertEqual(report.backend, steel_backend(STEEL_BACKEND_CPU))
        XCTAssertEqual(report.strategy, steel_compile_strategy(STEEL_COMPILE_STRATEGY_CPU_BAKED))
        XCTAssertEqual(report.cache_tier, steel_compile_cache_tier(STEEL_COMPILE_CACHE_NONE))
        XCTAssertEqual(report.injected, 1)
        XCTAssertEqual(report.verification_passed, 1)

        for _ in 0..<10 {
            requireOK(steel_sim_step(cpuSim, 2))
        }
        var used: Int32 = 0
        requireOK(steel_sim_last_step_used_compiled(cpuSim, &used))
        XCTAssertEqual(used, 1)
        XCTAssertLessThan(maxAbsDiff(readFloats(cpuSim!, STEEL_BUFFER_JOINT_Q),
                                     readFloats(cpuRef!, STEEL_BUFFER_JOINT_Q)), 1e-3)

        // Snapshot, step, restore, and verify replay on CPU.
        var snap: OpaquePointer?
        requireOK(steel_sim_snapshot(cpuSim, nil, 0, &snap))
        defer { steel_snapshot_destroy(snap) }
        XCTAssertEqual(steel_snapshot_world_count(snap), 8)
        let savedQ = readFloats(cpuSim!, STEEL_BUFFER_JOINT_Q)
        requireOK(steel_sim_step(cpuSim, 4))
        XCTAssertGreaterThan(maxAbsDiff(readFloats(cpuSim!, STEEL_BUFFER_JOINT_Q), savedQ), 1e-4)
        requireOK(steel_sim_restore(cpuSim, snap, nil, 0))
        XCTAssertEqual(maxAbsDiff(readFloats(cpuSim!, STEEL_BUFFER_JOINT_Q), savedQ), 0)

        // Clear compiled hooks on CPU.
        requireOK(steel_sim_clear_compiled(cpuSim))
        requireOK(steel_sim_step(cpuSim, 1))
        requireOK(steel_sim_last_step_used_compiled(cpuSim, &used))
        XCTAssertEqual(used, 0)
    }

    private func makeFreeSphereModel(
        radius: Float = 0.1,
        z: Float = 0.1,
        gravityZ: Float = -9.81,
        withGround: Bool = true
    ) -> OpaquePointer {
        var model: OpaquePointer?
        requireOK(steel_model_create(&model))
        let handle = model!
        let grav: [Float] = [0, 0, gravityZ]
        requireOK(steel_model_set_gravity(handle, grav))
        if withGround {
            var ground = steel_ground_desc()
            steel_ground_desc_init(&ground)
            ground.enabled = 1
            ground.friction = 0.6
            requireOK(steel_model_set_ground(handle, &ground))
        }
        requireOK(steel_model_begin_articulation(handle))
        var link = steel_link_desc()
        steel_link_desc_init(&link)
        link.joint_type = steel_joint_type(STEEL_JOINT_FREE)
        link.parent = -1
        link.parent_anchor.position = (0, 0, z)
        link.mass = 1.0
        link.inertia = (0.01, 0.02, 0.03)
        link.angular_damping = 0.0
        link.shape_type = steel_shape_type(STEEL_SHAPE_SPHERE)
        link.shape_size = (radius, 0, 0)
        link.friction = 0.6
        var idx: Int32 = -1
        requireOK(steel_model_add_link(handle, &link, &idx))
        return handle
    }

    func testCPUSetBodyMassPropertiesOffDiagonalInertiaMatchesMetal() {
        let model = makeFreeSphereModel(radius: 0.1, z: 1.0, gravityZ: 0.0, withGround: false)
        defer { steel_model_destroy(model) }

        var cpuDesc = steel_sim_desc()
        steel_sim_desc_init(&cpuDesc)
        cpuDesc.worlds = 2
        cpuDesc.dt = 0.005
        cpuDesc.iterations = 8
        cpuDesc.backend = steel_backend(STEEL_BACKEND_CPU)

        var metalDesc = cpuDesc
        metalDesc.backend = steel_backend(STEEL_BACKEND_METAL)

        var cpuSim: OpaquePointer?
        var metalSim: OpaquePointer?
        requireOK(steel_sim_create(model, &cpuDesc, &cpuSim))
        requireOK(steel_sim_create(model, &metalDesc, &metalSim))
        defer {
            steel_sim_destroy(cpuSim)
            steel_sim_destroy(metalSim)
        }

        // Apply a non-diagonal symmetric positive-definite 3x3 inertia tensor + COM offset.
        var mass: Float = 2.0
        let com: [Float] = [0.125, -0.25, 0.0625]
        let inertia: [Float] = [
            0.5, 0.0625, -0.03125,
            0.0625, 0.375, 0.015625,
            -0.03125, 0.015625, 0.25,
        ]
        requireOK(steel_sim_set_body_mass_properties(cpuSim, -1, 0, &mass, com, inertia))
        requireOK(steel_sim_set_body_mass_properties(metalSim, -1, 0, &mass, com, inertia))

        // Set identical initial tumbling velocities across both worlds.
        let q: [Float] = [0, 0, 1, 0, 0, 0, 1,  0, 0, 1, 0, 0, 0, 1]
        let qd: [Float] = [0.5, -0.25, 0.125, 1.5, -2.0, 3.0,  -0.2, 0.4, 0.1, -1.0, 2.5, -1.5]
        q.withUnsafeBufferPointer { pq in
            qd.withUnsafeBufferPointer { pqd in
                requireOK(steel_sim_set_state(cpuSim, pq.baseAddress, UInt64(q.count), pqd.baseAddress, UInt64(qd.count)))
                requireOK(steel_sim_set_state(metalSim, pq.baseAddress, UInt64(q.count), pqd.baseAddress, UInt64(qd.count)))
            }
        }

        for _ in 0..<40 {
            requireOK(steel_sim_step(cpuSim, 1))
            requireOK(steel_sim_step(metalSim, 1))
        }

        XCTAssertLessThan(maxAbsDiff(readFloats(cpuSim!, STEEL_BUFFER_JOINT_Q),
                                     readFloats(metalSim!, STEEL_BUFFER_JOINT_Q)), 1e-3)
        XCTAssertLessThan(maxAbsDiff(readFloats(cpuSim!, STEEL_BUFFER_JOINT_QD),
                                     readFloats(metalSim!, STEEL_BUFFER_JOINT_QD)), 2e-3)
        XCTAssertLessThan(maxAbsDiff(readFloats(cpuSim!, STEEL_BUFFER_BODY_POSITION),
                                     readFloats(metalSim!, STEEL_BUFFER_BODY_POSITION)), 1e-3)
        // Verifies C++ authored_body_rotation is NOT double-applied in CPU.publish().
        XCTAssertLessThan(maxQuatDiff(readFloats(cpuSim!, STEEL_BUFFER_BODY_ROTATION),
                                      readFloats(metalSim!, STEEL_BUFFER_BODY_ROTATION)), 1e-3)
    }

    func testCPUFailurePolicyIsolateAndAutoResetSurviveNaNAndRowOverflow() {
        // 1) Non-finite torque input under ISOLATE and AUTO_RESET.
        let model = makeFreeSphereModel(radius: 0.1, z: 0.5, gravityZ: -9.81, withGround: true)
        defer { steel_model_destroy(model) }

        for policy in [STEEL_FAILURE_ISOLATE, STEEL_FAILURE_AUTO_RESET] {
            var desc = steel_sim_desc()
            steel_sim_desc_init(&desc)
            desc.worlds = 3
            desc.dt = 1.0 / 240.0
            desc.iterations = 8
            desc.backend = steel_backend(STEEL_BACKEND_CPU)
            desc.failure_policy = steel_failure_policy(policy)

            var refDesc = desc
            refDesc.failure_policy = steel_failure_policy(STEEL_FAILURE_STRICT)

            var sim: OpaquePointer?
            var ref: OpaquePointer?
            requireOK(steel_sim_create(model, &desc, &sim))
            requireOK(steel_sim_create(model, &refDesc, &ref))
            defer {
                steel_sim_destroy(sim)
                steel_sim_destroy(ref)
            }

            // Inject NaN into world 1 torque.
            var tauBuf = steel_buffer()
            requireOK(steel_sim_get_buffer(sim, steel_buffer_id(STEEL_BUFFER_JOINT_TORQUE), &tauBuf))
            let tauPtr = tauBuf.data!.assumingMemoryBound(to: Float.self)
            tauPtr[1 * 6 + 2] = Float.nan

            requireOK(steel_sim_step(sim, 2))
            requireOK(steel_sim_step(ref, 2))

            var status = [UInt8](repeating: 0, count: 3)
            requireOK(steel_sim_get_world_status(sim, &status, 3))
            XCTAssertEqual(status[0], 0)
            XCTAssertEqual(status[2], 0)
            XCTAssertNotEqual(status[1] & UInt8(STEEL_WORLD_LAST_NON_FINITE), 0)

            let qSim = readFloats(sim!, STEEL_BUFFER_JOINT_Q)
            let qRef = readFloats(ref!, STEEL_BUFFER_JOINT_Q)
            // Healthy worlds 0 and 2 must match reference exactly.
            XCTAssertLessThan(maxAbsDiff(Array(qSim[0..<7]), Array(qRef[0..<7])), 1e-6)
            XCTAssertLessThan(maxAbsDiff(Array(qSim[14..<21]), Array(qRef[14..<21])), 1e-6)

            // Clear torque to 0 and keep stepping.
            tauPtr[1 * 6 + 2] = 0.0
            if policy == STEEL_FAILURE_ISOLATE {
                XCTAssertNotEqual(status[1] & UInt8(STEEL_WORLD_FAILED), 0)
                XCTAssertTrue(qSim[7..<14].contains { $0.isNaN })
                // Must keep stepping healthy worlds without throwing on isolated NaN world!
                requireOK(steel_sim_step(sim, 5))
                requireOK(steel_sim_step(ref, 5))
                let qSim2 = readFloats(sim!, STEEL_BUFFER_JOINT_Q)
                let qRef2 = readFloats(ref!, STEEL_BUFFER_JOINT_Q)
                XCTAssertLessThan(maxAbsDiff(Array(qSim2[0..<7]), Array(qRef2[0..<7])), 1e-6)
                XCTAssertLessThan(maxAbsDiff(Array(qSim2[14..<21]), Array(qRef2[14..<21])), 1e-6)

                // Reset isolated world 1 -> recovers cleanly.
                let mask: [UInt8] = [0, 1, 0]
                requireOK(steel_sim_reset(sim, mask, 3))
                requireOK(steel_sim_get_world_status(sim, &status, 3))
                XCTAssertEqual(status[1], 0)
                XCTAssertTrue(readFloats(sim!, STEEL_BUFFER_JOINT_Q).allSatisfy(\.isFinite))
            } else {
                XCTAssertEqual(status[1] & UInt8(STEEL_WORLD_FAILED), 0)
                XCTAssertTrue(qSim.allSatisfy(\.isFinite))
                requireOK(steel_sim_step(sim, 5))
                XCTAssertTrue(readFloats(sim!, STEEL_BUFFER_JOINT_Q).allSatisfy(\.isFinite))
            }
        }

        // 2) Row capacity overflow under ISOLATE: offending world overflows (3 rows > 1),
        //    healthy world high in the air must actually integrate under gravity instead of freezing.
        let overflowModel = makeFreeSphereModel(radius: 0.1, z: 0.05, gravityZ: -9.81, withGround: true)
        defer { steel_model_destroy(overflowModel) }

        var ovDesc = steel_sim_desc()
        steel_sim_desc_init(&ovDesc)
        ovDesc.worlds = 2
        ovDesc.dt = 1.0 / 240.0
        ovDesc.iterations = 8
        ovDesc.max_rows_per_world = 1
        ovDesc.backend = steel_backend(STEEL_BACKEND_CPU)
        ovDesc.failure_policy = steel_failure_policy(STEEL_FAILURE_ISOLATE)

        var ovSim: OpaquePointer?
        requireOK(steel_sim_create(overflowModel, &ovDesc, &ovSim))
        defer { steel_sim_destroy(ovSim) }

        // World 0 starts high (z = 5.0, no contact -> 0 rows); world 1 penetrates ground (z = 0.05 -> 3 rows > 1).
        let initQ: [Float] = [0, 0, 5.0, 0, 0, 0, 1,  0, 0, 0.05, 0, 0, 0, 1]
        let initQd = [Float](repeating: 0, count: 12)
        initQ.withUnsafeBufferPointer { pq in
            initQd.withUnsafeBufferPointer { pqd in
                requireOK(steel_sim_set_state(ovSim, pq.baseAddress, UInt64(initQ.count), pqd.baseAddress, UInt64(initQd.count)))
            }
        }

        requireOK(steel_sim_step(ovSim, 10))
        var ovStatus = [UInt8](repeating: 0, count: 2)
        requireOK(steel_sim_get_world_status(ovSim, &ovStatus, 2))
        XCTAssertEqual(ovStatus[0], 0)
        XCTAssertNotEqual(ovStatus[1] & UInt8(STEEL_WORLD_FAILED), 0)
        XCTAssertNotEqual(ovStatus[1] & UInt8(STEEL_WORLD_LAST_CAPACITY), 0)

        let qAfter = readFloats(ovSim!, STEEL_BUFFER_JOINT_Q)
        // World 0 must have fallen under gravity (z < 5.0 - 0.005).
        XCTAssertLessThan(qAfter[2], 4.995, "Healthy world 0 must integrate even when world 1 overflows rows")
        // Continuing to step advances world 0 further.
        let zMid = qAfter[2]
        requireOK(steel_sim_step(ovSim, 10))
        let qAfter2 = readFloats(ovSim!, STEEL_BUFFER_JOINT_Q)
        XCTAssertLessThan(qAfter2[2], zMid - 0.01)
    }
}
