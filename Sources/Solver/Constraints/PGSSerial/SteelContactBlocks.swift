// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import os
import simd
import Scene

/// Material anchors belong to the differentiated contact model. Their origin
/// is a specific input state and witness, even when a tape is reused.
package struct SteelContactAnchorKey: Hashable {
    let world, a, b, feature: Int32
}
package struct SteelContactAnchor {
    let localA, localB, normal: SIMD3<Float>
    let generation: UInt64
    let ordinal: Int
}
public final class SteelContactAnchorHistory {
    var contacts: [SteelContactAnchorKey: SteelContactAnchor] = [:]
    public init() {}
    var generation: UInt64 = 0
    var expectedStep: UInt64?
    var deviceAnchors: SteelDeviceContactAnchors?
    private var reportedDamping = false

    func reportDamping() {
        guard !reportedDamping else { return }
        reportedDamping = true
        Logger(subsystem: "Steel", category: "ContactAdjoint").warning(
            "Steel used a damped contact adjoint. Read the tape diagnostics for the affected worlds.")
    }
    package func expectNext(_ step: UInt64) { expectedStep = step }

    /// Invalidate all worlds, or only those explicitly selected by the mask.
    public func invalidate(_ mask: [Bool]? = nil) {
        generation += 1
        deviceAnchors?.invalidate(mask)
        guard let mask else {
            contacts.removeAll()
            expectedStep = nil
            return
        }
        contacts = contacts.filter {
            let world = Int($0.key.world)
            return !mask.indices.contains(world) || !mask[world]
        }
    }
}

/// Body-local material point pairs retained by the device recording path.
struct SteelDeviceContactAnchor {
    var localA, localB, normal: SIMD4<Float>
    var key: SIMD4<Int32>
    var generation: UInt64
    var ordinal: Int32
    var retained: UInt32
}

final class SteelDeviceContactAnchors {
    let buffer: MTLBuffer
    let points, worlds: Int

    init(device: MTLDevice, points: Int, worlds: Int) throws {
        self.points = points
        self.worlds = worlds
        guard let buffer = device.makeBuffer(
            length: points * worlds * MemoryLayout<SteelDeviceContactAnchor>.stride,
            options: .storageModeShared)
        else { throw SteelMetalRunError.commandBufferUnavailable }
        self.buffer = buffer
        invalidate(nil)
    }

    func invalidate(_ mask: [Bool]?) {
        let stride = points * MemoryLayout<SteelDeviceContactAnchor>.stride
        if let mask {
            for w in 0..<min(mask.count, worlds) where mask[w] {
                memset(buffer.contents() + w * stride, 0, stride)
            }
        } else {
            memset(buffer.contents(), 0, worlds * stride)
        }
    }
}

/// Per-collider world-local body and sphere radius. Uploaded once per detector.
package final class SteelDeviceContactGeometry {
    let shapes: MTLBuffer
    let count: Int

    package init(device: MTLDevice, bodies: [Int32], leaves: [SteelContactPatchLeaf]) throws {
        count = bodies.count
        var values = bodies.enumerated().map { i, body in
            let radius = leaves.indices.contains(i) && leaves[i].isSphere ? leaves[i].radius : 0
            return SIMD2(UInt32(bitPattern: body), radius.bitPattern)
        }
        if values.isEmpty { values.append(.zero) }
        guard let shapes = values.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
        }) else { throw SteelMetalRunError.commandBufferUnavailable }
        self.shapes = shapes
    }
}

struct SteelBlockSite {
    var key = SIMD4<Int32>.zero, ids = SIMD4<Int32>.zero
    var a = SIMD4<Float>.zero, b = SIMD4<Float>.zero, normal = SIMD4<Float>.zero
    var radii = SIMD4<Float>.zero
    var anchorA = SIMD4<Float>.zero, anchorB = SIMD4<Float>.zero, offset = SIMD4<Float>.zero,
        warm = SIMD4<Float>.zero, settings = SIMD4<Float>(1, 0, 0, 0)
}
struct SteelBlockLayout {
    var points, slots: UInt32
    var beta, dt: Float
    var sharedNormal, sharedTangent: UInt32
}

// Matches ContactBatchEntry in ContactBlocks.metal. Every address refers to one immutable substep tape.
struct SteelContactBatchEntry {
    let basis, sites, bias, scratch, errors, anchors, active, rigid: UInt64
    let layout: SteelBlockLayout
    let rigidRotations: UInt32
}

struct SteelContactBlockKernels {
    let incidentLanes: Int
    let witnesses, incident, responses, solve, anchorStatus: MTLComputePipelineState
    let historyKernel, modeKernel, velocityColumns: MTLComputePipelineState
    let headers, batchSolve, batchAnchors: MTLComputePipelineState
    let packSites, retainAnchors: MTLComputePipelineState
    let overlay: MTLComputePipelineState?

    init(solver: SteelMetalSolver, library: MTLLibrary) throws {
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try SteelShaderResources.backwardPipeline(name, in: library)
        }
        overlay =
            solver.supportsFreeAngularMaterials || solver.articulatedTorsionK != nil
            ? try pipeline("block_extended_rows") : nil
        historyKernel = try pipeline("block_anchor_response")
        modeKernel = try pipeline("block_support_modes")
        velocityColumns = try pipeline("block_velocity_columns")
        anchorStatus = try pipeline("block_anchor_status")
        witnesses = try pipeline("block_witnesses")
        let n = solver.model.dofCount / solver.model.worldCount
        let grouped = (8...64).contains(n) ? try pipeline("block_incident_group") : nil
        if let grouped, grouped.threadExecutionWidth == 32 {
            incident = grouped
            incidentLanes = 32
        } else {
            incident = try pipeline("block_incident")
            incidentLanes = 1
        }
        responses = try pipeline("block_responses")
        solve = try pipeline("block_coulomb")
        headers = try pipeline("block_headers")
        packSites = try pipeline("block_pack_sites")
        retainAnchors = try pipeline("block_retain_anchors")
        batchSolve = try pipeline("block_batch_solve")
        batchAnchors = try pipeline("block_batch_anchors")
        guard packSites.threadExecutionWidth == 32, solve.threadExecutionWidth == 32, batchSolve.threadExecutionWidth == 32 else {
            throw SteelConfigurationError.unsupported("the contact adjoint requires 32-lane Metal SIMD groups")
        }
    }
}

final class SteelContactBlocks {
    struct DeviceTape {
        let fresh, lineage, invalid: MTLBuffer
        let anchors: SteelDeviceContactAnchors
    }
    let deviceTape: DeviceTape?
    let kernels: SteelContactBlockKernels
    let sites, basis, geometry, birth, incidentVelocity, bias, errors, status, anchorResponse: MTLBuffer
    var scratch: MTLBuffer?
    private let scratchBytes: Int
    var generation: UInt64

    /// Per-tape output buffers are borrowed until the next recording. The
    /// nonlinear solve's temporary memory is still released at batch completion.
    func prepareNextDeviceRecording(generation: UInt64) throws {
        if scratch == nil {
            guard let buffer = sites.device.makeBuffer(length: scratchBytes, options: .storageModeShared)
            else { throw SteelConfigurationError.unsupported("conditional contact workspace exceeds device capacity") }
            scratch = buffer
        }
        self.generation = generation
    }

    let keys: [SteelContactAnchorKey?]
    var lineage: [SteelContactAnchor?]
    let current: [SteelContactAnchor?]
    let layout: SteelBlockLayout
    init(
        solver: SteelMetalSolver, library: MTLLibrary, sites values: [SteelBlockSite] = [],
        keys: [SteelContactAnchorKey?] = [], current: [SteelContactAnchor?] = [],
        lineage: [SteelContactAnchor?] = [], generation: UInt64, points: Int, dt: Float,
        deviceAnchors: SteelDeviceContactAnchors? = nil
    ) throws {
        let w = solver.model.worldCount, n = solver.model.dofCount / w, k = 3 * points
        self.keys = keys
        self.current = current
        self.lineage = lineage
        self.generation = generation
        if let cached = solver.blockKernels {
            kernels = cached
        } else {
            kernels = try SteelContactBlockKernels(solver: solver, library: library)
            solver.blockKernels = kernels
        }
        let extended = kernels.overlay != nil
        let capacity = extended ? max(k, solver.maxRows) : k
        layout = SteelBlockLayout(
            points: UInt32(points), slots: UInt32(capacity), beta: solver.options.beta, dt: dt,
            sharedNormal: solver.options.contactSharedAnchor ? 1 : 0,
            sharedTangent: solver.options.contactSharedAnchor || solver.options.contactFrictionSharedAnchor ? 1 : 0)
        func allocate(_ count: Int, _ stride: Int) throws -> MTLBuffer {
            guard count <= Int(UInt32.max), count <= solver.device.maxBufferLength / stride,
                let buffer = solver.device.makeBuffer(length: max(16, count * stride), options: .storageModeShared)
            else { throw SteelConfigurationError.unsupported("conditional contact workspace exceeds device capacity") }
            return buffer
        }
        anchorResponse = try allocate(w * points * 12 * n, 4)
        basis = try allocate(w * (1 + capacity * (n + 1)), 8)
        geometry = try allocate(w * capacity * n, 4)
        sites = try allocate(w * points, MemoryLayout<SteelBlockSite>.stride)
        birth = try allocate(w * points * 6 * n, 4)
        incidentVelocity = try allocate(w * n, 4)
        bias = try allocate(w * k, 4)
        let workspace = try allocate(k > 32 ? w * (2 * k * k + 10 * k) : 1, 4)
        scratch = workspace
        scratchBytes = workspace.length
        errors = try allocate(w, 4)
        status = try allocate(w * points, 4)
        if let deviceAnchors {
            let stride = MemoryLayout<SteelDeviceContactAnchor>.stride
            deviceTape = try DeviceTape(
                fresh: allocate(w * points, stride), lineage: allocate(w * points, stride),
                invalid: allocate(w, 4), anchors: deviceAnchors)
        } else {
            deviceTape = nil
        }
        values.withUnsafeBytes { if let base = $0.baseAddress { memcpy(sites.contents(), base, $0.count) } }
    }
}
