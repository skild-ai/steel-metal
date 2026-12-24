// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import simd

/// Device-side bridge between `SteelColoredSimulation`'s public world-major buffers
/// (`JOINT_Q`, `JOINT_QD`, `TARGET_POS`, `TARGET_VEL`, `JOINT_TORQUE`, `BODY_WRENCH`,
/// `BODY_POSITION`, `BODY_ROTATION`) and `ColoredSolver`'s internal packed buffers.
/// Encodes directly into the active `MTLCommandBuffer` so `steel_sim_step_encoded`
/// runs all substeps and callbacks without host synchronization.
final class ColoredStateBridge {
    private struct FreeRootInfo {
        var coordinate: UInt32
        var dof: UInt32
        var body: UInt32
        var floating: UInt32
        var packedDof: Int32
        var pad0: Int32 = 0
        var pad1: Int32 = 0
        var pad2: Int32 = 0
        var parentPos: SIMD4<Float>
        var parentRot: SIMD4<Float>
        var childPos: SIMD4<Float>
        var childRot: SIMD4<Float>
    }

    private struct ClosureEntry {
        var index: UInt32
        var value: Float
    }

    private struct ControlParams {
        var worlds: UInt32
        var dofs: UInt32
        var bodies: UInt32
        var artStrideFloats: UInt32
        var firstTargetPos: UInt32
        var firstTargetVel: UInt32
        var firstJointForce: UInt32
        var firstBodyForce: UInt32
        var readsBodyWrenches: UInt32
        var clearBodyWrenches: UInt32
    }

    private struct PublishParams {
        var worlds: UInt32
        var coords: UInt32
        var dofs: UInt32
        var bodies: UInt32
        var posesPerWorld: UInt32
        var freeRootCount: UInt32
        var closureCoordCount: UInt32
        var closureRateCount: UInt32
        var artStrideFloats: UInt32
        var poseStrideFloat4s: UInt32
        var twistStrideFloat4s: UInt32
        var sceneFloatStrideFloat4s: UInt32
        var bodyTable: UInt32
        var firstQ: UInt32
        var firstQd: UInt32
    }

    private let uploadPipeline: MTLComputePipelineState
    private let publishPipeline: MTLComputePipelineState
    private let dofMap: MTLBuffer
    private let publishCoordMap: MTLBuffer
    private let publishDofMap: MTLBuffer
    private let bodyFreeRoot: MTLBuffer
    private let freeRoots: MTLBuffer
    private let closureCoords: MTLBuffer
    private let closureRates: MTLBuffer
    private let freeRootCount: Int
    private let closureCoordCount: Int
    private let closureRateCount: Int

    init(solver: ColoredSolver) throws {
        let device = solver.device
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.metalSource, options: nil)
        } catch {
            throw ColoredSolverError.device("failed to compile colored bridge kernels: \(error)")
        }
        guard let uploadFn = library.makeFunction(name: "colored_upload_controls"),
              let publishFn = library.makeFunction(name: "colored_publish_state")
        else {
            throw ColoredSolverError.device("missing colored bridge kernel function")
        }
        do {
            uploadPipeline = try device.makeComputePipelineState(function: uploadFn)
            publishPipeline = try device.makeComputePipelineState(function: publishFn)
        } catch {
            throw ColoredSolverError.device("failed to build colored bridge pipeline: \(error)")
        }

        func makeTable<T>(_ values: [T], label: String) throws -> MTLBuffer {
            let count = max(values.count, 1)
            let length = count * MemoryLayout<T>.stride
            guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
                throw ColoredSolverError.device("cannot allocate \(label)")
            }
            buffer.label = label
            memset(buffer.contents(), 0, length)
            values.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress, !values.isEmpty {
                    buffer.contents().copyMemory(from: base, byteCount: bytes.count)
                }
            }
            return buffer
        }

        let layout = solver.scene.jointLayout
        let dofs = layout.dof.map(Int32.init)
        var pubCoords = layout.coordinate.map(Int32.init)
        var pubDofs = dofs
        for index in layout.closureCoordinates.keys where pubCoords.indices.contains(index) {
            pubCoords[index] = -1
        }
        for index in layout.closureRates.keys where pubDofs.indices.contains(index) {
            pubDofs[index] = -1
        }

        var bodyToFreeRoot = [Int32](repeating: -1, count: max(solver.bodiesPerWorld, 1))
        var rootInfos: [FreeRootInfo] = []
        rootInfos.reserveCapacity(layout.freeRoots.count)
        for (idx, root) in layout.freeRoots.enumerated() {
            let packedDof: Int32 = root.floating && layout.dof.indices.contains(root.dof)
                ? Int32(layout.dof[root.dof]) : -1
            if root.floating {
                for k in 0..<6 where pubDofs.indices.contains(root.dof + k) {
                    pubDofs[root.dof + k] = -1
                }
            } else if root.body >= 0 && root.body < bodyToFreeRoot.count {
                bodyToFreeRoot[root.body] = Int32(idx)
            }
            rootInfos.append(FreeRootInfo(
                coordinate: UInt32(root.coordinate),
                dof: UInt32(root.dof),
                body: UInt32(root.body),
                floating: root.floating ? 1 : 0,
                packedDof: packedDof,
                parentPos: SIMD4<Float>(SIMD3<Float>(root.parentFrame.position), 0),
                parentRot: SIMD4<Float>(root.parentFrame.rotation),
                childPos: SIMD4<Float>(SIMD3<Float>(root.childFrame.position), 0),
                childRot: SIMD4<Float>(root.childFrame.rotation)))
        }

        let closureCoordEntries = layout.closureCoordinates.keys.sorted().map {
            ClosureEntry(index: UInt32($0), value: layout.closureCoordinates[$0]!)
        }
        let closureRateEntries = layout.closureRates.keys.sorted().map {
            ClosureEntry(index: UInt32($0), value: layout.closureRates[$0]!)
        }

        freeRootCount = rootInfos.count
        closureCoordCount = closureCoordEntries.count
        closureRateCount = closureRateEntries.count

        dofMap = try makeTable(dofs, label: "colored bridge dof map")
        publishCoordMap = try makeTable(pubCoords, label: "colored bridge coord map")
        publishDofMap = try makeTable(pubDofs, label: "colored bridge publish dof map")
        bodyFreeRoot = try makeTable(bodyToFreeRoot, label: "colored bridge body free root")
        freeRoots = try makeTable(rootInfos, label: "colored bridge free roots")
        closureCoords = try makeTable(closureCoordEntries, label: "colored bridge closure coords")
        closureRates = try makeTable(closureRateEntries, label: "colored bridge closure rates")
    }

    func encodeUploadControls(
        solver: ColoredSolver, controls: MTLBuffer, readsBodyWrenches: Bool,
        into commandBuffer: MTLCommandBuffer
    ) throws {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw ColoredSolverError.device("cannot create control upload encoder")
        }
        encoder.label = "colored upload controls"
        let art = solver.buffers[.articulations]!
        var params = ControlParams(
            worlds: UInt32(solver.batchWorlds),
            dofs: UInt32(solver.jointDofCount),
            bodies: UInt32(solver.bodiesPerWorld),
            artStrideFloats: UInt32((art.length / solver.batchWorlds) / MemoryLayout<Float>.stride),
            firstTargetPos: UInt32(solver.scene.constants["A_TGT"] ?? 0),
            firstTargetVel: UInt32(solver.scene.constants["A_TGTV"] ?? 0),
            firstJointForce: UInt32(solver.scene.constants["A_JF"] ?? 0),
            firstBodyForce: UInt32(solver.scene.constants["A_BF"] ?? 0),
            readsBodyWrenches: readsBodyWrenches ? 1 : 0,
            clearBodyWrenches: (readsBodyWrenches || solver.hadBodyWrenches) ? 1 : 0)
        encoder.setComputePipelineState(uploadPipeline)
        encoder.setBuffer(controls, offset: 0, index: 0)
        encoder.setBuffer(art, offset: 0, index: 1)
        encoder.setBuffer(dofMap, offset: 0, index: 2)
        encoder.setBuffer(bodyFreeRoot, offset: 0, index: 3)
        encoder.setBuffer(freeRoots, offset: 0, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<ControlParams>.stride, index: 5)

        let width = max(solver.jointDofCount, solver.bodiesPerWorld, 1)
        let tgW = min(width, uploadPipeline.threadExecutionWidth)
        let tgH = min(solver.batchWorlds, max(uploadPipeline.maxTotalThreadsPerThreadgroup / max(tgW, 1), 1))
        encoder.dispatchThreads(
            MTLSize(width: width, height: solver.batchWorlds, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1))
        encoder.endEncoding()
    }

    func encodePublishState(
        solver: ColoredSolver, coordinates: MTLBuffer, velocities: MTLBuffer, poses: SteelPoseTarget,
        into commandBuffer: MTLCommandBuffer
    ) throws {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw ColoredSolverError.device("cannot create state publish encoder")
        }
        encoder.label = "colored publish state"
        let art = solver.buffers[.articulations]!
        let poseBuffer = solver.buffers[.poses]!
        let twists = solver.buffers[.twists]!
        let sceneFloats = solver.buffers[.sceneFloats]!
        let sceneFloatStride = solver.perWorldSceneFloats
            ? (sceneFloats.length / solver.batchWorlds) / MemoryLayout<SIMD4<Float>>.stride : 0
        var params = PublishParams(
            worlds: UInt32(solver.batchWorlds),
            coords: UInt32(solver.jointCoordinateCount),
            dofs: UInt32(solver.jointDofCount),
            bodies: UInt32(solver.bodiesPerWorld),
            posesPerWorld: UInt32(poses.posesPerWorld),
            freeRootCount: UInt32(freeRootCount),
            closureCoordCount: UInt32(closureCoordCount),
            closureRateCount: UInt32(closureRateCount),
            artStrideFloats: UInt32((art.length / solver.batchWorlds) / MemoryLayout<Float>.stride),
            poseStrideFloat4s: UInt32((poseBuffer.length / solver.batchWorlds) / MemoryLayout<SIMD4<Float>>.stride),
            twistStrideFloat4s: UInt32((twists.length / solver.batchWorlds) / MemoryLayout<SIMD4<Float>>.stride),
            sceneFloatStrideFloat4s: UInt32(sceneFloatStride),
            bodyTable: UInt32(solver.bodyTable),
            firstQ: UInt32(solver.scene.constants["A_Q"] ?? 0),
            firstQd: UInt32(solver.scene.constants["A_QD"] ?? 0))
        encoder.setComputePipelineState(publishPipeline)
        encoder.setBuffer(art, offset: 0, index: 0)
        encoder.setBuffer(poseBuffer, offset: 0, index: 1)
        encoder.setBuffer(twists, offset: 0, index: 2)
        encoder.setBuffer(sceneFloats, offset: 0, index: 3)
        encoder.setBuffer(publishCoordMap, offset: 0, index: 4)
        encoder.setBuffer(publishDofMap, offset: 0, index: 5)
        encoder.setBuffer(freeRoots, offset: 0, index: 6)
        encoder.setBuffer(closureCoords, offset: 0, index: 7)
        encoder.setBuffer(closureRates, offset: 0, index: 8)
        encoder.setBuffer(coordinates, offset: 0, index: 9)
        encoder.setBuffer(velocities, offset: 0, index: 10)
        encoder.setBuffer(poses.positions, offset: 0, index: 11)
        encoder.setBuffer(poses.rotations, offset: 0, index: 12)
        encoder.setBytes(&params, length: MemoryLayout<PublishParams>.stride, index: 13)

        let width = max(
            solver.jointCoordinateCount,
            solver.jointDofCount,
            solver.bodiesPerWorld,
            freeRootCount,
            closureCoordCount,
            closureRateCount,
            1)
        let tgW = min(width, publishPipeline.threadExecutionWidth)
        let tgH = min(solver.batchWorlds, max(publishPipeline.maxTotalThreadsPerThreadgroup / max(tgW, 1), 1))
        encoder.dispatchThreads(
            MTLSize(width: width, height: solver.batchWorlds, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1))
        encoder.endEncoding()
    }

    private static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct FreeRootInfo {
        uint coordinate;
        uint dof;
        uint body;
        uint floating;
        int packedDof;
        int pad0;
        int pad1;
        int pad2;
        float4 parentPos;
        float4 parentRot;
        float4 childPos;
        float4 childRot;
    };

    struct ClosureEntry {
        uint index;
        float value;
    };

    struct ControlParams {
        uint worlds;
        uint dofs;
        uint bodies;
        uint artStrideFloats;
        uint firstTargetPos;
        uint firstTargetVel;
        uint firstJointForce;
        uint firstBodyForce;
        uint readsBodyWrenches;
        uint clearBodyWrenches;
    };

    struct PublishParams {
        uint worlds;
        uint coords;
        uint dofs;
        uint bodies;
        uint posesPerWorld;
        uint freeRootCount;
        uint closureCoordCount;
        uint closureRateCount;
        uint artStrideFloats;
        uint poseStrideFloat4s;
        uint twistStrideFloat4s;
        uint sceneFloatStrideFloat4s;
        uint bodyTable;
        uint firstQ;
        uint firstQd;
    };

    static inline float3 quat_rotate(float4 q, float3 v) {
        float3 u = q.xyz;
        return v + 2.0f * cross(u, cross(u, v) + q.w * v);
    }

    static inline float4 quat_conj(float4 q) {
        return float4(-q.x, -q.y, -q.z, q.w);
    }

    static inline float4 quat_mul(float4 a, float4 b) {
        return float4(
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
        );
    }

    kernel void colored_upload_controls(
        device const float* controls [[buffer(0)]],
        device float* art [[buffer(1)]],
        device const int* dofMap [[buffer(2)]],
        device const int* bodyFreeRoot [[buffer(3)]],
        device const FreeRootInfo* freeRoots [[buffer(4)]],
        constant ControlParams& p [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint item = gid.x;
        uint world = gid.y;
        if (world >= p.worlds) return;
        uint totalDofs = p.worlds * p.dofs;
        uint artBase = world * p.artStrideFloats;

        if (item < p.dofs) {
            int packed = dofMap[item];
            if (packed >= 0) {
                uint wDof = world * p.dofs + item;
                art[artBase + p.firstTargetPos + uint(packed)] = controls[wDof];
                art[artBase + p.firstTargetVel + uint(packed)] = controls[totalDofs + wDof];
                art[artBase + p.firstJointForce + uint(packed)] = controls[2 * totalDofs + wDof];
            }
        }

        if (item < p.bodies) {
            float3 force = float3(0.0f);
            float3 torque = float3(0.0f);
            bool writeBody = (p.readsBodyWrenches != 0u || p.clearBodyWrenches != 0u);
            if (p.readsBodyWrenches != 0u) {
                uint src = 3 * totalDofs + (world * p.bodies + item) * 6;
                force = float3(controls[src], controls[src + 1], controls[src + 2]);
                torque = float3(controls[src + 3], controls[src + 4], controls[src + 5]);
            }
            int fr = bodyFreeRoot[item];
            if (fr >= 0) {
                writeBody = true;
                FreeRootInfo root = freeRoots[fr];
                uint d = 2 * totalDofs + world * p.dofs + root.dof;
                float3 jf = quat_rotate(root.parentRot, float3(controls[d], controls[d + 1], controls[d + 2]));
                float3 jt = quat_rotate(root.parentRot, float3(controls[d + 3], controls[d + 4], controls[d + 5]));
                force += jf;
                torque += jt;
            }
            if (writeBody) {
                uint dst = artBase + p.firstBodyForce + item * 8;
                art[dst + 0] = force.x;
                art[dst + 1] = force.y;
                art[dst + 2] = force.z;
                art[dst + 4] = torque.x;
                art[dst + 5] = torque.y;
                art[dst + 6] = torque.z;
            }
        }
    }

    kernel void colored_publish_state(
        device const float* art [[buffer(0)]],
        device const float4* poses [[buffer(1)]],
        device const float4* twists [[buffer(2)]],
        device const float4* sceneFloats [[buffer(3)]],
        device const int* coordMap [[buffer(4)]],
        device const int* dofMap [[buffer(5)]],
        device const FreeRootInfo* freeRoots [[buffer(6)]],
        device const ClosureEntry* closureCoords [[buffer(7)]],
        device const ClosureEntry* closureRates [[buffer(8)]],
        device float* outQ [[buffer(9)]],
        device float* outQd [[buffer(10)]],
        device float4* outPos [[buffer(11)]],
        device float4* outRot [[buffer(12)]],
        constant PublishParams& p [[buffer(13)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint item = gid.x;
        uint world = gid.y;
        if (world >= p.worlds) return;
        uint artBase = world * p.artStrideFloats;
        uint poseBase = world * p.poseStrideFloat4s;
        uint twistBase = world * p.twistStrideFloat4s;
        uint sfBase = world * p.sceneFloatStrideFloat4s;
        uint qBase = world * p.coords;
        uint qdBase = world * p.dofs;

        if (item < p.bodies) {
            float4 centre = poses[poseBase + item * 2];
            float4 q = poses[poseBase + item * 2 + 1];
            float3 com = sceneFloats[sfBase + p.bodyTable + item * 8 + 1].xyz;
            float3 pos = centre.xyz - quat_rotate(q, com);
            outPos[world * p.posesPerWorld + item] = float4(pos, 0.0f);
            outRot[world * p.posesPerWorld + item] = q;
        }

        if (item < p.coords) {
            int packed = coordMap[item];
            if (packed >= 0) {
                outQ[qBase + item] = art[artBase + p.firstQ + uint(packed)];
            }
        }

        if (item < p.dofs) {
            int packed = dofMap[item];
            if (packed >= 0) {
                outQd[qdBase + item] = art[artBase + p.firstQd + uint(packed)];
            }
        }

        if (item < p.closureCoordCount) {
            ClosureEntry e = closureCoords[item];
            outQ[qBase + e.index] = e.value;
        }

        if (item < p.closureRateCount) {
            ClosureEntry e = closureRates[item];
            outQd[qdBase + e.index] = e.value;
        }

        if (item < p.freeRootCount) {
            FreeRootInfo root = freeRoots[item];
            float4 centre = poses[poseBase + root.body * 2];
            float4 frameRot = poses[poseBase + root.body * 2 + 1];
            float3 com = sceneFloats[sfBase + p.bodyTable + root.body * 8 + 1].xyz;
            float3 framePos = centre.xyz - quat_rotate(frameRot, com);
            float4 toParent = quat_conj(root.parentRot);
            float3 linear = float3(0.0f);
            float3 angular = float3(0.0f);
            if (root.floating != 0u) {
                uint baseRate = artBase + p.firstQd + uint(root.packedDof);
                float3 origin = float3(art[baseRate + 0], art[baseRate + 1], art[baseRate + 2]);
                angular = float3(art[baseRate + 3], art[baseRate + 4], art[baseRate + 5]);
                float3 arm = quat_rotate(frameRot, com - root.childPos.xyz);
                angular = quat_rotate(root.parentRot, angular);
                linear = quat_rotate(root.parentRot, origin) + cross(angular, arm);
            } else {
                float4 rotation = quat_mul(quat_mul(toParent, frameRot), root.childRot);
                float3 position = quat_rotate(
                    toParent, framePos + quat_rotate(frameRot, root.childPos.xyz) - root.parentPos.xyz);
                outQ[qBase + root.coordinate + 0] = position.x;
                outQ[qBase + root.coordinate + 1] = position.y;
                outQ[qBase + root.coordinate + 2] = position.z;
                outQ[qBase + root.coordinate + 3] = rotation.x;
                outQ[qBase + root.coordinate + 4] = rotation.y;
                outQ[qBase + root.coordinate + 5] = rotation.z;
                outQ[qBase + root.coordinate + 6] = rotation.w;
                linear = twists[twistBase + root.body * 2].xyz;
                angular = twists[twistBase + root.body * 2 + 1].xyz;
            }
            linear = quat_rotate(toParent, linear);
            angular = quat_rotate(toParent, angular);
            outQd[qdBase + root.dof + 0] = linear.x;
            outQd[qdBase + root.dof + 1] = linear.y;
            outQd[qdBase + root.dof + 2] = linear.z;
            outQd[qdBase + root.dof + 3] = angular.x;
            outQd[qdBase + root.dof + 4] = angular.y;
            outQd[qdBase + root.dof + 5] = angular.z;
        }
    }
    """
}

extension ColoredSolver {
    private func ensureStateBridge() throws -> ColoredStateBridge {
        if let stateBridge { return stateBridge }
        let bridge = try ColoredStateBridge(solver: self)
        stateBridge = bridge
        return bridge
    }

    /// Encodes a GPU transfer from world-major `controls` (`targetPos`, `targetVel`,
    /// `appliedTau`, and optional `bodyWrenches`) into the solver's internal articulation buffer.
    public func encodeUploadControls(
        from controls: MTLBuffer, readsBodyWrenches: Bool, into commandBuffer: MTLCommandBuffer
    ) throws {
        try ensureStateBridge().encodeUploadControls(
            solver: self, controls: controls, readsBodyWrenches: readsBodyWrenches, into: commandBuffer)
    }

    /// Encodes a GPU transfer from the solver's internal buffers into world-major
    /// `coordinates`, `velocities`, and `poses`.
    public func encodePublishState(
        coordinates: MTLBuffer, velocities: MTLBuffer, poses: SteelPoseTarget,
        into commandBuffer: MTLCommandBuffer
    ) throws {
        try ensureStateBridge().encodePublishState(
            solver: self, coordinates: coordinates, velocities: velocities, poses: poses, into: commandBuffer)
    }

    /// Encodes `count` substeps into a caller-supplied `MTLCommandBuffer`, sharing the same
    /// substep encoder as `step()`.
    ///
    /// When `count` exceeds `ColoredScenePacker.Capacity.substeps` (or `frameSubsteps` is set),
    /// substeps are grouped into consecutive frames of at most `ColoredScenePacker.Capacity.substeps`
    /// substeps, all encoded into `commandBuffer`. `beforeSubstep` and `afterSubstep` receive the
    /// zero-based substep index relative to this call, with no active Metal encoder on
    /// `commandBuffer`. If either callback throws, solver counters and clocks are rolled back and
    /// `commandBuffer` is left uncommitted.
    public func encodeStep(
        into commandBuffer: MTLCommandBuffer,
        substeps count: Int,
        dt: Float,
        frameSubsteps: Int? = nil,
        beforeSubstep: ((MTLCommandBuffer, Int) throws -> Void)? = nil,
        afterSubstep: ((MTLCommandBuffer, Int) throws -> Void)? = nil
    ) throws {
        guard count >= 1 else {
            throw ColoredSolverError.scene("substeps must be at least 1")
        }
        if let frameSubsteps, frameSubsteps < 1 {
            throw ColoredSolverError.scene("frame substeps must be at least 1")
        }
        try steelValidateTimeStep(dt)

        let intervalSize = frameSubsteps ?? count
        try validateAmortizationIntervals(frameSubsteps: intervalSize)

        guard let parameterBuffer = device.makeBuffer(
            length: count * parameterStride, options: .storageModeShared)
        else {
            throw ColoredSolverError.device("cannot allocate encoded step parameters")
        }
        parameterBuffer.label = "colored encoded parameters"

        let savedSubstepCount = substepCount
        let savedPrepBlockCount = prepBlockCount
        let savedFrame = frame
        let savedPhase = phase
        let savedTime = time
        let savedSubsteps = substeps
        let savedFrameDuration = frameDuration

        let maxFrame = ColoredScenePacker.Capacity.substeps
        var frames: [Int] = []
        var remainingTotal = count
        while remainingTotal > 0 {
            var remainingInterval = min(remainingTotal, intervalSize)
            while remainingInterval > 0 {
                let chunk = min(remainingInterval, maxFrame)
                frames.append(chunk)
                remainingInterval -= chunk
                remainingTotal -= chunk
            }
        }

        chooseDispatchSizes()
        try ensureSparseScratchMapped(for: commandBuffer)

        do {
            var globalIndex = 0
            if beforeSubstep == nil && afterSubstep == nil {
                guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                    throw ColoredSolverError.device("no compute command encoder")
                }
                encoder.label = "colored encoded step"
                useSparseHeaps(on: encoder)
                for chunk in frames {
                    substeps = chunk
                    frameDuration = Double(chunk) * Double(dt)
                    for localSubstep in 0..<chunk {
                        encodeSubstep(
                            localSubstep, parameterBuffer: parameterBuffer,
                            parameterSlot: globalIndex, into: encoder)
                        globalIndex += 1
                    }
                    frame += 1
                    phase += frameDuration
                    time += frameDuration
                }
                encoder.endEncoding()
            } else {
                for chunk in frames {
                    substeps = chunk
                    frameDuration = Double(chunk) * Double(dt)
                    for localSubstep in 0..<chunk {
                        try beforeSubstep?(commandBuffer, globalIndex)
                        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                            throw ColoredSolverError.device("no compute command encoder")
                        }
                        encoder.label = "colored substep \(globalIndex)"
                        useSparseHeaps(on: encoder)
                        encodeSubstep(
                            localSubstep, parameterBuffer: parameterBuffer,
                            parameterSlot: globalIndex, into: encoder)
                        encoder.endEncoding()
                        try afterSubstep?(commandBuffer, globalIndex)
                        globalIndex += 1
                    }
                    frame += 1
                    phase += frameDuration
                    time += frameDuration
                }
            }
            recordObservationClock()
        } catch {
            substepCount = savedSubstepCount
            prepBlockCount = savedPrepBlockCount
            frame = savedFrame
            phase = savedPhase
            time = savedTime
            substeps = savedSubsteps
            frameDuration = savedFrameDuration
            throw error
        }
    }

    /// Synchronously executes `count` substeps in a single Metal command buffer with optional
    /// per-substep `beforeStep` and per-`interval` `afterStep` device encoders, transferring
    /// controls and state on the GPU between callbacks and physics substeps.
    public func advanceEncoded(
        substeps count: Int,
        interval: Int,
        dt: Float,
        controls: MTLBuffer,
        readsBodyWrenches: Bool,
        coordinates: MTLBuffer,
        velocities: MTLBuffer,
        poses: SteelPoseTarget,
        beforeStep: ((MTLCommandBuffer, Int) throws -> Void)? = nil,
        afterStep: ((MTLCommandBuffer, Int) throws -> Void)? = nil
    ) throws {
        guard interval > 0, count > 0, count % interval == 0 else {
            throw ColoredSolverError.scene("substeps must be a positive multiple of the observation interval")
        }
        try steelValidateTimeStep(dt)
        waitUntilIdle()
        inFlight.wait()
        do { try checkStepCapacity() } catch {
            inFlight.signal()
            throw error
        }
        guard let commands = queue.makeCommandBuffer() else {
            inFlight.signal()
            throw ColoredSolverError.device("no command buffer")
        }
        commands.label = "steel colored encoded \(count) substeps"
        do {
            try encodeStep(
                into: commands, substeps: count, dt: dt, frameSubsteps: interval,
                beforeSubstep: { cmd, index in
                    if let beforeStep {
                        try beforeStep(cmd, index)
                        try self.encodeUploadControls(from: controls, readsBodyWrenches: readsBodyWrenches, into: cmd)
                    } else if index % interval == 0 {
                        try self.encodeUploadControls(from: controls, readsBodyWrenches: readsBodyWrenches, into: cmd)
                    }
                },
                afterSubstep: { cmd, index in
                    let atBoundary = (index + 1) % interval == 0
                    let needsPublish = (atBoundary && afterStep != nil) || (beforeStep != nil && index + 1 < count)
                    if needsPublish {
                        try self.encodePublishState(
                            coordinates: coordinates, velocities: velocities, poses: poses, into: cmd)
                    }
                    if atBoundary {
                        try afterStep?(cmd, index)
                    }
                })
        } catch {
            inFlight.signal()
            throw error
        }
        commands.addCompletedHandler { [weak self] finished in
            guard let self else { return }
            self.keepWarm?.frameFinished(gpuSeconds: finished.gpuEndTime - finished.gpuStartTime)
            self.inFlight.signal()
        }
        keepWarm?.frameStarted()
        commands.commit()
        commands.waitUntilCompleted()
        hadBodyWrenches = hadBodyWrenches || readsBodyWrenches
        if let error = commands.error { throw error }
        try checkStepCapacity()
        lastAdvanceGPUSeconds = commands.gpuEndTime - commands.gpuStartTime
    }
}
