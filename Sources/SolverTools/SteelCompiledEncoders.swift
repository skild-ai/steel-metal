// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Solver

// MARK: - GPU Parameter Layouts (ABI-aligned with SteelRef tools metal_backend.cpp)

struct SteelBakedStepParamsGPU {
    var worldCount: UInt32
    var substeps: UInt32
    var ctrlPerWorld: UInt32
    var dt: Float
    var gx: Float
    var gy: Float
    var gz: Float
    var iterations: UInt32
    var lamStride: UInt32 = 0
}

struct SteelBakedDynamicsParamsGPU {
    var worldCount: UInt32
    var totalDofs: UInt32
    var refreshMass: UInt32
    var hasWorldGravity: UInt32
    var dt: Float
    var gx: Float
    var gy: Float
    var gz: Float
    var hasObservationTime: UInt32
    var predictContacts: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

struct SteelArtInstanceOffsetsGPU {
    var qOff: UInt32
    var dOff: UInt32
    var bOff: UInt32
    var aOff: UInt32
    var lOff: UInt32
}

struct SteelBakedArtDynParamsGPU {
    var worldCount: UInt32
    var totalDofs: UInt32
    var refreshMass: UInt32
    var hasWorldGravity: UInt32
    var dt: Float
    var gx: Float
    var gy: Float
    var gz: Float
    var hasObservationTime: UInt32
    var predictContacts: UInt32
    var instCount: UInt32
    var writeObsTime: UInt32
}

// MARK: - Compiled Metal Dynamics Encoders

/// JIT-compiled `SteelMetalDynamicsEncoder` generated from `SteelRefTools` symbolic tracing.
///
/// Replaces `steel_dynamics` / `steel_dynamics_tg` / `groupedMassFactor` with a straight-line
/// 1-thread-per-world Metal compute kernel while feeding downstream Metal contact staging,
/// row assembly, response, PGS solve, and integration unchanged.
public final class SteelMetalCompiledDynamicsEncoder: SteelMetalDynamicsEncoder {
    public let label: String
    public let metalSource: String
    public let nodeCount: Int
    public let articulationsPerWorld: Int
    public let bodiesPerWorld: Int
    public let coordsPerWorld: Int
    public let dofsPerWorld: Int
    private let pipeline: MTLComputePipelineState

    public init(
        label: String,
        metalSource: String,
        nodeCount: Int,
        articulationsPerWorld: Int,
        bodiesPerWorld: Int,
        coordsPerWorld: Int,
        dofsPerWorld: Int,
        pipeline: MTLComputePipelineState
    ) {
        self.label = label
        self.metalSource = metalSource
        self.nodeCount = nodeCount
        self.articulationsPerWorld = articulationsPerWorld
        self.bodiesPerWorld = bodiesPerWorld
        self.coordsPerWorld = coordsPerWorld
        self.dofsPerWorld = dofsPerWorld
        self.pipeline = pipeline
    }

    public func encodeDynamics(
        into encoder: MTLComputeCommandEncoder,
        context: SteelMetalDynamicsContext
    ) throws -> Bool {
        guard context.worldCount > 0,
              context.articulationCount == context.worldCount * articulationsPerWorld,
              context.bodyCount == context.worldCount * bodiesPerWorld,
              context.coordCount == context.worldCount * coordsPerWorld,
              context.dofCount == context.worldCount * dofsPerWorld
        else {
            return false
        }
        var params = SteelBakedDynamicsParamsGPU(
            worldCount: UInt32(context.worldCount),
            totalDofs: UInt32(context.dofCount),
            refreshMass: (context.refreshMass || context.partialMassRefresh) ? 1 : 0,
            hasWorldGravity: context.hasWorldGravity ? 1 : 0,
            dt: context.dt,
            gx: context.gravity.x,
            gy: context.gravity.y,
            gz: context.gravity.z,
            hasObservationTime: context.observationTime != nil ? 1 : 0,
            predictContacts: context.predictsContacts ? 1 : 0)
        encoder.setComputePipelineState(pipeline)
        encoder.setBytes(&params, length: MemoryLayout<SteelBakedDynamicsParamsGPU>.stride, index: 0)
        encoder.setBuffer(context.q, offset: 0, index: 1)
        encoder.setBuffer(context.qd, offset: 0, index: 2)
        encoder.setBuffer(context.controls, offset: 0, index: 3)
        encoder.setBuffer(context.worldGravity, offset: 0, index: 4)
        encoder.setBuffer(context.bodyRadius, offset: 0, index: 5)
        encoder.setBuffer(context.bodyQ, offset: 0, index: 6)
        encoder.setBuffer(context.bodyComWorld, offset: 0, index: 7)
        encoder.setBuffer(context.artOrigin, offset: 0, index: 8)
        encoder.setBuffer(context.jointS, offset: 0, index: 9)
        encoder.setBuffer(context.qdWork, offset: 0, index: 10)
        encoder.setBuffer(context.vHat, offset: 0, index: 11)
        encoder.setBuffer(context.L, offset: 0, index: 12)
        encoder.setBuffer(context.bodySpeed, offset: 0, index: 13)
        encoder.setBuffer(context.observationTime ?? context.bodySpeed, offset: 0, index: 14)
        let tgWidth = max(1, min(pipeline.maxTotalThreadsPerThreadgroup, min(64, context.worldCount)))
        encoder.dispatchThreads(
            MTLSize(width: context.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        return true
    }
}

/// Compiled `SteelMetalDynamicsEncoder` that partitions each world's articulations into unique
/// morphology classes, dispatches `W * instancesInClass` parallel GPU threads per class, and
/// uses in-place 2-stage register fission (`stage0` + `stage1` over `bL`/`bVHat` with zero extra
/// GPU scratch buffers) for high-DOF articulation classes (`> 28` DOFs).
public final class SteelMetalCompiledArticulationDynamicsEncoder: SteelMetalDynamicsEncoder {
    public struct ClassKernel {
        public let label: String
        public let stage0: MTLComputePipelineState
        public let stage1: MTLComputePipelineState?
        public let offsetsBuffer: MTLBuffer
        public let instanceCount: Int
        public let dofsPerArt: Int
    }

    public let label: String
    public let articulationsPerWorld: Int
    public let bodiesPerWorld: Int
    public let coordsPerWorld: Int
    public let dofsPerWorld: Int
    public let classes: [ClassKernel]
    private let hasStagedClass: Bool

    public init(
        label: String,
        articulationsPerWorld: Int,
        bodiesPerWorld: Int,
        coordsPerWorld: Int,
        dofsPerWorld: Int,
        classes: [ClassKernel]
    ) {
        self.label = label
        self.articulationsPerWorld = articulationsPerWorld
        self.bodiesPerWorld = bodiesPerWorld
        self.coordsPerWorld = coordsPerWorld
        self.dofsPerWorld = dofsPerWorld
        self.classes = classes
        self.hasStagedClass = classes.contains { $0.stage1 != nil }
    }

    public func encodeDynamics(
        into encoder: MTLComputeCommandEncoder,
        context: SteelMetalDynamicsContext
    ) throws -> Bool {
        guard !context.partialMassRefresh,
              context.worldCount > 0,
              context.articulationCount == context.worldCount * articulationsPerWorld,
              context.bodyCount == context.worldCount * bodiesPerWorld,
              context.coordCount == context.worldCount * coordsPerWorld,
              context.dofCount == context.worldCount * dofsPerWorld
        else {
            return false
        }
        if hasStagedClass && !context.refreshMass {
            return false
        }
        let obsBuf = context.observationTime ?? context.bodySpeed
        encoder.setBuffer(context.q, offset: 0, index: 1)
        encoder.setBuffer(context.qd, offset: 0, index: 2)
        encoder.setBuffer(context.controls, offset: 0, index: 3)
        encoder.setBuffer(context.worldGravity, offset: 0, index: 4)
        encoder.setBuffer(context.bodyRadius, offset: 0, index: 5)
        encoder.setBuffer(context.bodyQ, offset: 0, index: 6)
        encoder.setBuffer(context.bodyComWorld, offset: 0, index: 7)
        encoder.setBuffer(context.artOrigin, offset: 0, index: 8)
        encoder.setBuffer(context.jointS, offset: 0, index: 9)
        encoder.setBuffer(context.qdWork, offset: 0, index: 10)
        encoder.setBuffer(context.vHat, offset: 0, index: 11)
        encoder.setBuffer(context.L, offset: 0, index: 12)
        encoder.setBuffer(context.bodySpeed, offset: 0, index: 13)
        encoder.setBuffer(obsBuf, offset: 0, index: 14)

        for (idx, cls) in classes.enumerated() {
            let totalThreads = context.worldCount * cls.instanceCount
            guard totalThreads > 0 else { continue }
            var params = SteelBakedArtDynParamsGPU(
                worldCount: UInt32(context.worldCount),
                totalDofs: UInt32(context.dofCount),
                refreshMass: context.refreshMass ? 1 : 0,
                hasWorldGravity: context.hasWorldGravity ? 1 : 0,
                dt: context.dt,
                gx: context.gravity.x,
                gy: context.gravity.y,
                gz: context.gravity.z,
                hasObservationTime: context.observationTime != nil ? 1 : 0,
                predictContacts: context.predictsContacts ? 1 : 0,
                instCount: UInt32(cls.instanceCount),
                writeObsTime: idx == 0 ? 1 : 0)
            encoder.setComputePipelineState(cls.stage0)
            encoder.setBytes(&params, length: MemoryLayout<SteelBakedArtDynParamsGPU>.stride, index: 0)
            encoder.setBuffer(cls.offsetsBuffer, offset: 0, index: 15)
            let tg0 = max(1, min(cls.stage0.maxTotalThreadsPerThreadgroup, min(256, totalThreads)))
            encoder.dispatchThreads(
                MTLSize(width: totalThreads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tg0, height: 1, depth: 1))

            if let stage1 = cls.stage1 {
                params.writeObsTime = 0
                encoder.setComputePipelineState(stage1)
                encoder.setBytes(&params, length: MemoryLayout<SteelBakedArtDynParamsGPU>.stride, index: 0)
                let tg1 = max(1, min(stage1.maxTotalThreadsPerThreadgroup, min(256, totalThreads)))
                encoder.dispatchThreads(
                    MTLSize(width: totalThreads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: tg1, height: 1, depth: 1))
            }
        }
        return true
    }
}

// MARK: - Compiled Metal Full-Step Encoder

/// Compiled `SteelMetalFullStepEncoder` wrapping a `<prefix>_solver_full_step` Metal kernel
/// emitted by `SteelTraceTape.emitMetalWorldStep`. Supports contact-free unconstrained and
/// constrained worlds (joint limits, drives, velocity limits, mimics, rolled PGS) directly inside
/// `SteelResidentSolver.run(...)`.
public final class SteelMetalCompiledSolverFullStepEncoder: SteelMetalFullStepEncoder {
    public let label: String
    public let metalSource: String
    public let nodeCount: Int
    public let rolledPGS: Bool
    public let coordsPerWorld: Int
    public let dofsPerWorld: Int
    public let bakedRevision: Int?
    public let bakedOptionsStamp: SteelMetalFullStepOptionsStamp?
    private let pipeline: MTLComputePipelineState

    public init(
        label: String,
        pipeline: MTLComputePipelineState,
        coordsPerWorld: Int,
        dofsPerWorld: Int,
        bakedRevision: Int? = nil,
        bakedOptionsStamp: SteelMetalFullStepOptionsStamp? = nil,
        metalSource: String,
        nodeCount: Int = 0,
        rolledPGS: Bool = false
    ) {
        self.label = label
        self.pipeline = pipeline
        self.coordsPerWorld = coordsPerWorld
        self.dofsPerWorld = dofsPerWorld
        self.bakedRevision = bakedRevision
        self.bakedOptionsStamp = bakedOptionsStamp
        self.metalSource = metalSource
        self.nodeCount = nodeCount
        self.rolledPGS = rolledPGS
    }

    public func encodeFullStep(
        into command: MTLCommandBuffer,
        context: SteelMetalFullStepContext
    ) throws -> Bool {
        guard context.steps > 0,
              !context.hasWorldGravity,
              !context.hasExternalProducer,
              context.state.worldCount > 0,
              context.state.coordinatesPerWorld == coordsPerWorld,
              context.state.dofsPerWorld == dofsPerWorld
        else {
            return false
        }
        if let bakedRevision, context.modelRevision != bakedRevision {
            return false
        }
        if let bakedOptionsStamp,
           SteelMetalFullStepOptionsStamp(options: context.options) != bakedOptionsStamp
        {
            return false
        }
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
        var params = SteelBakedStepParamsGPU(
            worldCount: UInt32(context.state.worldCount),
            substeps: UInt32(context.steps),
            ctrlPerWorld: 1,
            dt: context.dt,
            gx: context.gravity.x,
            gy: context.gravity.y,
            gz: context.gravity.z,
            iterations: UInt32(context.options.iterations),
            lamStride: UInt32(context.maxRowsPerWorld))
        encoder.setComputePipelineState(pipeline)
        encoder.setBytes(&params, length: MemoryLayout<SteelBakedStepParamsGPU>.stride, index: 0)
        encoder.setBuffer(context.state.coordinates, offset: 0, index: 1)
        encoder.setBuffer(context.state.velocities, offset: 0, index: 2)
        encoder.setBuffer(context.state.controls, offset: 0, index: 3)
        encoder.setBuffer(context.positionLambda, offset: 0, index: 4)
        let tg = max(1, min(pipeline.maxTotalThreadsPerThreadgroup, min(256, context.state.worldCount)))
        encoder.dispatchThreads(
            MTLSize(width: context.state.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        encoder.endEncoding()
        return true
    }
}
