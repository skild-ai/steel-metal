// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import simd

/// Snapshot of the `SteelOptions` fields that alter unconstrained dynamics / Cholesky outputs.
/// Used by `SteelMetalSpecializationHooks` to invalidate stale baked Metal kernels automatically
/// when runtime options change.
public struct SteelMetalDynamicsOptionsStamp: Equatable, Sendable {
    public let angularDamping: Float
    public let scaleSaturatedDrives: Bool
    public let massMatrixRelativeLoad: Float
    public let fuseJointVelocityLimits: Bool
    public let velocityLimitActivationFraction: Float
    public let sleepEnabled: Bool
    public let massMatrixInterval: Int
    public let predictsContacts: Bool

    public init(options: SteelOptions) {
        angularDamping = options.angularDamping
        scaleSaturatedDrives = options.scaleSaturatedDrives
        massMatrixRelativeLoad = options.massMatrixRelativeLoad
        fuseJointVelocityLimits = options.fuseJointVelocityLimits
        velocityLimitActivationFraction = options.velocityLimitActivationFraction
        sleepEnabled = options.sleepEnabled
        massMatrixInterval = options.massMatrixInterval
        predictsContacts = options.speculativeContactGapMax != nil
    }
}

/// Snapshot of the `SteelOptions` fields that affect compiled constraint-stage pipelines
/// (`steel_response` and `steel_gs_solve`).
public struct SteelMetalConstraintOptionsStamp: Equatable, Sendable {
    public let frictionModel: SteelFrictionModel
    public let nesterovMomentum: Bool
    public let pinchBlocks: Bool
    public let contactWarmStart: Bool
    public let closureWarmStart: Bool
    public let sleepEnabled: Bool
    public let predictsContacts: Bool

    public init(options: SteelOptions) {
        frictionModel = options.frictionModel
        nesterovMomentum = options.nesterovMomentum
        pinchBlocks = options.pinchBlocks
        contactWarmStart = options.contactWarmStart
        closureWarmStart = options.closureWarmStart
        sleepEnabled = options.sleepEnabled
        predictsContacts = options.speculativeContactGapMax != nil
    }
}

/// Read-only snapshot of `SteelMetalSolver` state and compiled shader layout parameters
/// consumed by `SolverTools` for eligibility checking, constraint specialization, and verification.
package struct SteelMetalCompilationProfile: Sendable {
    package let worldLanes: Int
    package let serialWorldDofs: Int
    package let colorGroups: Int
    package let longestFactorRow: Int
    package let factorRows: Bool
    package let closureScratchBytes: Int
    package let maxWorldDofs: Int
    package let usesCompactRows: Bool
    package let usesDeviceDynamicsScratch: Bool
    package let predictsContacts: Bool
    package let hasJointFrictionLoad: Bool
    package let hasPrescribedMotion: Bool
    package let hasRodTree: Bool
    package let hasClosureMotion: Bool
    package let hadSleepEnabledDuringRun: Bool
    package let hasRecordingTape: Bool
    package let hasConstraintSolutionTape: Bool
    package let usesBodyWrenches: Bool
    package let hasNonUniformGravityState: Bool
    package let canBuildSpecializedConstraintLibrary: Bool
    package let maxRowsPerWorld: Int
    package let constraintFamilies: SteelConstraintFamilyLimits?
}

/// Compiled `steel_gs_solve` pipeline paired with the optimal SIMD lane width (`8`, `16`, or `32`)
/// and threadgroup lambda cache sizing selected for the model's static factor-row width.
public struct SteelMetalCompiledGsSolve {
    public let label: String
    public let pipeline: MTLComputePipelineState
    public let worldLanes: Int
    public let cooperativeLambdaBytes: Int

    public init(
        label: String,
        pipeline: MTLComputePipelineState,
        worldLanes: Int,
        cooperativeLambdaBytes: Int
    ) {
        self.label = label
        self.pipeline = pipeline
        self.worldLanes = worldLanes
        self.cooperativeLambdaBytes = cooperativeLambdaBytes
    }
}

/// Snapshot of every `SteelOptions` field baked into a compiled full-step Metal kernel.
/// Used by `compiledFullStepHook` to invalidate stale kernels automatically when runtime
/// options change.
public struct SteelMetalFullStepOptionsStamp: Equatable, Sendable {
    public let iterations: Int
    public let velocityIterations: Int
    public let beta: Float
    public let cfm: Float
    public let omega: Float
    public let angularDamping: Float
    public let scaleSaturatedDrives: Bool
    public let massMatrixRelativeLoad: Float
    public let fuseJointVelocityLimits: Bool
    public let velocityLimitActivationFraction: Float
    public let jointLimitActivationGap: Float
    public let jointLimitActivationSpeedScale: Float
    public let impactModel: SteelImpactModel
    public let nesterovMomentum: Bool
    public let convergenceEpsilon: Float
    public let sleepEnabled: Bool
    public let massMatrixInterval: Int

    public init(options: SteelOptions) {
        iterations = options.iterations
        velocityIterations = options.velocityIterations
        beta = options.beta
        cfm = options.cfm
        omega = options.omega
        angularDamping = options.angularDamping
        scaleSaturatedDrives = options.scaleSaturatedDrives
        massMatrixRelativeLoad = options.massMatrixRelativeLoad
        fuseJointVelocityLimits = options.fuseJointVelocityLimits
        velocityLimitActivationFraction = options.velocityLimitActivationFraction
        jointLimitActivationGap = options.jointLimitActivationGap
        jointLimitActivationSpeedScale = options.jointLimitActivationSpeedScale
        impactModel = options.impactModel
        nesterovMomentum = options.nesterovMomentum
        convergenceEpsilon = options.convergenceEpsilon
        sleepEnabled = options.sleepEnabled
        massMatrixInterval = options.massMatrixInterval
    }
}

/// Zero-copy GPU buffer contract passed to an injected Metal fused-dynamics stage
/// (`SteelMetalDynamicsEncoder`).
///
/// The injected encoder runs on the active `MTLComputeCommandEncoder` inside `SteelMetalSolver`
/// right before contact staging, row assembly, response, and PGS solve. When `encodeDynamics`
/// returns `true`, it must populate every output buffer below for all worlds/articulations:
/// - `bodyQ`: `[bodyCount]` `XForm` (`float4(pos, 0)`, `float4(quat xyzw)` — 32 bytes/body)
/// - `bodyComWorld`: `[bodyCount]` `float4(comWorld, 0)`
/// - `artOrigin`: `[articulationCount]` `float4(rootComWorld, 0)`
/// - `jointS`: `[dofCount * 6]` `float` (world-frame motion subspace columns)
/// - `qdWork`: `[dofCount]` `float` (prescaled generalized velocity)
/// - `vHat`: `[dofCount]` `float` (unconstrained predicted velocity)
/// - `L`: per-articulation lower-triangular reverse Cholesky factor (`H = L^T L`, matching
///   `Solver.metal`'s `Lbuf` layout) when `refreshMass == true`
/// - `bodySpeed`: `[bodyCount]` `float` (`|v_com| + |omega| * bodyRadius`)
/// - `observationTime`: `[worldCount]` `float` set to `dt` when non-nil
public struct SteelMetalDynamicsContext {
    public let device: MTLDevice
    public let worldCount: Int
    public let articulationCount: Int
    public let bodyCount: Int
    public let coordCount: Int
    public let dofCount: Int
    public let dt: Float
    public let gravity: F3
    public let hasWorldGravity: Bool
    public let refreshMass: Bool
    public let partialMassRefresh: Bool
    public let posesPublished: Bool
    public let predictsContacts: Bool
    public let stepCounter: Int
    public let modelRevision: Int
    public let options: SteelOptions

    // Inputs
    public let q: MTLBuffer
    public let qd: MTLBuffer
    public let controls: MTLBuffer
    public let worldGravity: MTLBuffer
    public let bodyRadius: MTLBuffer

    // Outputs consumed by downstream Metal contact / row / response / PGS / integrate stages
    public let bodyQ: MTLBuffer
    public let bodyComWorld: MTLBuffer
    public let artOrigin: MTLBuffer
    public let jointS: MTLBuffer
    public let qdWork: MTLBuffer
    public let vHat: MTLBuffer
    public let L: MTLBuffer
    public let bodySpeed: MTLBuffer
    public let observationTime: MTLBuffer?
}

/// Injectable Metal fused-dynamics stage replacing `steel_dynamics` / `steel_dynamics_tg` /
/// `groupedMassFactor` on the solver's active `MTLComputeCommandEncoder`.
///
/// Returning `false` cleanly falls back to the general Metal dynamics pipeline for that substep.
public protocol SteelMetalDynamicsEncoder: AnyObject {
    var label: String { get }
    func encodeDynamics(into encoder: MTLComputeCommandEncoder, context: SteelMetalDynamicsContext) throws -> Bool
}

/// Zero-copy GPU buffer contract passed to an injected Metal fused full-step rollout stage
/// (`SteelMetalFullStepEncoder`).
///
/// When `encodeFullStep` returns `true`, it advances `state.coordinates` (`q`) and
/// `state.velocities` (`qd`) by `context.steps` substeps of `context.dt` directly on `command`.
/// `SteelResidentSolver` then updates its step clock, refreshes `bodyTransforms` /
/// `bodyPositions` / `bodyRotations` / `linkRotations`, and signals any `completionEvent`.
public struct SteelMetalFullStepContext {
    public let device: MTLDevice
    public let state: SteelResidentState
    public let steps: Int
    public let dt: Float
    public let startStep: Int
    public let stepCounter: Int
    public let simulationTime: Double
    public let gravity: F3
    public let hasWorldGravity: Bool
    public let worldGravity: MTLBuffer
    public let modelRevision: Int
    public let options: SteelOptions
    public let hasExternalProducer: Bool
    public let hasCallbacks: Bool
    public let positionLambda: MTLBuffer
    public let maxRowsPerWorld: Int
}

/// Injectable Metal fused full-step rollout stage replacing the inner substep loop of
/// `SteelResidentSolver.run(...)` on the solver's active `MTLCommandBuffer`.
///
/// Returning `false` cleanly falls back to the general multi-stage Metal substep loop.
public protocol SteelMetalFullStepEncoder: AnyObject {
    var label: String { get }
    func encodeFullStep(into command: MTLCommandBuffer, context: SteelMetalFullStepContext) throws -> Bool
}

/// Collection of optional Metal pipeline specialization hooks attached to `SteelResidentSolver`
/// (and its underlying `SteelMetalSolver`).
///
/// When `expectedModelRevision`, `expectedDynamicsOptions`, or `expectedFullStepOptions` is set,
/// live model edits (`setBodyMassProperties`, `setBodyInertia`, `updateJointDOFs`,
/// `updateLinkFrames`, `updateShapeMaterial`) or option changes automatically invalidate the
/// hooks and fall back to the general Metal pipeline until the caller re-specializes.
public struct SteelMetalSpecializationHooks {
    public var dynamicsEncoder: (any SteelMetalDynamicsEncoder)?
    public var fullStepEncoder: (any SteelMetalFullStepEncoder)?
    /// Optional compiler-specialized `steel_response` pipeline using static ancestor-tree sparsity.
    public var responsePipeline: MTLComputePipelineState?
    /// Optional compiler-specialized `steel_gs_solve` pipeline with model-tuned `STEEL_WORLD_LANES`.
    public var gsSolveSpecialization: SteelMetalCompiledGsSolve?
    /// When non-nil, hooks are skipped if `solver.modelRevision != expectedModelRevision`.
    public var expectedModelRevision: Int?
    /// When non-nil, hooks are skipped if dynamics-affecting `SteelOptions` differ.
    public var expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp?
    /// When non-nil, `fullStepEncoder` is skipped if full-step-affecting `SteelOptions` differ.
    public var expectedFullStepOptions: SteelMetalFullStepOptionsStamp?
    /// When non-nil, `responsePipeline` and `gsSolveSpecialization` are skipped if constraint options differ.
    public var expectedConstraintOptions: SteelMetalConstraintOptionsStamp?

    public init(
        dynamicsEncoder: (any SteelMetalDynamicsEncoder)? = nil,
        fullStepEncoder: (any SteelMetalFullStepEncoder)? = nil,
        responsePipeline: MTLComputePipelineState? = nil,
        gsSolveSpecialization: SteelMetalCompiledGsSolve? = nil,
        expectedModelRevision: Int? = nil,
        expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp? = nil,
        expectedFullStepOptions: SteelMetalFullStepOptionsStamp? = nil,
        expectedConstraintOptions: SteelMetalConstraintOptionsStamp? = nil
    ) {
        self.dynamicsEncoder = dynamicsEncoder
        self.fullStepEncoder = fullStepEncoder
        self.responsePipeline = responsePipeline
        self.gsSolveSpecialization = gsSolveSpecialization
        self.expectedModelRevision = expectedModelRevision
        self.expectedDynamicsOptions = expectedDynamicsOptions
        self.expectedFullStepOptions = expectedFullStepOptions
        self.expectedConstraintOptions = expectedConstraintOptions
    }

    func matchesConstraint(modelRevision: Int, options: SteelOptions) -> Bool {
        if let expectedRev = expectedModelRevision, expectedRev != modelRevision {
            return false
        }
        if let expectedC = expectedConstraintOptions,
           expectedC != SteelMetalConstraintOptionsStamp(options: options) {
            return false
        }
        return true
    }

    func matches(modelRevision: Int, options: SteelOptions) -> Bool {
        if let expectedRev = expectedModelRevision, expectedRev != modelRevision {
            return false
        }
        if let expectedOpt = expectedDynamicsOptions,
           expectedOpt != SteelMetalDynamicsOptionsStamp(options: options) {
            return false
        }
        return true
    }

    func matchesFullStep(modelRevision: Int, options: SteelOptions) -> Bool {
        if let expectedRev = expectedModelRevision, expectedRev != modelRevision {
            return false
        }
        if let expectedFull = expectedFullStepOptions {
            return expectedFull == SteelMetalFullStepOptionsStamp(options: options)
        }
        if let expectedOpt = expectedDynamicsOptions,
           expectedOpt != SteelMetalDynamicsOptionsStamp(options: options) {
            return false
        }
        return true
    }

    func activeDynamicsEncoder(modelRevision: Int, options: SteelOptions) -> (any SteelMetalDynamicsEncoder)? {
        guard matches(modelRevision: modelRevision, options: options) else { return nil }
        return dynamicsEncoder
    }

    func activeFullStepEncoder(modelRevision: Int, options: SteelOptions) -> (any SteelMetalFullStepEncoder)? {
        guard matchesFullStep(modelRevision: modelRevision, options: options) else { return nil }
        return fullStepEncoder
    }

    func activeResponsePipeline(modelRevision: Int, options: SteelOptions) -> MTLComputePipelineState? {
        guard matchesConstraint(modelRevision: modelRevision, options: options) else { return nil }
        return responsePipeline
    }

    func activeGsSolveSpecialization(modelRevision: Int, options: SteelOptions) -> SteelMetalCompiledGsSolve? {
        guard matchesConstraint(modelRevision: modelRevision, options: options) else { return nil }
        return gsSolveSpecialization
    }
}

/// Zero-copy Metal buffer context passed to an optional compiled full-step kernel hook
/// installed directly on `SteelMetalSolver` for contact-free batched rollouts.
public struct SteelMetalCompiledFullStepContext {
    public let encoder: MTLComputeCommandEncoder
    public let steps: Int
    public let dt: Float
    public let worldCount: Int
    public let modelRevision: Int
    public let gravity: F3
    public let iterations: Int
    public let options: SteelOptions
    public let optionsStamp: SteelMetalFullStepOptionsStamp
    public let bQ: MTLBuffer
    public let bQd: MTLBuffer
    public let bControls: MTLBuffer
    public let bPositionLambda: MTLBuffer
    public let maxRowsPerWorld: Int

    public init(
        encoder: MTLComputeCommandEncoder,
        steps: Int,
        dt: Float,
        worldCount: Int,
        modelRevision: Int,
        gravity: F3,
        iterations: Int,
        options: SteelOptions = SteelOptions(),
        bQ: MTLBuffer,
        bQd: MTLBuffer,
        bControls: MTLBuffer,
        bPositionLambda: MTLBuffer,
        maxRowsPerWorld: Int
    ) {
        self.encoder = encoder
        self.steps = steps
        self.dt = dt
        self.worldCount = worldCount
        self.modelRevision = modelRevision
        self.gravity = gravity
        self.iterations = iterations
        self.options = options
        self.optionsStamp = SteelMetalFullStepOptionsStamp(options: options)
        self.bQ = bQ
        self.bQd = bQd
        self.bControls = bControls
        self.bPositionLambda = bPositionLambda
        self.maxRowsPerWorld = maxRowsPerWorld
    }
}
