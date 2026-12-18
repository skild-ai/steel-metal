// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import simd

/// Shared runtime step scalars derived from `SteelOptions` and mutable solver state.
///
/// Both `SteelMetalSolver` and `ColoredSolver` populate their device parameter blocks from this
/// struct instead of translating solver options independently.
struct SteelCommonStepParameters {
    var dt: Float
    var iterations: UInt32
    var baumgarte: Float
    var contactBeta: Float
    var maxDepenetration: Float
    var gravity: SIMD3<Float>
    var warmStartScale: Float
    var regularization: Float
    var relaxation: Float
    var restitutionSpeed: Float
    var speculativeScale: Float
    var contactGap: Float
    var frictionGap: Float
    var convergenceEpsilon: Float

    init(
        dt: Float,
        iterations: Int,
        contactHertz: Float,
        gravity: SIMD3<Float>,
        options: SteelOptions,
        maxDepenetration: Float? = nil,
        velocityIterations: Int? = nil,
        sampleSubsteps: Int = 1
    ) {
        self.dt = dt
        self.iterations = UInt32(iterations)
        self.baumgarte = options.beta
        let frequency = SteelContactFrequency.weights(
            hertz: Double(contactHertz.isFinite ? max(contactHertz, 0) : 0),
            dt: Double(dt),
            iterations: iterations,
            velocityIterations: velocityIterations ?? options.velocityIterations,
            sampleSubsteps: sampleSubsteps,
            fallbackBeta: options.beta)
        self.contactBeta = frequency.contactBeta
        self.maxDepenetration = maxDepenetration ?? options.maxDepenetrationVelocity
        self.gravity = gravity
        self.warmStartScale = options.contactWarmStart ? options.contactWarmStartDecay : 0
        self.regularization = frequency.regularization
        self.relaxation = options.omega
        self.restitutionSpeed = options.restitutionVelocityThreshold
        self.speculativeScale = options.contactSpeculativeScale
        self.contactGap = min(options.contactGapGate, .greatestFiniteMagnitude)
        self.frictionGap = min(max(options.contactFrictionGapMax, -.greatestFiniteMagnitude), .greatestFiniteMagnitude)
        self.convergenceEpsilon = max(options.convergenceEpsilon, 0)
    }
}

/// Shared runtime gravity state (uniform, per-world overrides, or authored per-world table).
struct SteelGravityState {
    var uniform: SIMD3<Float>
    var worldOverrides: [SIMD3<Float>] = []
    var usesAuthored: Bool = false

    init(uniform: SIMD3<Float>, usesAuthored: Bool = false) {
        self.uniform = uniform
        self.usesAuthored = usesAuthored
    }

    /// Gravity mode word packed into device step parameters:
    /// `-1` for authored per-world table, `1` for runtime per-world overrides, `0` for uniform.
    var modeWord: Float {
        usesAuthored ? -1 : (worldOverrides.isEmpty ? 0 : 1)
    }

    func worldGravity(_ world: Int) -> SIMD3<Float> {
        worldOverrides.isEmpty ? uniform : worldOverrides[world]
    }

    /// Apply a new uniform vector and optional per-world overrides, returning every world whose
    /// effective gravity changed (or all worlds when transitioning away from authored per-world
    /// gravity).
    mutating func apply(_ newUniform: SIMD3<Float>, overrides: [SIMD3<Float>], worldCount: Int) -> [Int] {
        var changed: [Int] = []
        changed.reserveCapacity(worldCount)
        for world in 0..<worldCount {
            let old = worldOverrides.isEmpty ? uniform : worldOverrides[world]
            let next = overrides.isEmpty ? newUniform : overrides[world]
            if usesAuthored || old != next {
                changed.append(world)
            }
        }
        usesAuthored = false
        uniform = newUniform
        worldOverrides = overrides
        return changed
    }
}

/// Shared runtime tuning (iterations, contact frequency, and gravity) across solver backends.
///
/// Each solver backend provides only its synchronization and device-buffer write hooks; validation,
/// no-op short-circuits, and changed-world detection live here once.
protocol SteelRuntimeConfigurableSolver: AnyObject {
    var runtimeWorldCount: Int { get }
    var runtimeIterations: Int { get set }
    var iterationsAreAdjustable: Bool { get }
    var runtimeContactHertz: Float { get set }
    var contactHertzIsAdjustable: Bool { get }
    var gravityState: SteelGravityState { get set }

    func prepareForRuntimeChange() throws
    func prepareForUniformGravityChange()
    func applyGravityChange(changedWorlds: [Int])
    func makeLockedOptionError(_ message: String) -> Error
}

extension SteelRuntimeConfigurableSolver {
    var iterationsAreAdjustable: Bool { true }
    var contactHertzIsAdjustable: Bool { true }
    func prepareForUniformGravityChange() {}
    func makeLockedOptionError(_ message: String) -> Error {
        SteelConfigurationError.unsupported(message)
    }

    func setRuntimeIterations(_ count: Int) throws {
        guard count >= 1 else {
            throw SteelConfigurationError.unsupported("iterations must be positive")
        }
        guard count != runtimeIterations else { return }
        guard iterationsAreAdjustable else {
            throw makeLockedOptionError("this scene compiles its iteration count into its kernels")
        }
        try prepareForRuntimeChange()
        runtimeIterations = count
    }

    func setRuntimeContactHertz(_ value: Float) throws {
        guard value.isFinite, value >= 0 else {
            throw SteelConfigurationError.unsupported("contact frequency must be finite and nonnegative")
        }
        guard value != runtimeContactHertz else { return }
        guard value == 0 || contactHertzIsAdjustable else {
            throw makeLockedOptionError("contact_hertz requires compliance, adhesion, and coupled friction to be off")
        }
        try prepareForRuntimeChange()
        runtimeContactHertz = value
    }

    func setRuntimeWorldGravity(_ vectors: [SIMD3<Float>]) throws {
        let overrides = try steelGravityOverrides(vectors, worlds: runtimeWorldCount)
        try prepareForRuntimeChange()
        let changed = gravityState.apply(vectors[0], overrides: overrides, worldCount: runtimeWorldCount)
        applyGravityChange(changedWorlds: changed)
    }

    func setRuntimeUniformGravity(_ value: SIMD3<Float>) {
        prepareForUniformGravityChange()
        let changed = gravityState.apply(value, overrides: [], worldCount: runtimeWorldCount)
        applyGravityChange(changedWorlds: changed)
    }
}

extension SteelCPUSolver: SteelRuntimeConfigurableSolver {
    var runtimeWorldCount: Int { model.worldCount }
    var runtimeIterations: Int {
        get { options.iterations }
        set { options.iterations = newValue }
    }
    var runtimeContactHertz: Float {
        get { options.contactHertz }
        set { options.contactHertz = newValue }
    }
    func prepareForRuntimeChange() throws {}
    func applyGravityChange(changedWorlds: [Int]) {
        let overrides = gravityState.worldOverrides
        articulationGravities = overrides.isEmpty ? [] : model.articulationWorld.map { overrides[Int($0)] }
    }
}

extension SteelMetalSolver: SteelRuntimeConfigurableSolver {
    var runtimeWorldCount: Int { model.worldCount }
    var runtimeIterations: Int {
        get { options.iterations }
        set { options.iterations = newValue }
    }
    var runtimeContactHertz: Float {
        get { options.contactHertz }
        set { options.contactHertz = newValue }
    }
    func prepareForRuntimeChange() throws {}
    func applyGravityChange(changedWorlds: [Int]) {
        let table = bModel["worldGravity"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        if options.sleepEnabled && !changedWorlds.isEmpty {
            let changedSet = Set(changedWorlds)
            let states = bSleepState.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
            let asleep = bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)
            for art in model.articulationWorld.indices where changedSet.contains(Int(model.articulationWorld[art])) {
                states[art].x = 0
                states[art].y = max(states[art].y, 1)
                asleep[art] = 0
            }
        }
        let overrides = gravityState.worldOverrides
        if !overrides.isEmpty {
            for (art, world) in model.articulationWorld.enumerated() {
                table[art] = SIMD4(overrides[Int(world)], 0)
            }
        }
    }
}

extension SteelResidentSolver: SteelRuntimeConfigurableSolver {
    var runtimeWorldCount: Int { model.worldCount }
    var runtimeIterations: Int {
        get { options.iterations }
        set {
            options.iterations = newValue
            solver.options.iterations = newValue
        }
    }
    var runtimeContactHertz: Float {
        get { options.contactHertz }
        set {
            options.contactHertz = newValue
            solver.options.contactHertz = newValue
        }
    }
    var gravityState: SteelGravityState {
        get { solver.gravityState }
        set { solver.gravityState = newValue }
    }
    func prepareForRuntimeChange() throws {
        try synchronize()
    }
    func applyGravityChange(changedWorlds: [Int]) {
        solver.applyGravityChange(changedWorlds: changedWorlds)
    }
}
