// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SteelCore
import SteelMetal

/// The solver settings a running session can change: what the settings panel edits and
/// `SimulationSession.apply(_:)` applies.
///
/// Substeps and iteration counts apply from the next frame. The backend, the
/// articulated contact response, the options preset and gravity rebuild the solver from the current
/// state (positions and velocities are kept; warm starts and other solver history are cleared).
public struct SimulationSettings: Equatable, Sendable {
    /// Which `SteelOptions` the iteration counts are applied to.
    public enum Preset: String, CaseIterable, Sendable {
        /// The options the content was loaded with (the demo's or the scene's).
        case loaded
        /// Newton `SolverSteel`'s defaults (`SteelOptions.newtonSteel`).
        case newtonSteel
    }

    /// Solver substeps per frame; a positive multiple of the content's control substeps.
    public var substeps: Int
    public var iterations: Int
    public var velocityIterations: Int
    /// Serial sweeps on `backend`, or the colored step, which runs on Metal.
    public var mode: SteelSolveMode
    public var backend: SteelBackend
    public var articulatedContactResponse: SteelArticulatedContactResponse
    public var preset: Preset
    /// Multiplies the model's gravity (0 turns it off).
    public var gravityScale: Float
    /// Contact regularization (0 = hard contacts).
    public var contactRegularization: Float

    /// The content's own settings, in the mode it was loaded for, on `backend`.
    public init(content: SimulationContent, backend: SteelBackend) {
        substeps = content.substeps
        iterations = content.options.iterations
        velocityIterations = content.options.velocityIterations
        mode = content.mode
        self.backend = backend
        articulatedContactResponse = .immediate
        preset = .loaded
        gravityScale = 1
        contactRegularization = content.options.contactRegularization
    }

    public init(
        substeps: Int, iterations: Int, velocityIterations: Int, mode: SteelSolveMode = .serial, backend: SteelBackend,
        articulatedContactResponse: SteelArticulatedContactResponse, preset: Preset = .loaded, gravityScale: Float = 1,
        contactRegularization: Float = 0
    ) {
        self.substeps = substeps
        self.iterations = iterations
        self.velocityIterations = velocityIterations
        self.mode = mode
        self.backend = backend
        self.articulatedContactResponse = articulatedContactResponse
        self.preset = preset
        self.gravityScale = gravityScale
        self.contactRegularization = contactRegularization
    }

    /// What steps the scene, for the status line.
    public var solverName: String { mode == .colored ? mode.rawValue : backend.description }

    public static let iterationRange = 1...64
    public static let velocityIterationRange = 0...32
    public static let substepRange = 1...32
    public static let gravityScales: ClosedRange<Float> = 0...2
    public static let regularizationRange: ClosedRange<Float> = 0...1

    /// The substep counts the content allows: multiples of its control period, up to 32.
    public static func substepChoices(controlSubsteps: Int) -> [Int] {
        Array(stride(from: max(controlSubsteps, 1), through: substepRange.upperBound, by: max(controlSubsteps, 1)))
    }

    /// Whether going from `old` to these settings needs a new solver.
    public func rebuildsSolver(from old: SimulationSettings) -> Bool {
        mode != old.mode || backend != old.backend || articulatedContactResponse != old.articulatedContactResponse
            || preset != old.preset || gravityScale != old.gravityScale
    }

    /// The solver options: the preset's, with these iteration counts and regularization.
    public func options(loaded: SteelOptions) -> SteelOptions {
        var options = preset == .newtonSteel ? SteelOptions.newtonSteel : loaded
        options.iterations = iterations
        options.velocityIterations = velocityIterations
        options.contactRegularization = contactRegularization
        return options
    }

    /// The model with gravity scaled.
    public func model(_ model: SteelModel) -> SteelModel {
        guard gravityScale != 1 else { return model }
        var scaled = model
        scaled.gravity = model.gravity * gravityScale
        return scaled
    }

    /// Settings the session accepts: counts in range and substeps a multiple of the control period.
    public func validate(controlSubsteps: Int) throws {
        guard Self.substepRange.contains(substeps), substeps % max(controlSubsteps, 1) == 0 else {
            throw ViewerError.invalidArgument(
                "substeps must be a multiple of \(controlSubsteps) between 1 and \(Self.substepRange.upperBound)")
        }
        guard Self.iterationRange.contains(iterations), Self.velocityIterationRange.contains(velocityIterations) else {
            throw ViewerError.invalidArgument(
                "iterations must be in \(Self.iterationRange), velocity iterations in \(Self.velocityIterationRange)")
        }
        guard gravityScale.isFinite, Self.gravityScales.contains(gravityScale) else {
            throw ViewerError.invalidArgument("gravity scale must be in \(Self.gravityScales)")
        }
        guard contactRegularization.isFinite, contactRegularization >= 0 else {
            throw ViewerError.invalidArgument("contact regularization must be finite and nonnegative")
        }
    }
}
