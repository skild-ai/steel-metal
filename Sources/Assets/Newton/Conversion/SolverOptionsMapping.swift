// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Solver
import Scene

extension SceneSolverOptions {
    var hasExplicitResponse: Bool {
        string("articulated_contact_response") != nil
            || string("contact_response") == "propagation_colored"
            || string("contact_response") == "immediate"
    }

    // Scene folders can use sim.js's contact_response.
    var newtonSelectors: (mode: String, response: String) {
        let response = string("articulated_contact_response")
            ?? (string("contact_response") == "immediate" ? "immediate" : nil)
        if response == "propagation_colored" { return ("colored", "propagation") }
        let mode = string("solve_mode") ?? (string("contact_response") == "propagation_colored" ? "colored" : "serial")
        return (mode, response ?? (mode == "colored" ? "propagation" : "immediate"))
    }
}

extension SteelScene {
    var requiresImmediateClosures: Bool {
        guard let metal = document.metalSolver,
            metal["closureDirectSolve"]?.boolValue == true || metal["closureEigenbasis"]?.boolValue == true
        else { return false }
        return joints.articulation.contains { $0 < 0 }
    }

    /// Response when a tool opens this folder in colored mode. A colored scene's
    /// own selector takes precedence over the mode default.
    public var coloredResponse: SteelArticulatedContactResponse {
        let selectors = solver.newtonSelectors
        if selectors.mode == "colored" && solver.hasExplicitResponse {
            return selectors.response == "immediate" ? .immediate : .propagation
        }
        return requiresImmediateClosures ? .immediate : .propagation
    }

    func validateTorsionDevice(propagation: Bool) throws {
        let key = "contact_torsion_device"
        if let value = solver.raw[key], value.boolValue == nil {
            throw SceneCompileError.unsupported(.init(.solverOption, "solver." + key, "expected a boolean"))
        }
        var active = false
        for (i, shape) in shapes.enumerated() where (shape.torsionRadius ?? 0) != 0 {
            guard SteelContactTorsion.validRadius(shape.torsionRadius!) else {
                throw SceneCompileError.unsupported(.init(.contactMaterial, "shapes[\(i)].torsion_radius", SteelContactTorsion.invalidRadius))
            }
            guard shape.isPlane || shapeHull[i] != nil || shapeMesh[i] != nil else {
                throw SceneCompileError.unsupported(.init(.contactMaterial, "shapes[\(i)].torsion_radius",
                    "torsional patch radius requires supported collision geometry"))
            }
            active = true
        }
        guard active else { return }
        if solver.bool(key) == false {
            throw SceneCompileError.unsupported(.init(.solverOption, "solver." + key,
                "contact_torsion_device=false requests host torsion grouping; Metal implements device grouping only"))
        }
        guard propagation else { return }
        // Native scene folders without Newton solver selectors use Metal device grouping intrinsically.
        let newtonSelector = solver.raw["articulated_contact_response"] != nil || solver.raw["solve_mode"] != nil
        if newtonSelector && solver.bool(key) != true {
            throw SceneCompileError.unsupported(.init(.solverOption, "solver." + key,
                "articulated propagation torsion requires contact_torsion_device=true"))
        }
    }
}



/// Defaults for Newton solver options without a native mapping. Strict import accepts
/// their default values and reports an unsupported nondefault value.
enum SteelDefaults {
    enum Value: Equatable {
        case bool(Bool), number(Double), string(String), null
    }

    static let values: [String: Value] = [
        "solve_mode": .string("serial"),
        "iterations": .number(12),
        "baumgarte": .number(0.2),
        "cfm": .number(1e-6),
        "relaxation": .number(1.0),
        "update_mass_matrix_interval": .number(1),
        "enable_joint_limits": .bool(false),
        "joint_limit_activation_gap": .null,
        "enable_joint_velocity_limits": .bool(false),
        "velocity_limit_activation_fraction": .number(0.0),
        "enable_joint_friction": .bool(false),
        "drive_mode": .string("augmented"),
        "fuse_joint_velocity_limits": .bool(true),
        "enable_bilateral_preelimination": .bool(false),
        "bilateral_preelimination_include_mimics": .bool(true),
        "friction_anchor_beta": .number(0.2),
        "contact_hertz": .number(0.0),
        "contact_damping_ratio": .number(1.0),
        "contact_regularization": .number(0.0),
        "velocity_iterations": .number(0),
        "velocity_drive_mode": .string("freeze"),
        "row_schedule": .string("interleaved"),
        "friction_mode": .string("fixed_normal"),
        "contact_warmstart": .bool(false),
        "contact_warmstart_decay": .number(1.0),
        "enable_restitution": .bool(true),
        "restitution_velocity_threshold": .number(0.5),
        "contact_speculative_scale": .number(1.0),
        "contact_gap_gate": .null,
        "contact_friction_scale": .number(1.0),
        "contact_friction_position_iterations": .number(-1),
        "contact_friction_gap_max": .null,
        "contact_shared_anchor": .bool(false),
        "contact_friction_shared_anchor": .bool(false),
        "contact_compliance": .bool(false),
        "enable_sleeping": .bool(false),
        "sleep_linear_threshold": .number(0.05),
        "sleep_angular_threshold": .number(0.15),
        "sleep_quiet_time": .number(0.5),
        "sleep_skip_constraints": .bool(true),
        "articulated_contact_response": .string("immediate"),
        "propagation_same_articulation_rows": .bool(false),
        "friction_combine": .string("average"),
        "restitution_combine": .string("average"),
        "free_rigid_torsional_friction": .null,
        "free_rigid_rolling_friction": .null,
        "nesterov_momentum": .bool(false),
        // Geometric contact matching is not provided; history uses the producer's contact identities.
        "contact_matching": .string("disabled"),
        "contact_matching_pos_threshold": .number(0.0005),
        "contact_matching_normal_dot_threshold": .number(0.995),
        "contact_matching_body_frame": .bool(false),
        // Heightfields are not supported, so their contact reduction cannot be switched off.
        "reduce_heightfield_contacts": .bool(true),
        // sim.js spellings of the same switches.
        "contact_response": .string("immediate"),
        "enable_torsional_rolling_friction": .bool(false),
        "torsional_rolling_friction_cone": .string("elliptic"),
        "torsional_rolling_friction_creep_speed": .number(0.0),
        "contact_warmstart_scale": .number(1.0),
    ]

    static func matches(_ value: JSONValue, _ def: Value) -> Bool {
        switch def {
        case .bool(let b): return value.boolValue == b
        case .number(let x): return value.doubleValue.map { abs($0 - x) <= 1e-12 * max(1, abs(x)) } ?? false
        case .string(let s): return value.stringValue == s
        case .null: return value.isNull
        }
    }

    /// Options that only change capacity, scheduling of host work, diagnostics or memory reuse, not
    /// the trajectory. They are accepted with any value.
    static let nonPhysical: Set<String> = [
        "substeps", "articulation_constraint_max", "free_body_constraint_max",
        "propagation_constraint_max", "warn_constraint_overflow", "row_watermark", "parallel_tree",
        "reuse_kinematics", "use_parallel_streams", "double_buffer",
        "propagation_cached_response", "propagation_cached_response_body_max",
    ]
}

/// What the compiler decided about the solver options of a scene.
public struct CompiledSolverSettings: Sendable {
    public var solveMode: SteelSolveMode = .serial
    /// Solver options with every Newton-vs-Steel default difference set explicitly.
    public var options: SteelOptions
    /// Newton's `articulated_contact_response` ("immediate" or "propagation").
    public var articulatedContactResponse: String
    /// Joint position limits are compiled (`enable_joint_limits`).
    public var jointLimits: Bool
    /// Joint velocity limits are compiled (`enable_joint_velocity_limits`).
    public var jointVelocityLimits: Bool
    /// Restitution coefficients are compiled (`enable_restitution`).
    public var restitution: Bool
    /// `drive_mode`: "augmented" (implicit PD, explicit part clamped) or "rows".
    public var driveMode: String
    /// `contact_friction_scale`: factor on every shape's friction coefficient.
    public var frictionScale: Double = 1
    /// Dry joint friction is compiled (`enable_joint_friction`).
    public var jointFriction: Bool = false
}

extension SceneCompiler {
    /// Maps the scene's `solver` object (and top-level `iterations`) onto Steel options. `dt` is the
    /// substep length; `report` throws in strict mode.
    static func solverSettings(
        _ scene: SteelScene, dt: Double, acceptsColoredSolveMode: Bool = false,
        report: (SceneCompileIssue) throws -> Void
    ) throws -> CompiledSolverSettings {
        var solver = scene.solver
        if solver.newtonSelectors.mode == "colored", scene.coloredResponse == .immediate {
            solver.raw["articulated_contact_response"] = .string("immediate")
        }
        var settings = try solverSettings(
            solver, iterations: scene.document.iterations, dt: dt,
            acceptsColoredSolveMode: acceptsColoredSolveMode, report: report)
        try scene.validateTorsionDevice(
            propagation: settings.articulatedContactResponse == "propagation"
                || scene.solver.string("contact_response") == "propagation_colored")
        if let overrides = scene.document.metalSolver {
            settings.options = try SceneFolderSolver.applying(overrides, to: settings.options)
        }
        return settings
    }

    static func solverSettings(
        _ solver: SceneSolverOptions, iterations: Int, dt: Double, acceptsColoredSolveMode: Bool = false,
        report: (SceneCompileIssue) throws -> Void
    ) throws -> CompiledSolverSettings {
        let raw = solver.raw
        // SteelOptions' defaults are Newton SolverSteel's; scene values override below.
        var o = SteelOptions()
        func number(_ key: String) -> Double? { raw[key]?.doubleValue }
        func bool(_ key: String) -> Bool? { raw[key]?.boolValue }
        func string(_ key: String) -> String? { raw[key]?.stringValue }
        func reject(_ key: String, _ why: String) throws {
            try report(SceneCompileIssue(.solverOption, "solver.\(key)", why))
        }

        if let cap = number("speculative_contact_gap_max") {
            if cap >= 0 && Float(cap).isFinite { o.speculativeContactGapMax = Float(cap) }
            else { try reject("speculative_contact_gap_max", "must be finite and nonnegative") }
        }
        if let grouped = bool("body_pair_reduction") { o.contactReductionPolicy = grouped ? .spatialExtremes : .allWitnesses }
        if let cell = number("body_pair_cell_size") { o.contactReductionCellSize = Float(cell) }
        if let reason = o.contactPreparationError {
            throw SceneCompileError.unsupported(.init(.solverOption, "solver", reason))
        }
        o.iterations = iterations
        if let sub = solver.integer("iterations"), sub != iterations {
            try reject(
                "iterations",
                "solver.iterations (\(sub)) differs from the top-level iterations (\(iterations)); the top-level value is the one sim.js and the exporter use"
            )
        }
        o.fuseJointVelocityLimits = bool("fuse_joint_velocity_limits") ?? true
        o.velocityIterations = solver.integer("velocity_iterations") ?? 0
        o.beta = Float(number("baumgarte") ?? 0.2)  // Steel 0.1
        let explicitHertz = number("contact_hertz") ?? 0
        let legacyRegularization = number("contact_regularization") ?? 0
        if !explicitHertz.isFinite || explicitHertz < 0 {
            try reject("contact_hertz", "must be finite and nonnegative")
        } else if !legacyRegularization.isFinite || legacyRegularization < 0 {
            try reject("contact_regularization", "must be finite and nonnegative")
        } else if explicitHertz > 0 && legacyRegularization > 0 {
            try reject("contact_hertz", "cannot be combined with legacy contact_regularization > 0")
        } else if explicitHertz > 0 {
            o.contactHertz = Float(explicitHertz)
        } else if legacyRegularization > 0 {
            o.contactHertz = Float(SteelContactFrequency.hertzFromLegacyRegularization(
                legacyRegularization, dt: dt, beta: Double(o.beta)))
        } else {
            o.contactHertz = 0
        }
        o.cfm = Float(number("cfm") ?? 1e-6)
        o.omega = Float(number("relaxation") ?? 1)
        o.restitutionVelocityThreshold = Float(number("restitution_velocity_threshold") ?? 0.5)
        o.contactSpeculativeScale = Float(number("contact_speculative_scale") ?? 1)  // Steel 1.5
        o.velocityLimitActivationFraction = Float(number("velocity_limit_activation_fraction") ?? 0)  // Steel 0.9
        // `deterministic` is accepted and ignored: every run repeats bit for bit. So is
        // `propagation_color_order`: every colored scene colors its contacts the same way.
        if let interval = solver.integer("update_mass_matrix_interval"), interval >= 1 {
            o.massMatrixInterval = interval
        } else if raw["update_mass_matrix_interval"] != nil {
            try reject("update_mass_matrix_interval", "requires a positive integer")
        }
        o.sleepEnabled = bool("enable_sleeping") ?? false
        o.sleepLinearSpeed = Float(number("sleep_linear_threshold") ?? 0.05)  // Steel 0.004
        o.sleepAngularSpeed = Float(number("sleep_angular_threshold") ?? 0.15)  // Steel 0.04
        let sleepQuiet = number("sleep_quiet_time") ?? 0.5
        if !sleepQuiet.isFinite || sleepQuiet < 0 || !dt.isFinite || dt <= 0 || !(sleepQuiet / dt).isFinite {
            try reject("sleep_quiet_time", "must be finite and non-negative")
        } else {
            o.sleepSteps = max(Int(min((sleepQuiet / dt).rounded(.up), Double(Int32.max))), 1)
            o.sleepQuietTime = Float(sleepQuiet)
        }
        // Steel bounds depenetration per body only when authored (default unbounded); Steel caps it
        // globally at 1 m/s. A large finite value keeps the shader's fast-math away from infinities.
        o.maxDepenetrationVelocity = SceneCompiler.unboundedDepenetrationVelocity

        let legacyColored = string("contact_response") == "propagation_colored"
        let (solveMode, response) = solver.newtonSelectors
        let canColor = acceptsColoredSolveMode || response == "immediate"
        switch solveMode {
        case "serial": break
        case "colored" where canColor: break
        case "colored": try reject("solve_mode", SceneCompiler.coloredUnsupported)
        case let other: try reject("solve_mode", "unknown solve mode \"\(other)\"")
        }
        let colored = solveMode == "colored" && canColor
        if legacyColored && !colored {
            try reject("contact_response", SceneCompiler.coloredUnsupported)
        }
        // warn_constraint_overflow is accepted and ignored: the overflow flags report overflow.
        let capacityKeys = ["articulation_constraint_max", "free_body_constraint_max", "propagation_constraint_max"]
        if capacityKeys.contains(where: { raw[$0] != nil && raw[$0]?.isNull == false }) {
            func limit(_ index: Int, fallback: Int?) throws -> Int? {
                let key = capacityKeys[index]
                guard let value = raw[key], !value.isNull else { return fallback }
                guard let n = solver.integer(key), n > 0, n <= Int(UInt16.max) else {
                    try reject(key, "requires a positive packed row capacity")
                    return fallback
                }
                return n
            }
            var propagation = try limit(2, fallback: nil)
            if propagation != nil && response != "propagation" {
                try reject(capacityKeys[2], "requires the propagation contact response")
                propagation = nil
            }
            o.constraintFamilies = try SteelConstraintFamilyLimits(articulation: limit(0, fallback: 32)!,
                freeBody: limit(1, fallback: 512)!, propagation: propagation)
        }
        try applyArticulatedContactResponse(response, to: &o, report: report)
        if !colored && response == "propagation" && o.sleepEnabled {
            try reject("enable_sleeping", "sleeping with propagation requires the colored solver")
            o.sleepEnabled = false
        }
        o.nesterovMomentum = bool("nesterov_momentum") ?? false
        if o.nesterovMomentum && !colored && response != "immediate" {
            try reject("nesterov_momentum", "requires immediate response")
            o.nesterovMomentum = false
        }

        if let mode = string("friction_mode") {
            switch mode {
            case "fixed_normal": o.frictionModel = .newtonFixedNormal
            case "bisection": o.frictionModel = .newtonBisection
            case "bisection_desaxce": o.frictionModel = .newtonBisectionDeSaxce
            case "coulomb_newton": o.frictionModel = .newtonCoulombNewton
            default: try reject("friction_mode", "unknown friction mode \(mode)")
            }
        }
        o.contactCompliance = bool("contact_compliance") ?? false
        if o.contactCompliance && (!colored || response == "immediate") {
            try reject("contact_compliance", "immediate rigid contacts lack the per-contact hydroelastic material arrays required for compliance")
        }
        let coupled = o.frictionModel != .newtonFixedNormal
        if let beta = raw["friction_anchor_beta"], !beta.isNull {
            if let value = beta.doubleValue, value.isFinite, value >= 0 {
                if coupled && value > 0 {
                    try reject("friction_anchor_beta", "coupled friction requires point friction with friction_anchor_beta=0")
                } else {
                    o.frictionAnchorBeta = Float(value)
                }
            } else {
                try reject("friction_anchor_beta", "friction_anchor_beta must be finite and non-negative, got \(beta)")
            }
        }
        func combine(_ key: String) throws -> SteelMaterialCombine {
            switch string(key) ?? "average" {
            case "average": return .average
            case "min": return .min
            case "multiply": return .multiply
            case "max": return .max
            case let other:
                try reject(key, "unknown combine mode \"\(other)\" (average, min, multiply, max)")
                return .average
            }
        }
        o.frictionCombine = try combine("friction_combine")
        o.restitutionCombine = try combine("restitution_combine")
        for (key, apply) in [
            (
                "free_rigid_torsional_friction",
                { (o: inout SteelOptions, v: Float) in o.freeRigidTorsionalFriction = v }
            ),
            ("free_rigid_rolling_friction", { (o: inout SteelOptions, v: Float) in o.freeRigidRollingFriction = v }),
        ] {
            guard let value = raw[key], !value.isNull else { continue }
            if let x = value.doubleValue, x.isFinite, x >= 0 {
                apply(&o, Float(x))
            } else {
                try reject(key, "\(key) must be finite and non-negative [m], or null")
            }
        }
        if let value = number("contact_friction_position_iterations") {
            if let n = Int32(exactly: value), n >= -1 { o.contactFrictionPositionIterations = Int(n) }
            else { try reject("contact_friction_position_iterations", "expected -1 or a nonnegative 32-bit integer") }
        }
        o.contactFrictionGapMax = Float(number("contact_friction_gap_max") ?? .infinity)
        o.contactWarmStart = bool("contact_warmstart") ?? false
        o.contactWarmStartDecay = Float(number("contact_warmstart_decay") ?? 1)
        if !o.contactWarmStartDecay.isFinite || o.contactWarmStartDecay < 0 {
            try reject("contact_warmstart_decay", "expected a finite nonnegative scale")
        }
        if o.contactFrictionPositionIterations >= 0 && o.contactWarmStart {
            try reject("contact_friction_position_iterations", "requires contact_warmstart=false")
        }
        o.contactSharedAnchor = bool("contact_shared_anchor") ?? false
        o.contactFrictionSharedAnchor = bool("contact_friction_shared_anchor") ?? false
        let frictionScale = number("contact_friction_scale") ?? 1
        if !(frictionScale.isFinite && frictionScale >= 0) {
            try reject(
                "contact_friction_scale", "contact_friction_scale must be finite and non-negative, got \(frictionScale)"
            )
        }

        let driveMode = string("drive_mode") ?? "augmented"
        if driveMode != "augmented" && driveMode != "rows" {
            try reject("drive_mode", "unknown drive mode \"\(driveMode)\"")
        }
        if driveMode == "rows" {
            // Steel: drive rows act inside the solve, so every finite limit keeps its row.
            o.jointLimitActivationGap = .infinity
            o.jointLimitActivationSpeedScale = 0
        }

        if let value = number("joint_limit_activation_gap") {
            if value >= 0 {
                o.jointLimitActivationGap = Float(value)
                o.jointLimitActivationSpeedScale = 0
            } else { try reject("joint_limit_activation_gap", "expected a nonnegative distance") }
        }
        if let value = number("contact_gap_gate") {
            if Float(value).isFinite && value >= 0 { o.contactGapGate = Float(value) }
            else { try reject("contact_gap_gate", "expected a finite nonnegative distance") }
        }
        let mapped: Set<String> = [
            "speculative_contact_gap_max",
            "body_pair_reduction", "body_pair_cell_size",
            "fuse_joint_velocity_limits", "joint_limit_activation_gap", "contact_gap_gate",
            "iterations", "velocity_iterations", "contact_hertz", "contact_regularization", "baumgarte", "cfm",
            "relaxation", "restitution_velocity_threshold", "contact_speculative_scale",
            "velocity_limit_activation_fraction", "deterministic", "propagation_color_order",
            "update_mass_matrix_interval", "enable_sleeping",
            "sleep_linear_threshold", "sleep_angular_threshold", "sleep_quiet_time", "solve_mode",
            "articulated_contact_response", "contact_response", "drive_mode", "enable_joint_limits",
            "enable_joint_velocity_limits", "enable_restitution", "friction_mode", "friction_anchor_beta",
            "friction_combine", "restitution_combine", "contact_friction_scale",
            "contact_friction_position_iterations", "contact_friction_gap_max", "contact_warmstart", "contact_warmstart_decay",
            "free_rigid_torsional_friction", "free_rigid_rolling_friction",
            "contact_shared_anchor", "contact_friction_shared_anchor", "contact_torsion_device",
            "contact_compliance", "enable_joint_friction", "nesterov_momentum",
        ]
        for key in raw.keys.sorted() where !mapped.contains(key) && !SteelDefaults.nonPhysical.contains(key) {
            guard let def = SteelDefaults.values[key] else {
                try reject(key, "unknown Steel option; its effect cannot be mapped")
                continue
            }
            let value = raw[key]!
            if !SteelDefaults.matches(value, def) {
                try reject(key, "non-default value \(value) has no Steel counterpart (Steel default \(def))")
            }
        }
        return CompiledSolverSettings(
            solveMode: colored ? .colored : .serial, options: o, articulatedContactResponse: response,
            jointLimits: bool("enable_joint_limits") ?? false,
            jointVelocityLimits: bool("enable_joint_velocity_limits") ?? false,
            restitution: bool("enable_restitution") ?? true,
            driveMode: driveMode, frictionScale: frictionScale,
            jointFriction: bool("enable_joint_friction") ?? false)
    }

    /// The compiled solver accepts colored immediate. Propagation requires the packed solver.
    static let coloredUnsupported =
        "colored propagation requires ColoredSolver (steel-viewer scene <folder> --mode colored)"

    /// Newton's articulated contact response.
    static func applyArticulatedContactResponse(
        _ response: String, to options: inout SteelOptions,
        report: (SceneCompileIssue) throws -> Void
    ) throws {
        switch response {
        case "immediate":
            break
        case "propagation":
            // A solver construction parameter (CompiledScene.configuration), not an SteelOptions field.
            break
        default:
            try report(
                SceneCompileIssue(
                    .solverOption, "solver.articulated_contact_response",
                    "unknown articulated contact response \"\(response)\""))
        }
    }
}
