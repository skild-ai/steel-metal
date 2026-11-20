import Foundation
import SteelMetal
import SteelScene
import SteelSceneIO

/// Newton `SolverSteel` constructor defaults, by option name, as `solver_options_effective` reports
/// them (Newton a7a32688, `solvers/steel/solver_steel.py` `SolverSteel.__init__`). A scene option that
/// the compiler does not map must equal its default here, else the compiler rejects it.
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
        "propagation_color_order": .string("contact"),
        "friction_combine": .string("average"),
        "restitution_combine": .string("average"),
        "free_rigid_torsional_friction": .null,
        "free_rigid_rolling_friction": .null,
        "nesterov_momentum": .bool(false),
        // sim.js spellings of the same switches.
        "contact_response": .string("immediate"),
        "enable_torsional_rolling_friction": .bool(false),
        "contact_warmstart_scale": .number(1.0),
    ]

    /// Options that only change capacity, scheduling of host work, diagnostics or memory reuse, not
    /// the trajectory. They are accepted with any value.
    static let nonPhysical: Set<String> = [
        "substeps", "articulation_constraint_max", "free_body_constraint_max",
        "propagation_constraint_max", "warn_constraint_overflow", "row_watermark", "parallel_tree",
        "reuse_kinematics", "use_parallel_streams", "double_buffer", "deterministic",
        "contact_torsion_device", "propagation_cached_response", "propagation_cached_response_body_max",
        "body_pair_cell_size",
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
        let raw = scene.solver.raw
        // Newton's integration and contact/limit treatment (semi-implicit Euler, no diagonal load,
        // Steel's bias without impact targets, speed-aware limit gate); scene values override below.
        var o = SteelOptions.newtonSteel
        func number(_ key: String) -> Double? { raw[key]?.doubleValue }
        func bool(_ key: String) -> Bool? { raw[key]?.boolValue }
        func string(_ key: String) -> String? { raw[key]?.stringValue }
        func reject(_ key: String, _ why: String) throws {
            try report(SceneCompileIssue(.solverOption, "solver.\(key)", why))
        }

        o.iterations = scene.document.iterations
        if let sub = scene.solver.integer("iterations"), sub != scene.document.iterations {
            try reject(
                "iterations",
                "solver.iterations (\(sub)) differs from the top-level iterations (\(scene.document.iterations)); the top-level value is the one sim.js and the exporter use"
            )
        }
        o.velocityIterations = scene.solver.integer("velocity_iterations") ?? 0
        // Defaults that differ between Newton Steel and Steel: always written.
        o.contactRegularization = Float(number("contact_regularization") ?? 0)  // Steel 0.01
        o.beta = Float(number("baumgarte") ?? 0.2)  // Steel 0.1
        o.cfm = Float(number("cfm") ?? 1e-6)
        o.omega = Float(number("relaxation") ?? 1)
        o.restitutionVelocityThreshold = Float(number("restitution_velocity_threshold") ?? 0.5)
        o.contactSpeculativeScale = Float(number("contact_speculative_scale") ?? 1)  // Steel 1.5
        o.velocityLimitActivationFraction = Float(number("velocity_limit_activation_fraction") ?? 0)  // Steel 0.9
        o.massMatrixInterval = max(scene.solver.integer("update_mass_matrix_interval") ?? 1, 1)
        o.sleepEnabled = bool("enable_sleeping") ?? false
        o.sleepLinearSpeed = Float(number("sleep_linear_threshold") ?? 0.05)  // Steel 0.004
        o.sleepAngularSpeed = Float(number("sleep_angular_threshold") ?? 0.15)  // Steel 0.04
        o.sleepSteps = max(Int(((number("sleep_quiet_time") ?? 0.5) / dt).rounded(.up)), 1)
        o.sleepQuietTime = Float(number("sleep_quiet_time") ?? 0.5)
        // Steel bounds depenetration per body only when authored (default unbounded); Steel caps it
        // globally at 1 m/s. A large finite value keeps the shader's fast-math away from infinities.
        o.maxDepenetrationVelocity = SceneCompiler.unboundedDepenetrationVelocity

        let legacyColored = string("contact_response") == "propagation_colored"
        let solveMode = string("solve_mode") ?? (legacyColored ? "colored" : "serial")
        switch solveMode {
        case "serial": break
        case "colored" where acceptsColoredSolveMode: break
        case "colored": try reject("solve_mode", SceneCompiler.coloredUnsupported)
        case let other: try reject("solve_mode", "unknown solve mode \"\(other)\"")
        }
        let colored = solveMode == "colored" && acceptsColoredSolveMode
        if legacyColored && !colored {
            try reject("contact_response", SceneCompiler.coloredUnsupported)
        }
        var response = string("articulated_contact_response") ?? (colored ? "propagation" : "immediate")
        if colored && response != "propagation" {
            try reject("articulated_contact_response", "colored solve mode requires propagation")
            response = "propagation"
        }
        try applyArticulatedContactResponse(response, to: &o, report: report)
        if !colored && response == "propagation" && o.sleepEnabled {
            try reject("enable_sleeping", "sleeping with propagation requires the colored solver")
            o.sleepEnabled = false
        }
        o.nesterovMomentum = bool("nesterov_momentum") ?? false
        o.propagationSameArticulationRows = bool("propagation_same_articulation_rows") ?? false
        o.enableBilateralPreelimination = bool("enable_bilateral_preelimination") ?? false
        o.bilateralPreeliminationIncludeMimics = bool("bilateral_preelimination_include_mimics") ?? true
        if o.nesterovMomentum && ((!colored && response != "immediate") || (string("row_schedule") ?? "interleaved") != "interleaved") {
            try reject("nesterov_momentum", "requires immediate response and row_schedule='interleaved'")
            o.nesterovMomentum = false
        }
        if o.propagationSameArticulationRows && response != "propagation" {
            try reject("propagation_same_articulation_rows", "requires articulated_contact_response='propagation'")
            o.propagationSameArticulationRows = false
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
        let coupled = o.frictionModel != .newtonFixedNormal
        if let beta = raw["friction_anchor_beta"], !beta.isNull {
            guard let value = beta.doubleValue, value.isFinite, value >= 0 else {
                try reject("friction_anchor_beta", "friction_anchor_beta must be finite and non-negative, got \(beta)")
                return CompiledSolverSettings(
                    solveMode: colored ? .colored : .serial, options: o, articulatedContactResponse: response,
                    jointLimits: false, jointVelocityLimits: false, restitution: true,
                    driveMode: "augmented")
            }
            if coupled && value > 0 {
                try reject("friction_anchor_beta", "coupled friction requires point friction with friction_anchor_beta=0")
            } else {
                o.frictionAnchorBeta = Float(value)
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
        o.contactSharedAnchor = bool("contact_shared_anchor") ?? false
        o.contactFrictionSharedAnchor = bool("contact_friction_shared_anchor") ?? false
        let frictionScale = number("contact_friction_scale") ?? 1
        if !(frictionScale.isFinite && frictionScale >= 0) {
            try reject(
                "contact_friction_scale", "contact_friction_scale must be finite and non-negative, got \(frictionScale)"
            )
        }

        let velocityDriveMode = string("velocity_drive_mode") ?? "freeze"
        if velocityDriveMode != "freeze" && velocityDriveMode != "active" {
            try reject("velocity_drive_mode", "unknown velocity drive mode \(velocityDriveMode)")
        }
        o.activeVelocityDrives = velocityDriveMode == "active"
        let driveMode = string("drive_mode") ?? "augmented"
        if driveMode != "augmented" && driveMode != "rows" {
            try reject("drive_mode", "unknown drive mode \"\(driveMode)\"")
        }
        if driveMode == "rows" {
            // Steel: drive rows act inside the solve, so every finite limit keeps its row.
            o.jointLimitActivationGap = .infinity
            o.jointLimitActivationSpeedScale = 0
        }

        let mapped: Set<String> = [
            "iterations", "velocity_iterations", "contact_regularization", "baumgarte", "cfm",
            "relaxation", "restitution_velocity_threshold", "contact_speculative_scale",
            "velocity_limit_activation_fraction", "update_mass_matrix_interval", "enable_sleeping",
            "sleep_linear_threshold", "sleep_angular_threshold", "sleep_quiet_time", "solve_mode",
            "articulated_contact_response", "contact_response", "drive_mode", "velocity_drive_mode", "enable_joint_limits",
            "enable_joint_velocity_limits", "enable_restitution", "friction_mode", "friction_anchor_beta",
            "friction_combine", "restitution_combine", "contact_friction_scale",
            "free_rigid_torsional_friction", "free_rigid_rolling_friction",
            "contact_shared_anchor", "contact_friction_shared_anchor",
            "enable_joint_friction", "nesterov_momentum", "propagation_same_articulation_rows",
            "enable_bilateral_preelimination", "bilateral_preelimination_include_mimics",
        ]
        for key in raw.keys.sorted() where !mapped.contains(key) && !SteelDefaults.nonPhysical.contains(key) {
            guard let def = SteelDefaults.values[key] else {
                try reject(key, "unknown Steel option; its effect cannot be mapped")
                continue
            }
            let value = raw[key]!
            let matches: Bool
            switch def {
            case .bool(let b): matches = value.boolValue == b
            case .number(let x): matches = value.doubleValue.map { abs($0 - x) <= 1e-12 * max(1, abs(x)) } ?? false
            case .string(let s): matches = value.stringValue == s
            case .null: matches = value.isNull
            }
            if !matches {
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

    /// Newton's `solve_mode="colored"` (and sim.js's `contact_response="propagation_colored"`):
    /// a scene compiled to a model runs the serial sweep; the colored step runs the scene folder
    /// itself (`ColoredSolver`).
    static let coloredUnsupported =
        "solve_mode \"colored\" is not supported for a scene compiled to a model: the colored step packs the scene itself (steel-viewer scene <folder> --mode colored)"

    /// Newton's `articulated_contact_response`: "immediate" or "propagation" (with the serial sweep).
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
