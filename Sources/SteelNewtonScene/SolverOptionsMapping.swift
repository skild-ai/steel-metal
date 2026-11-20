import Foundation
import SteelMetal
import SteelScene
import SteelSceneIO

extension SceneSolverOptions {
    // Newton accepts the prerelease aliases. Scene folders also use sim.js's contact_response.
    var newtonSelectors: (mode: String, response: String) {
        let response = string("articulated_contact_response")
        if response == "propagation_colored" { return ("colored", "propagation") }
        var mode = string("solve_mode") ?? (string("contact_response") == "propagation_colored" ? "colored" : "serial")
        if mode == "matrix_free" || mode == "split" { mode = "serial" }
        return (mode, response ?? (mode == "colored" ? "propagation" : "immediate"))
    }
}

extension SteelScene {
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
            guard shape.heightfield == nil, shape.isPlane || shapeHull[i] != nil else {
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

extension SceneSolverOptions {
    func matchPositionThreshold() throws -> Float {
        guard let value = number("contact_matching_pos_threshold") else { return SteelContactMatching.defaultPositionThreshold }
        let position = Float(value)
        guard value == 0 || position != 0 else {
            throw SceneCompileError.unsupported(.init(.solverOption, "solver.contact_matching_pos_threshold",
                                                      "value underflows the solver's Float distance"))
        }
        return position
    }
}

extension SteelRowSchedule {
    init?(newtonName: String) {
        switch newtonName {
        case "interleaved": self = .interleaved
        case "contact_then_internal": self = .contactThenInternal
        case "phased": self = .phased
        default: return nil
        }
    }
}

extension SteelPropagationColorOrder {
    init?(newtonName: String) {
        switch newtonName {
        case "contact": self = .contact
        case "longest_first": self = .longestFirst
        case "rotating": self = .rotating
        default: return nil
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

        if let cap = number("speculative_contact_gap_max") {
            if cap >= 0 && Float(cap).isFinite { o.speculativeContactGapMax = Float(cap) }
            else { try reject("speculative_contact_gap_max", "must be finite and nonnegative") }
        }
        if let value = string("contact_matching") {
            if let mode = SteelContactMatching(newton: value) { o.contactMatching = mode }
            else { throw SceneCompileError.unsupported(.init(.solverOption, "solver.contact_matching", "expected disabled, latest or sticky")) }
        }
        o.matchBodyFrame = bool("contact_matching_body_frame") ?? false
        o.matchPositionThreshold = try scene.solver.matchPositionThreshold()
        if let dot = number("contact_matching_normal_dot_threshold") { o.matchNormalDotThreshold = Float(dot) }
        if let grouped = bool("body_pair_reduction") { o.contactReductionPolicy = grouped ? .spatialExtremes : .allWitnesses }
        if let cell = number("body_pair_cell_size") { o.contactReductionCellSize = Float(cell) }
        if let reason = o.contactPreparationError {
            throw SceneCompileError.unsupported(.init(.solverOption, "solver", reason))
        }
        o.reduceHeightfieldContacts = bool("reduce_heightfield_contacts") ?? true
        o.iterations = scene.document.iterations
        if let sub = scene.solver.integer("iterations"), sub != scene.document.iterations {
            try reject(
                "iterations",
                "solver.iterations (\(sub)) differs from the top-level iterations (\(scene.document.iterations)); the top-level value is the one sim.js and the exporter use"
            )
        }
        o.fuseJointVelocityLimits = bool("fuse_joint_velocity_limits") ?? true
        o.velocityIterations = scene.solver.integer("velocity_iterations") ?? 0
        // Defaults that differ between Newton Steel and Steel: always written.
        o.contactRegularization = Float(number("contact_regularization") ?? 0)  // Steel 0.01
        o.beta = Float(number("baumgarte") ?? 0.2)  // Steel 0.1
        o.cfm = Float(number("cfm") ?? 1e-6)
        o.omega = Float(number("relaxation") ?? 1)
        o.restitutionVelocityThreshold = Float(number("restitution_velocity_threshold") ?? 0.5)
        o.contactSpeculativeScale = Float(number("contact_speculative_scale") ?? 1)  // Steel 1.5
        o.velocityLimitActivationFraction = Float(number("velocity_limit_activation_fraction") ?? 0)  // Steel 0.9
        if let value = scene.solver.integer("deterministic"), let rawMode = Int32(exactly: value),
           let mode = SteelDeterminism(rawValue: rawMode) {
            o.deterministic = mode
        } else if raw["deterministic"] != nil {
            try reject("deterministic", "expected NOT_GUARANTEED (0) or RUN_TO_RUN (1)")
        }
        if let interval = scene.solver.integer("update_mass_matrix_interval"), interval >= 1 {
            o.massMatrixInterval = interval
        } else if raw["update_mass_matrix_interval"] != nil {
            try reject("update_mass_matrix_interval", "requires a positive integer")
        }
        o.sleepEnabled = bool("enable_sleeping") ?? false
        o.sleepLinearSpeed = Float(number("sleep_linear_threshold") ?? 0.05)  // Steel 0.004
        o.sleepAngularSpeed = Float(number("sleep_angular_threshold") ?? 0.15)  // Steel 0.04
        o.sleepSteps = max(Int(((number("sleep_quiet_time") ?? 0.5) / dt).rounded(.up)), 1)
        o.sleepQuietTime = Float(number("sleep_quiet_time") ?? 0.5)
        // Steel bounds depenetration per body only when authored (default unbounded); Steel caps it
        // globally at 1 m/s. A large finite value keeps the shader's fast-math away from infinities.
        o.maxDepenetrationVelocity = SceneCompiler.unboundedDepenetrationVelocity

        let legacyColored = string("contact_response") == "propagation_colored"
        let solveMode = scene.solver.newtonSelectors.mode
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
        var response = scene.solver.newtonSelectors.response
        if colored && response != "propagation" {
            try reject("articulated_contact_response", "colored solve mode requires propagation")
            response = "propagation"
        }
        try scene.validateTorsionDevice(propagation: response == "propagation" || legacyColored)
        o.warnConstraintOverflow = bool("warn_constraint_overflow") ?? true
        let capacityKeys = ["articulation_constraint_max", "free_body_constraint_max", "propagation_constraint_max"]
        // Watermarks need the per-family accounting; without an authored budget they are not kept,
        // and asking for them does not switch Steel to Newton's per-family capacities.
        if capacityKeys.contains(where: { raw[$0] != nil && raw[$0]?.isNull == false }) {
            func limit(_ index: Int, fallback: Int?) throws -> Int? {
                let key = capacityKeys[index]
                guard let value = raw[key], !value.isNull else { return fallback }
                guard let n = scene.solver.integer(key), n > 0, n <= Int(UInt16.max) else {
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
                freeBody: limit(1, fallback: 512)!, propagation: propagation,
                rowWatermark: bool("row_watermark") ?? false, warnConstraintOverflow: o.warnConstraintOverflow)
        }
        try applyArticulatedContactResponse(response, to: &o, report: report)
        if !colored && response == "propagation" && o.sleepEnabled {
            try reject("enable_sleeping", "sleeping with propagation requires the colored solver")
            o.sleepEnabled = false
        }
        if let value = raw["row_schedule"], !value.isNull {
            if let schedule = SteelRowSchedule(newtonName: value.stringValue ?? "") { o.rowSchedule = schedule }
            else { try reject("row_schedule", "unknown row schedule") }
        }
        // This setting is used only if a caller runs the scene with the colored engine.
        o.propagationColorOrder = colored ? .contact : .native
        if let value = raw["propagation_color_order"], !value.isNull {
            if let order = SteelPropagationColorOrder(newtonName: value.stringValue ?? "") { o.propagationColorOrder = order }
            else { try reject("propagation_color_order", "unknown propagation color order") }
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
        o.contactCompliance = bool("contact_compliance") ?? false
        if o.contactCompliance && !colored {
            try reject("contact_compliance", "serial rigid contacts lack the per-contact hydroelastic material arrays required for compliance")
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
        o.sleepSkipConstraints = bool("sleep_skip_constraints") ?? true
        let mapped: Set<String> = [
            "speculative_contact_gap_max", "contact_matching", "contact_matching_pos_threshold", "contact_matching_normal_dot_threshold", "contact_matching_body_frame",
            "body_pair_reduction", "body_pair_cell_size", "reduce_heightfield_contacts",
            "fuse_joint_velocity_limits", "row_schedule", "propagation_color_order", "joint_limit_activation_gap", "contact_gap_gate", "sleep_skip_constraints",
            "iterations", "velocity_iterations", "contact_regularization", "baumgarte", "cfm",
            "relaxation", "restitution_velocity_threshold", "contact_speculative_scale",
            "velocity_limit_activation_fraction", "deterministic", "update_mass_matrix_interval", "enable_sleeping",
            "sleep_linear_threshold", "sleep_angular_threshold", "sleep_quiet_time", "solve_mode",
            "articulated_contact_response", "contact_response", "drive_mode", "velocity_drive_mode", "enable_joint_limits",
            "enable_joint_velocity_limits", "enable_restitution", "friction_mode", "friction_anchor_beta",
            "friction_combine", "restitution_combine", "contact_friction_scale",
            "contact_friction_position_iterations", "contact_friction_gap_max", "contact_warmstart", "contact_warmstart_decay",
            "free_rigid_torsional_friction", "free_rigid_rolling_friction",
            "contact_shared_anchor", "contact_friction_shared_anchor", "contact_torsion_device",
            "contact_compliance", "enable_joint_friction", "nesterov_momentum", "propagation_same_articulation_rows",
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
