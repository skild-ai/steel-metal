// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// The `solver` object of `scene.json`: Newton `SolverSteel` options by their Steel names. Every key
/// is optional. The typed properties return nil when the key is absent; `Defaults` lists the value
/// sim.js uses then. Options this reader does not name stay readable through `raw`.
public struct SceneSolverOptions: Codable, Equatable, Sendable {
    public var raw: [String: JSONValue]

    public init(raw: [String: JSONValue]) { self.raw = raw }

    public init(from decoder: Decoder) throws {
        raw = try decoder.singleValueContainer().decode([String: JSONValue].self)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(raw)
    }

    // MARK: Known options, with the JSON type the reader enforces.

    public enum ValueType: Sendable { case bool, number, integer, string }

    /// Every option name sim.js reads, with its expected JSON type. A present key of another type
    /// is a load error. (`contact_gap_gate`, `contact_friction_gap_max` and
    /// `joint_limit_activation_gap` may also be null, meaning "off".)
    public static let knownOptions: [String: ValueType] = [
        "solve_mode": .string, "articulated_contact_response": .string,
        "substeps": .integer, "iterations": .integer, "velocity_iterations": .integer,
        "enable_joint_limits": .bool, "enable_joint_friction": .bool, "enable_joint_velocity_limits": .bool,
        "fuse_joint_velocity_limits": .bool,
        "contact_regularization": .number, "contact_compliance": .bool, "enable_restitution": .bool,
        "restitution_velocity_threshold": .number, "friction_anchor_beta": .number,
        "contact_warmstart": .bool, "contact_warmstart_decay": .number, "closure_warmstart": .bool,
        "friction_mode": .string, "drive_mode": .string, "velocity_drive_mode": .string,
        "contact_response": .string, "row_schedule": .string, "propagation_color_order": .string,
        "friction_combine": .string, "restitution_combine": .string,
        "nesterov_momentum": .bool, "enable_sleeping": .bool,
        "sleep_linear_threshold": .number, "sleep_angular_threshold": .number, "sleep_motion_threshold": .number, "sleep_quiet_time": .number,
        "enable_torsional_rolling_friction": .bool, "torsional_rolling_friction_cone": .string,
        "torsional_rolling_friction_creep_speed": .number,
        "free_rigid_torsional_friction": .number, "free_rigid_rolling_friction": .number,
        "speculative_contact_gap_max": .number, "contact_matching": .string, "contact_matching_pos_threshold": .number, "contact_matching_normal_dot_threshold": .number,
        "contact_matching_body_frame": .bool,
        "body_pair_reduction": .bool, "reduce_heightfield_contacts": .bool, "body_pair_cell_size": .number, "cfm": .number, "relaxation": .number, "baumgarte": .number,
        "contact_speculative_scale": .number, "contact_gap_gate": .number,
        "velocity_limit_activation_fraction": .number, "contact_friction_gap_max": .number,
        "contact_friction_scale": .number, "contact_shared_anchor": .bool,
        "contact_friction_shared_anchor": .bool, "contact_friction_position_iterations": .integer,
        "joint_limit_activation_gap": .number,
        "enable_bilateral_preelimination": .bool, "bilateral_preelimination_include_mimics": .bool,
        "propagation_same_articulation_rows": .bool,
        "update_mass_matrix_interval": .integer, "deterministic": .integer,
        "articulation_constraint_max": .integer, "free_body_constraint_max": .integer,
        "propagation_constraint_max": .integer, "row_watermark": .bool, "warn_constraint_overflow": .bool,
    ]

    /// The values sim.js uses for absent options (its Steel defaults).
    public enum Defaults {
        public static let enableJointLimits = false
        public static let enableJointFriction = false
        public static let enableJointVelocityLimits = false
        public static let contactRegularization = 0.0
        public static let frictionAnchorBeta = 0.2
        public static let contactWarmstart = false
        public static let enableRestitution = true
        public static let restitutionVelocityThreshold = 0.5
        public static let frictionMode = "fixed_normal"
        public static let frictionCombine = "average"
        public static let restitutionCombine = "average"
        public static let velocityIterations = 0
        public static let cfm = 1.0e-6
        public static let relaxation = 1.0
        public static let baumgarte = 0.2
        public static let enableSleeping = false
        public static let sleepLinearThreshold = 0.05
        public static let sleepAngularThreshold = 0.15
        public static let sleepMotionThreshold = 0.0
        public static let sleepQuietTime = 0.5
    }

    public func bool(_ key: String) -> Bool? { raw[key]?.boolValue }
    public func number(_ key: String) -> Double? { raw[key]?.doubleValue }
    public func integer(_ key: String) -> Int? { raw[key]?.intValue }
    public func string(_ key: String) -> String? { raw[key]?.stringValue }

    public var substeps: Int? { integer("substeps") }
    public var iterations: Int? { integer("iterations") }
    public var velocityIterations: Int? { integer("velocity_iterations") }
    public var enableJointLimits: Bool? { bool("enable_joint_limits") }
    public var enableJointFriction: Bool? { bool("enable_joint_friction") }
    public var enableJointVelocityLimits: Bool? { bool("enable_joint_velocity_limits") }
    public var contactRegularization: Double? { number("contact_regularization") }
    public var contactCompliance: Bool? { bool("contact_compliance") }
    public var enableRestitution: Bool? { bool("enable_restitution") }
    public var restitutionVelocityThreshold: Double? { number("restitution_velocity_threshold") }
    public var frictionAnchorBeta: Double? { number("friction_anchor_beta") }
    public var contactWarmstart: Bool? { bool("contact_warmstart") }
    /// "fixed_normal", "bisection", "bisection_desaxce" or "coulomb_newton".
    public var frictionMode: String? { string("friction_mode") }
    /// "rows" solves drives as constraint rows; absent: implicit drives in the mass matrix.
    public var driveMode: String? { string("drive_mode") }
    /// sim.js's contact scheduling: "immediate", or "propagation_colored" (Newton's colored
    /// propagation sweep, rejected by the compiler).
    public var contactResponse: String? { string("contact_response") }
    /// "average", "min", "multiply" or "max".
    public var frictionCombine: String? { string("friction_combine") }
    public var restitutionCombine: String? { string("restitution_combine") }
    public var nesterovMomentum: Bool? { bool("nesterov_momentum") }
    public var enableSleeping: Bool? { bool("enable_sleeping") }
    public var enableTorsionalRollingFriction: Bool? { bool("enable_torsional_rolling_friction") }

    /// Checks the JSON type of every known option. Returns (key, expected type) of the first mismatch.
    func firstTypeMismatch() -> (key: String, expected: ValueType)? {
        for key in raw.keys.sorted() {
            guard let expected = Self.knownOptions[key], let value = raw[key] else { continue }
            let ok: Bool
            switch expected {
            case .bool: ok = value.boolValue != nil
            case .number: ok = value.doubleValue != nil || (value.isNull && Self.nullable.contains(key))
            case .integer: ok = value.intValue != nil || (value.isNull && Self.nullable.contains(key))
            case .string: ok = value.stringValue != nil || (value.isNull && Self.nullable.contains(key))
            }
            if !ok { return (key, expected) }
        }
        return nil
    }

    private static let nullable: Set<String> = [
        "contact_gap_gate", "contact_friction_gap_max", "joint_limit_activation_gap",
        "free_rigid_torsional_friction", "free_rigid_rolling_friction",
        "speculative_contact_gap_max", "body_pair_cell_size", "friction_anchor_beta",
        "articulation_constraint_max", "free_body_constraint_max", "propagation_constraint_max",
        "propagation_color_order", "sleep_motion_threshold",
    ]
}
