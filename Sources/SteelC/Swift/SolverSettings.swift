import CSteel
import SteelMetal
import SteelScene

extension steel_solver_overrides {
    func apply(to options: inout SteelOptions) throws {
        if !speculative_contact_gap_max.isNaN {
            guard speculative_contact_gap_max.isFinite && speculative_contact_gap_max >= 0 else {
                throw SteelCError.invalid("speculative_contact_gap_max must be finite and nonnegative")
            }
            options.speculativeContactGapMax = speculative_contact_gap_max
        }
        // Geometric contact matching is not provided: only Newton's defaults are accepted.
        try steelRequireDefault("contact_matching", contact_matching == -1 || contact_matching == 0, "disabled (0)")
        try steelRequireDefault("contact_matching_body_frame", contact_matching_body_frame == -1 || contact_matching_body_frame == 0, "0")
        try steelRequireDefault("contact_matching_pos_threshold",
                                contact_matching_pos_threshold.isNaN || contact_matching_pos_threshold == 0.0005, "0.0005")
        try steelRequireDefault("contact_matching_normal_dot_threshold",
                                contact_matching_normal_dot_threshold.isNaN || contact_matching_normal_dot_threshold == 0.995, "0.995")
        if body_pair_reduction != -1 {
            guard (0...1).contains(body_pair_reduction) else { throw SteelCError.invalid("invalid body_pair_reduction") }
            options.contactReductionPolicy = body_pair_reduction == 1 ? .spatialExtremes : .allWitnesses
        }
        if reduce_heightfield_contacts != -1 {
            guard (0...1).contains(reduce_heightfield_contacts) else { throw SteelCError.invalid("invalid reduce_heightfield_contacts") }
            options.reduceHeightfieldContacts = reduce_heightfield_contacts == 1
        }
        if !body_pair_cell_size.isNaN {
            options.contactReductionCellSize = body_pair_cell_size
        }
        if let reason = options.contactPreparationError { throw SteelCError.invalid(reason) }
        if deterministic != -1 {
            guard let mode = SteelDeterminism(rawValue: deterministic) else {
                throw SteelCError.invalid("deterministic requires NOT_GUARANTEED (0) or RUN_TO_RUN (1)")
            }
            options.deterministic = mode
        }
        if update_mass_matrix_interval != -1 {
            guard update_mass_matrix_interval >= 1 else { throw SteelCError.invalid("update_mass_matrix_interval must be >= 1") }
            options.massMatrixInterval = Int(update_mass_matrix_interval)
        }
        if fuse_joint_velocity_limits != -1 {
            guard fuse_joint_velocity_limits == 0 || fuse_joint_velocity_limits == 1 else {
                throw SteelCError.invalid("fuse_joint_velocity_limits must be zero or one")
            }
            options.fuseJointVelocityLimits = fuse_joint_velocity_limits != 0
        }
        if row_schedule != -1 {
            guard let schedule = SteelRowSchedule(rawValue: row_schedule) else { throw SteelCError.invalid("invalid row_schedule") }
            options.rowSchedule = schedule
        }
        if propagation_color_order != -1 {
            guard let order = SteelPropagationColorOrder(rawValue: propagation_color_order) else { throw SteelCError.invalid("invalid propagation_color_order") }
            options.propagationColorOrder = order
        }
        if !joint_limit_activation_gap.isNaN {
            guard joint_limit_activation_gap >= 0 else { throw SteelCError.invalid("joint_limit_activation_gap must be nonnegative") }
            options.jointLimitActivationGap = joint_limit_activation_gap
            options.jointLimitActivationSpeedScale = 0
        }
        if !contact_gap_gate.isNaN {
            guard contact_gap_gate.isFinite && contact_gap_gate >= 0 else {
                throw SteelCError.invalid("contact_gap_gate must be finite and nonnegative")
            }
            options.contactGapGate = contact_gap_gate
        }
        if sleep_skip_constraints != -1 {
            guard sleep_skip_constraints == 0 || sleep_skip_constraints == 1 else {
                throw SteelCError.invalid("sleep_skip_constraints must be zero or one")
            }
            options.sleepSkipConstraints = sleep_skip_constraints != 0
        }
        if !free_rigid_torsional_friction.isNaN {
            guard free_rigid_torsional_friction.isFinite && free_rigid_torsional_friction >= 0 else {
                throw SteelCError.invalid("invalid free_rigid_torsional_friction")
            }
            options.freeRigidTorsionalFriction = free_rigid_torsional_friction
        }
        if !free_rigid_rolling_friction.isNaN {
            guard free_rigid_rolling_friction.isFinite && free_rigid_rolling_friction >= 0 else {
                throw SteelCError.invalid("invalid free_rigid_rolling_friction")
            }
            options.freeRigidRollingFriction = free_rigid_rolling_friction
        }
        if contact_compliance != -1 {
            guard contact_compliance == 0 || contact_compliance == 1 else { throw SteelCError.invalid("invalid contact_compliance") }
            options.contactCompliance = contact_compliance != 0
        }
        if contact_warmstart != -1 {
            guard contact_warmstart == 0 || contact_warmstart == 1 else { throw SteelCError.invalid("invalid contact_warmstart") }
            options.contactWarmStart = contact_warmstart == 1
        }
        if contact_warmstart_decay != -1 {
            guard contact_warmstart_decay.isFinite, contact_warmstart_decay >= 0 else { throw SteelCError.invalid("invalid contact_warmstart_decay") }
            options.contactWarmStartDecay = contact_warmstart_decay
        }
        if friction_anchor_beta != -1 {
            guard friction_anchor_beta.isFinite, friction_anchor_beta >= 0 else { throw SteelCError.invalid("invalid friction_anchor_beta") }
            options.frictionAnchorBeta = friction_anchor_beta
        }
        if contact_friction_position_iterations != -2 {
            guard contact_friction_position_iterations >= -1 else { throw SteelCError.invalid("invalid contact_friction_position_iterations") }
            options.contactFrictionPositionIterations = Int(contact_friction_position_iterations)
        }
        if !contact_friction_gap_max.isNaN { options.contactFrictionGapMax = contact_friction_gap_max }
        if options.contactCompliance && options.contactFrictionPositionIterations >= 0 {
            throw SteelCError.invalid("contact_compliance requires contact_friction_position_iterations=-1")
        }
        if options.contactWarmStart && options.contactFrictionPositionIterations >= 0 {
            throw SteelCError.invalid("delayed friction requires contact_warmstart=false")
        }
    }
}

extension steel_sim_desc {
    func solverSettings(scene: SceneDescription.Solver?, mode: SteelSolveMode) throws -> (SteelArticulatedContactResponse, SteelOptions) {
        let response: SteelArticulatedContactResponse
        let automatic: SteelArticulatedContactResponse = mode == .colored ? .propagation : .immediate
        switch contact_response {
        case steel_contact_response(STEEL_RESPONSE_AUTO): response = automatic
        case steel_contact_response(STEEL_RESPONSE_SCENE):
            guard let scene else { throw SteelCError.invalid("scene response requires an imported model") }
            response = scene.solveMode == mode ? scene.articulatedContactResponse : automatic
        case steel_contact_response(STEEL_RESPONSE_IMMEDIATE): response = .immediate
        case steel_contact_response(STEEL_RESPONSE_PROPAGATION): response = .propagation
        default: throw SteelCError.invalid("unknown contact response \(contact_response)")
        }
        if mode == .colored && response != .propagation {
            throw SteelCError.invalid("colored solve mode requires the propagation contact response")
        }
        var options: SteelOptions
        switch options_preset {
        case steel_options_preset(STEEL_PRESET_SCENE):
            guard let scene else { throw SteelCError.invalid("scene preset requires an imported model") }
            options = scene.options
        case steel_options_preset(STEEL_PRESET_DEFAULT): options = SteelOptions()
        case steel_options_preset(STEEL_PRESET_NEWTON): options = .newtonSteel
        default: throw SteelCError.invalid("unknown options preset \(options_preset)")
        }
        // Bit 2 was body_parent_f, which Steel does not provide.
        guard observables & 2 == 0 else {
            throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "body_parent_f is not supported; only contact_f can be observed")
        }
        let requested = SteelObservables(rawValue: observables)
        guard requested.isSubset(of: .contactForce) else { throw SteelCError.invalid("unknown observable flag") }
        options.observables = requested
        switch friction_law {
        case steel_friction_law(STEEL_FRICTION_PRESET): break
        case steel_friction_law(STEEL_FRICTION_MATERIAL): options.frictionModel = .steelMetal
        case steel_friction_law(STEEL_FRICTION_FIXED_NORMAL): options.frictionModel = .newtonFixedNormal
        case steel_friction_law(STEEL_FRICTION_BISECTION): options.frictionModel = .newtonBisection
        case steel_friction_law(STEEL_FRICTION_BISECTION_DE_SAXCE): options.frictionModel = .newtonBisectionDeSaxce
        case steel_friction_law(STEEL_FRICTION_COULOMB_NEWTON): options.frictionModel = .newtonCoulombNewton
        default: throw SteelCError.invalid("unknown friction law")
        }
        if contact_regularization != -1 {
            guard contact_regularization.isFinite, contact_regularization >= 0 else {
                throw SteelCError.invalid("contact_regularization must be finite and nonnegative")
            }
            options.contactRegularization = contact_regularization
        }
        func flag(_ value: Int32, preset: Bool) throws -> Bool {
            switch value {
            case -1: return preset
            case 0: return false
            case 1: return true
            default: throw SteelCError.invalid("solver flags must be -1 (inherit), 0, or 1")
            }
        }

        func speed(_ value: Float, preset: Float) throws -> Float {
            if value == -1 { return preset }
            guard value.isFinite, value >= 0 else { throw SteelCError.invalid("invalid sleep speed threshold") }
            return value
        }
        options.sleepEnabled = try flag(sleeping, preset: options.sleepEnabled)
        if sleep_quiet_time != -1 {
            guard sleep_quiet_time.isFinite, sleep_quiet_time >= 0, sleep_steps == 0 else {
                throw SteelCError.invalid("sleep_quiet_time requires nonnegative finite seconds and no sleep_steps override")
            }
            options.sleepQuietTime = sleep_quiet_time
        } else if sleep_steps != 0 { options.sleepSteps = Int(sleep_steps) }
        options.sleepLinearSpeed = try speed(sleep_linear_speed, preset: options.sleepLinearSpeed)
        options.sleepAngularSpeed = try speed(sleep_angular_speed, preset: options.sleepAngularSpeed)
        options.nesterovMomentum = try flag(nesterov, preset: options.nesterovMomentum)
        options.enableBilateralPreelimination = try flag(
            bilateral_preelimination, preset: options.enableBilateralPreelimination)
        options.bilateralPreeliminationIncludeMimics = try flag(
            bilateral_include_mimics, preset: options.bilateralPreeliminationIncludeMimics)
        options.propagationSameArticulationRows = try flag(
            propagation_same_articulation_rows, preset: options.propagationSameArticulationRows)
        if options.propagationSameArticulationRows && response != .propagation {
            throw SteelCError.invalid("propagation_same_articulation_rows requires the propagation contact response")
        }
        return (response, options)
    }
}

/// A Newton option Steel does not provide: its default is accepted, any other value is rejected.
func steelRequireDefault(_ name: String, _ isDefault: Bool, _ value: String) throws {
    guard isDefault else {
        throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "\(name) supports only its default value \(value)")
    }
}
