// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Solver
import Scene

extension steel_sim_desc {
    func resolvedSolveMode() throws -> SteelSolveMode {
        switch solve_mode {
        case steel_solve_mode(STEEL_SOLVE_SERIAL): return .serial
        case steel_solve_mode(STEEL_SOLVE_COLORED): return .colored
        default: throw SteelCError.invalid("unknown solve_mode \(solve_mode)")
        }
    }

    func constraintFamilyLimits() throws -> SteelConstraintFamilyLimits? {
        guard articulation_constraint_max != 0 || free_body_constraint_max != 0 || propagation_constraint_max != 0 else {
            return nil
        }
        let articulation = articulation_constraint_max == 0 ? 32 : Int(articulation_constraint_max)
        let freeBody = free_body_constraint_max == 0 ? 512 : Int(free_body_constraint_max)
        let propagation = propagation_constraint_max == 0 ? nil : Int(propagation_constraint_max)
        let limits = SteelConstraintFamilyLimits(articulation: articulation, freeBody: freeBody, propagation: propagation)
        guard limits.articulation <= Int(UInt16.max), limits.freeBody <= Int(UInt16.max),
              (limits.propagation ?? 0) <= Int(UInt16.max),
              limits.articulation + limits.freeBody + limits.effectivePropagation <= Int(UInt16.max)
        else {
            throw SteelCError.invalid("constraint capacities exceed the packed row index range")
        }
        return limits
    }

    func solverSettings(
        scene description: SceneDescription?, mode: SteelSolveMode,
        closureWarmStart: Int32 = -1, builderHasClosures: Bool = false
    ) throws -> (SteelArticulatedContactResponse, SteelOptions) {
        var scene = description?.solver
        var options: SteelOptions
        switch options_preset {
        case steel_options_preset(STEEL_PRESET_SCENE):
            guard let scene else { throw SteelCError.invalid("scene preset requires an imported model") }
            options = scene.options
        case steel_options_preset(STEEL_PRESET_DEFAULT): options = SteelOptions()
        default: throw SteelCError.invalid("unknown options preset \(options_preset)")
        }
        options.closureWarmStart = try flag(closureWarmStart, preset: options.closureWarmStart, name: "closure_warmstart")
        // An override also changes a scene's topology-dependent default, while
        // an explicitly authored response still takes precedence.
        if closureWarmStart != -1 { scene?.options.closureWarmStart = options.closureWarmStart }
        let response: SteelArticulatedContactResponse
        let hasClosures = builderHasClosures || description?.joints.contains(where: \.isLoopClosure) == true
        let automatic = mode.defaultResponse(for: options, hasClosures: hasClosures)
        switch contact_response {
        case steel_contact_response(STEEL_RESPONSE_AUTO): response = automatic
        case steel_contact_response(STEEL_RESPONSE_SCENE):
            guard let scene else { throw SteelCError.invalid("scene response requires an imported model") }
            response = scene.solveMode == mode ? scene.response(hasClosures: hasClosures) : automatic
        case steel_contact_response(STEEL_RESPONSE_IMMEDIATE): response = .immediate
        case steel_contact_response(STEEL_RESPONSE_PROPAGATION): response = .propagation
        default: throw SteelCError.invalid("unknown contact response \(contact_response)")
        }
        if hasClosures && options.closureWarmStart && response != .immediate {
            throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "closure_warmstart requires immediate response for models with closures")
        }
        let requested = SteelObservables(rawValue: observables)
        guard requested.isSubset(of: [.contactForce, .bodyParentForce]) else {
            throw SteelCError.invalid("unknown observable flag")
        }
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

        func flag(_ value: Int32, preset: Bool, name: String) throws -> Bool {
            switch value {
            case -1: return preset
            case 0: return false
            case 1: return true
            default: throw SteelCError.invalid("\(name) must be -1 (inherit), 0, or 1")
            }
        }
        func nonNegativeFinite(_ value: Float, name: String) throws -> Float? {
            if value.isNaN { return nil }
            guard value.isFinite, value >= 0 else {
                throw SteelCError.invalid("\(name) must be finite and nonnegative")
            }
            return value
        }

        if let v = try nonNegativeFinite(contact_regularization, name: "contact_regularization") {
            options.contactRegularization = v
        }
        options.sleepEnabled = try flag(sleeping, preset: options.sleepEnabled, name: "sleeping")
        if let v = try nonNegativeFinite(sleep_quiet_time, name: "sleep_quiet_time") {
            guard sleep_steps == 0 else {
                throw SteelCError.invalid("sleep_quiet_time requires no sleep_steps override")
            }
            options.sleepQuietTime = v
        } else if sleep_steps != 0 {
            options.sleepSteps = Int(sleep_steps)
        }
        if let v = try nonNegativeFinite(sleep_linear_speed, name: "sleep_linear_speed") { options.sleepLinearSpeed = v }
        if let v = try nonNegativeFinite(sleep_angular_speed, name: "sleep_angular_speed") { options.sleepAngularSpeed = v }
        options.nesterovMomentum = try flag(nesterov, preset: options.nesterovMomentum, name: "nesterov")
        options.pinchBlocks = try flag(pinch_blocks, preset: options.pinchBlocks, name: "pinch_blocks")

        if let v = try nonNegativeFinite(speculative_contact_gap_max, name: "speculative_contact_gap_max") {
            options.speculativeContactGapMax = v > 0 ? v : nil
        } else if options.speculativeContactGapMax == nil && (mode == .serial || response == .immediate) {
            // Default normal-range velocity-gated speculative gap (1.5 cm) with normal-only
            // gating beyond 2 mm under Newton friction so non-touching speculative pairs do not spam friction rows.
            options.speculativeContactGapMax = 0.015
            if options.frictionModel != .steelMetal && contact_friction_gap_max.isNaN && options.contactFrictionGapMax == .infinity {
                options.contactFrictionGapMax = 0.002
            }
        }
        if let v = try nonNegativeFinite(mass_matrix_relative_load, name: "mass_matrix_relative_load") {
            options.massMatrixRelativeLoad = v
        }
        if body_pair_reduction != -1 {
            options.contactReductionPolicy = try flag(body_pair_reduction, preset: false, name: "body_pair_reduction")
                ? .spatialExtremes : .allWitnesses
        }
        if !body_pair_cell_size.isNaN {
            options.contactReductionCellSize = body_pair_cell_size
        }
        if let reason = options.contactPreparationError { throw SteelCError.invalid(reason) }
        if update_mass_matrix_interval != -1 {
            guard update_mass_matrix_interval >= 1 else {
                throw SteelCError.invalid("update_mass_matrix_interval must be >= 1")
            }
            options.massMatrixInterval = Int(update_mass_matrix_interval)
        }
        options.fuseJointVelocityLimits = try flag(
            fuse_joint_velocity_limits, preset: options.fuseJointVelocityLimits, name: "fuse_joint_velocity_limits")
        if !joint_limit_activation_gap.isNaN {
            guard joint_limit_activation_gap >= 0 else {
                throw SteelCError.invalid("joint_limit_activation_gap must be nonnegative")
            }
            options.jointLimitActivationGap = joint_limit_activation_gap
            options.jointLimitActivationSpeedScale = 0
        }
        if let v = try nonNegativeFinite(contact_gap_gate, name: "contact_gap_gate") {
            options.contactGapGate = v
        }
        if let v = try nonNegativeFinite(free_rigid_torsional_friction, name: "free_rigid_torsional_friction") {
            options.freeRigidTorsionalFriction = v
        }
        if let v = try nonNegativeFinite(free_rigid_rolling_friction, name: "free_rigid_rolling_friction") {
            options.freeRigidRollingFriction = v
        }
        options.contactCompliance = try flag(contact_compliance, preset: options.contactCompliance, name: "contact_compliance")
        options.contactWarmStart = try flag(contact_warmstart, preset: options.contactWarmStart, name: "contact_warmstart")
        if let v = try nonNegativeFinite(contact_warmstart_decay, name: "contact_warmstart_decay") {
            options.contactWarmStartDecay = v
        }
        if let v = try nonNegativeFinite(friction_anchor_beta, name: "friction_anchor_beta") {
            options.frictionAnchorBeta = v
        }
        if contact_friction_position_iterations != -2 {
            guard contact_friction_position_iterations >= -1 else {
                throw SteelCError.invalid("invalid contact_friction_position_iterations")
            }
            options.contactFrictionPositionIterations = Int(contact_friction_position_iterations)
        }
        if !contact_friction_gap_max.isNaN { options.contactFrictionGapMax = contact_friction_gap_max }
        if options.contactCompliance && options.contactFrictionPositionIterations >= 0 {
            throw SteelCError.invalid("contact_compliance requires contact_friction_position_iterations=-1")
        }
        if options.contactWarmStart && options.contactFrictionPositionIterations >= 0 {
            throw SteelCError.invalid("delayed friction requires contact_warmstart=false")
        }
        return (response, options)
    }
}
