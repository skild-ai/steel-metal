import CSteel
import SteelMetal
import SteelScene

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
        let supported: SteelObservables = [.contactForce, .bodyParentForce]
        let requested = SteelObservables(rawValue: observables)
        guard requested.isSubset(of: supported) else { throw SteelCError.invalid("unknown observable flag") }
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
