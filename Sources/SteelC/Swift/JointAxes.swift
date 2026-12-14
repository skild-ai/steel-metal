// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import simd
import Solver
import Scene

extension steel_link_desc {
    var coordinateWidth: Int {
        if joint_type == STEEL_JOINT_D6 { return Int(d6_linear) + Int(d6_angular) }
        if joint_type == STEEL_JOINT_CABLE { return d6_linear == 0 ? 4 : 7 }
        return SteelJointType(rawValue: joint_type)!.coordCount
    }

    var velocityWidth: Int {
        if joint_type == STEEL_JOINT_D6 { return coordinateWidth }
        if joint_type == STEEL_JOINT_CABLE { return d6_linear == 0 ? 3 : 6 }
        return SteelJointType(rawValue: joint_type)!.dofCount
    }

    var axes: [steel_dof_desc] {
        Array(
            [d6_axes.0, d6_axes.1, d6_axes.2, d6_axes.3, d6_axes.4, d6_axes.5].prefix(Int(d6_linear) + Int(d6_angular)))
    }

    func validateAxes() throws {
        if joint_type == STEEL_JOINT_CABLE {
            guard (d6_linear == 0 || d6_linear == 3), d6_angular == 3 else {
                throw SteelCError.invalid("a cable joint requires (3, 3) extensible or (0, 3) inextensible dofs")
            }
            guard dahl_eps_max.isFinite && dahl_eps_max >= 0 && dahl_tau.isFinite && dahl_tau >= 0 else {
                throw SteelCError.invalid("cable Dahl hysteresis parameters must be finite and nonnegative")
            }
            for a in axes {
                guard [a.armature, a.passive_stiffness, a.passive_damping].allSatisfy({ $0.isFinite && $0 >= 0 }) else {
                    throw SteelCError.invalid("cable dof stiffness, damping, and armature must be finite and nonnegative")
                }
            }
            return
        }
        guard d6_linear <= 3, d6_angular <= 3,
            (joint_type == STEEL_JOINT_D6) == (d6_linear + d6_angular > 0)
        else {
            throw SteelCError.invalid("a D6 requires one to six axes, at most three linear and three angular")
        }
        guard angular_damping == -1 || (angular_damping.isFinite && angular_damping >= 0),
            spring_reference.isFinite,
            [
                linear_damping, max_linear_speed, max_angular_speed, max_depenetration_speed,
                joint_friction, joint_friction_load_coefficient,
            ].allSatisfy({ $0.isFinite && $0 >= 0 })
        else { throw SteelCError.invalid("invalid damping, body speed cap or joint material") }
        for a in axes {
            let length = simd_length_squared(a.direction)
            guard length.isFinite, length > 1e-12, a.lower <= a.upper, a.lower < .infinity, a.upper > -.infinity,
                a.effort_limit >= 0, a.velocity_limit >= 0, a.spring_reference.isFinite,
                [
                    a.armature, a.target_ke, a.target_kd, a.passive_stiffness, a.passive_damping,
                    a.friction, a.friction_load_coefficient,
                ].allSatisfy({ $0.isFinite && $0 >= 0 })
            else { throw SteelCError.invalid("D6 axes require a finite nonzero direction and valid gains and bounds") }
        }
    }
}

extension steel_dof_desc {
    var direction: SIMD3<Float> { SIMD3(axis.0, axis.1, axis.2) }

    var sceneDof: SceneDescription.Dof {
        var d = SceneDescription.Dof(axis: SIMD3<Double>(simd_normalize(direction)))
        d.armature = Double(armature)
        d.lower = Double(lower)
        d.upper = Double(upper)
        d.velocityLimit = velocity_limit.isFinite ? Double(velocity_limit) : nil
        d.passiveStiffness = Double(passive_stiffness)
        d.passiveDamping = Double(passive_damping)
        d.springReference = Double(spring_reference)
        d.friction = Double(friction)
        d.frictionLoadCoefficient = Double(friction_load_coefficient)
        if target_ke != 0 || target_kd != 0 {
            d.drive = .init(
                stiffness: Double(target_ke), damping: Double(target_kd),
                maxForce: effort_limit.isFinite ? Double(effort_limit) : nil)
            d.drive?.clampsExplicitEffort = clamp_explicit_drive_effort != 0
        }
        return d
    }

    func apply(to model: inout SteelModel, dof: Int) {
        model.clampsExplicitDriveEffort[dof] = clamp_explicit_drive_effort != 0
        model.armature[dof] = armature
        model.targetKe[dof] = target_ke
        model.targetKd[dof] = target_kd
        model.effortLimit[dof] = effort_limit
        model.limitLower[dof] = lower
        model.limitUpper[dof] = upper
        model.velocityLimit[dof] = velocity_limit
        model.passiveStiffness[dof] = passive_stiffness
        model.passiveDamping[dof] = passive_damping
        model.springReference[dof] = spring_reference
        model.jointFriction[dof] = friction
        model.jointFrictionLoadCoefficient[dof] = friction_load_coefficient
    }
}
