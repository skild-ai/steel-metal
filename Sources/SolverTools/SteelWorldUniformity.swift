// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import Solver
import simd

/// Validate that every world shares identical topology, kinematics, inertial/DOF parameters,
/// loop closures, and per-articulation gravity with world 0 so a single world-0 compiled kernel
/// is exact across the entire batch.
func steelValidateUniformWorldParameters(model: SteelModel) -> String? {
    let worlds = model.worldCount
    guard worlds > 0 else { return "model has zero worlds" }
    guard model.isUniformWorldLayout else { return "compiled Metal kernels require a uniform world layout" }
    guard model.articulationCount > 0, model.bodyCount > 0, model.dofCount > 0, model.coordCount > 0 else {
        return "compiled Metal kernels require at least one articulation, body, coordinate, and DOF"
    }
    guard model.articulationCount % worlds == 0,
          model.bodyCount % worlds == 0,
          model.jointCount % worlds == 0,
          model.coordCount % worlds == 0,
          model.dofCount % worlds == 0
    else { return "model entity counts are not divisible by worldCount" }

    let (na, nb, nj, nq, nd) = (
        model.articulationCount / worlds, model.bodyCount / worlds,
        model.jointCount / worlds, model.coordCount / worlds, model.dofCount / worlds)
    guard na > 0, nb > 0, nj > 0, nq > 0, nd > 0 else {
        return "compiled Metal kernels require non-empty worlds"
    }
    for w in 0...worlds {
        guard Int(model.worldArticulationStart[w]) == w * na,
              Int(model.worldBodyStart[w]) == w * nb,
              Int(model.worldJointStart[w]) == w * nj,
              Int(model.worldCoordStart[w]) == w * nq,
              Int(model.worldDofStart[w]) == w * nd
        else { return "non-uniform world CSR offsets at world \(w)" }
    }

    let initArtGrav = model.initialArticulationGravities
    if !initArtGrav.isEmpty {
        guard initArtGrav.count == model.articulationCount else { return "initialArticulationGravities length mismatch" }
        let gRef = initArtGrav[0]
        for w in 0..<worlds {
            let gWorld = initArtGrav[w * na]
            for la in 1..<na where initArtGrav[w * na + la] != gWorld {
                return "compiled Metal kernels require uniform gravity within each world (world \(w) differs)"
            }
            if w > 0 && gWorld != gRef {
                return "compiled Metal kernels require uniform authored gravity across worlds (world \(w) differs)"
            }
        }
    }

    if let closureErr = validateUniformClosures(model: model, worlds: worlds, bodiesPerWorld: nb) {
        return closureErr
    }
    guard worlds > 1 else { return nil }

    for w in 1..<worlds {
        let (aOff, bOff, jOff, qOff, dOff) = (w * na, w * nb, w * nj, w * nq, w * nd)
        for la in 0..<na {
            let aw = aOff + la
            guard model.articulationDofCount[la] == model.articulationDofCount[aw],
                  model.articulationRootIsFree[la] == model.articulationRootIsFree[aw],
                  Int(model.articulationJointStart[la]) == Int(model.articulationJointStart[aw]) - jOff,
                  Int(model.articulationJointStart[la + 1]) - Int(model.articulationJointStart[la])
                      == Int(model.articulationJointStart[aw + 1]) - Int(model.articulationJointStart[aw]),
                  Int(model.articulationDofStart[la]) == Int(model.articulationDofStart[aw]) - dOff
            else { return "compiled Metal kernels require uniform articulation topology across worlds (world \(w) differs)" }
        }
        for b in 0..<nb {
            let bw = bOff + b
            guard model.bodyMass[b] == model.bodyMass[bw],
                  model.bodyInertia[b] == model.bodyInertia[bw],
                  model.bodyCom[b] == model.bodyCom[bw],
                  model.bodyGravityScale[b] == model.bodyGravityScale[bw],
                  model.bodyMotionParameters[b] == model.bodyMotionParameters[bw],
                  model.bodySpeedLimits[b] == model.bodySpeedLimits[bw]
            else { return "compiled Metal kernels require uniform body dynamics across worlds (world \(w), body \(b) differs)" }
        }
        for j in 0..<nj {
            let jw = jOff + j
            let (p0, pw) = (Int(model.jointParent[j]), Int(model.jointParent[jw]))
            let (anc0, ancw) = (Int(model.jointAncestor[j]), Int(model.jointAncestor[jw]))
            let parentsMatch = (p0 < 0 && pw < 0) || (p0 >= 0 && pw >= 0 && p0 == pw - bOff)
            let ancestorsMatch = (anc0 < 0 && ancw < 0) || (anc0 >= 0 && ancw >= 0 && anc0 == ancw - jOff)
            guard model.jointType[j] == model.jointType[jw], parentsMatch,
                  Int(model.jointChild[j]) == Int(model.jointChild[jw]) - bOff, ancestorsMatch,
                  Int(model.jointQStart[j]) == Int(model.jointQStart[jw]) - qOff,
                  Int(model.jointQStart[j + 1]) - Int(model.jointQStart[j])
                      == Int(model.jointQStart[jw + 1]) - Int(model.jointQStart[jw]),
                  Int(model.jointQdStart[j]) == Int(model.jointQdStart[jw]) - dOff,
                  Int(model.jointQdStart[j + 1]) - Int(model.jointQdStart[j])
                      == Int(model.jointQdStart[jw + 1]) - Int(model.jointQdStart[jw]),
                  model.jointD6LinearDofCount[j] == model.jointD6LinearDofCount[jw],
                  model.jointXp[j] == model.jointXp[jw],
                  model.jointXc[j] == model.jointXc[jw],
                  model.jointAxis[j] == model.jointAxis[jw]
            else { return "compiled Metal kernels require uniform joint kinematics across worlds (world \(w), joint \(j) differs)" }
        }
        for d in 0..<nd {
            let dw = dOff + d
            guard model.jointDofAxis[d] == model.jointDofAxis[dw],
                  model.solveAxis(d) == model.solveAxis(dw),
                  model.armature[d] == model.armature[dw],
                  model.targetKe[d] == model.targetKe[dw],
                  model.targetKd[d] == model.targetKd[dw],
                  model.passiveStiffness[d] == model.passiveStiffness[dw],
                  model.passiveDamping[d] == model.passiveDamping[dw],
                  model.springReference[d] == model.springReference[dw],
                  model.effortLimit[d] == model.effortLimit[dw],
                  model.clampsExplicitDriveEffort[d] == model.clampsExplicitDriveEffort[dw],
                  model.limitLower[d] == model.limitLower[dw],
                  model.limitUpper[d] == model.limitUpper[dw],
                  model.velocityLimit[d] == model.velocityLimit[dw],
                  model.jointFriction[d] == model.jointFriction[dw],
                  model.jointFrictionLoadCoefficient[d] == model.jointFrictionLoadCoefficient[dw]
            else { return "compiled Metal kernels require uniform DOF parameters across worlds (world \(w), dof \(d) differs)" }
        }
    }
    return nil
}

private func validateUniformClosures(model: SteelModel, worlds: Int, bodiesPerWorld nb: Int) -> String? {
    let total = model.closureBodyA.count
    guard total > 0 else { return nil }
    guard model.closureWorldStart.count == worlds + 1,
          model.closureWorldStart[0] == 0,
          Int(model.closureWorldStart[worlds]) == total,
          total % worlds == 0
    else { return "compiled Metal kernels require uniform loop closure counts across worlds" }
    let nc = total / worlds
    for w in 0...worlds where Int(model.closureWorldStart[w]) != w * nc {
        return "non-uniform loop closure CSR offsets at world \(w)"
    }
    guard model.closureBodyB.count == total,
          model.closureRA.count == total,
          model.closureRB.count == total,
          model.closureRestRotation.count == total,
          model.closureLockRotation.count == total
    else { return "loop closure array lengths do not match closure count" }
    for lc in 0..<nc {
        let (a0, b0) = (Int(model.closureBodyA[lc]), Int(model.closureBodyB[lc]))
        guard (a0 == -1 || (a0 >= 0 && a0 < nb)), (b0 == -1 || (b0 >= 0 && b0 < nb)) else {
            return "loop closure \(lc) body index out of world-0 bounds"
        }
    }
    guard worlds > 1 else { return nil }
    func matchesOptional<T: Equatable>(_ array: [T], _ lc: Int, _ cw: Int) -> Bool {
        array.count != total || array[lc] == array[cw]
    }
    for w in 1..<worlds {
        let (bOff, cOff) = (w * nb, w * nc)
        for lc in 0..<nc {
            let cw = cOff + lc
            let (a0, aw) = (Int(model.closureBodyA[lc]), Int(model.closureBodyA[cw]))
            let (b0, bw) = (Int(model.closureBodyB[lc]), Int(model.closureBodyB[cw]))
            let aMatch = (a0 == -1 && aw == -1) || (a0 >= 0 && aw >= 0 && a0 == aw - bOff)
            let bMatch = (b0 == -1 && bw == -1) || (b0 >= 0 && bw >= 0 && b0 == bw - bOff)
            guard aMatch, bMatch,
                  model.closureRA[lc] == model.closureRA[cw],
                  model.closureRB[lc] == model.closureRB[cw],
                  model.closureRestRotation[lc] == model.closureRestRotation[cw],
                  model.closureLockRotation[lc] == model.closureLockRotation[cw],
                  model.closureIsInitiallyEnabled(lc) == model.closureIsInitiallyEnabled(cw),
                  matchesOptional(model.closureHingeAxisA, lc, cw),
                  matchesOptional(model.closureHingeAxisB, lc, cw),
                  matchesOptional(model.closureArmature, lc, cw),
                  matchesOptional(model.closureDamping, lc, cw),
                  matchesOptional(model.closureFracture, lc, cw),
                  matchesOptional(model.closureFractureLinear, lc, cw),
                  matchesOptional(model.closureStartsReleased, lc, cw),
                  matchesOptional(model.closureIsCable, lc, cw)
            else { return "compiled Metal kernels require uniform loop closures across worlds (world \(w), closure \(lc) differs)" }
        }
    }
    return nil
}

/// Build a single-world `SteelModel` slice from World 0 of a uniform multi-world model
/// so tracing and `W = 1` differential verification stay sub-millisecond at any batch size.
func steelExtractWorldZeroModel(from model: SteelModel) -> SteelModel? {
    steelExtractWorldPrefixModel(from: model, worlds: 1)
}

/// Build a `targetWorlds`-world prefix `SteelModel` from Worlds `0..<targetWorlds` of a uniform
/// multi-world model (preserving loop closures, mimics, exclusions, and initial states).
func steelExtractWorldPrefixModel(from model: SteelModel, worlds targetWorlds: Int) -> SteelModel? {
    guard model.worldCount > 0, targetWorlds > 0, targetWorlds <= model.worldCount else { return nil }
    if targetWorlds == model.worldCount { return model }
    guard model.isUniformWorldLayout else { return nil }

    let (a0, a1) = (Int(model.worldArticulationStart[0]), Int(model.worldArticulationStart[1]))
    let artsPerWorld = a1 - a0
    guard artsPerWorld > 0 else { return nil }

    var arts: [SteelArticulation] = []
    arts.reserveCapacity(artsPerWorld)
    for a in a0..<a1 {
        let (j0, j1) = (Int(model.articulationJointStart[a]), Int(model.articulationJointStart[a + 1]))
        let nb = j1 - j0
        guard nb > 0 else { return nil }
        var bodies: [SteelBody] = []
        var joints: [SteelJoint] = []
        bodies.reserveCapacity(nb)
        joints.reserveCapacity(nb)

        var bodyToLocal: [Int: Int] = [:]
        for lj in 0..<nb { bodyToLocal[Int(model.jointChild[j0 + lj])] = lj }
        for lj in 0..<nb {
            let j = j0 + lj
            let c = Int(model.jointChild[j])
            var body = SteelBody(
                mass: model.bodyMass[c], inertia: model.bodyInertia[c], com: model.bodyCom[c],
                shape: model.bodyShape[c], friction: model.bodyFriction[c],
                restitution: model.bodyRestitution[c], gravityScale: model.bodyGravityScale[c])
            if c < model.bodyMotionParameters.count {
                let mp = model.bodyMotionParameters[c]
                body.angularDamping = mp.x; body.linearDamping = mp.y
                body.maxDepenetrationSpeed = mp.z; body.kinematic = mp.w != 0
            }
            if c < model.bodySpeedLimits.count {
                body.maxLinearSpeed = model.bodySpeedLimits[c].x
                body.maxAngularSpeed = model.bodySpeedLimits[c].y
            }
            if c < model.bodyAngularFriction.count {
                body.torsionalFriction = model.bodyAngularFriction[c].x
                body.rollingFriction = model.bodyAngularFriction[c].y
            }
            if c < model.bodyTorsionRadius.count { body.minTorsionalPatchRadius = model.bodyTorsionRadius[c] }
            bodies.append(body)

            let jType = SteelJointType(rawValue: model.jointType[j]) ?? .revolute
            let pGlobal = Int(model.jointParent[j])
            let pLocal: Int
            if pGlobal >= 0 {
                guard let mapped = bodyToLocal[pGlobal], mapped < lj else { return nil }
                pLocal = mapped
            } else {
                pLocal = -1
            }
            let (ds, de) = (Int(model.jointQdStart[j]), Int(model.jointQdStart[j + 1]))
            let nd = de - ds
            let safeAxis = simd_length_squared(model.jointAxis[j]) > 0 ? model.jointAxis[j] : F3(0, 0, 1)
            var joint = SteelJoint(
                type: jType, parent: Int32(pLocal), child: Int32(lj),
                parentAnchor: model.jointXp[j], childAnchor: model.jointXc[j], axis: safeAxis,
                armature: nd > 0 ? model.armature[ds] : 0,
                d6Axes: jType == .d6 ? (ds..<de).map { model.jointDofAxis[$0] } : [],
                d6LinearDofCount: jType == .d6 ? Int(model.jointD6LinearDofCount[j]) : 0)
            if nd == 1 {
                joint.targetKe = model.targetKe[ds]; joint.targetKd = model.targetKd[ds]
                joint.passiveStiffness = model.passiveStiffness[ds]; joint.passiveDamping = model.passiveDamping[ds]
                joint.springReference = model.springReference[ds]; joint.effortLimit = model.effortLimit[ds]
                joint.clampsExplicitDriveEffort = model.clampsExplicitDriveEffort[ds]
                joint.velocityLimit = model.velocityLimit[ds]
                joint.limitLower = model.limitLower[ds]; joint.limitUpper = model.limitUpper[ds]
                joint.friction = model.jointFriction[ds]
                joint.frictionLoadCoefficient = model.jointFrictionLoadCoefficient[ds]
            }
            joints.append(joint)
        }
        arts.append(SteelArticulation(bodies: bodies, joints: joints))
    }

    var sliced = SteelModel(articulations: arts, worlds: targetWorlds, gravity: model.gravity, allowWorldRootForest: true)
    sliced.authoredLinearDamping = model.authoredLinearDamping
    sliced.authoredAngularDamping = model.authoredAngularDamping
    sliced.groundEnabled = model.groundEnabled
    sliced.groundFriction = model.groundFriction
    sliced.groundRestitution = model.groundRestitution
    sliced.groundAngularFriction = model.groundAngularFriction
    sliced.groundAdhesion = model.groundAdhesion
    sliced.groundTorsionRadius = model.groundTorsionRadius
    sliced.groundContactGap = model.groundContactGap
    sliced.staticShapes = model.staticShapes
    sliced.staticPoses = model.staticPoses
    sliced.staticFriction = model.staticFriction
    sliced.staticRestitution = model.staticRestitution
    sliced.staticAngularFriction = model.staticAngularFriction
    sliced.staticContactGaps = model.staticContactGaps
    sliced.staticAdhesion = model.staticAdhesion
    sliced.staticTorsionRadius = model.staticTorsionRadius

    let nq0 = Int(model.worldCoordStart[1] - model.worldCoordStart[0])
    let nd0 = Int(model.worldDofStart[1] - model.worldDofStart[0])
    let nb0 = Int(model.worldBodyStart[1] - model.worldBodyStart[0])
    let nj0 = Int(model.worldJointStart[1] - model.worldJointStart[0])
    let (nqN, ndN, nbN, njN) = (nq0 * targetWorlds, nd0 * targetWorlds, nb0 * targetWorlds, nj0 * targetWorlds)
    guard sliced.coordCount == nqN, sliced.dofCount == ndN, sliced.bodyCount == nbN, sliced.jointCount == njN else {
        return nil
    }

    sliced.initialQ = Array(model.initialQ[0..<nqN])
    sliced.initialQd = Array(model.initialQd[0..<ndN])
    sliced.initialTargetPos = Array(model.initialTargetPos[0..<ndN])
    sliced.initialTargetVel = Array(model.initialTargetVel[0..<ndN])
    sliced.jointXp = Array(model.jointXp[0..<njN])
    sliced.jointXc = Array(model.jointXc[0..<njN])
    sliced.jointAxis = Array(model.jointAxis[0..<njN])
    sliced.jointDofAxis = Array(model.jointDofAxis[0..<ndN])
    if model.solveDofAxes.count >= ndN { sliced.solveDofAxes = Array(model.solveDofAxes[0..<ndN]) }
    sliced.armature = Array(model.armature[0..<ndN])
    sliced.targetKe = Array(model.targetKe[0..<ndN])
    sliced.targetKd = Array(model.targetKd[0..<ndN])
    sliced.passiveStiffness = Array(model.passiveStiffness[0..<ndN])
    sliced.passiveDamping = Array(model.passiveDamping[0..<ndN])
    sliced.springReference = Array(model.springReference[0..<ndN])
    sliced.effortLimit = Array(model.effortLimit[0..<ndN])
    sliced.clampsExplicitDriveEffort = Array(model.clampsExplicitDriveEffort[0..<ndN])
    sliced.limitLower = Array(model.limitLower[0..<ndN])
    sliced.limitUpper = Array(model.limitUpper[0..<ndN])
    sliced.velocityLimit = Array(model.velocityLimit[0..<ndN])
    sliced.jointFriction = Array(model.jointFriction[0..<ndN])
    sliced.jointFrictionLoadCoefficient = Array(model.jointFrictionLoadCoefficient[0..<ndN])

    sliced.bodyMotionParameters = Array(model.bodyMotionParameters[0..<nbN])
    sliced.bodySpeedLimits = Array(model.bodySpeedLimits[0..<nbN])
    sliced.bodyAngularFriction = model.bodyAngularFriction.count >= nbN ? Array(model.bodyAngularFriction[0..<nbN]) : []
    sliced.bodyTorsionRadius = model.bodyTorsionRadius.count >= nbN ? Array(model.bodyTorsionRadius[0..<nbN]) : []
    sliced.bodyContactGaps = model.bodyContactGaps.count >= nbN ? Array(model.bodyContactGaps[0..<nbN]) : []
    sliced.bodyAdhesion = model.bodyAdhesion.count >= nbN ? Array(model.bodyAdhesion[0..<nbN]) : []
    if model.nonCollidingPatchRadii.count >= nbN {
        sliced.nonCollidingPatchRadii = Array(model.nonCollidingPatchRadii[0..<nbN])
    }
    sliced.builtinAngularMaterial = model.builtinAngularMaterial.filter { $0.key < nbN }

    let bodyLimit = model.collisionExcludedIsGlobal ? nbN : nb0
    sliced.collisionExcluded = Set(model.collisionExcluded.filter { key in
        let (lo, hi) = (Int(key >> 32), Int(key & 0xffff_ffff))
        return lo >= 0 && lo < bodyLimit && hi >= 0 && hi < bodyLimit
    })
    sliced.collisionExcludedStatic = Set(model.collisionExcludedStatic.filter { key in
        let body = Int(key >> 32)
        return body >= 0 && body < bodyLimit
    })
    sliced.collisionExcludedIsGlobal = (targetWorlds > 1) && model.collisionExcludedIsGlobal

    if !model.closureBodyA.isEmpty {
        guard model.closureWorldStart.count > targetWorlds else { return nil }
        let (c0, c1) = (Int(model.closureWorldStart[0]), Int(model.closureWorldStart[targetWorlds]))
        guard c0 == 0, c1 >= 0, c1 <= model.closureBodyA.count,
              model.closureBodyB.count >= c1, model.closureRA.count >= c1, model.closureRB.count >= c1,
              model.closureRestRotation.count >= c1, model.closureLockRotation.count >= c1
        else { return nil }
        for c in c0..<c1 {
            let (a, b) = (Int(model.closureBodyA[c]), Int(model.closureBodyB[c]))
            guard (a == -1 || (a >= 0 && a < nbN)), (b == -1 || (b >= 0 && b < nbN)) else { return nil }
        }
        func sliceOpt<T>(_ src: [T], factor: Int = 1) -> [T]? {
            if src.isEmpty { return [] }
            guard src.count >= c1 * factor else { return nil }
            return Array(src[(c0 * factor)..<(c1 * factor)])
        }
        sliced.closureBodyA = Array(model.closureBodyA[c0..<c1])
        sliced.closureBodyB = Array(model.closureBodyB[c0..<c1])
        sliced.closureRA = Array(model.closureRA[c0..<c1])
        sliced.closureRB = Array(model.closureRB[c0..<c1])
        sliced.closureRestRotation = Array(model.closureRestRotation[c0..<c1])
        sliced.closureLockRotation = Array(model.closureLockRotation[c0..<c1])
        guard let en = sliceOpt(model.closureEnabled),
              let ha = sliceOpt(model.closureHingeAxisA),
              let hb = sliceOpt(model.closureHingeAxisB),
              let arm = sliceOpt(model.closureArmature),
              let damp = sliceOpt(model.closureDamping),
              let frac = sliceOpt(model.closureFracture),
              let fracLin = sliceOpt(model.closureFractureLinear),
              let rel = sliceOpt(model.closureStartsReleased),
              let isCab = sliceOpt(model.closureIsCable),
              let cabPR = sliceOpt(model.closureCableParentRot),
              let cabCR = sliceOpt(model.closureCableChildRot),
              let cabRQ = sliceOpt(model.closureCableRestQ),
              let cabKe = sliceOpt(model.closureCableKe, factor: 6),
              let cabKd = sliceOpt(model.closureCableKd, factor: 6),
              let cabEps = sliceOpt(model.closureCableDahlEpsMax),
              let cabTau = sliceOpt(model.closureCableDahlTau)
        else { return nil }
        sliced.closureEnabled = en; sliced.closureHingeAxisA = ha; sliced.closureHingeAxisB = hb
        sliced.closureArmature = arm; sliced.closureDamping = damp; sliced.closureFracture = frac
        sliced.closureFractureLinear = fracLin; sliced.closureStartsReleased = rel
        sliced.closureIsCable = isCab; sliced.closureCableParentRot = cabPR
        sliced.closureCableChildRot = cabCR; sliced.closureCableRestQ = cabRQ
        sliced.closureCableKe = cabKe; sliced.closureCableKd = cabKd
        sliced.closureCableDahlEpsMax = cabEps; sliced.closureCableDahlTau = cabTau
        sliced.closureWorldStart = Array(model.closureWorldStart[0...targetWorlds])
    }

    if !model.mimicConstraints.isEmpty {
        sliced.mimicConstraints = model.mimicConstraints.filter {
            $0.followerDof >= 0 && $0.followerDof < ndN && $0.leaderDof >= 0 && $0.leaderDof < ndN
                && $0.followerCoordinate >= 0 && $0.followerCoordinate < nqN
                && $0.leaderCoordinate >= 0 && $0.leaderCoordinate < nqN
        }
    }
    let initArtGrav = model.initialArticulationGravities
    if initArtGrav.count >= artsPerWorld { sliced.gravity = initArtGrav[0] }
    return sliced
}

// MARK: - Unified Composable Compilation Eligibility Validation

/// Shared eligibility checks required by every compiled Metal path (full-step, dynamics-stage,
/// and direct `SteelMetalCodegen`). Single source of truth for model/option/solver-state guards.
func steelCommonIneligibilityReason(
    model: SteelModel,
    options: SteelOptions,
    profile: SteelMetalCompilationProfile? = nil,
    isHeterogeneousWorlds: Bool = false,
    allActive: Bool = true
) -> String? {
    if isHeterogeneousWorlds { return "heterogeneous worlds use the general solver" }
    if model.hasCableJoints { return "cable joints use the general solver" }
    if model.hasDahlHysteresis { return "Dahl hysteresis uses the general solver" }
    if !model.kinematicRotations.isEmpty { return "kinematic rotations use the general solver" }
    if (profile?.hasPrescribedMotion ?? false) || model.bodyMotionParameters.contains(where: { $0.w != 0 }) {
        return "prescribed kinematic motion uses the general solver"
    }
    if (profile?.hasJointFrictionLoad ?? false) || model.jointFrictionLoadCoefficient.contains(where: { $0 > 0 }) {
        return "load-dependent joint friction uses the general solver"
    }
    if options.sleepEnabled || (profile?.hadSleepEnabledDuringRun ?? false) {
        return "island sleeping uses the general solver"
    }
    if options.massMatrixInterval > 1 { return "compiled Metal kernels require massMatrixInterval == 1" }
    if profile?.hasRodTree == true { return "RodTree fast path uses the general solver" }
    if profile?.hasClosureMotion == true { return "closure rotor motion uses the general solver" }
    if profile?.usesBodyWrenches == true { return "external body wrenches use the general solver" }
    if profile?.hasRecordingTape == true { return "backward tape recording uses the general solver" }
    if !allActive { return "inactive bodies or articulations use the general solver" }
    return steelValidateUniformWorldParameters(model: model)
}

/// Additional eligibility checks for compiled dynamics-stage hooks beyond `steelCommonIneligibilityReason`.
func steelDynamicsStageIneligibilityReason(observables: SteelObservables) -> String? {
    observables.contains(.bodyParentForce)
        ? "dynamics-stage compilation does not support .bodyParentForce observables" : nil
}

/// Worst-case per-world constraint row count that general Metal (`steel_build_rows` +
/// `steel_vel_limit_rows`) can demand for a contact-free, closure-free, dry-friction-free world.
/// Full-step compilation bakes joint constraints into registers without using the solver's row
/// buffer, so it must only activate when `capacity.maxRowsPerWorld` covers this upper bound —
/// otherwise explicit small row caps would silently bypass `RowCapacityError`.
func steelMaxFullStepRowsPerWorld(singleModel: SteelModel, options: SteelOptions) -> Int {
    var worst = singleModel.mimicConstraints.count
    let infFrac = options.velocityLimitActivationFraction.isInfinite
    for j in 0..<singleModel.jointCount {
        guard let jt = SteelJointType(rawValue: singleModel.jointType[j]) else { continue }
        let dStart = Int(singleModel.jointQdStart[j])
        let dEnd = Int(singleModel.jointQdStart[j + 1])
        let isScalar = jt.hasScalarCoordinates
        if isScalar {
            for d in dStart..<dEnd {
                if singleModel.limitLower[d].isFinite { worst += 1 }
                if singleModel.limitUpper[d].isFinite { worst += 1 }
                let cap = singleModel.effortLimit[d]
                let hasDrive = (singleModel.targetKe[d] > 0 || singleModel.targetKd[d] > 0)
                let boundedDrive = cap.isFinite && cap > 0 && hasDrive
                if boundedDrive { worst += 1 }
            }
        }
        if isScalar || jt == .free {
            for d in dStart..<dEnd {
                let vlim = singleModel.velocityLimit[d]
                guard vlim > 0 && vlim.isFinite && !infFrac else { continue }
                let cap = singleModel.effortLimit[d]
                let hasDrive = (singleModel.targetKe[d] > 0 || singleModel.targetKd[d] > 0)
                let boundedDrive = isScalar && cap.isFinite && cap > 0 && hasDrive
                if !(boundedDrive && options.fuseJointVelocityLimits) {
                    worst += 2
                }
            }
        }
    }
    return worst
}

/// Additional eligibility checks for compiled full-step rollout hooks beyond `steelCommonIneligibilityReason`.
func steelFullStepIneligibilityReason(
    model: SteelModel,
    singleModel: SteelModel? = nil,
    options: SteelOptions,
    profile: SteelMetalCompilationProfile?,
    hasContacts: Bool,
    hasExternalProducer: Bool,
    observables: SteelObservables
) -> String? {
    if hasExternalProducer { return "full-step compilation does not support external contact producers" }
    if hasContacts { return "full-step compilation requires a contact-free model" }
    if !model.closureBodyA.isEmpty { return "full-step compilation does not support loop closures" }
    if !model.mimicConstraints.isEmpty, let reason = validateFullStepMimics(model: model) { return reason }
    if !observables.isEmpty { return "full-step compilation does not support solver observables" }
    if profile?.hasConstraintSolutionTape == true { return "full-step compilation does not support constraint solution recording" }
    if profile?.hasNonUniformGravityState == true { return "full-step compilation requires uniform runtime gravity" }
    if model.jointFriction.contains(where: { $0 > 0 }) { return "full-step compilation does not support dry joint friction" }
    if options.velocityIterations > 0 { return "full-step compilation does not support velocity relaxation iterations" }
    if options.impactModel != .steelBias { return "full-step compilation requires impactModel == .steelBias" }
    if options.nesterovMomentum { return "full-step compilation does not support Nesterov momentum" }
    if options.convergenceEpsilon > 0 { return "full-step compilation does not support early-exit convergenceEpsilon" }
    if let proto = singleModel {
        let worstRows = steelMaxFullStepRowsPerWorld(singleModel: proto, options: options)
        if let families = profile?.constraintFamilies, worstRows > 0 {
            return "full-step compilation does not enforce explicit constraint family budgets (articulation=\(families.articulation), freeBody=\(families.freeBody))"
        }
        if let cap = profile?.maxRowsPerWorld, worstRows > cap {
            return "full-step compilation requires maxRowsPerWorld (\(cap)) >= worst-case joint constraint rows (\(worstRows))"
        }
    }
    return nil
}

/// Additional eligibility checks for unconstrained `SteelMetalCodegen.compileFullStepEncoder`.
func steelUnconstrainedFullStepIneligibilityReason(model: SteelModel, options: SteelOptions) -> String? {
    if let common = steelCommonIneligibilityReason(model: model, options: options) { return common }
    if let fullStep = steelFullStepIneligibilityReason(
        model: model, options: options, profile: nil,
        hasContacts: modelHasAnyPotentialContacts(model),
        hasExternalProducer: !model.contactBodyOfShape.isEmpty,
        observables: options.observables)
    { return fullStep }
    if !model.mimicConstraints.isEmpty { return "unconstrained full-step codegen does not support mimic constraints" }
    if model.bodySpeedLimits.contains(where: { $0.x > 0 || $0.y > 0 }) {
        return "unconstrained full-step codegen does not support body speed limits"
    }
    for d in 0..<model.dofCount {
        if model.limitLower[d].isFinite || model.limitUpper[d].isFinite {
            return "unconstrained full-step codegen does not support joint limits"
        }
        if model.velocityLimit[d] > 0 && model.velocityLimit[d].isFinite {
            return "unconstrained full-step codegen does not support joint velocity limits"
        }
        if (model.targetKe[d] > 0 || model.targetKd[d] > 0), !model.clampsExplicitDriveEffort[d],
           model.effortLimit[d] > 0 && model.effortLimit[d].isFinite
        {
            return "unconstrained full-step codegen does not support explicit bounded drive rows"
        }
    }
    return nil
}

private func modelHasAnyPotentialContacts(_ model: SteelModel) -> Bool {
    guard model.worldCount > 0 else { return false }
    if !model.contactBodyOfShape.isEmpty { return true }
    let nb = model.bodyCount / model.worldCount
    for w in 0..<model.worldCount {
        let bStart = w * nb
        let colliding = (0..<nb).filter { model.bodyShape[bStart + $0] != .none }
        guard !colliding.isEmpty else { continue }
        if model.groundEnabled || !model.staticShapes.isEmpty { return true }
        for i in 0..<colliding.count {
            for j in (i + 1)..<colliding.count {
                let (a, b) = (colliding[i], colliding[j])
                let keyLocal = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                let keyGlobal = (UInt64(min(bStart + a, bStart + b)) << 32) | UInt64(max(bStart + a, bStart + b))
                let excluded = model.collisionExcludedIsGlobal
                    ? model.collisionExcluded.contains(keyGlobal)
                    : model.collisionExcluded.contains(keyLocal)
                if !excluded { return true }
            }
        }
    }
    return false
}

private func validateFullStepMimics(model: SteelModel) -> String? {
    var dofToArt = [Int](repeating: -1, count: model.dofCount)
    for a in 0..<model.articulationCount {
        let d0 = Int(model.articulationDofStart[a])
        let ndA = Int(model.articulationDofCount[a])
        for d in d0..<(d0 + ndA) where d >= 0 && d < model.dofCount { dofToArt[d] = a }
    }
    for mimic in model.mimicConstraints where mimic.enabled {
        guard mimic.followerDof >= 0, mimic.followerDof < model.dofCount,
              mimic.leaderDof >= 0, mimic.leaderDof < model.dofCount,
              mimic.followerDof != mimic.leaderDof,
              dofToArt[mimic.followerDof] >= 0,
              dofToArt[mimic.followerDof] == dofToArt[mimic.leaderDof]
        else { return "full-step compilation only supports same-articulation mimic constraints" }
    }
    guard model.worldCount > 1 else { return nil }
    let worlds = model.worldCount
    let (ndPerW, nqPerW) = (model.dofCount / worlds, model.coordCount / worlds)
    let w0Mimics = model.mimicConstraints.filter { $0.followerDof >= 0 && $0.followerDof < ndPerW }
    guard model.mimicConstraints.count == w0Mimics.count * worlds else {
        return "full-step compilation requires uniform mimic constraints across worlds"
    }
    for w in 1..<worlds {
        let wMimics = model.mimicConstraints.filter {
            $0.followerDof >= w * ndPerW && $0.followerDof < (w + 1) * ndPerW
        }
        guard wMimics.count == w0Mimics.count else {
            return "full-step compilation requires uniform mimic constraints across worlds"
        }
        for (a, b) in zip(w0Mimics, wMimics) {
            guard b.followerDof == a.followerDof + w * ndPerW,
                  b.leaderDof == a.leaderDof + w * ndPerW,
                  b.followerCoordinate == a.followerCoordinate + w * nqPerW,
                  b.leaderCoordinate == a.leaderCoordinate + w * nqPerW,
                  b.offset == a.offset, b.scale == a.scale, b.enabled == a.enabled
            else { return "full-step compilation requires uniform mimic constraints across worlds" }
        }
    }
    return nil
}
