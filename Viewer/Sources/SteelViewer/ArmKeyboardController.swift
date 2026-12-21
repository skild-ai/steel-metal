// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import Solver
import SteelViewerRender
import simd

/// A detected fixed-base robot arm (plus optional gripper) in world 0 of a `SteelModel`.
public struct ArmRig: Sendable, Equatable {
    public struct JointSpec: Sendable, Equatable {
        public let jointIndex: Int
        public let parentBody: Int
        public let childBody: Int
        public let qIndex: Int
        public let dofIndex: Int
        public let isRevolute: Bool
        public let axis: F3
        public let lower: Float
        public let upper: Float

        /// Maps normalized gripper closure in [0, 1] (0 = open, 1 = squeezed/closed) to joint target.
        public func gripperTarget(forClosure closure: Float) -> Float {
            let c = min(max(closure, 0), 1)
            return upper + c * (lower - upper)
        }

        /// Maps a current gripper joint position back to normalized closure in [0, 1].
        public func gripperClosure(forPosition position: Float) -> Float {
            let span = upper - lower
            guard span > 1e-6 else { return 0 }
            return min(max((upper - position) / span, 0), 1)
        }
    }

    public let name: String
    public let articulation: Int
    public let endEffectorBody: Int
    public let endEffectorLocalPoint: F3
    /// Root-to-tip driven 1-DOF arm joints (at least 2).
    public let armJoints: [JointSpec]
    /// Driven 1-DOF gripper/finger joints (empty if the arm has no gripper).
    public let gripperJoints: [JointSpec]

    public var hasGripper: Bool { !gripperJoints.isEmpty }
}

/// Interactive keyboard end-effector IK + gripper controller for robot arms in `SteelViewer`.
///
/// Remains completely passive until the user presses an arm control key (so existing scene
/// controllers and initial joint targets run undisturbed). Once engaged, integrates the
/// end-effector target position/orientation from `WASDQE` + `IJKL/UO`, solves damped
/// least-squares (DLS) inverse kinematics via `SteelCPUSolver` forward kinematics, and drives
/// gripper joints via `F` (squeeze) / `R` (open) / `G` (toggle).
public final class ArmKeyboardController {
    public let model: SteelModel
    public let rigs: [ArmRig]
    public private(set) var activeRigIndex: Int = 0

    private var active = false
    private var orientationControlled = false
    private var targetPosition: F3 = .zero
    private var targetRotation: Quat = Quat(real: 1, imag: .zero)
    private var targetQ: [Float] = []
    private var gripperClosure: Float = 0
    private var input: ArmControlInput = .zero
    private var ikState: SteelState

    private static let gripperKeywords = [
        "gripper", "jaw", "finger", "claw", "pinch", "pad", "thumb",
    ]

    public init?(model: SteelModel, jointNames: [String] = [], bodyNames: [String] = []) {
        let detected = Self.detectRigs(in: model, jointNames: jointNames, bodyNames: bodyNames)
        guard !detected.isEmpty else { return nil }
        self.model = model
        self.rigs = detected
        self.ikState = SteelState(model: model)
    }

    public var activeRig: ArmRig { rigs[activeRigIndex] }

    /// Whether the user has engaged interactive arm control or is currently sending input.
    public var isEngaged: Bool { active || !input.isZero }

    public var status: ArmControlStatus {
        let rig = activeRig
        return ArmControlStatus(
            armName: rig.name,
            armIndex: activeRigIndex,
            armCount: rigs.count,
            active: active,
            hasGripper: rig.hasGripper,
            targetPosition: targetPosition,
            gripperClosure: gripperClosure
        )
    }

    public func setInput(_ newInput: ArmControlInput) {
        input = newInput
    }

    public func reset(state: SteelState, kinematics: SteelCPUSolver) {
        active = false
        orientationControlled = false
        input = .zero
        syncFromState(state, kinematics: kinematics)
    }

    public func perform(_ action: ArmControlAction, state: SteelState, kinematics: SteelCPUSolver) {
        switch action {
        case .cycleArm:
            guard rigs.count > 1 else { return }
            activeRigIndex = (activeRigIndex + 1) % rigs.count
            orientationControlled = false
            syncFromState(state, kinematics: kinematics)
        case .resyncTarget:
            orientationControlled = false
            syncFromState(state, kinematics: kinematics)
            active = true
        case .toggleGripper:
            if !active {
                syncFromState(state, kinematics: kinematics)
                active = true
            }
            guard activeRig.hasGripper else { return }
            gripperClosure = gripperClosure >= 0.5 ? 0 : 1
        }
    }

    /// Runs one control step. Returns `true` when arm/gripper `state.targetPos` was written.
    public func apply(dt: Float, state: inout SteelState, kinematics: SteelCPUSolver) -> Bool {
        if !active {
            guard !input.isZero else { return false }
            syncFromState(state, kinematics: kinematics)
            active = true
        }

        let rig = activeRig
        let safeDt = min(max(dt, 0), 0.1)

        if simd_length_squared(input.linearVelocity) > 0 {
            targetPosition += input.linearVelocity * safeDt
        }
        if simd_length_squared(input.angularVelocity) > 0 {
            let omega = input.angularVelocity
            let speed = simd_length(omega)
            let angle = speed * safeDt
            if angle > 1e-6 {
                let delta = Quat(angle: angle, axis: omega / speed)
                targetRotation = simd_normalize(delta * targetRotation)
                orientationControlled = true
            }
        }
        if rig.hasGripper, input.gripperVelocity != 0 {
            gripperClosure = min(max(gripperClosure + input.gripperVelocity * safeDt, 0), 1)
        }

        solveIK(rig: rig, state: state, kinematics: kinematics)

        for (k, joint) in rig.armJoints.enumerated() {
            state.targetPos[joint.dofIndex] = targetQ[k]
            state.targetVel[joint.dofIndex] = 0
        }
        for joint in rig.gripperJoints {
            state.targetPos[joint.dofIndex] = joint.gripperTarget(forClosure: gripperClosure)
            state.targetVel[joint.dofIndex] = 0
        }
        return true
    }

    // MARK: - Sync & IK

    private func syncFromState(_ state: SteelState, kinematics: SteelCPUSolver) {
        let rig = activeRig
        let poses = kinematics.worldBodyStates(state)
        let eePose = poses[rig.endEffectorBody].pose
        targetPosition = eePose.point(rig.endEffectorLocalPoint)
        targetRotation = eePose.rotation
        targetQ = rig.armJoints.map { clampJoint(state.q[$0.qIndex], $0) }
        if rig.hasGripper {
            let avg = rig.gripperJoints.reduce(Float(0)) { acc, j in
                acc + j.gripperClosure(forPosition: state.q[j.qIndex])
            } / Float(rig.gripperJoints.count)
            gripperClosure = min(max(avg, 0), 1)
        } else {
            gripperClosure = 0
        }
    }

    private func solveIK(rig: ArmRig, state: SteelState, kinematics: SteelCPUSolver) {
        let n = rig.armJoints.count
        guard n > 0 else { return }
        if targetQ.count != n {
            targetQ = rig.armJoints.map { clampJoint(state.q[$0.qIndex], $0) }
        }
        ikState.q = state.q

        let useOrientation = orientationControlled && n >= 5
        let m = useOrientation ? 6 : 3
        let dampingSq: Float = 0.04 * 0.04
        let rotWeight: Float = 0.25
        let maxStep: Float = 0.15

        var cols = [SIMD3<Float>](repeating: .zero, count: n)
        var rotCols = [SIMD3<Float>](repeating: .zero, count: n)

        for _ in 0..<4 {
            for k in 0..<n { ikState.q[rig.armJoints[k].qIndex] = targetQ[k] }
            let poses = kinematics.worldBodyStates(ikState)
            let eePose = poses[rig.endEffectorBody].pose
            let pEE = eePose.point(rig.endEffectorLocalPoint)

            var ePos = targetPosition - pEE
            let posErrLen = simd_length(ePos)
            if posErrLen > 0.25 { ePos *= 0.25 / posErrLen }

            var eRot = F3.zero
            if useOrientation {
                let qErr = targetRotation * eePose.rotation.conjugate
                let sign: Float = qErr.real < 0 ? -1 : 1
                eRot = qErr.imag * (2 * sign)
                let rotErrLen = simd_length(eRot)
                if rotErrLen > 0.5 { eRot *= 0.5 / rotErrLen }
            }

            if posErrLen < 1e-4 && (!useOrientation || simd_length(eRot) < 1e-3) {
                break
            }

            for k in 0..<n {
                let j = rig.armJoints[k]
                let parentPose = j.parentBody >= 0 ? poses[j.parentBody].pose : .identity
                let jointWorld = parentPose * model.jointXp[j.jointIndex]
                let axisWorld = jointWorld.vector(j.axis)
                if j.isRevolute {
                    cols[k] = simd_cross(axisWorld, pEE - jointWorld.position)
                    rotCols[k] = axisWorld * rotWeight
                } else {
                    cols[k] = axisWorld
                    rotCols[k] = .zero
                }
            }

            // Build m x m symmetric positive-definite matrix A = J J^T + lambda^2 I and rhs e.
            var a = [Float](repeating: 0, count: m * m)
            var rhs = [Float](repeating: 0, count: m)
            rhs[0] = ePos.x; rhs[1] = ePos.y; rhs[2] = ePos.z
            if useOrientation {
                rhs[3] = eRot.x * rotWeight
                rhs[4] = eRot.y * rotWeight
                rhs[5] = eRot.z * rotWeight
            }

            for k in 0..<n {
                let p = cols[k]
                let v: [Float] = useOrientation
                    ? [p.x, p.y, p.z, rotCols[k].x, rotCols[k].y, rotCols[k].z]
                    : [p.x, p.y, p.z]
                for r in 0..<m {
                    for c in 0...r {
                        a[r * m + c] += v[r] * v[c]
                    }
                }
            }
            for i in 0..<m { a[i * m + i] += dampingSq }

            guard let y = solveSPD(a, rhs: rhs, n: m) else { break }

            for k in 0..<n {
                var dq = cols[k].x * y[0] + cols[k].y * y[1] + cols[k].z * y[2]
                if useOrientation {
                    dq += rotCols[k].x * y[3] + rotCols[k].y * y[4] + rotCols[k].z * y[5]
                }
                dq = min(max(dq, -maxStep), maxStep)
                targetQ[k] = clampJoint(targetQ[k] + dq, rig.armJoints[k])
            }
        }
    }

    private func clampJoint(_ q: Float, _ j: ArmRig.JointSpec) -> Float {
        var v = q
        if j.lower.isFinite { v = max(v, j.lower) }
        if j.upper.isFinite { v = min(v, j.upper) }
        return v
    }

    /// Solves `A y = rhs` for small `n x n` SPD `A` (lower triangle populated) via Cholesky.
    private func solveSPD(_ a: [Float], rhs: [Float], n: Int) -> [Float]? {
        var l = [Float](repeating: 0, count: n * n)
        for i in 0..<n {
            for j in 0...i {
                var sum = a[i * n + j]
                for k in 0..<j { sum -= l[i * n + k] * l[j * n + k] }
                if i == j {
                    guard sum > 1e-12 else { return nil }
                    l[i * n + j] = sqrt(sum)
                } else {
                    l[i * n + j] = sum / l[j * n + j]
                }
            }
        }
        var z = [Float](repeating: 0, count: n)
        for i in 0..<n {
            var sum = rhs[i]
            for k in 0..<i { sum -= l[i * n + k] * z[k] }
            z[i] = sum / l[i * n + i]
        }
        var y = [Float](repeating: 0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = z[i]
            for k in (i + 1)..<n { sum -= l[k * n + i] * y[k] }
            y[i] = sum / l[i * n + i]
        }
        return y
    }

    // MARK: - Arm Auto-Detection

    /// Detects fixed-base driven robot arms (and their optional grippers) in world 0 of `model`.
    public static func detectRigs(
        in model: SteelModel,
        jointNames: [String] = [],
        bodyNames: [String] = []
    ) -> [ArmRig] {
        var rigs: [ArmRig] = []
        let bodiesPerWorld = model.bodyCount / max(model.worldCount, 1)

        for art in 0..<model.articulationCount where Int(model.articulationWorld[art]) == 0 {
            let jStart = Int(model.articulationJointStart[art])
            let jEnd = Int(model.articulationJointStart[art + 1])
            guard jStart < jEnd else { continue }

            // Skip floating-base articulations (humanoids, quadrupeds, free bodies).
            let rootType = SteelJointType(rawValue: model.jointType[jStart])
            if rootType == .free { continue }

            // Collect all driven 1-DOF joints (revolute or prismatic with targetKe > 0).
            var drivenJoints: [Int] = []
            var drivenSet: Set<Int> = []
            var childCountByBody: [Int: Int] = [:]
            var jointOfBody: [Int: Int] = [:]
            for j in jStart..<jEnd {
                let child = Int(model.jointChild[j])
                jointOfBody[child] = j
                let jt = SteelJointType(rawValue: model.jointType[j])
                guard jt == .revolute || jt == .prismatic else { continue }
                let dof = Int(model.jointQdStart[j])
                guard dof < model.targetKe.count, model.targetKe[dof] > 0 else { continue }
                drivenJoints.append(j)
                drivenSet.insert(j)
                let parent = Int(model.jointParent[j])
                if parent >= 0 { childCountByBody[parent, default: 0] += 1 }
            }
            guard drivenJoints.count >= 2 else { continue }

            func nameMatchesGripper(_ s: String) -> Bool {
                let low = s.lowercased()
                return gripperKeywords.contains { low.contains($0) }
            }

            // 1. Name-based gripper detection.
            var gripperIndices: [Int] = []
            for j in drivenJoints {
                let jName = j < jointNames.count ? jointNames[j] : ""
                let bIdx = Int(model.jointChild[j])
                let bName = bIdx < bodyNames.count ? bodyNames[bIdx] : ""
                if nameMatchesGripper(jName) || nameMatchesGripper(bName) {
                    gripperIndices.append(j)
                }
            }

            // 2. Structural fallback: 2+ leaf sibling driven joints sharing the same parent body
            //    (e.g. unnamed 2-finger parallel gripper).
            if gripperIndices.isEmpty {
                var leafByParent: [Int: [Int]] = [:]
                for j in drivenJoints {
                    let child = Int(model.jointChild[j])
                    guard (childCountByBody[child] ?? 0) == 0 else { continue }
                    let parent = Int(model.jointParent[j])
                    if parent >= 0 { leafByParent[parent, default: []].append(j) }
                }
                if let best = leafByParent.values
                    .filter({ $0.count >= 2 })
                    .max(by: { $0.count < $1.count })
                {
                    let types = Set(best.map { model.jointType[$0] })
                    if types.count == 1 {
                        gripperIndices = best
                    }
                }
            }

            let gripperSet = Set(gripperIndices)
            let nonGripperDriven = drivenJoints.filter { !gripperSet.contains($0) }
            guard nonGripperDriven.count >= 2 else { continue }

            // Compute depth of each joint in the articulation tree.
            func depth(of j: Int) -> Int {
                var d = 0, cur = j
                while cur >= jStart {
                    let anc = Int(model.jointAncestor[cur])
                    if anc < jStart || anc == cur { break }
                    d += 1
                    cur = anc
                }
                return d
            }

            // End-effector body: parent of gripper joints if present, else deepest driven child body.
            let eeBody: Int
            if let firstGrip = gripperIndices.first, Int(model.jointParent[firstGrip]) >= 0 {
                eeBody = Int(model.jointParent[firstGrip])
            } else {
                let deepest = nonGripperDriven.max { depth(of: $0) < depth(of: $1) }!
                eeBody = Int(model.jointChild[deepest])
            }
            guard eeBody >= 0 && eeBody < bodiesPerWorld else { continue }

            // Walk ancestors from eeBody up to root to collect the ordered arm chain.
            var chainIndices: [Int] = []
            var curJoint = jointOfBody[eeBody]
            while let j = curJoint, j >= jStart {
                if drivenSet.contains(j) && !gripperSet.contains(j) {
                    chainIndices.append(j)
                }
                let anc = Int(model.jointAncestor[j])
                curJoint = (anc >= jStart && anc != j) ? anc : nil
            }
            chainIndices.reverse()
            guard chainIndices.count >= 2 else { continue }

            func makeSpec(_ j: Int) -> ArmRig.JointSpec {
                let qIdx = Int(model.jointQStart[j])
                let dofIdx = Int(model.jointQdStart[j])
                let isRev = SteelJointType(rawValue: model.jointType[j]) == .revolute
                let rawLo = dofIdx < model.limitLower.count ? model.limitLower[dofIdx] : -.infinity
                let rawHi = dofIdx < model.limitUpper.count ? model.limitUpper[dofIdx] : .infinity
                let lo: Float
                let hi: Float
                if gripperSet.contains(j), (!rawLo.isFinite || !rawHi.isFinite || rawLo >= rawHi) {
                    lo = isRev ? -0.5 : 0.0
                    hi = isRev ? 0.5 : 0.04
                } else {
                    lo = rawLo
                    hi = rawHi
                }
                return ArmRig.JointSpec(
                    jointIndex: j,
                    parentBody: Int(model.jointParent[j]),
                    childBody: Int(model.jointChild[j]),
                    qIndex: qIdx,
                    dofIndex: dofIdx,
                    isRevolute: isRev,
                    axis: model.jointAxis[j],
                    lower: lo,
                    upper: hi
                )
            }

            // Pinch point: average of gripper joint parent anchors on eeBody, else eeBody origin.
            var eeLocal = F3.zero
            let attachedGrippers = gripperIndices.filter { Int(model.jointParent[$0]) == eeBody }
            if !attachedGrippers.isEmpty {
                for g in attachedGrippers { eeLocal += model.jointXp[g].position }
                eeLocal /= Float(attachedGrippers.count)
            }

            let rootBody = Int(model.jointChild[jStart])
            let baseName = (rootBody >= 0 && rootBody < bodyNames.count && !bodyNames[rootBody].isEmpty)
                ? bodyNames[rootBody]
                : "Arm \(rigs.count + 1)"

            rigs.append(ArmRig(
                name: baseName,
                articulation: art,
                endEffectorBody: eeBody,
                endEffectorLocalPoint: eeLocal,
                armJoints: chainIndices.map(makeSpec),
                gripperJoints: gripperIndices.map(makeSpec)
            ))
        }
        return rigs
    }
}
