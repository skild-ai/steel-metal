// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import simd
import Solver

/// Dual-Franka circular jump-rope swing + closed-loop Roboduck jumping policy controller.
/// Matches `steel-webgpu` `CTRL_KIND == 4` (`control.type == "jump_rope_policy"`).
public final class JumpRopePolicyController: Controller {
    public struct Config: Codable, Sendable {
        public let type: String
        public let omega: Double
        public let ramp: Double
        public let phaseOffset: Double
        public let refPos: [Double]
        public let refYaw: Double
        public let duckFreeQ: Int
        public let duckFreeQd: Int
        public let armDofs: [Int]
        public let armFourier: [[Double]]
        public let gripperDofs: [Int]
        public let gripperTargets: [Double]
        public let duckQIdx: [Int]
        public let duckDofs: [Int]
        public let duckHome: [Double]
        public let duckLower: [Double]
        public let duckUpper: [Double]
        public let jumpBase: [Double]
        public let mlpHidden: Int
        public let mlpActionScale: Double
        public let mlpW1: [Double]
        public let mlpB1: [Double]
        public let mlpW2: [Double]
        public let mlpB2: [Double]
        public let jumpingEnabled: Bool?

        enum CodingKeys: String, CodingKey {
            case type, omega, ramp
            case phaseOffset = "phase_offset"
            case refPos = "ref_pos"
            case refYaw = "ref_yaw"
            case duckFreeQ = "duck_free_q"
            case duckFreeQd = "duck_free_qd"
            case armDofs = "arm_dofs"
            case armFourier = "arm_fourier"
            case gripperDofs = "gripper_dofs"
            case gripperTargets = "gripper_targets"
            case duckQIdx = "duck_q_idx"
            case duckDofs = "duck_dofs"
            case duckHome = "duck_home"
            case duckLower = "duck_lower"
            case duckUpper = "duck_upper"
            case jumpBase = "jump_base"
            case mlpHidden = "mlp_hidden"
            case mlpActionScale = "mlp_action_scale"
            case mlpW1 = "mlp_w1"
            case mlpB1 = "mlp_b1"
            case mlpW2 = "mlp_w2"
            case mlpB2 = "mlp_b2"
            case jumpingEnabled = "jumping_enabled"
        }
    }

    public enum LoadError: Error, CustomStringConvertible {
        case invalid(String)
        public var description: String {
            switch self { case .invalid(let msg): return "jump_rope_policy: \(msg)" }
        }
    }

    public let omega: Float
    public let ramp: Float
    public let phaseOffset: Float
    public let refPos: SIMD3<Float>
    public let refQuatInv: simd_quatf
    public let duckFreeQ: Int
    public let duckFreeQd: Int
    public let armDofs: [Int]
    public let armFourier: [Float] // 14 * 9
    public let gripperDofs: [Int]
    public let gripperTargets: [Float]
    public let duckQIdx: [Int]
    public let duckDofs: [Int]
    public let duckHome: [Float]
    public let duckLower: [Float]
    public let duckUpper: [Float]
    public let jumpBase: [Float] // 16
    public let mlpHidden: Int
    public let mlpActionScale: Float
    public let mlpW1: [Float] // H * 24
    public let mlpB1: [Float] // H
    public let mlpW2: [Float] // 14 * H
    public let mlpB2: [Float] // 14

    /// Test toggle: when `false`, the Roboduck holds its home standing pose without jumping (positive collision control).
    public var jumpingEnabled: Bool = true

    private var obsScratch: [Float]
    private var hiddenScratch: [Float]

    public static func load(_ scene: SteelScene, compiled: CompiledScene) throws -> JumpRopePolicyController? {
        guard let control = scene.document.control, control["type"]?.stringValue == "jump_rope_policy" else {
            return nil
        }
        let cfg = try JSONDecoder().decode(Config.self, from: JSONEncoder().encode(control))
        return try JumpRopePolicyController(config: cfg, compiled: compiled)
    }

    public init(config cfg: Config, compiled: CompiledScene) throws {
        func mapCoord(_ idx: Int, label: String) throws -> Int {
            guard compiled.steelCoordOfSceneCoord.indices.contains(idx) else {
                throw LoadError.invalid("\(label) coord \(idx) out of range")
            }
            let mapped = compiled.steelCoordOfSceneCoord[idx]
            guard mapped >= 0 else { throw LoadError.invalid("\(label) coord \(idx) is not a tree coordinate") }
            return mapped
        }
        func mapDof(_ idx: Int, label: String) throws -> Int {
            guard compiled.steelDofOfSceneDof.indices.contains(idx) else {
                throw LoadError.invalid("\(label) dof \(idx) out of range")
            }
            let mapped = compiled.steelDofOfSceneDof[idx]
            guard mapped >= 0 else { throw LoadError.invalid("\(label) dof \(idx) is not a tree dof") }
            return mapped
        }

        guard cfg.refPos.count == 3 else { throw LoadError.invalid("ref_pos must have 3 elements") }
        guard cfg.armDofs.count == 14, cfg.armFourier.count == 14,
              cfg.armFourier.allSatisfy({ $0.count == 9 }) else {
            throw LoadError.invalid("arm_dofs must be 14 and arm_fourier 14x9")
        }
        guard cfg.gripperDofs.count == cfg.gripperTargets.count else {
            throw LoadError.invalid("gripper_dofs and gripper_targets length mismatch")
        }
        guard cfg.duckQIdx.count == 14, cfg.duckDofs.count == 14,
              cfg.duckHome.count == 14, cfg.duckLower.count == 14, cfg.duckUpper.count == 14 else {
            throw LoadError.invalid("duck joint arrays must each have 14 elements")
        }
        guard cfg.jumpBase.count == 16 else { throw LoadError.invalid("jump_base must have 16 elements") }
        let h = cfg.mlpHidden
        guard h >= 1, h <= 64,
              cfg.mlpW1.count == h * 24, cfg.mlpB1.count == h,
              cfg.mlpW2.count == 14 * h, cfg.mlpB2.count == 14 else {
            throw LoadError.invalid("invalid MLP dimensions for hidden=\(h)")
        }

        self.omega = Float(cfg.omega)
        self.ramp = max(Float(cfg.ramp), 1e-6)
        self.phaseOffset = Float(cfg.phaseOffset)
        self.refPos = SIMD3<Float>(Float(cfg.refPos[0]), Float(cfg.refPos[1]), Float(cfg.refPos[2]))
        let halfYaw = 0.5 * Float(cfg.refYaw)
        self.refQuatInv = simd_quatf(ix: 0, iy: 0, iz: -sinf(halfYaw), r: cosf(halfYaw))

        self.duckFreeQ = try mapCoord(cfg.duckFreeQ, label: "duck_free_q")
        self.duckFreeQd = try mapDof(cfg.duckFreeQd, label: "duck_free_qd")
        self.armDofs = try cfg.armDofs.map { try mapDof($0, label: "arm_dofs") }
        self.armFourier = cfg.armFourier.flatMap { $0.map(Float.init) }
        self.gripperDofs = try cfg.gripperDofs.map { try mapDof($0, label: "gripper_dofs") }
        self.gripperTargets = cfg.gripperTargets.map(Float.init)
        self.duckQIdx = try cfg.duckQIdx.map { try mapCoord($0, label: "duck_q_idx") }
        self.duckDofs = try cfg.duckDofs.map { try mapDof($0, label: "duck_dofs") }
        self.duckHome = cfg.duckHome.map(Float.init)
        self.duckLower = cfg.duckLower.map(Float.init)
        self.duckUpper = cfg.duckUpper.map(Float.init)
        self.jumpBase = cfg.jumpBase.map(Float.init)
        self.mlpHidden = h
        self.mlpActionScale = Float(cfg.mlpActionScale)
        self.mlpW1 = cfg.mlpW1.map(Float.init)
        self.mlpB1 = cfg.mlpB1.map(Float.init)
        self.mlpW2 = cfg.mlpW2.map(Float.init)
        self.mlpB2 = cfg.mlpB2.map(Float.init)
        self.jumpingEnabled = cfg.jumpingEnabled ?? true
        self.obsScratch = [Float](repeating: 0, count: 24)
        self.hiddenScratch = [Float](repeating: 0, count: h)
    }

    public var requiresPerSubstepState: Bool { false }

    public func prepare(for layout: ControlLayout) throws {
        try layout.validate(dofs: armDofs + gripperDofs + duckDofs, for: "jump_rope_policy")
        guard duckFreeQ + 6 < layout.coordinatesPerWorld else {
            throw ControlError.invalid(controller: "jump_rope_policy", "duck_free_q out of range")
        }
        guard duckFreeQd + 5 < layout.dofsPerWorld else {
            throw ControlError.invalid(controller: "jump_rope_policy", "duck_free_qd out of range")
        }
        for q in duckQIdx {
            guard (0..<layout.coordinatesPerWorld).contains(q) else {
                throw ControlError.invalid(controller: "jump_rope_policy", "duck coordinate \(q) out of range")
            }
        }
    }

    @inline(__always)
    private static func wrapAngle(_ a: Float) -> Float {
        atan2f(sinf(a), cosf(a))
    }

    public func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        let t = max(Float(time.midpoint), 0.0)
        let u = min(max(t / ramp, 0.0), 1.0)
        let s = u * u * (3.0 - 2.0 * u)
        let integral = (t <= ramp) ? (ramp * (u * u * u - 0.5 * u * u * u * u)) : (t - 0.5 * ramp)
        let theta = phaseOffset + omega * integral
        let thetaDot = omega * s

        let c1 = cosf(theta), s1 = sinf(theta)
        let c2 = cosf(2.0 * theta), s2 = sinf(2.0 * theta)
        let c3 = cosf(3.0 * theta), s3 = sinf(3.0 * theta)
        let c4 = cosf(4.0 * theta), s4 = sinf(4.0 * theta)

        // 1. Dual Franka circular swings (14 DOFs, 4-harmonic Fourier with analytic velocity feedforward).
        for k in 0..<14 {
            let b = k * 9
            let qTgt = armFourier[b + 0]
                + armFourier[b + 1] * c1 + armFourier[b + 2] * s1
                + armFourier[b + 3] * c2 + armFourier[b + 4] * s2
                + armFourier[b + 5] * c3 + armFourier[b + 6] * s3
                + armFourier[b + 7] * c4 + armFourier[b + 8] * s4
            let qdTgt = thetaDot * (
                1.0 * (-armFourier[b + 1] * s1 + armFourier[b + 2] * c1)
                + 2.0 * (-armFourier[b + 3] * s2 + armFourier[b + 4] * c2)
                + 3.0 * (-armFourier[b + 5] * s3 + armFourier[b + 6] * c3)
                + 4.0 * (-armFourier[b + 7] * s4 + armFourier[b + 8] * c4)
            )
            let dof = armDofs[k]
            for world in 0..<commands.layout.worlds {
                commands.setTargetPosition(qTgt, world: world, dof: dof)
                commands.setTargetVelocity(qdTgt, world: world, dof: dof)
            }
        }

        // 2. Closed Franka grippers.
        for g in 0..<gripperDofs.count {
            let dof = gripperDofs[g]
            let tgt = gripperTargets[g]
            for world in 0..<commands.layout.worlds {
                commands.setTargetPosition(tgt, world: world, dof: dof)
                commands.setTargetVelocity(0.0, world: world, dof: dof)
            }
        }

        // 3. Roboduck closed-loop jump-rope policy (structured phase baseline + 2-layer tanh MLP).
        if !jumpingEnabled {
            for k in 0..<14 {
                let dof = duckDofs[k]
                let home = duckHome[k]
                for world in 0..<commands.layout.worlds {
                    commands.setTargetPosition(home, world: world, dof: dof)
                    commands.setTargetVelocity(0.0, world: world, dof: dof)
                }
            }
            return
        }

        let dCrouch = Self.wrapAngle(theta - (jumpBase[0] + jumpBase[1]))
        let gCrouch = s * expf(-0.5 * powf(dCrouch / max(jumpBase[2], 0.05), 2.0))
        let dLaunch = Self.wrapAngle(theta - jumpBase[0])
        let gLaunch = s * expf(-0.5 * powf(dLaunch / max(jumpBase[3], 0.05), 2.0))
        let dTuck = Self.wrapAngle(theta - (jumpBase[0] + jumpBase[4]))
        let gTuck = s * expf(-0.5 * powf(dTuck / max(jumpBase[5], 0.05), 2.0))

        let dHip = jumpBase[6] * gCrouch + jumpBase[9] * gLaunch + jumpBase[12] * gTuck
        let dKnee = jumpBase[7] * gCrouch + jumpBase[10] * gLaunch + jumpBase[13] * gTuck
        let dAnkle = jumpBase[8] * gCrouch + jumpBase[11] * gLaunch + jumpBase[14] * gTuck
        let headTrack = jumpBase[15] * s * s1

        for world in 0..<commands.layout.worlds {
            let px = state.q(world: world, coordinate: duckFreeQ + 0)
            let py = state.q(world: world, coordinate: duckFreeQ + 1)
            let pz = state.q(world: world, coordinate: duckFreeQ + 2)
            let qx = state.q(world: world, coordinate: duckFreeQ + 3)
            let qy = state.q(world: world, coordinate: duckFreeQ + 4)
            let qz = state.q(world: world, coordinate: duckFreeQ + 5)
            let qw = state.q(world: world, coordinate: duckFreeQ + 6)
            let qLen = max(sqrtf(qx * qx + qy * qy + qz * qz + qw * qw), 1e-8)
            let quat = simd_quatf(ix: qx / qLen, iy: qy / qLen, iz: qz / qLen, r: qw / qLen)
            let qInv = quat.conjugate

            let posRel = refQuatInv.act(SIMD3<Float>(px, py, pz) - refPos)
            let gBody = qInv.act(SIMD3<Float>(0, 0, -1))
            let fwdRel = (refQuatInv * quat).act(SIMD3<Float>(1, 0, 0))

            let vw = SIMD3<Float>(
                state.qd(world: world, dof: duckFreeQd + 0),
                state.qd(world: world, dof: duckFreeQd + 1),
                state.qd(world: world, dof: duckFreeQd + 2))
            let ww = SIMD3<Float>(
                state.qd(world: world, dof: duckFreeQd + 3),
                state.qd(world: world, dof: duckFreeQd + 4),
                state.qd(world: world, dof: duckFreeQd + 5))
            let vBody = qInv.act(vw)
            let wBody = qInv.act(ww)

            let lhr = state.q(world: world, coordinate: duckQIdx[1]) - duckHome[1]
            let lhp = state.q(world: world, coordinate: duckQIdx[2]) - duckHome[2]
            let lk  = state.q(world: world, coordinate: duckQIdx[3]) - duckHome[3]
            let la  = state.q(world: world, coordinate: duckQIdx[4]) - duckHome[4]
            let rhr = state.q(world: world, coordinate: duckQIdx[10]) - duckHome[10]
            let rhp = state.q(world: world, coordinate: duckQIdx[11]) - duckHome[11]
            let rk  = state.q(world: world, coordinate: duckQIdx[12]) - duckHome[12]
            let ra  = state.q(world: world, coordinate: duckQIdx[13]) - duckHome[13]

            obsScratch[0] = posRel.x * 2.0
            obsScratch[1] = posRel.y * 2.0
            obsScratch[2] = posRel.z * 3.0
            obsScratch[3] = gBody.x
            obsScratch[4] = gBody.y
            obsScratch[5] = gBody.z + 1.0
            obsScratch[6] = fwdRel.y
            obsScratch[7] = vBody.x * 0.5
            obsScratch[8] = vBody.y * 0.5
            obsScratch[9] = vBody.z * 0.5
            obsScratch[10] = wBody.x * 0.25
            obsScratch[11] = wBody.y * 0.25
            obsScratch[12] = wBody.z * 0.25
            obsScratch[13] = s1
            obsScratch[14] = c1
            obsScratch[15] = s2
            obsScratch[16] = c2
            obsScratch[17] = s
            obsScratch[18] = 0.5 * (lhp - rhp)
            obsScratch[19] = 0.5 * (lk + rk)
            obsScratch[20] = 0.5 * (la + ra)
            obsScratch[21] = 0.5 * (lhr - rhr)
            obsScratch[22] = 0.5 * (lhp + rhp)
            obsScratch[23] = 0.5 * (lk - rk)

            for j in 0..<mlpHidden {
                var acc = mlpB1[j]
                let row = j * 24
                for i in 0..<24 { acc += mlpW1[row + i] * obsScratch[i] }
                hiddenScratch[j] = tanhf(acc)
            }

            for k in 0..<14 {
                var acc = mlpB2[k]
                let row = k * mlpHidden
                for j in 0..<mlpHidden { acc += mlpW2[row + j] * hiddenScratch[j] }
                let delta = mlpActionScale * tanhf(acc)

                var baseOff: Float = 0.0
                switch k {
                case 2: baseOff = dHip
                case 3: baseOff = dKnee
                case 4: baseOff = dAnkle
                case 5: baseOff = headTrack
                case 6: baseOff = -0.7 * headTrack
                case 11: baseOff = -dHip
                case 12: baseOff = dKnee
                case 13: baseOff = dAnkle
                default: break
                }
                let raw = duckHome[k] + baseOff + delta
                let clamped = min(max(raw, duckLower[k]), duckUpper[k])
                commands.setTargetPosition(clamped, world: world, dof: duckDofs[k])
                commands.setTargetVelocity(0.0, world: world, dof: duckDofs[k])
            }
        }
    }
}
