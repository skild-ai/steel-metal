// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import Solver

/// Continuous ramped crank motor with anti-windup lead clamp (matches `steel-webgpu` `CTRL_KIND == 2`
/// / Newton `walkers_strandbeest.py` `crank_targets`).
final class CrankController: Controller {
    let qIndex: Int
    let dof: Int
    let q0: Float
    let omega: Float
    let ramp: Float
    let lead: Float

    private struct Config: Decodable {
        let qIdx: Int
        let dof: Int
        let omega: Double
        let ramp: Double?
        let lead: Double?

        enum CodingKeys: String, CodingKey {
            case qIdx = "q_idx"
            case dof, omega, ramp, lead
        }
    }

    init(qIndex: Int, dof: Int, q0: Float, omega: Float, ramp: Float, lead: Float) {
        self.qIndex = qIndex
        self.dof = dof
        self.q0 = q0
        self.omega = omega
        self.ramp = max(ramp, 1e-6)
        self.lead = max(lead, 0)
    }

    static func load(_ scene: SteelScene, compiled: CompiledScene) throws -> CrankController? {
        guard let control = scene.document.control, control["type"]?.stringValue == "crank" else { return nil }
        let cfg = try JSONDecoder().decode(Config.self, from: JSONEncoder().encode(control))
        guard compiled.steelCoordOfSceneCoord.indices.contains(cfg.qIdx),
              compiled.steelDofOfSceneDof.indices.contains(cfg.dof)
        else { throw ViewerError.load("crank controller indices (q_idx=\(cfg.qIdx), dof=\(cfg.dof)) out of range") }
        let steelQ = compiled.steelCoordOfSceneCoord[cfg.qIdx]
        let steelDof = compiled.steelDofOfSceneDof[cfg.dof]
        guard steelQ >= 0, steelDof >= 0 else {
            throw ViewerError.load("crank controller target (q_idx=\(cfg.qIdx), dof=\(cfg.dof)) is not a tree coordinate")
        }
        let q0 = compiled.initialState.q.indices.contains(steelQ) ? compiled.initialState.q[steelQ] : 0
        return CrankController(
            qIndex: steelQ,
            dof: steelDof,
            q0: q0,
            omega: Float(cfg.omega),
            ramp: Float(cfg.ramp ?? 1.0),
            lead: Float(cfg.lead ?? (250.0 / 3000.0))
        )
    }

    var requiresPerSubstepState: Bool { false }

    func prepare(for layout: ControlLayout) throws {
        try layout.validate(dofs: [dof], for: "crank")
        guard (0..<layout.coordinatesPerWorld).contains(qIndex) else {
            throw ControlError.invalid(controller: "crank", "coordinate \(qIndex) out of range")
        }
    }

    func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        let t = Float(time.midpoint)
        let s = min(max(t / ramp, 0), 1)
        let v = omega * s
        let qRef = q0 + (t >= ramp ? omega * (t - 0.5 * ramp) : 0.5 * omega * t * t / ramp)
        for world in 0..<commands.layout.worlds {
            let qCur = state.q(world: world, coordinate: qIndex)
            let qTgt = lead > 0 ? min(max(qRef, qCur - lead), qCur + lead) : qRef
            commands.setTargetPosition(qTgt, world: world, dof: dof)
            commands.setTargetVelocity(v, world: world, dof: dof)
        }
    }
}

/// Smoothstep counter-twist controller for cable plectoneme demos (matches `steel-webgpu` `CTRL_KIND == 3`
/// / Newton `example_cable_plectoneme.py`).
final class PlectonemeController: Controller {
    struct Endpoint {
        let dof: Int
        let twistSign: Float
    }

    let totalAngle: Float
    let tStart: Float
    let tEnd: Float
    let endpoints: [Endpoint]

    private struct Config: Decodable {
        let turns: Double?
        let tStart: Double?
        let tEnd: Double?

        enum CodingKeys: String, CodingKey {
            case turns
            case tStart = "t_start"
            case tEnd = "t_end"
        }
    }

    init(totalAngle: Float, tStart: Float, tEnd: Float, endpoints: [Endpoint]) {
        self.totalAngle = totalAngle
        self.tStart = tStart
        self.tEnd = tEnd
        self.endpoints = endpoints
    }

    static func load(_ scene: SteelScene, compiled: CompiledScene) throws -> PlectonemeController? {
        guard let control = scene.document.control, control["type"]?.stringValue == "plectoneme" else { return nil }
        let cfg = try JSONDecoder().decode(Config.self, from: JSONEncoder().encode(control))
        var endpoints: [Endpoint] = []
        for anchor in scene.document.rodAnchors ?? [] {
            let sgn = Float(anchor.twistSign ?? 0)
            guard abs(sgn) > 0, let dof = compiled.dof(ofJoint: "rod_anchor_twist_\(anchor.body)") else { continue }
            endpoints.append(Endpoint(dof: dof, twistSign: sgn))
        }
        for clamp in scene.document.rodClamps ?? [] {
            let sgn = Float(clamp.twistSign ?? 0)
            guard abs(sgn) > 0, let dof = compiled.dof(ofJoint: "rod_clamp_twist_\(clamp.body)") else { continue }
            endpoints.append(Endpoint(dof: dof, twistSign: sgn))
        }
        guard !endpoints.isEmpty else { return nil }
        let turns = Float(cfg.turns ?? 6.0)
        return PlectonemeController(
            totalAngle: 2.0 * Float.pi * turns,
            tStart: Float(cfg.tStart ?? 0.5),
            tEnd: Float(cfg.tEnd ?? 6.5),
            endpoints: endpoints
        )
    }

    var requiresPerSubstepState: Bool { false }

    func prepare(for layout: ControlLayout) throws {
        try layout.validate(dofs: endpoints.map(\.dof), for: "plectoneme")
    }

    func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        let t = Float(time.midpoint)
        let dur = max(tEnd - tStart, 1e-6)
        let u = min(max((t - tStart) / dur, 0), 1)
        let angle = totalAngle * (u * u * (3.0 - 2.0 * u))
        let rate = (t >= tStart && t <= tEnd) ? totalAngle * (6.0 * u * (1.0 - u)) / dur : 0.0
        for endpoint in endpoints {
            for world in 0..<commands.layout.worlds {
                commands.setTargetPosition(endpoint.twistSign * angle, world: world, dof: endpoint.dof)
                commands.setTargetVelocity(endpoint.twistSign * rate, world: world, dof: endpoint.dof)
            }
        }
    }
}

/// Fader-to-wheel velocity controller (matches `Prepare.metal` `CTRL_KIND == 1` / `pelican_bicycle`):
/// plays back baked arm targets when present and drives `wheel_v` proportionally to `fader_q / travel`.
final class FaderController: Controller {
    let faderCoordinate: Int
    let wheelDof: Int
    let travel: Float
    let maxSpeed: Float
    let baked: BakedTargetPlayback?

    private struct Config: Decodable {
        let faderQ: Int
        let wheelV: Int
        let travel: Double
        let maxSpeed: Double

        enum CodingKeys: String, CodingKey {
            case faderQ = "fader_q"
            case wheelV = "wheel_v"
            case travel
            case maxSpeed = "max_speed"
        }
    }

    init(faderCoordinate: Int, wheelDof: Int, travel: Float, maxSpeed: Float, baked: BakedTargetPlayback?) {
        self.faderCoordinate = faderCoordinate
        self.wheelDof = wheelDof
        self.travel = travel
        self.maxSpeed = maxSpeed
        self.baked = baked
    }

    static func load(_ scene: SteelScene, compiled: CompiledScene) throws -> FaderController? {
        guard let control = scene.document.control, control["type"]?.stringValue == "fader" else { return nil }
        let cfg = try JSONDecoder().decode(Config.self, from: JSONEncoder().encode(control))
        guard compiled.steelCoordOfSceneCoord.indices.contains(cfg.faderQ),
              compiled.steelDofOfSceneDof.indices.contains(cfg.wheelV)
        else { throw ViewerError.load("fader controller indices (fader_q=\(cfg.faderQ), wheel_v=\(cfg.wheelV)) out of range") }
        let steelQ = compiled.steelCoordOfSceneCoord[cfg.faderQ]
        let steelDof = compiled.steelDofOfSceneDof[cfg.wheelV]
        let travel = Float(cfg.travel), maxSpeed = Float(cfg.maxSpeed)
        guard travel.isNormal, travel > 0, maxSpeed.isFinite else {
            throw ViewerError.load("fader controller requires positive normal Float travel and finite Float max_speed")
        }
        guard steelQ >= 0, steelDof >= 0 else {
            throw ViewerError.load("fader controller target (fader_q=\(cfg.faderQ), wheel_v=\(cfg.wheelV)) is not a tree coordinate")
        }
        let baked = scene.targets.isEmpty ? nil : try BakedTargetPlayback(scene: scene, compiled: compiled)
        return FaderController(
            faderCoordinate: steelQ,
            wheelDof: steelDof,
            travel: travel,
            maxSpeed: maxSpeed,
            baked: baked
        )
    }

    func prepare(for layout: ControlLayout) throws {
        try baked?.prepare(for: layout)
        try layout.validate(dofs: [wheelDof], for: "fader")
        guard (0..<layout.coordinatesPerWorld).contains(faderCoordinate) else {
            throw ControlError.invalid(controller: "fader", "coordinate \(faderCoordinate) out of range")
        }
    }

    func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        baked?.control(time, state: state, commands: commands)
        for world in 0..<commands.layout.worlds {
            let q = state.q(world: world, coordinate: faderCoordinate)
            let ratio = travel > 0 ? min(max(q / travel, 0), 1) : 0
            commands.setTargetVelocity(maxSpeed * ratio, world: world, dof: wheelDof)
        }
    }
}
