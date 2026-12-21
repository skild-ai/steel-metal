// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Solver
import Assets

/// Samples joint targets every substep. Each track stores targets at the
/// ends of consecutive sampling intervals, with an optional lead-in before the repeating part.
final class DriveCycle: Controller, Decodable {
    struct Track: Decodable {
        var dof: Int
        let position: [Float]
        let velocity: [Float]
    }

    let rate: Double
    let repeatFrom: Int
    private var tracks: [Track]

    enum CodingKeys: String, CodingKey {
        case rate, tracks
        case repeatFrom = "repeat_from"
    }

    static func load(_ scene: SteelScene, resolve: (Int) -> Int?) throws -> DriveCycle? {
        guard let control = scene.document.control, control["type"]?.stringValue == "drive_cycle" else { return nil }
        guard scene.targets.isEmpty else {
            throw ViewerError.load("drive_cycle cannot be combined with a baked target table")
        }
        let joints = scene.joints
        let activeDofs = Set((0..<joints.count).filter {
            joints.articulation[$0] >= 0 && [SceneJointType.revolute.rawValue, SceneJointType.prismatic.rawValue,
                SceneJointType.d6.rawValue].contains(joints.type[$0])
        }.flatMap { joints.dofRange($0) })
        let cycle = try JSONDecoder().decode(DriveCycle.self, from: JSONEncoder().encode(control))
        let count = cycle.tracks.first?.position.count ?? 0
        guard cycle.rate.isFinite, cycle.rate > 0, (0..<count).contains(cycle.repeatFrom) else {
            throw ViewerError.load("drive_cycle needs a positive sample rate and a valid repeat_from frame")
        }
        var seen = Set<Int>()
        for i in cycle.tracks.indices {
            let track = cycle.tracks[i]
            guard track.position.count == count, track.velocity.count == count,
                track.position.allSatisfy(\.isFinite), track.velocity.allSatisfy(\.isFinite),
                activeDofs.contains(track.dof), let dof = resolve(track.dof), dof >= 0, seen.insert(dof).inserted
            else { throw ViewerError.load("invalid drive_cycle samples or driven DOF \(track.dof)") }
            cycle.tracks[i].dof = dof
        }
        return cycle
    }

    var requiresPerSubstepState: Bool { false }

    func prepare(for layout: ControlLayout) throws {
        try layout.validate(dofs: tracks.map(\.dof), for: "drive_cycle")
    }

    func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        let count = tracks[0].position.count
        var sample = max(0, (time.time + time.period) * rate - 1)
        if sample >= Double(count) {
            sample = Double(repeatFrom)
                + (sample - Double(repeatFrom)).truncatingRemainder(dividingBy: Double(count - repeatFrom))
        }
        let a = min(Int(sample), count - 1), b = a + 1 == count ? repeatFrom : a + 1
        let t = Float(sample - Double(a))
        for track in tracks {
            let q = track.position[a] + t * (track.position[b] - track.position[a])
            let qd = track.velocity[a] + t * (track.velocity[b] - track.velocity[a])
            for world in 0..<commands.layout.worlds {
                commands.setTargetPosition(q, world: world, dof: track.dof)
                commands.setTargetVelocity(qd, world: world, dof: track.dof)
            }
        }
    }
}
