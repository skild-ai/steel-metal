// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
import Solver

/// Plays back a scene folder's baked drive targets (`SceneTargets`), as sim.js does.
///
/// Column `k` of the targets drives `dofs[k]`. Sampling follows Documentation/SceneFormat.md
/// ("Baked targets"): 60 Hz rows, read at `midpoint * 60 - 0.5` with linear interpolation, or at
/// `floor(time * 60)` when the targets are held, clamped to the recorded rows. Only position targets
/// are written; velocity targets keep their initial values. sim.js reads the targets once per
/// solver substep, so run this controller with a control period of one substep to match it.
///
/// Not reproduced: sim.js's integral correction of the first `integralCount` dofs. It is a quirk of
/// the browser port, absent from Newton's own runs.
public final class BakedTargetPlayback: Controller {
    public let targets: SceneTargets
    public let dofs: [Int]

    /// - Parameters:
    ///   - targets: the scene's baked targets.
    ///   - dofs: the per-world dof driven by each column (`targets.driven` entries).
    public init(targets: SceneTargets, dofs: [Int]) throws {
        let name = "baked target playback"
        guard !targets.isEmpty else { throw ControlError.invalid(controller: name, "the scene has no baked targets") }
        guard dofs.count == targets.driven else {
            throw ControlError.invalid(
                controller: name, "needs one dof per driven column (\(targets.driven)), got \(dofs.count)")
        }
        guard targets.values.count == targets.frames * targets.driven else {
            throw ControlError.invalid(
                controller: name, "holds \(targets.values.count) values for \(targets.frames) x \(targets.driven)")
        }
        guard Set(dofs).count == dofs.count else { throw ControlError.invalid(controller: name, "dofs repeat") }
        self.targets = targets
        self.dofs = dofs
    }

    /// Playback of `scene`'s baked targets on the model `compiled` from it, with the column-to-dof
    /// mapping of the format: column `k` is the k-th dof of the simulated articulations (articulations
    /// that are not a lone FREE or DISTANCE joint), in articulation order.
    public convenience init(scene: SteelScene, compiled: CompiledScene) throws {
        try self.init(targets: scene.targets, dofs: try Self.drivenDofs(scene: scene, compiled: compiled))
    }

    /// The per-world Steel dof of each driven column; see `init(scene:compiled:)`.
    public static func drivenDofs(scene: SteelScene, compiled: CompiledScene) throws -> [Int] {
        let name = "baked target playback"
        let joints = scene.joints
        var byArticulation: [Int: [Int]] = [:]
        for j in 0..<joints.count where joints.articulation[j] >= 0 {
            byArticulation[joints.articulation[j], default: []].append(j)
        }
        var sceneDofs: [Int] = []
        for articulation in byArticulation.keys.sorted() {
            let members = byArticulation[articulation, default: []]
            let loneBody =
                members.count == 1
                && [SceneJointType.free.rawValue, SceneJointType.distance.rawValue].contains(joints.type[members[0]])
            if loneBody { continue }
            for j in members { sceneDofs += Array(joints.qdStart[j]..<joints.qdStart[j + 1]) }
        }
        guard sceneDofs.count >= scene.targets.driven else {
            throw ControlError.invalid(
                controller: name, "\(scene.targets.driven) driven columns but only \(sceneDofs.count) articulated dofs")
        }
        let dofsPerWorld = compiled.model.dofCount / max(compiled.worldCount, 1)
        return try sceneDofs.prefix(scene.targets.driven).map { sceneDof in
            let steel = compiled.steelDofOfSceneDof[sceneDof]
            guard steel >= 0, compiled.worldOfSceneDof[sceneDof] == 0, steel < dofsPerWorld else {
                throw ControlError.invalid(controller: name, "scene dof \(sceneDof) is not a dof of world 0's tree")
            }
            return steel
        }
    }

    public var requiresPerSubstepState: Bool { false }

    public func prepare(for layout: ControlLayout) throws {
        try layout.validate(dofs: dofs, for: "baked target playback")
    }

    public func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        let last = Double(targets.frames - 1)
        let index =
            targets.held
            ? (time.time * SceneTargets.sampleRate).rounded(.down)
            : time.midpoint * SceneTargets.sampleRate - 0.5
        let f = min(max(index, 0), last)
        let a = Int(f), b = min(a + 1, targets.frames - 1)
        let t = Float(f - Double(a))
        for (column, dof) in dofs.enumerated() {
            let value = targets.value(frame: a, dof: column) * (1 - t) + targets.value(frame: b, dof: column) * t
            for world in 0..<commands.layout.worlds {
                commands.setTargetPosition(value, world: world, dof: dof)
            }
        }
    }
}
