// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Combine
import Foundation
import Scene
import Solver
import SteelViewer
import SwiftUI

/// Targets are set on the main thread and sampled between simulation frames.
final class RobotJointControls: Controller, ObservableObject {
    struct Joint: Identifiable {
        let id: Int  // Compiled dof, unique across all instances in the editor's world.
        let robot: String
        let name: String
        let range: ClosedRange<Double>
        let angular: Bool
    }

    let objectWillChange = ObservableObjectPublisher()
    let joints: [Joint]
    private let initialTargets: [Int: Double]
    private let lock = NSLock()
    private var targets: [Int: Double]

    init(scene: EditorScene, compiled: CompiledScene) {
        var joints: [Joint] = []
        var targets: [Int: Double] = [:]
        var jointOffset = 0
        let compiledIndex = Dictionary(
            uniqueKeysWithValues: compiled.sceneJointOfSteelJoint.enumerated().map { ($1, $0) })
        for entity in scene.entities {
            defer { jointOffset += entity.model.joints.count }
            for actuator in entity.model.actuators where actuator.kind == .position && actuator.dof == 0 {
                let joint = entity.model.joints[actuator.joint]
                guard entity.kind == .robot, joint.kind == .revolute || joint.kind == .prismatic,
                    let index = compiledIndex[jointOffset + actuator.joint],
                    let dof = joint.dofs.first, let drive = dof.drive, drive.stiffness > 0
                else { continue }
                var lo = dof.lower, hi = dof.upper
                if let limits = actuator.controlRange {
                    guard actuator.gear != 0 else { continue }
                    let a = limits.lowerBound / actuator.gear, b = limits.upperBound / actuator.gear
                    lo = max(lo, min(a, b))
                    hi = min(hi, max(a, b))
                }
                guard lo.isFinite, hi.isFinite, lo < hi else { continue }
                let id = Int(compiled.model.jointQdStart[index])
                guard targets[id] == nil else { continue }
                joints.append(
                    .init(
                        id: id, robot: entity.name, name: joint.name, range: lo...hi, angular: joint.kind == .revolute))
                targets[id] = min(max(drive.targetPosition, lo), hi)
            }
        }
        self.joints = joints
        initialTargets = targets
        self.targets = targets
    }

    func prepare(for layout: ControlLayout) {
        lock.withLock { targets = initialTargets }
        // The simulation runner may reset off the main thread, including while paused.
        DispatchQueue.main.async { self.objectWillChange.send() }
    }

    func target(_ joint: Joint) -> Double { lock.withLock { targets[joint.id]! } }

    @MainActor func set(_ value: Double, for joint: Joint) {
        guard value.isFinite else { return }
        objectWillChange.send()
        lock.withLock { targets[joint.id] = min(max(value, joint.range.lowerBound), joint.range.upperBound) }
    }

    func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        lock.withLock {
            for (dof, value) in targets {
                commands.setTargetPosition(Float(value), world: 0, dof: dof)
            }
        }
    }
}

struct RobotJointPanel: View {
    let controls: RobotJointControls

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text("Joint targets").font(.headline)
                ForEach(Array(controls.joints.enumerated()), id: \.element.id) { index, joint in
                    if index == 0 || controls.joints[index - 1].robot != joint.robot {
                        Text(joint.robot).font(.subheadline)
                    }
                    JointSlider(controls: controls, joint: joint)
                }
            }.padding()
        }.frame(width: 220)
    }
}

private struct JointSlider: View {
    @ObservedObject var controls: RobotJointControls
    let joint: RobotJointControls.Joint

    var body: some View {
        let value = controls.target(joint)
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(joint.name.replacingOccurrences(of: "_", with: " ")).lineLimit(1)
                Spacer()
                Text(joint.angular ? String(format: "%.0f°", value * 180 / .pi) : String(format: "%.3f m", value))
                    .monospacedDigit()
            }.font(.caption)
            Slider(
                value: Binding(
                    get: { controls.target(joint) },
                    set: { controls.set($0, for: joint) }), in: joint.range
            )
            .accessibilityLabel(joint.name)
        }
    }
}
