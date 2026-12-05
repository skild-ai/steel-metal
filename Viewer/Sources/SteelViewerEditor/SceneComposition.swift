// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
import simd

extension SceneDescription.Shape {
    var isEditorFloor: Bool {
        body == nil && geometry == .plane && abs(pose.position.z) < 1e-9
            && simd_distance(pose.rotation.act(SIMD3(0, 0, 1)), SIMD3(0, 0, 1)) < 1e-9
    }
}

extension SceneDescription {
    /// Give world-attached props a fixed body so picking them identifies their imported instance.
    func withOwnedWorldGeometry() -> Self {
        guard
            shapes.contains(where: { $0.body == nil && !$0.isEditorFloor && $0.geometry != .plane })
                || visuals.contains(where: { $0.body == nil })
        else { return self }
        var copy = self
        let anchor = copy.bodies.count
        copy.bodies.append(.init(name: name, mass: 1, principalInertia: .one))
        copy.joints.append(.fixed("World geometry mount", parent: nil, child: anchor, parentFrame: .identity))
        for i in copy.shapes.indices where copy.shapes[i].body == nil && copy.shapes[i].geometry != .plane {
            copy.shapes[i].body = anchor
        }
        for i in copy.visuals.indices where copy.visuals[i].body == nil { copy.visuals[i].body = anchor }
        return copy
    }

    /// Compose single-world assets. The shared editor floor is always shape zero.
    mutating func appendInstance(_ asset: Self, placement: ScenePose, fixedBase: Bool?) {
        let base = asset.joints.first { $0.parent == nil && !$0.isLoopClosure }?.child
        let bodyStart = bodies.count, jointStart = joints.count
        let articulationStart = (joints.compactMap(\.sourceArticulation).max() ?? -1) + 1
        for var body in asset.bodies {
            if let pose = body.passthrough?.pose { body.passthrough?.pose = placement * pose }
            bodies.append(body)
        }
        for var joint in asset.joints {
            if let parent = joint.parent {
                joint.parent = parent + bodyStart
            } else {
                joint.parentFrame = placement * joint.parentFrame
                if joint.child == base, !joint.isLoopClosure, let fixedBase {
                    if fixedBase && joint.kind == .free {
                        // Weld the two attachment frames at the current joint coordinates.
                        let q = joint.position ?? joint.kind.neutralCoordinates
                        let motion = ScenePose(
                            position: SIMD3(q[0], q[1], q[2]),
                            rotation: simd_quatd(ix: q[3], iy: q[4], iz: q[5], r: q[6]))
                        joint.parentFrame = joint.parentFrame * motion
                        joint.kind = .fixed
                        joint.dofs = []
                        joint.position = nil
                        joint.velocity = nil
                    } else if !fixedBase && joint.kind == .fixed {
                        joint.kind = .free
                        joint.dofs = Joint.defaultDofs(.free)
                        joint.position = joint.kind.neutralCoordinates
                        joint.velocity = nil
                    }
                }
            }
            joint.child += bodyStart
            joint.mimic?.leader += jointStart
            if let group = joint.sourceArticulation, group >= 0 { joint.sourceArticulation = group + articulationStart }
            joints.append(joint)
        }
        for var constraint in asset.mimicConstraints {
            constraint.follower += jointStart
            constraint.relationship.leader += jointStart
            mimicConstraints.append(constraint)
        }
        importedEqualities.append(contentsOf: asset.importedEqualities)
        var shapeMap: [Int] = []
        for var shape in asset.shapes {
            if shape.isEditorFloor {
                shapeMap.append(0)
                continue
            }
            if let body = shape.body { shape.body = body + bodyStart } else { shape.pose = placement * shape.pose }
            shapeMap.append(shapes.count)
            shapes.append(shape)
        }
        for pair in asset.excludedShapePairs {
            let a = shapeMap[pair.a], b = shapeMap[pair.b]
            if a != b { excludedShapePairs.append(.init(a, b)) }
        }
        for var visual in asset.visuals {
            if let body = visual.body { visual.body = body + bodyStart } else { visual.pose = placement * visual.pose }
            visuals.append(visual)
        }
        for var actuator in asset.actuators {
            actuator.joint += jointStart
            actuators.append(actuator)
        }
    }
}
