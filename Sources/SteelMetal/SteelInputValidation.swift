// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/// Invalid caller input rejected before changing solver state or history.
public enum SteelInputError: Error, CustomStringConvertible {
    case timeStep(Float)
    case stepCount(Int)
    case gravityLayout(Int)
    case stateLayout
    case nonFiniteValue(field: String, index: Int)
    case quaternion(joint: Int)
    case kinematicContactsRequireExternalStream

    public var description: String {
        switch self {
        case .kinematicContactsRequireExternalStream:
            return "prescribed surface rotation requires fresh external contacts and timed pose publication"
        case .timeStep(let value):
            return "Steel timestep must be finite and positive; received \(value)"
        case .stepCount(let value):
            return "Steel step count must be nonnegative; received \(value)"
        case .gravityLayout(let worlds):
            return "Steel gravity requires one vector or one vector per world (\(worlds))"
        case .stateLayout:
            return "Steel state coordinate/control counts do not match the model"
        case .nonFiniteValue(let field, let index):
            return "Steel state \(field)[\(index)] must be finite"
        case .quaternion(let joint):
            return "Steel joint \(joint) requires a unit quaternion (squared-norm tolerance 0.001)"
        }
    }
}

@inline(__always)
func steelValidateTimeStep(_ dt: Float) throws {
    guard dt.isFinite && dt > 0 else { throw SteelInputError.timeStep(dt) }
}

/// Accept a broadcast or one gravity vector per local world. Return an empty table for a uniform field.
func steelGravityOverrides(_ values: [SIMD3<Float>], worlds: Int) throws -> [SIMD3<Float>] {
    guard !values.isEmpty, values.count == 1 || values.count == worlds else {
        throw SteelInputError.gravityLayout(worlds)
    }
    for (i, g) in values.enumerated() where !g.x.isFinite || !g.y.isFinite || !g.z.isFinite {
        throw SteelInputError.nonFiniteValue(field: "gravity", index: i)
    }
    return values.dropFirst().allSatisfy { $0 == values[0] } ? [] : values
}

extension SteelState {
    func validateInput(for model: SteelModel) throws {
        guard hasExpectedLayout(for: model) else { throw SteelInputError.stateLayout }
        guard time.isFinite else { throw SteelInputError.nonFiniteValue(field: "time", index: 0) }
        for (field, values) in [
            ("q", q), ("qd", qd), ("targetPos", targetPos),
            ("targetVel", targetVel), ("appliedTau", appliedTau), ("bodyWrenches", bodyWrenches),
        ] {
            if let index = values.firstIndex(where: { !$0.isFinite }) {
                throw SteelInputError.nonFiniteValue(field: field, index: index)
            }
        }
        // FK assumes unit quaternions. Zero and arbitrary nonunit values can
        // produce invalid inertia even though every input component is finite.
        for joint in 0..<model.jointCount {
            let type = SteelJointType(rawValue: model.jointType[joint])!
            guard type == .ball || type == .free else { continue }
            let start = Int(model.jointQStart[joint]) + (type == .ball ? 0 : 3)
            let squared = (start..<(start + 4)).reduce(0.0) {
                $0 + Double(q[$1]) * Double(q[$1])
            }
            guard abs(squared - 1) <= 0.001 else {
                throw SteelInputError.quaternion(joint: joint)
            }
        }
    }
}
