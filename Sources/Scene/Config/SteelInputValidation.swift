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
package func steelValidateTimeStep(_ dt: Float) throws {
    guard dt.isFinite && dt > 0 else { throw SteelInputError.timeStep(dt) }
}

/// Accept a broadcast or one gravity vector per local world. Return an empty table for a uniform field.
package func steelGravityOverrides(_ values: [SIMD3<Float>], worlds: Int) throws -> [SIMD3<Float>] {
    guard !values.isEmpty, values.count == 1 || values.count == worlds else {
        throw SteelInputError.gravityLayout(worlds)
    }
    for (i, g) in values.enumerated() where !g.x.isFinite || !g.y.isFinite || !g.z.isFinite {
        throw SteelInputError.nonFiniteValue(field: "gravity", index: i)
    }
    return values.dropFirst().allSatisfy { $0 == values[0] } ? [] : values
}
