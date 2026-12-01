// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene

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
