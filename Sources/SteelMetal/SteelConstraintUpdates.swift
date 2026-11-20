import SteelCore
import simd

private extension SIMD4 where Scalar == Float {
    var xyz: F3 { F3(x, y, z) }
}

/// A constraint edit that cannot be applied to the solver's compiled layout.
public enum SteelConstraintUpdateError: Error, Equatable, CustomStringConvertible {
    case invalidMimic(Int)
    case invalidLoopClosure(Int)
    case invalidParameters(String)

    public var description: String {
        switch self {
        case .invalidMimic(let index): return "mimic row \(index) is out of range"
        case .invalidLoopClosure(let index): return "loop closure \(index) is out of range"
        case .invalidParameters(let message): return message
        }
    }
}

struct SteelMimicParameters {
    var offset: Float
    var scale: Float
    var enabled: Bool

    mutating func update(offset: Float?, scale: Float?, enabled: Bool?) throws {
        guard offset?.isFinite != false && scale?.isFinite != false else {
            throw SteelConstraintUpdateError.invalidParameters("mimic coefficients must be finite")
        }
        if let offset { self.offset = offset }
        if let scale { self.scale = scale }
        if let enabled { self.enabled = enabled }
    }
}

struct SteelClosureParameters {
    var enabled: Bool
    var parentAnchor: F3
    var childAnchor: F3
    var parentHingeAxis: F3
    var childHingeAxis: F3
    var restRotation: Quat

    mutating func update(
        enabled: Bool?, parentAnchor: F3?, childAnchor: F3?, parentHingeAxis: F3?, childHingeAxis: F3?,
        restRotation: Quat?, isHinge: Bool, isWeld: Bool
    ) throws {
        func finite(_ v: F3) -> Bool { v.x.isFinite && v.y.isFinite && v.z.isFinite }
        func direction(_ v: F3) throws -> F3 {
            let magnitude = max(abs(v.x), abs(v.y), abs(v.z))
            guard isHinge, finite(v), magnitude > 0 else {
                throw SteelConstraintUpdateError.invalidParameters("hinge axes require a revolute closure and finite nonzero vectors")
            }
            return simd_normalize(v / magnitude)
        }
        for anchor in [parentAnchor, childAnchor].compactMap({ $0 }) where !finite(anchor) {
            throw SteelConstraintUpdateError.invalidParameters("closure anchors must be finite")
        }
        if let restRotation {
            let v = restRotation.vector
            let magnitude = max(abs(v.x), abs(v.y), abs(v.z), abs(v.w))
            guard isWeld, finite(v.xyz), v.w.isFinite, magnitude > 0 else {
                throw SteelConstraintUpdateError.invalidParameters("a finite nonzero rest rotation requires a weld closure")
            }
            self.restRotation = Quat(vector: simd_normalize(v / magnitude))
        }
        if let parentHingeAxis { self.parentHingeAxis = try direction(parentHingeAxis) }
        if let childHingeAxis { self.childHingeAxis = try direction(childHingeAxis) }
        if let parentAnchor { self.parentAnchor = parentAnchor }
        if let childAnchor { self.childAnchor = childAnchor }
        if let enabled { self.enabled = enabled }
    }
}

extension SteelCPUSolver {
    /// Updates one compiled scalar mimic row between substeps.
    public func updateMimic(
        _ index: Int, offset: Float? = nil, scale: Float? = nil, enabled: Bool? = nil
    ) throws {
        guard model.mimicConstraints.indices.contains(index) else { throw SteelConstraintUpdateError.invalidMimic(index) }
        var record = mimicParameters(index)
        try record.update(offset: offset, scale: scale, enabled: enabled)
        mimicOverrides[index] = record
    }

    /// Updates one compiled closure between substeps. Anchors and hinge axes use the endpoint's
    /// compiled body frame, or the world frame when the parent is the world.
    public func updateLoopClosure(
        _ index: Int, enabled: Bool? = nil, parentAnchor: F3? = nil, childAnchor: F3? = nil,
        parentHingeAxis: F3? = nil, childHingeAxis: F3? = nil, restRotation: Quat? = nil
    ) throws {
        guard model.closureBodyA.indices.contains(index) else { throw SteelConstraintUpdateError.invalidLoopClosure(index) }
        var record = closureOverrides[index] ?? model.closureParameters(index)
        try record.update(
            enabled: enabled, parentAnchor: parentAnchor, childAnchor: childAnchor,
            parentHingeAxis: parentHingeAxis, childHingeAxis: childHingeAxis, restRotation: restRotation,
            isHinge: record.parentHingeAxis != .zero, isWeld: model.closureLockRotation[index] != 0)
        closureOverrides[index] = record
        let base = contactPairWarmCapacity * SteelWarmLayout.rowsPerPair + index * 6
        for row in base..<(base + 6) { warmLambda[row] = 0 }
    }

    func mimicParameters(_ index: Int) -> SteelMimicParameters {
        let source = model.mimicConstraints[index]
        return mimicOverrides[index] ?? SteelMimicParameters(offset: source.offset, scale: source.scale, enabled: source.enabled)
    }
}

extension SteelMetalSolver {
    /// Updates one compiled scalar mimic row between completed substeps.
    public func updateMimic(
        _ index: Int, offset: Float? = nil, scale: Float? = nil, enabled: Bool? = nil
    ) throws {
        guard mimicRecordIndices.indices.contains(index) else { throw SteelConstraintUpdateError.invalidMimic(index) }
        let records = bModel["mimics"]!.contents().assumingMemoryBound(to: SIMD4<Int32>.self)
        let i = mimicRecordIndices[index]
        var dofs = records[i], values = records[i + 1]
        var record = SteelMimicParameters(
            offset: Float(bitPattern: UInt32(bitPattern: values.z)), scale: Float(bitPattern: UInt32(bitPattern: values.w)),
            enabled: dofs.w >= 0)
        try record.update(offset: offset, scale: scale, enabled: enabled)
        if record.enabled != (dofs.w >= 0) { dofs.w = ~dofs.w }
        values.z = Int32(bitPattern: record.offset.bitPattern)
        values.w = Int32(bitPattern: record.scale.bitPattern)
        records[i] = dofs
        records[i + 1] = values
    }

    /// Updates one compiled closure between completed substeps. An edit clears only this closure's
    /// warm start. Explicit enable/disable and fracture are independent.
    public func updateLoopClosure(
        _ index: Int, enabled: Bool? = nil, parentAnchor: F3? = nil, childAnchor: F3? = nil,
        parentHingeAxis: F3? = nil, childHingeAxis: F3? = nil, restRotation: Quat? = nil
    ) throws {
        guard model.closureBodyA.indices.contains(index) else { throw SteelConstraintUpdateError.invalidLoopClosure(index) }
        let data = bModel["closures"]!.contents()
        let words = data.assumingMemoryBound(to: SIMD4<Float>.self)
        let header = data.assumingMemoryBound(to: SIMD4<Int32>.self)
        let i = index * Self.closureWords, isHinge = header[i].z == 2, isWeld = header[i].z == 1
        var record = SteelClosureParameters(
            enabled: words[i + 7].w == 0, parentAnchor: words[i + 1].xyz, childAnchor: words[i + 2].xyz,
            parentHingeAxis: words[i + 7].xyz, childHingeAxis: isHinge ? words[i + 3].xyz : .zero,
            restRotation: isWeld ? Quat(vector: words[i + 3]) : Quat(real: 1, imag: .zero))
        try record.update(
            enabled: enabled, parentAnchor: parentAnchor, childAnchor: childAnchor,
            parentHingeAxis: parentHingeAxis, childHingeAxis: childHingeAxis, restRotation: restRotation,
            isHinge: isHinge, isWeld: isWeld)
        words[i + 1] = SIMD4(record.parentAnchor, words[i + 1].w)
        words[i + 2] = SIMD4(record.childAnchor, words[i + 2].w)
        if isHinge { words[i + 3] = SIMD4(record.childHingeAxis, 0) }
        if isWeld { words[i + 3] = record.restRotation.vector }
        words[i + 7] = SIMD4(record.parentHingeAxis, record.enabled ? 0 : 1)
        clearClosureHistory(index)
    }
}

extension SteelModel {
    func closureIsInitiallyEnabled(_ index: Int) -> Bool {
        !closureEnabled.indices.contains(index) || closureEnabled[index]
    }

    func closureParameters(_ index: Int) -> SteelClosureParameters {
        SteelClosureParameters(
            enabled: closureIsInitiallyEnabled(index), parentAnchor: closureRA[index], childAnchor: closureRB[index],
            parentHingeAxis: closureHingeAxisA[index], childHingeAxis: closureHingeAxisB[index],
            restRotation: closureRestRotation[index])
    }
}
