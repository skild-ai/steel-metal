import Darwin
import SteelCore
import simd

/// One authored collider may expand into several ordered narrow-phase leaves.
struct SteelEditedCollider {
    let source: Int
    let leaves: [Int]

    init<Owner: BinaryInteger>(body: Int, slot: Int, owners: [Owner], sources: [Int]) throws {
        var seen: Set<Int> = [], selected: Int?, result: [Int] = []
        for leaf in owners.indices where Int(owners[leaf]) == body {
            let id = sources.indices.contains(leaf) ? sources[leaf] : leaf
            if seen.insert(id).inserted && seen.count - 1 == slot { selected = id }
            if id == selected { result.append(leaf) }
        }
        guard let selected else { throw SteelConfigurationError.unsupported("collider slot outside the body") }
        source = selected
        leaves = result
    }

    func donorLeaves(_ donor: Self?) throws -> [Int] {
        guard let donor else { return leaves }
        guard donor.leaves.count == leaves.count else {
            throw SteelConfigurationError.unsupported("different terrain leaf counts require rebuilding the collision topology")
        }
        return donor.leaves
    }

    static func validateGeometry(pose: Transform?, sourceBody: Int?, gap: Float?, margin: Float?) throws {
        guard pose != nil || sourceBody != nil || gap != nil || margin != nil else {
            throw SteelConfigurationError.unsupported("supply a shape pose, source geometry, gap or margin")
        }
        guard [gap, margin].compactMap({ $0 }).allSatisfy({ $0.isFinite && abs($0) <= .greatestFiniteMagnitude / 4 }) else {
            throw SteelConfigurationError.unsupported("shape gap and surface margin must be finite and representable")
        }
        if let pose { try SteelLinkFrameUpdate(parent: pose).validate() }
    }
}

/// Match in authored shape identity space even when a cache stores collision leaves.
struct SteelEditedContactHistory {
    let source: Int?
    let retireWitnesses: Bool

    func affects(_ a: Int, _ b: Int, sources: [Int] = []) -> Bool {
        guard let source else { return true }
        func authored(_ shape: Int) -> Int { sources.indices.contains(shape) ? sources[shape] : shape }
        return authored(a) == source || authored(b) == source
    }
}

/// Most contact tables reserve far more slots than any one scene uses. Test
/// contiguous keys in blocks so a live edit only decodes blocks with history.
func forEachOccupiedContactSlot(_ keys: UnsafePointer<UInt32>, count: Int, visit: (Int, UInt32) -> Void) {
    let empty = SIMD64<UInt32>.zero
    withUnsafeBytes(of: empty) { zeros in
        var start = 0
        while start < count {
            let end = min(start + SIMD64<UInt32>.scalarCount, count)
            if memcmp(keys + start, zeros.baseAddress!, (end - start) * MemoryLayout<UInt32>.stride) != 0 {
                for slot in start..<end {
                    let key = keys[slot]
                    if key != 0 { visit(slot, key) }
                }
            }
            start = end
        }
    }
}

/// Preserve authored DOF properties while a body is driven by prescribed motion.
struct SteelBodyPrescriptionEdit {
    let prescribed: Bool

    func changes(_ current: Bool) -> Bool { current != prescribed }

    func validate(initiallyElided: Bool, crossArticulationParent: @autoclosure () -> Bool) throws {
        guard !prescribed else { return }
        guard !initiallyElided else {
            throw SteelConfigurationError.unsupported("a response-elided prescribed articulation requires reconstruction")
        }
        guard !crossArticulationParent() else {
            throw SteelConfigurationError.unsupported("a cross-articulation closure requires its prescribed parent")
        }
    }

    func response(current: F3, saved: inout F3?) -> F3 {
        if prescribed {
            saved = current
            return F3(SteelModel.prescribedArmature, 0, 0)
        }
        let restored = saved ?? current
        saved = nil
        return restored
    }
}

/// Dependencies of a live edit, independent of the contact solver or its storage layout.
enum SteelLiveModelEdit {
    case bodyMotion, gravity, prescription, inertia
    case joint(SteelJointDOFUpdate), frames(SteelLinkFrameUpdate)
    case material(Int), geometry(Int)

    var contactHistory: SteelEditedContactHistory? {
        switch self {
        case .bodyMotion, .gravity: return nil
        case .joint(let update) where update.armature == nil: return nil
        case .frames(let update) where update.com == nil: return nil
        case .geometry(let source): return .init(source: source, retireWitnesses: true)
        case .material(let source): return .init(source: source, retireWitnesses: false)
        case .inertia, .prescription, .joint, .frames: return .init(source: nil, retireWitnesses: false)
        }
    }

    func finish(refreshMass: () -> Void, invalidate: (SteelEditedContactHistory) -> Void, wake: () -> Void) {
        switch self {
        case .joint, .frames, .prescription, .inertia: refreshMass()
        case .bodyMotion, .gravity, .material, .geometry: break
        }
        if let contactHistory { invalidate(contactHistory) }
        wake()
    }

    func wakeTargets(owner: Int, isSupport: Bool, visibleBodies: () -> [Int]) -> [Int] {
        if owner < 0 { return visibleBodies() }
        if case .geometry = self, isSupport { return visibleBodies() }
        return [owner]
    }
}

extension ColoredPackedScene {
    func editedCollider(body: Int, slot: Int) throws -> SteelEditedCollider {
        try SteelEditedCollider(body: body, slot: slot, owners: shapeBodies, sources: contactShapeSources)
    }
}
