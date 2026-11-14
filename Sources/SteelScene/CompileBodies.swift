import SteelMetal

extension CompileBuilder {
    /// Body and joint features the solver has no place for, and the per-body values it holds as one
    /// option (angular damping of free bodies, depenetration cap).
    mutating func checkBodies(_ options: inout FPGSOptions) throws {
        for (b, body) in d.bodies.enumerated() {
            let loc = "bodies[\(b)] (\(body.name))"
            if body.kinematic { try report(.kinematicBody, "\(loc).kinematic", "the solver has no prescribed-motion bodies") }
            if let v = body.maxLinearSpeed, v.isFinite {
                try report(.speedCap, "\(loc).maxLinearSpeed", "the solver has no per-body speed caps")
            }
            if let v = body.maxAngularSpeed, v.isFinite {
                try report(.speedCap, "\(loc).maxAngularSpeed", "the solver has no per-body speed caps")
            }
            if body.linearDamping != 0 {
                try report(.linearDamping, "\(loc).linearDamping", "the solver applies its linear drag to every body of an articulation, not to free bodies alone")
            }
        }
        let caps = d.bodies.map(\.maxDepenetrationSpeed)
        let finiteCaps = Set(caps.compactMap { $0 }.filter(\.isFinite))
        if finiteCaps.count == 1, caps.allSatisfy({ $0 != nil }), let cap = finiteCaps.first {
            options.maxDepenetrationVelocity = Float(cap)
        } else if !finiteCaps.isEmpty {
            try report(.depenetrationCap, "bodies[].maxDepenetrationSpeed", "per-body caps differ; the solver has one global cap")
        }
        for (j, joint) in d.joints.enumerated() {
            if joint.mimic != nil {
                try report(.mimic, "joints[\(j)] (\(joint.name)).mimic", "the solver has no mimic constraints")
            }
            if let k = joint.dofs.firstIndex(where: { $0.friction != 0 }) {
                try report(.jointFriction, "joints[\(j)] (\(joint.name)).dofs[\(k)].friction", "the solver has no joint Coulomb friction")
            }
        }
        // Angular damping of free bodies: one solver value.
        var angular: Set<Double> = []
        for joint in d.joints where joint.kind == .free || joint.kind == .distance {
            if let damping = d.bodies[joint.child].angularDamping { angular.insert(damping) }
        }
        if angular.count > 1 {
            try report(.angularDamping, "bodies[].angularDamping", "free bodies have different angular damping \(angular.sorted()); the solver has one value (lenient: the largest)")
        }
        if let damping = angular.max() { options.angularDamping = Float(damping) }
    }
}
