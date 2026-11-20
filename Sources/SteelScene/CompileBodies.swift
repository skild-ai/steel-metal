extension CompileBuilder {
    /// A standalone free root can carry a prescribed pose and contact twist.
    func supportsKinematicBody(_ body: Int) -> Bool {
        guard let joint = d.joints.first(where: { !$0.isLoopClosure && $0.child == body }),
              joint.parent == nil, joint.kind == .free else { return false }
        return !d.joints.contains { !$0.isLoopClosure && $0.parent == body }
    }

    mutating func checkBodies() throws {
        for (b, body) in d.bodies.enumerated() where body.kinematic && !supportsKinematicBody(b) {
            let loc = "bodies[\(b)] (\(body.name))"
            try report(.kinematicBody, "\(loc).kinematic", "prescribed motion requires a standalone free body")
        }
    }
}
