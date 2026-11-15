import Metal
import SteelCore
import SteelMetal

extension DemoSolver {
    /// Writes every body's world pose after the last `advance` into `target`, without a host
    /// round trip of the state where the backend allows: the resident solver's own pose buffers
    /// (fresh after every run), the Metal solver's GPU pose publication (one small command), or
    /// forward kinematics of the CPU backend's state. Only the pose bytes are copied.
    public func publishPoses(into target: DemoPoseTarget) throws {
        let worlds = model.worldCount
        let bodies = model.bodyCount / max(worlds, 1)
        precondition(target.posesPerWorld >= bodies, "the pose target has fewer poses per world than bodies")
        let needed = worlds * target.posesPerWorld * 16
        precondition(
            target.positions.length >= needed && target.rotations.length >= needed, "the pose target is too small")
        if let resident {
            let state = resident.state
            copy(state.bodyPositions, state.bodyRotations, into: target, bodies: bodies)
        } else if let metal {
            let publisher = try metalPosePublisher(metal)
            try publisher.publisher.publish()
            copy(publisher.positions, publisher.rotations, into: target, bodies: bodies)
        } else if let cpu {
            let poses = cpu.worldPoses(cpuState)
            let positions = target.positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            let rotations = target.rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            for world in 0..<worlds {
                for body in 0..<bodies {
                    let pose = poses[world * bodies + body]
                    positions[world * target.posesPerWorld + body] = SIMD4(pose.position, 0)
                    rotations[world * target.posesPerWorld + body] = pose.rotation.vector
                }
            }
        }
    }

    private func metalPosePublisher(
        _ metal: SteelMetalSolver
    ) throws -> (publisher: SteelBodyPosePublisher, positions: MTLBuffer, rotations: MTLBuffer) {
        if let posePublisher { return posePublisher }
        let bytes = max(model.bodyCount * 16, 16)
        guard let device = MTLCreateSystemDefaultDevice(),
            let positions = device.makeBuffer(length: bytes, options: .storageModeShared),
            let rotations = device.makeBuffer(length: bytes, options: .storageModeShared)
        else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "published body poses", bytes: bytes)
        }
        let made = (
            try SteelBodyPosePublisher(solver: metal, positions: positions, rotations: rotations), positions, rotations
        )
        posePublisher = made
        return made
    }

    /// Copies world-major `float4` poses with `bodies` per world into the target's layout.
    private func copy(_ positions: MTLBuffer, _ rotations: MTLBuffer, into target: DemoPoseTarget, bodies: Int) {
        let bytes = bodies * 16
        for world in 0..<model.worldCount {
            let source = world * bodies * 16, destination = world * target.posesPerWorld * 16
            (target.positions.contents() + destination).copyMemory(
                from: positions.contents() + source, byteCount: bytes)
            (target.rotations.contents() + destination).copyMemory(
                from: rotations.contents() + source, byteCount: bytes)
        }
    }
}

extension DemoSolver {
    /// Changes the solver options in place, keeping the state and solver history; false when the
    /// backend fixes its options at creation (the resident loop) and needs a new solver instead.
    public func setOptions(_ options: SteelOptions) -> Bool {
        if resident != nil { return false }
        if let metal { metal.options = options }
        if let cpu { cpu.options = options }
        return true
    }
}

extension DemoSolver {
    /// Where contacts come from, as running: the built-in narrow phase, SteelCollision's producer
    /// inside the resident loop, or the producer fed from a host readback every substep (scenes the
    /// resident loop does not take: prescribed rotating surfaces, sleeping).
    public var contactPath: String {
        if resident != nil { return "producer contacts in the resident loop" }
        if usesContactProducer { return "producer contacts fed from the host every substep" }
        return "built-in contacts"
    }
}
