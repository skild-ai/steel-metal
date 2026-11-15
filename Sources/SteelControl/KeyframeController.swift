/// One pose of a keyframed trajectory: position targets for the controller's dofs at `time`.
public struct JointKeyframe: Equatable, Sendable {
    /// Seconds from the start of the trajectory.
    public var time: Double
    /// One position target per driven dof (rad or m).
    public var positions: [Float]

    public init(time: Double, positions: [Float]) {
        self.time = time
        self.positions = positions
    }
}

/// How a keyframed trajectory moves between keyframes.
public enum KeyframeInterpolation: Sendable, Equatable {
    /// Hold each keyframe until the next one.
    case step
    /// Straight lines between keyframes.
    case linear
    /// Cubic ease in and out (smoothstep) between keyframes: zero slope at every keyframe.
    case smooth
}

/// Keyframed joint targets, the same trajectory in every world.
///
/// The trajectory is sampled at the middle of each control step (the solver holds the target for
/// the whole step). Before the first keyframe the first is held; after the last, the last is held,
/// or with `loops` the trajectory repeats with period `keyframes.last.time`. Velocity targets of
/// the driven dofs are the trajectory's slope (zero for `.step`), so the drives' damping follows the
/// motion instead of braking it.
public final class KeyframeController: Controller {
    public let dofs: [Int]
    public let keyframes: [JointKeyframe]
    public let interpolation: KeyframeInterpolation
    public let loops: Bool

    public init(
        dofs: [Int], keyframes: [JointKeyframe], interpolation: KeyframeInterpolation = .smooth,
        loops: Bool = false
    ) throws {
        let name = "keyframe controller"
        guard !keyframes.isEmpty else { throw ControlError.invalid(controller: name, "needs at least one keyframe") }
        guard Set(dofs).count == dofs.count else { throw ControlError.invalid(controller: name, "dofs repeat") }
        for (i, frame) in keyframes.enumerated() {
            guard frame.positions.count == dofs.count else {
                throw ControlError.invalid(
                    controller: name, "keyframe \(i) has \(frame.positions.count) positions for \(dofs.count) dofs")
            }
            guard frame.time.isFinite, frame.positions.allSatisfy(\.isFinite) else {
                throw ControlError.invalid(controller: name, "keyframe \(i) is not finite")
            }
            guard i == 0 || frame.time > keyframes[i - 1].time else {
                throw ControlError.invalid(controller: name, "keyframe times must increase (keyframe \(i))")
            }
        }
        guard !loops || keyframes[keyframes.count - 1].time > 0 else {
            throw ControlError.invalid(controller: name, "a looping trajectory needs a last keyframe after time 0")
        }
        self.dofs = dofs
        self.keyframes = keyframes
        self.interpolation = interpolation
        self.loops = loops
    }

    public func prepare(for layout: ControlLayout) throws {
        try layout.validate(dofs: dofs, for: "keyframe controller")
    }

    public func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        let (segment, fraction, rate) = locate(time.midpoint)
        let a = keyframes[segment].positions
        let b = keyframes[min(segment + 1, keyframes.count - 1)].positions
        for (i, dof) in dofs.enumerated() {
            let position = a[i] + (b[i] - a[i]) * fraction.value
            let velocity = (b[i] - a[i]) * fraction.slope * rate
            for world in 0..<commands.layout.worlds {
                commands.setTargetPosition(position, world: world, dof: dof)
                commands.setTargetVelocity(velocity, world: world, dof: dof)
            }
        }
    }

    /// The keyframe segment containing `t`, the eased fraction along it and its derivative with
    /// respect to the fraction, and the segment's rate (1 / duration).
    func locate(_ t: Double) -> (segment: Int, fraction: (value: Float, slope: Float), rate: Float) {
        var t = t
        if loops {
            let period = keyframes[keyframes.count - 1].time
            t = t.truncatingRemainder(dividingBy: period)
            if t < 0 { t += period }
        }
        guard t > keyframes[0].time else { return (0, (0, 0), 0) }
        guard t < keyframes[keyframes.count - 1].time else { return (keyframes.count - 1, (0, 0), 0) }
        // Binary search for the last keyframe at or before t.
        var low = 0, high = keyframes.count - 1
        while high - low > 1 {
            let mid = (low + high) / 2
            if keyframes[mid].time <= t { low = mid } else { high = mid }
        }
        let duration = keyframes[high].time - keyframes[low].time
        let s = Float((t - keyframes[low].time) / duration)
        let rate = Float(1 / duration)
        switch interpolation {
        case .step: return (low, (0, 0), rate)
        case .linear: return (low, (s, 1), rate)
        case .smooth: return (low, (s * s * (3 - 2 * s), 6 * s * (1 - s)), rate)
        }
    }
}
