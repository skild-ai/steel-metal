/// Constant PD set-points: holds the drive targets of chosen dofs at fixed values in every world.
///
/// The drive gains and effort limits are the model's (`SteelModel.targetKe`, `targetKd`,
/// `effortLimit`); this controller only chooses where the drives pull to.
public final class SetPointController: Controller {
    /// Per-world dof indices this controller drives.
    public let dofs: [Int]
    public let positions: [Float]
    /// Velocity targets, one per dof (zero: the drive damps towards rest).
    public let velocities: [Float]

    /// - Parameters:
    ///   - dofs: per-world dof indices, without repeats.
    ///   - positions: one position target per dof (rad or m).
    ///   - velocities: one velocity target per dof; nil for zero.
    public init(dofs: [Int], positions: [Float], velocities: [Float]? = nil) throws {
        let name = "set-point controller"
        let velocities = velocities ?? Array(repeating: 0, count: dofs.count)
        guard positions.count == dofs.count, velocities.count == dofs.count else {
            throw ControlError.invalid(
                controller: name,
                "needs one position and velocity per dof (\(dofs.count) dofs, \(positions.count) positions, \(velocities.count) velocities)"
            )
        }
        guard Set(dofs).count == dofs.count else { throw ControlError.invalid(controller: name, "dofs repeat") }
        guard (positions + velocities).allSatisfy(\.isFinite) else {
            throw ControlError.invalid(controller: name, "targets must be finite")
        }
        self.dofs = dofs
        self.positions = positions
        self.velocities = velocities
    }

    public func prepare(for layout: ControlLayout) throws {
        try layout.validate(dofs: dofs, for: "set-point controller")
    }

    public func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        for world in 0..<commands.layout.worlds {
            for (i, dof) in dofs.enumerated() {
                commands.setTargetPosition(positions[i], world: world, dof: dof)
                commands.setTargetVelocity(velocities[i], world: world, dof: dof)
            }
        }
    }
}
