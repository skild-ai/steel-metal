import SteelMetal

extension ControlLayout {
    /// The layout of a batched FPGS model.
    public init(model: FPGSModel) {
        self.init(worlds: model.worldCount, coordinatesPerWorld: model.coordCount / model.worldCount,
                  dofsPerWorld: model.dofCount / model.worldCount)
    }
}

extension Controller {
    /// Runs one control step against a CPU state: reads `q`/`qd` and writes `targetPos`,
    /// `targetVel` and `appliedTau` in place, without copying or allocating. Upload the controls
    /// to a GPU solver afterwards (`FPGSMetalSolver.uploadControls`).
    public func control(_ time: ControlTime, state: inout FPGSState, layout: ControlLayout) {
        state.q.withUnsafeBufferPointer { q in
            state.qd.withUnsafeBufferPointer { qd in
                state.targetPos.withUnsafeMutableBufferPointer { position in
                    state.targetVel.withUnsafeMutableBufferPointer { velocity in
                        state.appliedTau.withUnsafeMutableBufferPointer { force in
                            control(time, state: ControlState(layout: layout, jointQ: q, jointQd: qd),
                                    commands: ControlCommands(layout: layout, targetPosition: position,
                                                              targetVelocity: velocity, jointForce: force))
                        }
                    }
                }
            }
        }
    }
}
