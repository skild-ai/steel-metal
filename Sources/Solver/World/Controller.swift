// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene

/// A controller reads the simulator state and writes its control inputs, once per control step,
/// for every world of a batch at once.
///
/// The simulation host calls `prepare(for:)` before the first control step and after every reset,
/// then `control(_:state:commands:)` before each control step. The solver holds the commands
/// constant for `ControlTime.period` seconds (one or more solver substeps).
///
/// Contract:
/// - `state` and `commands` are views into memory the host owns (CPU arrays or shared Metal
///   buffers). They are valid only during the call; do not keep them.
/// - Commands persist between control steps: a controller writes only the entries it drives and
///   leaves the rest (for example the targets authored in the model) untouched.
/// - `control` runs on the simulation thread and must not allocate per call in steady state, so it
///   scales to many worlds and high control rates. Allocate in `init` or `prepare(for:)`.
///
/// The protocol is deliberately small. Scripted playback, PD set-points, inverse kinematics,
/// sampling-based model-predictive control and neural policies all have this shape: what differs
/// is what they hold (a trajectory, a solver for rollouts, a network), not what they are given.
/// See Documentation/Modes.md.
public protocol Controller: AnyObject {
    /// Checks the controller against the batch layout and clears any internal state (integrators,
    /// planner warm starts, recurrent policy state). Throws `ControlError` when the controller
    /// cannot drive this layout, for example a dof index out of range.
    func prepare(for layout: ControlLayout) throws

    /// Writes the commands for the control step that starts at `time.time`.
    func control(_ time: ControlTime, state: ControlState, commands: ControlCommands)

    /// Whether `control(_:state:commands:)` requires fresh GPU state between substeps of a single
    /// frame. Returning `false` allows a driver to stage all substeps of a frame from the frame-start
    /// state and submit the entire frame in one command buffer.
    var requiresPerSubstepState: Bool { get }
}

extension Controller {
    /// Stateless controllers that drive any layout need no preparation.
    public func prepare(for layout: ControlLayout) throws {}
    public var requiresPerSubstepState: Bool { true }
}

/// The shape of the arrays a controller reads and writes. Every array is world-major: element
/// `world * perWorld + index` belongs to `world`. Dof and coordinate indices are per world.
public struct ControlLayout: Equatable, Sendable {
    public let worlds: Int
    /// Joint coordinates per world (a free joint has 7, a ball joint 4).
    public let coordinatesPerWorld: Int
    /// Joint degrees of freedom per world: the width of velocities and of every command array.
    public let dofsPerWorld: Int

    public init(worlds: Int, coordinatesPerWorld: Int, dofsPerWorld: Int) {
        precondition(worlds >= 1 && coordinatesPerWorld >= 0 && dofsPerWorld >= 0)
        self.worlds = worlds
        self.coordinatesPerWorld = coordinatesPerWorld
        self.dofsPerWorld = dofsPerWorld
    }

    /// Throws unless every index in `dofs` names a dof of one world.
    public func validate(dofs: [Int], for controller: String) throws {
        if let bad = dofs.first(where: { !(0..<dofsPerWorld).contains($0) }) {
            throw ControlError.dofOutOfRange(controller: controller, dof: bad, dofsPerWorld: dofsPerWorld)
        }
    }
}

/// When a control step happens.
public struct ControlTime: Equatable, Sendable {
    /// Simulated seconds at the start of the control step.
    public var time: Double
    /// Control steps since the last `prepare(for:)`.
    public var step: Int
    /// Seconds the solver holds these commands: the control step's length.
    public var period: Double

    public init(time: Double, step: Int, period: Double) {
        self.time = time
        self.step = step
        self.period = period
    }

    /// The middle of the control step, where held commands are best sampled from a trajectory.
    public var midpoint: Double { time + period / 2 }
}

/// Read-only simulator state for one control step.
public struct ControlState {
    public let layout: ControlLayout
    /// Joint coordinates, `worlds * coordinatesPerWorld` values.
    public let jointQ: UnsafeBufferPointer<Float>
    /// Joint velocities, `worlds * dofsPerWorld` values.
    public let jointQd: UnsafeBufferPointer<Float>

    public init(layout: ControlLayout, jointQ: UnsafeBufferPointer<Float>, jointQd: UnsafeBufferPointer<Float>) {
        precondition(
            jointQ.count == layout.worlds * layout.coordinatesPerWorld
                && jointQd.count == layout.worlds * layout.dofsPerWorld,
            "control state does not match its layout")
        self.layout = layout
        self.jointQ = jointQ
        self.jointQd = jointQd
    }

    @inlinable public func q(world: Int, coordinate: Int) -> Float {
        jointQ[world * layout.coordinatesPerWorld + coordinate]
    }

    @inlinable public func qd(world: Int, dof: Int) -> Float {
        jointQd[world * layout.dofsPerWorld + dof]
    }
}

/// The control inputs a controller writes, `worlds * dofsPerWorld` values each. Drives are
/// implicit PD terms towards the targets, with the gains and effort limits of the model;
/// `jointForce` is added as a generalized force (N or N m).
public struct ControlCommands {
    public let layout: ControlLayout
    public let targetPosition: UnsafeMutableBufferPointer<Float>
    public let targetVelocity: UnsafeMutableBufferPointer<Float>
    public let jointForce: UnsafeMutableBufferPointer<Float>

    public init(
        layout: ControlLayout, targetPosition: UnsafeMutableBufferPointer<Float>,
        targetVelocity: UnsafeMutableBufferPointer<Float>, jointForce: UnsafeMutableBufferPointer<Float>
    ) {
        let count = layout.worlds * layout.dofsPerWorld
        precondition(
            targetPosition.count == count && targetVelocity.count == count && jointForce.count == count,
            "control commands do not match their layout")
        self.layout = layout
        self.targetPosition = targetPosition
        self.targetVelocity = targetVelocity
        self.jointForce = jointForce
    }

    @inlinable public func setTargetPosition(_ value: Float, world: Int, dof: Int) {
        targetPosition[world * layout.dofsPerWorld + dof] = value
    }

    @inlinable public func setTargetVelocity(_ value: Float, world: Int, dof: Int) {
        targetVelocity[world * layout.dofsPerWorld + dof] = value
    }

    @inlinable public func setJointForce(_ value: Float, world: Int, dof: Int) {
        jointForce[world * layout.dofsPerWorld + dof] = value
    }
}

/// Why a controller cannot be built or cannot drive a layout.
public enum ControlError: Error, Equatable, CustomStringConvertible {
    case dofOutOfRange(controller: String, dof: Int, dofsPerWorld: Int)
    case invalid(controller: String, String)

    public var description: String {
        switch self {
        case let .dofOutOfRange(controller, dof, dofs):
            return "\(controller): dof \(dof) is out of range for \(dofs) dofs per world"
        case let .invalid(controller, message):
            return "\(controller): \(message)"
        }
    }
}
