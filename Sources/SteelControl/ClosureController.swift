/// A controller defined by a closure: the quickest way to script a demo or try a control law.
///
/// ```swift
/// let pd = ClosureController { time, state, commands in
///     for world in 0..<state.layout.worlds {
///         let error = 0.5 - state.q(world: world, coordinate: 0)
///         commands.setJointForce(40 * error - 4 * state.qd(world: world, dof: 0), world: world, dof: 0)
///     }
/// }
/// ```
public final class ClosureController: Controller {
    public typealias Body = (ControlTime, ControlState, ControlCommands) -> Void
    public typealias Prepare = (ControlLayout) throws -> Void

    private let body: Body
    private let prepareBody: Prepare?

    /// - Parameters:
    ///   - prepare: optional check and reset, called like `Controller.prepare(for:)`.
    ///   - control: called once per control step; see `Controller` for its contract.
    public init(prepare: Prepare? = nil, control: @escaping Body) {
        self.body = control
        self.prepareBody = prepare
    }

    public func prepare(for layout: ControlLayout) throws {
        try prepareBody?(layout)
    }

    public func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        body(time, state, commands)
    }
}
