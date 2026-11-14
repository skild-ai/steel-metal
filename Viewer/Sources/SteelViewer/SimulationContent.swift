import SteelControl
import SteelCore
import SteelMetal
import SteelViewerRender

/// Everything a `SimulationSession` needs to simulate and draw one scene: the compiled model and
/// its initial state, solver settings, timing, the controller and the visuals.
public struct SimulationContent {
    /// The demo name or scene folder name.
    public var name: String
    public var model: FPGSModel
    public var initialState: FPGSState
    public var options: FPGSOptions
    /// Row capacity to start with; the session grows it when a step overflows it.
    public var capacity: FPGSCapacity
    /// Seconds per frame (one call of `SimulationSession.step()`).
    public var frameDt: Float
    /// Solver substeps per frame.
    public var substeps: Int
    /// Solver substeps per control step; divides `substeps`. The controller runs every
    /// `controlSubsteps` substeps, and the solver holds its commands in between.
    public var controlSubsteps: Int
    public var controller: Controller?
    public var visuals: VisualScene
    /// Which bodies the mouse spring may pull.
    public var draggable: DragPolicy
    /// What was approximated or left out when the scene was loaded, for the user to see.
    public var notes: [String]

    public init(name: String, model: FPGSModel, initialState: FPGSState, options: FPGSOptions,
                capacity: FPGSCapacity, frameDt: Float, substeps: Int, controlSubsteps: Int,
                controller: Controller?, visuals: VisualScene, draggable: DragPolicy = .all, notes: [String]) {
        self.name = name
        self.model = model
        self.initialState = initialState
        self.options = options
        self.capacity = capacity
        self.frameDt = frameDt
        self.substeps = substeps
        self.controlSubsteps = controlSubsteps
        self.controller = controller
        self.visuals = visuals
        self.draggable = draggable
        self.notes = notes
    }

    public var worlds: Int { model.worldCount }
    /// Solver step length in seconds.
    public var solverDt: Float { frameDt / Float(substeps) }
}
