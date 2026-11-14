import SteelControl
import SteelCore
import SteelDemos
import SteelMetal
import SteelViewerRender

/// Everything a `SimulationSession` needs to simulate and draw one scene: the compiled model and
/// its initial state, solver settings, timing, the controller and the visuals.
public struct SimulationContent {
    /// The demo name or scene folder name.
    public var name: String
    public var model: SteelModel
    public var initialState: SteelState
    public var options: SteelOptions
    /// Row capacity to start with; the session grows it when a step overflows it.
    public var capacity: SteelCapacity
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
    /// SteelCollision's contact producer setup, when contacts come from it rather than the
    /// solver's built-in narrow phase (`DemoSetup.contacts(for:)`).
    public var contacts: DemoContacts?
    /// The collision shapes, drawn instead of `visuals` when asked (scene descriptions; nil when the
    /// visuals already are the collision shapes, as for demos).
    public var collisionVisuals: VisualScene?
    /// Builds this content again with other choices (world count, contact source), which resets
    /// the simulation; nil when the source cannot.
    public var reload: ((ContentChoices) throws -> SimulationContent)?

    public init(name: String, model: SteelModel, initialState: SteelState, options: SteelOptions,
                capacity: SteelCapacity, frameDt: Float, substeps: Int, controlSubsteps: Int,
                controller: Controller?, visuals: VisualScene, draggable: DragPolicy = .all, notes: [String],
                contacts: DemoContacts? = nil) {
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
        self.contacts = contacts
    }

    public var worlds: Int { model.worldCount }

    /// What a reload may change.
    public var choices: ContentChoices { ContentChoices(worlds: worlds, contacts: contactSource) }
    /// The demo contact source the content was built with (nil: not a demo).
    public var contactSource: DemoContactSource?
    /// Solver step length in seconds.
    public var solverDt: Float { frameDt / Float(substeps) }
}

/// Choices that need the content built again: `SimulationContent.reload`.
public struct ContentChoices: Equatable, Sendable {
    public var worlds: Int
    /// Demos only: where contacts come from (nil for other content).
    public var contacts: DemoContactSource?

    public init(worlds: Int, contacts: DemoContactSource? = nil) {
        self.worlds = worlds
        self.contacts = contacts
    }

    public static let worldRange = 1...1024
}
