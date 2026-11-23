import Foundation
import SteelCore
import SteelMetal
import SteelScene

/// Steps a compiled scene (`SteelScene.CompiledScene`) headless through `DemoSolver`, the stepping
/// code the viewer and `steel-demo` share: producer contacts when the scene has a binding, the row
/// capacity grown on overflow as the viewer's session does. No controller runs; the drives hold
/// their initial targets.
public struct CompiledSceneRunner {
    public struct Outcome {
        /// Frames simulated (the frame that went non-finite, when `finite` is false).
        public var frames: Int
        public var finite: Bool
        /// Largest |qd| entry at the end.
        public var peakSpeed: Float
        public var state: SteelState
    }

    public let compiled: CompiledScene
    public let backend: DemoBackend

    public init(compiled: CompiledScene, backend: DemoBackend) {
        self.compiled = compiled
        self.backend = backend
    }

    /// Simulates `frames` frames of `compiled.substeps` solver steps.
    public func run(frames: Int) throws -> Outcome {
        var capacity = compiled.capacity
        var state = compiled.initialState
        let contacts = compiled.contacts.map(DemoContacts.init(binding:))
        func makeSolver() throws -> any SteelSolving {
            try DemoSolver.make(
                model: compiled.model, state: state, options: compiled.options, capacity: capacity,
                backend: backend, contacts: contacts, articulatedContactResponse: compiled.articulatedContactResponse)
        }
        var solver = try makeSolver()
        for frame in 0..<frames {
            var attempts = 0
            while true {
                do {
                    try solver.advance(frames: 1, substeps: compiled.substeps, dt: Float(compiled.dt))
                    break
                } catch {
                    guard let demanded = DemoSolver.rowOverflowDemand(error), attempts < 6 else { throw error }
                    attempts += 1
                    capacity = DemoSetup.grown(capacity, demanded: demanded)
                    solver = try makeSolver()
                }
            }
            solver.download(into: &state)
            let finite = state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite)
            if !finite {
                return Outcome(frames: frame + 1, finite: false, peakSpeed: .nan, state: state)
            }
        }
        let peak = state.qd.map(abs).max() ?? 0
        return Outcome(frames: frames, finite: true, peakSpeed: peak, state: state)
    }
}
