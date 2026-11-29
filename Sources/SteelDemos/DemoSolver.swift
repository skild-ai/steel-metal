import Foundation
import Metal
import SteelCollision
import SteelCore
import SteelMetal

/// Makes the solver for a model, whichever way it is to be solved: the CPU reference, the serial
/// Metal solver, the resident loop, or the colored step. The headless runner, the benchmark and
/// the viewer make theirs here and drive it through `SteelSolving`, so the choice of mode and
/// backend lives in this one place and nothing that steps a solver depends on which it got.
public enum DemoSolver {
    /// Builds the solver and uploads `state`, with cleared solver history.
    /// Throws `SteelMetalModelError` when the model exceeds a Metal kernel limit for the requested
    /// schedule, and other errors for Metal setup failures or an invalid state.
    ///
    /// - Parameters:
    ///   - contacts: when given, the scene collides by SteelCollision's colliders
    ///     (`DemoSetup.contacts(for:)`): the serial solvers take their contacts from its producer
    ///     instead of the built-in narrow phase, and the colored step collides those colliders
    ///     itself.
    ///   - articulatedContactResponse: Newton's `articulated_contact_response` for the serial
    ///     solvers (default `.immediate`); `.propagation` throws `SteelConfigurationError` for
    ///     models it does not support.
    ///   - frameDuration, substeps: the frame the colored step is packed for; every `advance` may
    ///     ask for another.
    public static func make(
        model: SteelModel, state: SteelState, options: SteelOptions, capacity: SteelCapacity,
        mode: SteelSolveMode = .serial, backend: DemoBackend, contacts: DemoContacts? = nil,
        articulatedContactResponse: SteelArticulatedContactResponse = .immediate,
        frameDuration: Float = 1.0 / 60, substeps: Int = 4, name: String = "scene",
        reducedBodies: [SteelReducedBody] = []
    ) throws -> any SteelSolving {
        if !reducedBodies.isEmpty {
            guard mode == .serial, backend == .metal else {
                throw DemoRunError.invalidConfiguration("reduced bodies require the resident serial Metal solver")
            }
            return try ResidentStepper(
                model: model, state: state, options: options, capacity: capacity, contacts: contacts,
                response: articulatedContactResponse, reducedBodies: reducedBodies)
        }
        switch mode {
        case .colored:
            guard backend == .metal, let device = MTLCreateSystemDefaultDevice() else {
                throw DemoRunError.invalidConfiguration("the colored step runs on Metal, not on the \(backend) backend")
            }
            let input = try ColoredSceneInput(
                name: name, model: model, state: state, options: options, frameDuration: Double(frameDuration),
                substeps: substeps, colliders: contacts.map { ($0.binding.scene, $0.binding.bodyTargets) })
            let colored = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device)
            colored.time = state.time
            try colored.uploadControls(state)
            return colored
        case .serial:
            if backend == .metal, let contacts {
                return try ResidentStepper(
                    model: model, state: state, options: options, capacity: capacity, contacts: contacts,
                    response: articulatedContactResponse)
            }
            switch backend {
            case .cpu:
                let feed = try contacts.map {
                    try DemoContactFeed($0, model: model, options: options, capacity: capacity)
                }
                return try CPUStepper(
                    model: model, state: state, options: options, capacity: capacity, contacts: feed,
                    response: articulatedContactResponse)
            case .metal:
                return try MetalStepper(
                    model: model, state: state, options: options, capacity: capacity,
                    response: articulatedContactResponse)
            }
        }
    }

    /// The row demand behind a row-capacity error from either backend, or nil for any other error.
    public static func rowOverflowDemand(_ error: Error) -> Int? {
        switch error {
        case SteelStepError.rowCapacityExceeded(let usage), SteelMetalRunError.rowCapacityExceeded(let usage):
            return usage.map(\.demanded).max() ?? 0
        default:
            return nil
        }
    }
}
