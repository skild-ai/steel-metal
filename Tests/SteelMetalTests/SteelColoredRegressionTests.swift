import Metal
import SteelCore
import XCTest
import simd
@testable import SteelMetal

/// Colored-solver state that must not depend on body order, observables or the reset path taken.
final class SteelColoredRegressionTests: XCTestCase {
    private let dt: Float = 1 / 240
    private let identity = Quat(real: 1, imag: .zero)

    private func solver(_ input: ColoredSceneInput, worlds: Int = 1) throws -> (ColoredSolver, ColoredPackedScene) {
        let scene = try ColoredScenePacker.pack(input)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        return (try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false, batchWorlds: worlds), scene)
    }

    private func advance(_ solver: ColoredSolver, _ steps: Int) throws {
        for _ in 0..<steps {
            let command = try solver.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
        }
    }

    private func restingBox(friction: Float, ground: Float, gravity: F3) -> SteelModel {
        let body = SteelBody(mass: 1, inertia: F3(0.0027, 0.0035, 0.0045), shape: .box(F3(0.09, 0.075, 0.05)),
                             friction: friction)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [
            .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0.05), rotation: identity))
        ])], worlds: 1, gravity: gravity)
        model.groundEnabled = true
        model.groundFriction = ground
        return model
    }

    func testFrictionAnchorsCarryBetweenShapesOfUnequalFriction() throws {
        var options = SteelOptions.newtonSteel
        options.frictionAnchorBeta = 0.2
        options.contactWarmStart = true
        options.iterations = 12
        options.velocityIterations = 0
        options.angularDamping = 0
        // Below the slip limit the anchors hold the box where it stopped, whichever shape is the slicker.
        for (box, ground) in [(Float(0.7), Float(0.7)), (0.5, 1.0), (1.0, 0.5)] {
            let model = restingBox(friction: box, ground: ground, gravity: F3(1.5, 0, -9.81))
            let input = try ColoredSceneInput(name: "unequal anchors", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            let (colored, _) = try solver(input)
            colored.detectsContactsEverySubstep = true
            try advance(colored, 60)
            let settled = colored.bodyFrame(0).position
            try advance(colored, 240)
            XCTAssertLessThan(simd_distance(settled, colored.bodyFrame(0).position), 2e-5, "box \(box) ground \(ground)")
        }
    }
}
