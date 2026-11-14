import Foundation
import SteelCore
import SteelDemos
import SteelMetal
@testable import SteelViewer
@testable import SteelViewerRender

/// Paths and small scenes shared by the viewer tests.
enum Fixtures {
    /// The steel-metal repository (this package's parent folder).
    static let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    static func golden(_ name: String) -> URL { repository.appendingPathComponent("Conformance/golden/\(name)") }
    static func sceneIO(_ name: String) -> URL {
        repository.appendingPathComponent("Tests/SteelSceneIOTests/Fixtures/\(name)")
    }

    /// A short, fast demo configuration: two substeps per frame on the given backend.
    static func configuration(_ backend: DemoBackend = .metal(.serial), worlds: Int = 1) -> DemoRunConfiguration {
        var config = DemoRunConfiguration()
        config.backend = backend
        config.substeps = 2
        config.worlds = worlds
        return config
    }

    /// One free body (a red sphere of radius 0.1) released at `start` under gravity, nothing else.
    static func probe(start: F3 = F3(0.3, -0.2, 1.0)) -> SimulationContent {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.004))
        let joint = SteelJoint(type: .free, parent: -1, child: 0,
                              parentAnchor: Transform(position: start, rotation: Quat(real: 1, imag: .zero)))
        let model = SteelModel(articulations: [SteelArticulation(bodies: [body], joints: [joint])], worlds: 1)
        let visuals = VisualScene(bodiesPerWorld: 1,
                                  shapes: [VisualShape(attachment: .body(0), geometry: .sphere(radius: 0.1), color: SIMD3(1, 0, 0))],
                                  camera: VisualCamera(target: SIMD3(0, 0, 0.6), distance: 3), showsGround: false)
        return SimulationContent(name: "probe", model: model, initialState: SteelState(model: model), options: SteelOptions(),
                                 capacity: SteelCapacity(), frameDt: 1.0 / 60, substeps: 2, controlSubsteps: 2,
                                 controller: nil, visuals: visuals, notes: [])
    }
}
