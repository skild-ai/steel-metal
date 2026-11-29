#if compiler(>=6.2)
import simd
import SteelCore
import SteelMetal
import SteelViewerRender

@MainActor
@available(macOS 26.0, *)
public enum ReducedViewer {
    public static func stage(example name: String?, playing: Bool) throws -> ViewerStage {
        let examples = try name.map { name in
            guard let example = ReducedExample(rawValue: name) else {
                throw ViewerError.invalidArgument("deformables expects beam, sheet or solid")
            }
            return [example]
        } ?? ReducedExample.allCases

        var shapes: [VisualShape] = []
        var bodies: [SteelReducedBody] = []
        var triangles: [SIMD3<UInt32>] = []
        var colors: [UInt32] = []
        for (index, example) in examples.enumerated() {
            let surface = example.surface()
            let offset = UInt32(colors.count)
            let origin = SIMD3<Float>(-0.15, 0.29 * (Float(index) - Float(examples.count - 1) / 2), 0.135)
            let initial = SteelReducedInitialState(coordinates: [example.initialCoordinate], translation: origin)
            bodies.append(SteelReducedBody(asset: try example.asset(vertices: surface.vertices), initialStates: [initial]))
            triangles.append(contentsOf: surface.triangles.map { $0 &+ SIMD3(repeating: offset) })
            colors.append(contentsOf: repeatElement(example.color, count: surface.vertices.count))

            let mountSize = SIMD3<Float>(0.022, example.size.y * 1.08, example.size.z * 1.08)
            let mountPosition = origin - SIMD3(mountSize.x / 2, 0, 0)
            let postHeight = origin.z - mountSize.z / 2
            shapes.append(VisualShape(
                attachment: .world, geometry: .box(size: mountSize),
                transform: Transform(position: mountPosition, rotation: Transform.identity.rotation),
                color: SIMD3(0.29, 0.32, 0.34)))
            shapes.append(VisualShape(
                attachment: .world, geometry: .box(size: SIMD3(0.038, max(mountSize.y * 0.48, 0.035), postHeight)),
                transform: Transform(position: SIMD3(mountPosition.x - 0.012, origin.y, postHeight / 2),
                                     rotation: Transform.identity.rotation),
                color: SIMD3(0.39, 0.42, 0.44)))
        }
        let camera = VisualCamera(
            eye: examples.count == 1 ? SIMD3(0.48, -0.43, 0.49) : SIMD3(0.82, -0.31, 0.64),
            target: SIMD3(0.025, 0, 0.13), fieldOfView: 39)
        var model = SteelModel(articulations: [], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        let title = examples.count == 1 ? examples[0].name : "Deformable specimens"
        var content = SimulationContent(
            name: title, model: model, initialState: SteelState(model: model), options: SteelOptions(),
            capacity: SteelCapacity(maxRowsPerWorld: 1), frameDt: 1.0 / 60, substeps: 4, controlSubsteps: 1,
            controller: nil, visuals: VisualScene(bodiesPerWorld: 0, shapes: shapes, camera: camera, showsGround: true),
            notes: [])
        content.reducedBodies = bodies
        let stage = try ViewerStage.session(content, backend: .metal, playing: playing)
        guard let player = stage.player as? SessionPlayer,
              player.session.reducedPointPositions?.pointsPerWorld == colors.count else {
            throw ViewerError.rendering("the resident solver's reduced points do not match the display mesh")
        }
        let session = player.session
        player.deformableSurface = try ReducedSurfaceScene(
            base: player.renderScene.scene, triangles: triangles, colors: colors) { [weak session] in
                session?.reducedPointPositions?.positions
            }
        return stage
    }
}
#endif
