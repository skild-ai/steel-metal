#if compiler(>=6.2)
import Metal
import MetalSimRenderer
import simd
import SteelCore
import SteelMetal
import SteelViewerRender

@MainActor
@available(macOS 26.0, *)
public enum ReducedViewer {
    public static func stage(example name: String?, playing: Bool) throws -> ViewerStage {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw ViewerError.rendering("the deformable viewer needs a Metal device")
        }
        let examples = try name.map { name in
            guard let example = ReducedExample(rawValue: name) else {
                throw ViewerError.invalidArgument("deformables expects beam, sheet or solid")
            }
            return [example]
        } ?? ReducedExample.allCases
        let player = try ReducedViewerPlayer(device: device, examples: examples, playing: playing)
        return try ViewerStage(player: player, device: device)
    }
}

@MainActor
@available(macOS 26.0, *)
private final class ReducedViewerPlayer: Player {
    private struct Body {
        let asset: SteelReducedAsset
        let origin: SIMD3<Float>
        let coordinate: Float
        let firstVertex: Int
    }

    let renderScene: RenderScene
    var renderableScene: any GPUSimRenderableScene { scene }
    var isPlaying: Bool
    var speed: Double = 1
    let supportsSpeed = true

    private let title: String
    private let device: MTLDevice
    private let scene: ReducedSurfaceScene
    private let bodies: [Body]
    private var solvers: [SteelReducedSolver] = []
    private var events: [MTLSharedEvent] = []
    private var frame = 0
    private var requestedSteps = 0
    private var owed = 0.0
    private var error: String?

    private static let frameTime = 1.0 / 60
    private static let substeps = 4

    init(device: MTLDevice, examples: [ReducedExample], playing: Bool) throws {
        self.device = device
        isPlaying = playing
        title = examples.count == 1 ? examples[0].name : "Deformable specimens"
        var shapes: [VisualShape] = []
        var bodies: [Body] = []
        var triangles: [SIMD3<UInt32>] = []
        var colors: [UInt32] = []
        for (index, example) in examples.enumerated() {
            let surface = example.surface()
            let offset = UInt32(colors.count)
            let origin = SIMD3<Float>(-0.15, 0.29 * (Float(index) - Float(examples.count - 1) / 2), 0.135)
            bodies.append(Body(asset: try example.asset(vertices: surface.vertices), origin: origin,
                               coordinate: example.initialCoordinate, firstVertex: Int(offset)))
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
        renderScene = try RenderScene(
            device: device, visuals: VisualScene(bodiesPerWorld: 0, shapes: shapes, camera: camera, showsGround: true),
            worlds: 1, poses: [])
        scene = try ReducedSurfaceScene(base: renderScene.scene, triangles: triangles, colors: colors)
        self.bodies = bodies
        try initialize()
    }

    private func initialize() throws {
        solvers = try bodies.map { body in
            try SteelReducedSolver(
                asset: body.asset, device: device, timeStep: Float(Self.frameTime) / Float(Self.substeps),
                iterations: 3, gravity: .zero, initialCoordinates: [body.coordinate], translation: body.origin)
        }
        events = try bodies.map { _ in
            guard let event = device.makeSharedEvent() else {
                throw ViewerError.rendering("cannot create a deformable surface event")
            }
            return event
        }
        try publish(advancing: 0)
    }

    private func publish(advancing frames: Int) throws {
        scene.revision += 1
        let value = scene.revision
        let published = try bodies.indices.map { index in
            let body = bodies[index]
            let event = events[index]
            let command = try solvers[index].publishPointPositions(
                advancing: frames * Self.substeps, to: scene.positions,
                offset: body.firstVertex * MemoryLayout<SIMD4<Float>>.stride,
                signal: event, value: value)
            return ReducedSurfaceScene.Publication(event: event, value: value, command: command)
        }
        scene.publications = published
    }

    func advance(wallSeconds: Double) {
        if let failure = scene.publications.compactMap({ $0.command.error }).first {
            error = failure.localizedDescription
            isPlaying = false
        }
        guard error == nil else { return }
        var frames = requestedSteps
        requestedSteps = 0
        if isPlaying {
            owed += min(max(wallSeconds, 0), SessionPlayer.maximumWallSeconds) * speed
            let due = Int(owed / Self.frameTime)
            frames += min(due, SessionPlayer.maximumFramesPerDraw)
            owed = due > SessionPlayer.maximumFramesPerDraw ? 0 : owed - Double(due) * Self.frameTime
        }
        guard frames > 0 else { return }
        do {
            try publish(advancing: frames)
            frame += frames
        } catch {
            self.error = "\(error)"
            isPlaying = false
        }
    }

    func stepOnce() { requestedSteps += 1 }

    func reset() {
        do {
            // Pending commands keep their old output buffer alive.
            let count = bodies.reduce(0) { $0 + $1.asset.pointCount }
            scene.positions = try ReducedSurfaceScene.makePositions(device: device, count: count)
            try initialize()
            frame = 0
            requestedSteps = 0
            owed = 0
            error = nil
        } catch {
            self.error = "\(error)"
            isPlaying = false
        }
    }

    var status: PlayerStatus {
        var status = PlayerStatus(title: title, backend: "Metal", worlds: 1, time: Double(frame) * Self.frameTime,
                                  frame: frame, isPlaying: isPlaying, speed: speed, error: error, notes: [])
        status.substeps = Self.substeps
        status.solverPath = "Reduced dynamics"
        return status
    }
}
#endif
