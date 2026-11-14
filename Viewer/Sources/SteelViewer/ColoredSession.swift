import Foundation
import Metal
import simd
import SteelColored
import SteelCore
import SteelDemos
import SteelViewerRender

/// A scene folder for the colored backend, with what the viewer draws for it. Bodies are the
/// folder's, in its order and frames: the backend packs the folder itself.
public struct ColoredSceneContent {
    public var name: String
    public var folder: URL
    public var visuals: VisualScene
    public var collisionVisuals: VisualScene?
    public var notes: [String]
    /// Whether the scene's baked joint targets drive its joints.
    public var playsBakedTargets: Bool

    public init(name: String, folder: URL, visuals: VisualScene, collisionVisuals: VisualScene? = nil, notes: [String] = [],
                playsBakedTargets: Bool = true) {
        self.name = name
        self.folder = folder
        self.visuals = visuals
        self.collisionVisuals = collisionVisuals
        self.notes = notes
        self.playsBakedTargets = playsBakedTargets
    }
}

/// A scene folder running on the colored backend (`SteelColored`).
///
/// A frame is one GPU submission holding every substep; the scene's baked joint targets and the
/// mouse spring act on the GPU. The session waits for each frame before returning, so poses and
/// statistics are always those of the frame just stepped.
public final class ColoredSession: PlayableSession {
    public let content: ColoredSceneContent
    public private(set) var time = 0.0
    public private(set) var frame = 0
    public private(set) var statistics = SessionStatistics()
    public private(set) var failure: ViewerError?
    public private(set) var settings: SimulationSettings
    public private(set) var lastApplied: String?
    public private(set) var spring: MouseSpring?

    private let solver: ColoredSolver
    private let sceneGravity: SIMD3<Float>

    public init(content: ColoredSceneContent) throws {
        self.content = content
        guard let device = MTLCreateSystemDefaultDevice() else { throw ViewerError.simulation("no Metal device") }
        do {
            solver = try ColoredSolver(scene: try ColoredScenePacker.pack(sceneFolder: content.folder), device: device)
        } catch {
            throw ViewerError.simulation("cannot create the colored solver for \(content.name): \(error)")
        }
        solver.playsBakedTargets = content.playsBakedTargets
        sceneGravity = solver.scene.gravity
        settings = SimulationSettings(substeps: solver.scene.substeps, iterations: solver.scene.iterations,
                                      velocityIterations: Int(solver.scene.constants["VELITERS"] ?? 0), backend: .colored,
                                      articulatedContactResponse: .propagation)
    }

    public var name: String { content.name }
    public var notes: [String] { content.notes }
    public var worlds: Int { 1 }
    public var bodiesPerWorld: Int { solver.scene.bodyCount }
    public var frameDt: Float { Float(1 / solver.scene.framesPerSecond) }

    public var solverPath: String {
        var path = "colored (SteelColored): propagation response, GPU contacts every substep"
        if !content.playsBakedTargets { path += ", baked targets off" }
        if settings.gravityScale != 1 { path += String(format: ", gravity %.2fx", settings.gravityScale) }
        return path
    }

    /// Scene capacities the last frame reached, where contacts or pairs beyond them were dropped.
    public var notices: [String] {
        let counted = solver.statistics
        var notices: [String] = []
        if counted.peakContacts > ColoredScenePacker.Capacity.contacts {
            notices.append("contacts peaked at \(counted.peakContacts), over the capacity of \(ColoredScenePacker.Capacity.contacts): the excess was dropped")
        }
        if counted.peakPairs > ColoredScenePacker.Capacity.pairs {
            notices.append("broad-phase pairs peaked at \(counted.peakPairs), over the capacity of \(ColoredScenePacker.Capacity.pairs): the excess was dropped")
        }
        return notices
    }

    public func step(frames: Int = 1) throws {
        if let failure { throw failure }
        for _ in 0..<frames {
            let clock = ContinuousClock()
            let start = clock.now
            if let spring {
                solver.setPick(body: spring.body, localPoint: spring.localAnchor, target: spring.target)
            } else {
                solver.releasePick()
            }
            let gpuSeconds: Double
            do {
                gpuSeconds = try FrameProfile.measure(.step) {
                    let commands = try solver.step()
                    commands.waitUntilCompleted()
                    if let error = commands.error { throw error }
                    return commands.gpuEndTime - commands.gpuStartTime
                }
            } catch {
                let stopped = ViewerError.simulation("frame \(frame): \(error)")
                failure = stopped
                throw stopped
            }
            time += 1 / solver.scene.framesPerSecond
            frame += 1
            FrameProfile.shared?.simulated(seconds: 1 / solver.scene.framesPerSecond)
            let wall = clock.now - start
            statistics.record(wallSeconds: Double(wall.components.seconds) + Double(wall.components.attoseconds) * 1e-18,
                              substeps: settings.substeps, simulatedSeconds: 1 / solver.scene.framesPerSecond, gpuSeconds: gpuSeconds)
        }
    }

    public func reset() throws {
        solver.reset()
        spring = nil
        time = 0
        frame = 0
        failure = nil
        statistics = SessionStatistics()
    }

    /// Substeps, iterations and gravity change from the next frame. The rest is fixed for the
    /// colored backend, and asking to change it is an error, not a substitution.
    public func apply(_ new: SimulationSettings) throws {
        guard new != settings else { return }
        try new.validate(controlSubsteps: 1)
        guard new.backend == .colored else {
            throw ViewerError.invalidArgument("\(name) was loaded for the colored backend; start the viewer with --backend \(new.backend) to run it there")
        }
        guard new.velocityIterations == settings.velocityIterations else {
            throw ViewerError.invalidArgument("the colored backend compiles the velocity iteration count into its kernels; it cannot change while running")
        }
        guard new.articulatedContactResponse == settings.articulatedContactResponse, new.preset == settings.preset else {
            throw ViewerError.invalidArgument("the colored backend has one contact response (propagation) and runs the scene's own solver options")
        }
        if new.iterations != solver.iterations {
            guard solver.iterationsAreAdjustable else {
                throw ViewerError.invalidArgument("this scene starts friction at a fixed iteration, which the colored backend compiles into its kernels; iterations cannot change while running")
            }
            solver.iterations = new.iterations
        }
        solver.substeps = new.substeps
        solver.gravity = sceneGravity * new.gravityScale
        settings = new
        lastApplied = "applied from the next frame"
    }

    public func canGrab(body: Int) -> Bool { solver.scene.draggableBodies.indices.contains(body) && solver.scene.draggableBodies[body] }

    public func grab(_ spring: MouseSpring) throws {
        guard canGrab(body: spring.body) else { throw ViewerError.invalidArgument("body \(spring.body) cannot be dragged") }
        self.spring = spring
    }
    public func drag(to target: F3) { spring?.target = target }
    public func release() { spring = nil }

    public func bodyPoses() -> [Transform] {
        (0..<solver.scene.bodyCount).map { body in
            let frame = solver.bodyFrame(body)
            let q = frame.orientation
            return Transform(position: frame.position, rotation: Quat(real: q.w, imag: SIMD3(q.x, q.y, q.z)))
        }
    }

    public func publishPoses(into poses: PoseBuffers, fromSolver: Bool) throws { poses.write(bodyPoses()) }
}
