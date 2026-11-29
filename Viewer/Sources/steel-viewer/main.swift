import Foundation
import SteelDemos
import SteelMetal
import SteelViewer

// steel-viewer: run steel-metal demos and scene folders with rendering. See Documentation/Viewer.md.

func fail(_ message: String, status: Int32 = 2) -> Never {
    FileHandle.standardError.write(Data(("steel-viewer: " + message + "\n").utf8))
    exit(status)
}

func listDemos() {
    let width = DemoCatalog.names.map(\.count).max() ?? 10
    for entry in DemoCatalog.entries {
        let support = DemoContactSupport.classify(entry.makeScene())
        let note = support == .builtIn ? "" : "  [contacts: \(support.label)]"
        print("\(entry.name.padding(toLength: width, withPad: " ", startingAt: 0))  \(entry.summary)\(note)")
    }
}

@MainActor
func run(_ arguments: ViewerArguments) throws {
    var content: SimulationContent
    let backend = arguments.configuration.backend
    // GPU trace documents need Metal's capture layer before the first device exists.
    if arguments.window.gpuTrace != nil { setenv("METAL_CAPTURE_ENABLED", "1", 1) }
    switch arguments.command {
    case .help:
        print(ViewerArguments.usage)
        return
    case .list:
        listDemos()
        return
    case .gallery(let directory):
        guard let viewer = Bundle.main.executableURL else {
            throw ViewerError.rendering(
                "cannot find the steel-viewer executable, which renders the gallery's thumbnails")
        }
        let gallery = try SceneGallery(index: SceneIndex(directory: directory), viewer: viewer)
        ViewerWindow.run(title: "Scenes — steel-viewer") { window in
            gallery.onTitleChange = { [weak window] title in window?.title = "\(title) — steel-viewer" }
            return SceneGalleryView(gallery: gallery)
        }
        gallery.stop()
        return
    case .demo(let name):
        content = try SimulationContent.demo(named: name, configuration: arguments.configuration)
    case .deformables(let example):
        #if compiler(>=6.2)
        if #available(macOS 26.0, *) {
            let stage = try ReducedViewer.stage(example: example, playing: !arguments.paused && arguments.headless == nil)
            try runStage(stage, arguments: arguments, name: stage.player.status.title, backend: "Metal reduced")
            return
        }
        #endif
        throw ViewerError.rendering("deformables requires macOS 26 and a Metal 4 SDK")
    case .load(let command, _):
        guard let entry = ContentLoaders.entry(command), let request = arguments.loadRequest else {
            throw ViewerError.invalidArgument("unknown command \(command)")
        }
        content = try entry.content(request, mode: arguments.configuration.mode)
    }
    for note in content.notes { print("note: \(note)") }
    let offscreen = arguments.headless != nil
    let stage = try ViewerStage.session(content, backend: backend, playing: !offscreen && !arguments.paused,
                                        concurrent: !offscreen)
    try runStage(stage, arguments: arguments, name: content.name,
                 backend: content.mode == .colored ? "colored" : "\(backend)")
}

@MainActor
func runStage(_ stage: ViewerStage, arguments: ViewerArguments, name: String, backend: String) throws {
    if let headless = arguments.headless {
        // Debug: STEEL_VIEWER_CAMERA=ex,ey,ez,tx,ty,tz looks from eye e at target t (simulation
        // frame), through the scene's lens.
        if let value = ProcessInfo.processInfo.environment["STEEL_VIEWER_CAMERA"] {
            let v = value.split(separator: ",").compactMap { Float($0) }
            guard v.count == 6 else { throw ViewerError.invalidArgument("STEEL_VIEWER_CAMERA needs six numbers") }
            let scene = stage.player.renderScene
            OrbitCamera(
                VisualCamera(
                    eye: SIMD3(v[0], v[1], v[2]) + scene.floorOffset,
                    target: SIMD3(v[3], v[4], v[5]) + scene.floorOffset,
                    fieldOfView: scene.camera.fieldOfView)
            ).apply(to: stage.renderer)
        }
        let capture = HeadlessCapture(stage: stage, width: headless.width, height: headless.height)
        let files = try capture.capture(frames: headless.frames, to: headless.output)
        let status = stage.player.status
        print(
            "\(name) on \(backend): \(headless.frames) frames, t = \(String(format: "%.3f", status.time)) s"
                + (status.millisecondsPerFrame.map { ms in
                    String(format: ", %.3f ms/frame", ms)
                        + (status.substeps.map {
                            $0 > 1 ? String(format: " (%d substeps of %.3f ms)", $0, ms / Double($0)) : ""
                        } ?? "")
                } ?? ""))
        print(files.count == 1 ? "wrote \(files[0].path)" : "wrote \(files.count) images to \(headless.output.path)")
        if let value = ProcessInfo.processInfo.environment["STEEL_VIEWER_BENCH"], let frames = Int(value), frames > 0 {
            stage.quality = RenderQuality.fromEnvironment()
            let ms = try RenderBenchmark.millisecondsPerFrame(
                stage: stage, width: headless.width, height: headless.height,
                frames: frames)
            print(
                String(
                    format: "render benchmark: %.3f ms/frame at %dx%d (%@)", ms, headless.width, headless.height,
                    ProcessInfo.processInfo.environment["STEEL_VIEWER_RENDER"] ?? "defaults"))
        }
    } else {
        if let failure = ViewerWindow.run(
            stage: stage, title: "\(name) — steel-viewer", options: arguments.window)
        {
            throw ViewerError.rendering("GPU capture: \(failure)")
        }
        if let trace = arguments.window.gpuTrace { print("wrote \(trace.path)") }
    }
}

do {
    let arguments = try ViewerArguments.parse(Array(CommandLine.arguments.dropFirst()))
    try MainActor.assumeIsolated { try run(arguments) }
} catch let error as ViewerError {
    if case .invalidArgument = error { fail("\(error)\n\n" + ViewerArguments.usage) }
    fail("\(error)", status: 1)
} catch {
    fail("\(error)", status: 1)
}
