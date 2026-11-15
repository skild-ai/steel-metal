import Foundation
import SteelDemos
import SteelMetal
import SteelViewer
import SteelViewerNewton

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
    let content: ViewerContent
    let backend = arguments.configuration.backend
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
        let gallery = try SceneGallery(index: SceneIndex(directory: directory), viewer: viewer) { folder in
            .colored(try NewtonSceneFolderLoader.loadColored(ContentLoadRequest(url: folder)))
        }
        ViewerWindow.run(title: "Scenes — steel-viewer") { window in
            gallery.onTitleChange = { [weak window] title in window?.title = "\(title) — steel-viewer" }
            return SceneGalleryView(gallery: gallery)
        }
        gallery.stop()
        return
    case .demo(let name):
        guard arguments.mode == .serial else {
            throw ViewerError.invalidArgument(
                "the demos are built as solver models and have no scene description for the colored step to pack; open a file or a scene folder with --mode colored"
            )
        }
        content = .model(try SimulationContent.demo(named: name, configuration: arguments.configuration))
    case .load(let command, _):
        guard let entry = ContentLoaders.entry(command), let request = arguments.loadRequest else {
            throw ViewerError.invalidArgument("unknown command \(command)")
        }
        if arguments.mode == .colored {
            content = try entry.content(request, mode: .colored)
        } else {
            var loaded = try entry.loader(request)
            loaded.reload = { choices in
                var changed = request
                changed.worlds = choices.worlds
                return try entry.loader(changed)
            }
            content = .model(loaded)
        }
    }
    for note in content.notes { print("note: \(note)") }
    if let headless = arguments.headless {
        let stage = try ViewerStage.session(content, backend: backend, playing: false)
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
            "\(content.name) on \(content.mode == .colored ? "colored" : "\(backend)"): \(headless.frames) frames, t = \(String(format: "%.3f", status.time)) s"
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
        // GPU trace documents need Metal's capture layer, enabled before the first device exists.
        if arguments.window.gpuTrace != nil { setenv("METAL_CAPTURE_ENABLED", "1", 1) }
        let stage = try ViewerStage.session(content, backend: backend, playing: !arguments.paused, concurrent: true)
        if let failure = ViewerWindow.run(
            stage: stage, title: "\(content.name) — steel-viewer", options: arguments.window)
        {
            throw ViewerError.rendering("GPU capture: \(failure)")
        }
        if let trace = arguments.window.gpuTrace { print("wrote \(trace.path)") }
    }
}

// Optional front ends register their loaders here (remove a line to drop one).
NewtonSceneFolderLoader.register()

do {
    let arguments = try ViewerArguments.parse(Array(CommandLine.arguments.dropFirst()))
    try MainActor.assumeIsolated { try run(arguments) }
} catch let error as ViewerError {
    if case .invalidArgument = error { fail("\(error)\n\n" + ViewerArguments.usage) }
    fail("\(error)", status: 1)
} catch {
    fail("\(error)", status: 1)
}
