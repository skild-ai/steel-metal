import Foundation
import SteelDemos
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
    let content: SimulationContent
    switch arguments.command {
    case .help:
        print(ViewerArguments.usage)
        return
    case .list:
        listDemos()
        return
    case .demo(let name):
        content = try SimulationContent.demo(named: name, configuration: arguments.configuration)
    case .load(let command, _):
        guard let entry = ContentLoaders.entry(command), let request = arguments.loadRequest else {
            throw ViewerError.invalidArgument("unknown command \(command)")
        }
        content = try entry.loader(request)
    }
    for note in content.notes { print("note: \(note)") }
    let backend = arguments.configuration.backend
    if let headless = arguments.headless {
        let stage = try ViewerStage.session(content, backend: backend, playing: false)
        let capture = HeadlessCapture(stage: stage, width: headless.width, height: headless.height)
        let files = try capture.capture(frames: headless.frames, to: headless.output)
        let status = stage.player.status
        print("\(content.name) on \(backend): \(headless.frames) frames, t = \(String(format: "%.3f", status.time)) s"
              + (status.millisecondsPerStep.map { String(format: ", %.3f ms/step", $0) } ?? ""))
        print(files.count == 1 ? "wrote \(files[0].path)" : "wrote \(files.count) images to \(headless.output.path)")
    } else {
        let stage = try ViewerStage.session(content, backend: backend, playing: !arguments.paused)
        ViewerWindow.run(stage: stage, title: "\(content.name) — steel-viewer")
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
