import Foundation
import SteelCore
import SteelMetal
import SteelDemos

// steel-demo: run the ported demo scenes headless. See Documentation/Demos.md.

let backendNames = DemoBackend.all.map(\.description).joined(separator: ", ")

let usage = """
    usage:
      steel-demo list [--verbose]
      steel-demo run <name> [options]

    run options:
      --mode <m>          serial (default): the solver for batches of worlds; colored: the
                          colored step, one world on Metal
      --backend <b>       \(backendNames) (default metal)
      --worlds <n>        batched copies of the scene in one model (default 1)
      --steps <n>         scene frames to simulate (default 120)
      --dt <s>            frame length in seconds (default: the scene's authored dt)
      --substeps <n>      solver steps per frame (default 4)
      --iterations <n>    position iterations (default 6)
      --velocity-iterations <n>   velocity iterations (default 1)
      --scale <n>         avbd-metal size picker: 1 (original), 2, 4, 8, 16 (default 1)
      --param key=value   demo tunable (repeatable)
      --rows <n>          constraint rows per world (default: compiler recommendation,
                          grown automatically after an overflow)
      --contacts <c>      automatic, built-in or producer (default automatic: SteelCollision's
                          producer wherever the built-in narrow phase is inexact)
      --submit <n>        frames per Metal command buffer when not recording (default 60)
      --record <dir>      write trajectory.json + trajectory.bin into <dir>
      --record-every <n>  record every n-th frame (default 1)
      --no-controller     do not run the demo's default controller (the drives hold
                          the targets authored in the scene)
      --json              print the result as JSON instead of text

    Timing covers stepping only: compilation, solver setup, state download and
    trajectory writing are excluded. world-steps/s counts solver steps x worlds.
    """

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

func listDemos(verbose: Bool) {
    let width = (DemoCatalog.names + DemoCatalog.unavailable.map(\.name)).map(\.count).max() ?? 10
    for entry in DemoCatalog.entries {
        let scene = entry.makeScene()
        let support = DemoContactSupport.classify(scene)
        let name = entry.name.padding(toLength: width, withPad: " ", startingAt: 0)
        let contacts = support == .builtIn ? "" : "  [contacts: \(support.label)]"
        print("\(name)  \(entry.summary)\(contacts)")
        if verbose {
            let dynamic = scene.bodies.filter(\.isDynamic).count
            print(
                String(repeating: " ", count: width + 2)
                    + "tags: \(entry.tags.joined(separator: ", ")); bodies \(scene.bodies.count) (\(dynamic) dynamic), joints \(scene.joints.count), dt \(scene.settings.dt)"
            )
            if let detail = support.detail {
                print(String(repeating: " ", count: width + 2) + "contacts: \(detail)")
            }
        }
    }
    for (name, reason) in DemoCatalog.unavailable {
        print("\(name.padding(toLength: width, withPad: " ", startingAt: 0))  (not runnable here: \(reason))")
    }
}

func format(_ value: Double, _ digits: Int = 3) -> String {
    value.isFinite ? String(format: "%.\(digits)f", value) : "n/a"
}

func printResult(_ r: DemoRunResult) {
    let c = r.configuration
    print("demo        \(r.demo) (scale \(c.scale))")
    print(
        "mode        \(c.mode.rawValue)  backend \(c.backend)  worlds \(c.worlds)  bodies/world \(r.bodiesPerWorld)  dofs/world \(r.dofsPerWorld)"
    )
    print(
        "schedule    \(r.framesCompleted)/\(c.frames) frames x \(c.substeps) substeps, frame dt \(format(Double(r.frameDt), 5)) s, iterations \(c.iterations)+\(c.velocityIterations)"
    )
    if r.usesContactProducer {
        print("contacts    SteelCollision producer (built-in coverage: \(r.contactSupport.label))")
    } else if r.contactSupport != .builtIn, let detail = r.contactSupport.detail {
        print("contacts    \(r.contactSupport.label): \(detail)")
    }
    for warning in r.warnings.prefix(3) { print("warning     \(warning)") }
    if r.warnings.count > 3 { print("warning     ... \(r.warnings.count - 3) more") }
    print("setup       compile \(format(r.compileSeconds * 1000, 1)) ms, solver \(format(r.setupSeconds * 1000, 1)) ms")
    let substeps = max(1, r.configuration.substeps)
    var timing = "timing      \(format(r.msPerFrame)) ms/frame (\(substeps) × \(format(r.msPerSolverStep)) ms)"
    if let gpu = r.gpuSeconds, r.framesCompleted > 0 {
        timing += ", GPU \(format(gpu * 1000 / Double(r.framesCompleted))) ms/frame"
    }
    timing +=
        ", \(format(r.worldStepsPerSecond, 0)) world-steps/s, could run at \(format(r.realTimeFactor, 2))x real time"
    print(timing)
    if let s = r.summary {
        print(
            "state       t=\(format(s.time, 3)) s, \(s.dynamicBodies) bodies, finite \(s.finite), z [\(format(Double(s.lowestZ))), \(format(Double(s.highestZ)))], mean (\(format(Double(s.meanPosition.x))), \(format(Double(s.meanPosition.y))), \(format(Double(s.meanPosition.z))))"
        )
        print(
            "            max |v| \(format(Double(s.maxLinearSpeed))) m/s, max |w| \(format(Double(s.maxAngularSpeed))) rad/s, broken closures \(s.brokenClosures), peak rows \(s.peakRowUsage)/\(s.rowCapacity)"
                + (r.rowCapacityRegrowths > 0 ? " (grown \(r.rowCapacityRegrowths)x after overflow)" : ""))
    }
    print("errors      \(r.error ?? "none")")
}

func jsonResult(_ r: DemoRunResult) -> [String: Any] {
    let c = r.configuration
    func num(_ v: Double) -> Any { v.isFinite ? v : NSNull() }
    var out: [String: Any] = [
        "demo": r.demo, "scale": c.scale, "mode": c.mode.rawValue, "backend": c.backend.description, "worlds": c.worlds,
        "framesRequested": c.frames, "framesCompleted": r.framesCompleted, "substeps": c.substeps,
        "frameDt": Double(r.frameDt), "iterations": c.iterations, "velocityIterations": c.velocityIterations,
        "bodiesPerWorld": r.bodiesPerWorld, "dofsPerWorld": r.dofsPerWorld,
        "contacts": r.usesContactProducer ? "producer" : r.contactSupport.label, "warnings": r.warnings,
        "compileSeconds": r.compileSeconds, "setupSeconds": r.setupSeconds, "stepSeconds": r.stepSeconds,
        "msPerFrame": num(r.msPerFrame), "msPerStep": num(r.msPerSolverStep),
        "worldStepsPerSecond": num(r.worldStepsPerSecond), "error": r.error ?? NSNull(),
        "rowCapacityRegrowths": r.rowCapacityRegrowths,
    ]
    if let gpu = r.gpuSeconds { out["gpuSeconds"] = gpu }
    if let s = r.summary {
        out["state"] =
            [
                "time": s.time, "bodies": s.dynamicBodies, "finite": s.finite,
                "lowestZ": num(Double(s.lowestZ)), "highestZ": num(Double(s.highestZ)),
                "maxLinearSpeed": num(Double(s.maxLinearSpeed)), "maxAngularSpeed": num(Double(s.maxAngularSpeed)),
                "brokenClosures": s.brokenClosures, "peakRows": s.peakRowUsage, "rowCapacity": s.rowCapacity,
            ] as [String: Any]
    }
    return out
}

var arguments = Array(CommandLine.arguments.dropFirst())
guard let command = arguments.first else {
    print(usage)
    exit(0)
}
arguments.removeFirst()

switch command {
case "list":
    listDemos(verbose: arguments.contains("--verbose") || arguments.contains("-v"))
case "run":
    guard let name = arguments.first, !name.hasPrefix("-") else { fail("run needs a demo name\n\n" + usage) }
    arguments.removeFirst()
    var config = DemoRunConfiguration()
    var recordDirectory: URL?
    var json = false
    var index = 0
    func value(_ flag: String) -> String {
        index += 1
        guard index < arguments.count else { fail("\(flag) needs a value") }
        return arguments[index]
    }
    func int(_ flag: String) -> Int {
        let text = value(flag)
        guard let v = Int(text) else { fail("\(flag) expects an integer, got \(text)") }
        return v
    }
    while index < arguments.count {
        let flag = arguments[index]
        switch flag {
        case "--backend":
            let text = value(flag)
            guard let backend = DemoBackend(name: text) else {
                fail("unknown backend \(text); use one of: \(backendNames)")
            }
            config.backend = backend
        case "--mode":
            let text = value(flag)
            guard let mode = SteelSolveMode(rawValue: text) else { fail("--mode: serial or colored, got \(text)") }
            config.mode = mode
        case "--worlds": config.worlds = int(flag)
        case "--steps", "--frames": config.frames = int(flag)
        case "--dt":
            let text = value(flag)
            guard let v = Float(text) else { fail("--dt expects seconds, got \(text)") }
            config.frameDt = v
        case "--substeps": config.substeps = int(flag)
        case "--iterations": config.iterations = int(flag)
        case "--velocity-iterations": config.velocityIterations = int(flag)
        case "--scale": config.scale = int(flag)
        case "--submit": config.framesPerSubmission = int(flag)
        case "--rows": config.rowsPerWorld = int(flag)
        case "--contacts":
            let text = value(flag)
            guard let source = DemoContactSource(rawValue: text) else {
                fail(
                    "unknown contact source \(text); use one of: \(DemoContactSource.allCases.map(\.rawValue).joined(separator: ", "))"
                )
            }
            config.contacts = source
        case "--param":
            let text = value(flag)
            let parts = text.split(separator: "=", maxSplits: 1)
            guard parts.count == 2, let v = Float(parts[1]) else { fail("--param expects key=value, got \(text)") }
            config.params[String(parts[0])] = v
        case "--record": recordDirectory = URL(fileURLWithPath: value(flag))
        case "--record-every": config.recordEvery = int(flag)
        case "--json": json = true
        case "--no-controller": config.usesDefaultController = false
        default: fail("unknown option \(flag)\n\n" + usage)
        }
        index += 1
    }
    if recordDirectory != nil, config.recordEvery == nil { config.recordEvery = 1 }
    if recordDirectory == nil { config.recordEvery = nil }
    guard let entry = DemoCatalog.entry(named: name) else {
        if let missing = DemoCatalog.unavailable.first(where: { $0.name == name }) {
            fail("\(name) cannot run here: \(missing.reason)")
        }
        fail(DemoRunError.unknownDemo(name).description)
    }
    let recorder = recordDirectory.map(DemoTrajectoryRecorder.init(directory:))
    do {
        let result = try DemoRunner.run(entry, configuration: config, recorder: recorder)
        if json {
            let data = try JSONSerialization.data(
                withJSONObject: jsonResult(result),
                options: [.prettyPrinted, .sortedKeys])
            print(String(decoding: data, as: UTF8.self))
        } else {
            printResult(result)
            if let recordDirectory {
                print("trajectory  \(recordDirectory.appendingPathComponent(DemoTrajectoryRecorder.indexName).path)")
            }
        }
        exit(result.error == nil ? 0 : 1)
    } catch {
        fail("\(error)")
    }
case "help", "--help", "-h":
    print(usage)
default:
    fail("unknown command \(command)\n\n" + usage)
}
