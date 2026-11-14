import Foundation
import Metal
import SteelCore
import SteelDemos
import SteelMetal
import SteelNewtonScene
import SteelScene
import SteelSceneIO

// steel-bench: per-step and per-frame timing of one scene through `DemoSolver`, the stepping code
// the viewer and steel-demo share. See Documentation/Performance.md.

let usage = """
usage: steel-bench <demo name | Newton scene folder> [options]
  --backend <b>      metal-serial (default), metal-colored (the viewer's two Metal backends: serial or
                     the historical colored schedule, immediate response) or latency (colored with
                     propagation, Newton's colored mode)
  --contacts <c>     scene folders: automatic (default, as the viewer), producer or builtin
  --no-sleep         turn free-body sleeping off (a sleeping scene otherwise runs the host
                     contact feed, since the resident loop does not sleep)
  --frames <n>       timed frames per repeat (default 120)
  --warmup <n>       untimed frames before the first repeat (default 30)
  --repeats <n>      timed repeats; medians are over every timed frame (default 3)
  --worlds <n>       batched copies of the scene (default 1)
  --cadence <c>      frame: one advance per frame (default);
                     substep: one advance per substep with a state download after each,
                     as the viewer does for a scene with baked targets
  --profile <n>      print the GPU time per dispatch, the median over n profiled frames
                     (instrumented: ranks kernels, does not measure the step)
  --idle <ms>        sleep this long before every timed frame (the GPU clocks down when idle)
  --pipelined        resident path: submit every frame without waiting (run(waitUntilCompleted:
                     false)) and synchronize once per repeat; reports throughput per frame
  --capture-gputrace <path>  capture exactly one frame step into a .gputrace document with an
                     MTLCaptureScope on the solver's queue (needs METAL_CAPTURE_ENABLED=1);
                     command buffers, encoders, pipelines and per-stage debug groups are
                     labelled. Runs instead of the timing.
  --capture-step <n> the frame index to capture (default 60: steady state after warm-up)
  --iterations <n>   override the position iterations of the scene
  --legacy-schedule  the schedule before Documentation/Performance.md's changes where it is
                     switchable: contacts every substep, one launch per color slot
  --contacts-every-substep   collide before every substep (the historical cadence) instead of
                     once per frame
  --json             one JSON line instead of text
"""

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

var arguments = Array(CommandLine.arguments.dropFirst())
guard let target = arguments.first, !target.hasPrefix("-") else { fail(usage) }
arguments.removeFirst()
var backend = DemoBackend.metal(.serial)
var frames = 120, warmup = 30, repeats = 3, worlds = 1
var profileFrames = 0
var idleMilliseconds = 0, pipelined = false
var contactSource = SceneContactSource.automatic
var capturePath: String?, captureStep = 60, everySubstep = false, iterationOverride: Int?
var perSubstep = false, profile = false, json = false, noSleep = false, latency = false
while !arguments.isEmpty {
    let flag = arguments.removeFirst()
    func value() -> String {
        guard !arguments.isEmpty else { fail("\(flag) needs a value") }
        return arguments.removeFirst()
    }
    func int() -> Int {
        guard let n = Int(value()), n >= 0 else { fail("\(flag) needs a nonnegative integer") }
        return n
    }
    switch flag {
    case "--backend":
        let name = value()
        if name == "latency" { latency = true; backend = .metal(.colored); continue }
        guard let b = DemoBackend(name: name), case .metal = b else { fail("--backend: metal-serial, metal-colored or latency") }
        backend = b
    case "--no-sleep": noSleep = true
    case "--contacts":
        switch value() {
        case "automatic": contactSource = .automatic
        case "producer": contactSource = .producer
        case "builtin", "built-in": contactSource = .builtIn
        default: fail("--contacts: automatic, producer or builtin")
        }
    case "--frames": frames = max(1, int())
    case "--warmup": warmup = int()
    case "--repeats": repeats = max(1, int())
    case "--worlds": worlds = max(1, int())
    case "--capture-gputrace": capturePath = value()
    case "--capture-step": captureStep = int()
    case "--iterations": iterationOverride = max(1, int())
    case "--contacts-every-substep": everySubstep = true
    case "--legacy-schedule": everySubstep = true; SteelScheduleOverrides.fusedColoredSweeps = false
    case "--idle": idleMilliseconds = int()
    case "--pipelined": pipelined = true
    case "--cadence":
        switch value() {
        case "frame": perSubstep = false
        case "substep": perSubstep = true
        default: fail("--cadence: frame or substep")
        }
    case "--profile": profileFrames = max(1, int()); profile = true
    case "--json": json = true
    default: fail("unknown option \(flag)\n\(usage)")
    }
}

/// What the bench steps: the solver inputs of a compiled demo or scene folder.
struct Workload {
    var name: String
    var model: SteelModel
    var state: SteelState
    var options: SteelOptions
    var capacity: SteelCapacity
    var contacts: DemoContacts?
    var substeps: Int
    var dt: Float
    var iterations: String
}

func load() throws -> Workload {
    let url = URL(fileURLWithPath: target)
    if FileManager.default.fileExists(atPath: url.appendingPathComponent("scene.json").path) {
        // The viewer's Newton folder path (NewtonSceneFolderLoader + SimulationContent.description).
        let scene = try SteelScene.load(from: url)
        let (description, _) = try NewtonSceneConversion.description(of: scene, lenient: true)
        let replicated = worlds > 1 ? try description.replicated(worlds: worlds) : description
        let compiled = try SceneCompiler.compile(replicated, options: SceneCompileOptions(lenient: true, contacts: contactSource))
        return Workload(name: url.lastPathComponent, model: compiled.model, state: compiled.initialState,
                        options: compiled.options, capacity: compiled.capacity,
                        contacts: compiled.contacts.map(DemoContacts.init(binding:)),
                        substeps: compiled.substeps, dt: Float(compiled.dt),
                        iterations: "\(compiled.options.iterations)+\(compiled.options.velocityIterations)")
    }
    guard let entry = DemoCatalog.entry(named: target) else { fail("no demo or scene folder named \(target)") }
    var configuration = DemoRunConfiguration()
    configuration.backend = backend
    configuration.worlds = worlds
    let setup = try DemoSetup(entry: entry, configuration: configuration)
    let compiled = try setup.compile()
    let options = configuration.options()
    return Workload(name: entry.name, model: compiled.model, state: compiled.initialState, options: options,
                    capacity: setup.initialCapacity(for: compiled), contacts: try setup.contacts(for: compiled),
                    substeps: configuration.substeps, dt: setup.solverDt,
                    iterations: "\(options.iterations)+\(options.velocityIterations)")
}

func median(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return .nan }
    let sorted = values.sorted()
    return sorted.count % 2 == 1 ? sorted[sorted.count / 2] : 0.5 * (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2])
}

func percentile(_ values: [Double], _ p: Double) -> Double {
    guard !values.isEmpty else { return .nan }
    let sorted = values.sorted()
    return sorted[min(sorted.count - 1, Int((Double(sorted.count - 1) * p).rounded()))]
}

func seconds(_ d: Duration) -> Double {
    Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
}

let workload: Workload
do { workload = try load() } catch { fail("load: \(error)") }

var capacity = workload.capacity
var hostState = workload.state
var options = workload.options
if noSleep { options.sleepEnabled = false }
if let iterationOverride { options.iterations = iterationOverride }

/// The solver a frame steps: `DemoSolver` (exactly what the viewer runs), or the resident loop and
/// the Metal solver built the way `DemoSolver` builds them, which expose the profiling hooks.
enum Stepper {
    case resident(SteelResidentSolver)
    case metal(SteelMetalSolver)
    case demo(DemoSolver)
}

func makeSolver() throws -> Stepper {
    guard case .metal(let mode) = backend else { fail("Metal only") }
    let eligible = workload.model.kinematicRotations.isEmpty && !options.sleepEnabled
    if let contacts = workload.contacts, eligible {
        let producer = try contacts.binding.makeGPUProducer(maxPairsPerBody: 48)
        let configuration = latency ? SteelSolverConfiguration.latency : nil
        let resident = try SteelResidentSolver(model: workload.model, initialState: hostState, producer: producer,
            bodyTargets: contacts.binding.bodyTargets, worldOrigins: contacts.binding.worldOrigins, options: options,
            capacity: capacity, solveMode: mode,
            articulatedContactResponse: configuration?.articulatedContactResponse ?? .immediate)
        if everySubstep { resident.contactCadence = .everySubstep }
        return .resident(resident)
    }
    if workload.contacts == nil && !latency {
        let solver = try SteelMetalSolver(model: workload.model, options: options, capacity: capacity, solveMode: mode)
        if everySubstep { solver.contactCadence = .everySubstep }
        try solver.uploadChecked(hostState, resetSolverHistory: true)
        return .metal(solver)
    }
    if latency { fail("latency: resident producer scenes only") }
    return .demo(try DemoSolver(model: workload.model, state: hostState, options: options, capacity: capacity,
                                backend: backend, contacts: workload.contacts))
}
var solver: Stepper
do { solver = try makeSolver() } catch { fail("solver: \(error)") }

func advance(_ steps: Int) throws -> Double {
    switch solver {
    case .resident(let r):
        try r.run(steps: steps, dt: workload.dt)
        return r.lastGPUTime
    case .metal(let m):
        try m.run(steps: steps, dt: workload.dt)
        return m.lastGPUTime
    case .demo(let d):
        try d.advance(substeps: steps, dt: workload.dt)
        return d.lastGPUTime ?? .nan
    }
}

func download() throws {
    switch solver {
    case .resident(let r): try r.download(into: &hostState)
    case .metal(let m): m.download(into: &hostState)
    case .demo(let d): d.download(into: &hostState)
    }
}

/// One frame as the viewer steps it; returns (wall seconds, GPU seconds).
func frame() throws -> (Double, Double) {
    let clock = ContinuousClock()
    for _ in 0..<8 {
        do {
            let start = clock.now
            var gpu = 0.0
            if perSubstep {
                for _ in 0..<workload.substeps {
                    gpu += try advance(1)
                    try download()
                }
            } else {
                gpu = try advance(workload.substeps)
                try download()
            }
            return (seconds(clock.now - start), gpu)
        } catch {
            guard let demanded = DemoSolver.rowOverflowDemand(error) else { throw error }
            capacity = DemoSetup.grown(capacity, demanded: demanded)
            solver = try makeSolver()
        }
    }
    throw DemoRunError.invalidConfiguration("row capacity kept overflowing")
}

if let capturePath {
    let manager = MTLCaptureManager.shared()
    guard manager.supportsDestination(.gpuTraceDocument) else {
        fail("--capture-gputrace: GPU trace documents are unavailable; run with METAL_CAPTURE_ENABLED=1")
    }
    let queue: MTLCommandQueue
    switch solver {
    case .resident(let r): queue = r.commandQueue
    case .metal(let m): queue = m.queue
    case .demo: fail("--capture-gputrace: not available on the host contact feed")
    }
    let url = URL(fileURLWithPath: capturePath)
    try? FileManager.default.removeItem(at: url)
    let scope = manager.makeCaptureScope(commandQueue: queue)
    scope.label = "\(workload.name) frame \(captureStep)"
    let descriptor = MTLCaptureDescriptor()
    descriptor.captureObject = scope
    descriptor.destination = .gpuTraceDocument
    descriptor.outputURL = url
    do {
        for _ in 0..<captureStep { _ = try frame() }
        SteelGPUDebugLabels.enabled = true
        try manager.startCapture(with: descriptor)
        scope.begin()
        let (wallSeconds, gpuSeconds) = try frame()
        scope.end()
        manager.stopCapture()
        SteelGPUDebugLabels.enabled = false
        print(String(format: "capture     frame %d of %@ -> %@ (wall %.3f ms, GPU %.3f ms under capture)",
                     captureStep, workload.name, capturePath, wallSeconds * 1e3, gpuSeconds * 1e3))
        var rows = 0, pairs = "n/a"
        switch solver {
        case .resident(let r):
            rows = r.lastRunRowDemand.max() ?? 0
            pairs = "\(r.lastRunContactPairDemand.max() ?? 0)"
        case .metal(let m):
            rows = m.rowCapacityUsage.map(\.demanded).max() ?? 0
        case .demo: break
        }
        print("step stats  substeps \(workload.substeps), iterations \(options.iterations)+\(options.velocityIterations), "
              + "bodies \(workload.model.bodyCount / workload.model.worldCount), dofs \(workload.model.dofCount / workload.model.worldCount), "
              + "rows used \(rows) of \(capacity.maxRowsPerWorld), contact pairs \(pairs)")
    } catch { fail("capture: \(error)") }
    exit(0)
}

var wall: [Double] = [], gpu: [Double] = []
do {
    for _ in 0..<warmup { _ = try frame() }
    for _ in 0..<repeats {
        if pipelined {
            guard case .resident(let r) = solver else { fail("--pipelined: resident path only") }
            let clock = ContinuousClock()
            let start = clock.now
            for _ in 0..<frames {
                try r.run(steps: workload.substeps, dt: workload.dt, waitUntilCompleted: false)
            }
            try r.synchronize()
            let perFrame = seconds(clock.now - start) / Double(frames)
            wall += Array(repeating: perFrame, count: frames)
            gpu += Array(repeating: .nan, count: frames)
            continue
        }
        for _ in 0..<frames {
            if idleMilliseconds > 0 { usleep(useconds_t(idleMilliseconds * 1000)) }
            let (w, g) = try frame()
            wall.append(w)
            gpu.append(g)
        }
    }
} catch {
    fail("step: \(error)")
}

/// FNV-1a over the bits of q and qd after the timed frames: equal hashes mean bitwise-equal
/// trajectories for runs with the same frame counts.
func stateHash() -> String {
    try? download()
    var hash: UInt64 = 0xcbf2_9ce4_8422_2325
    for value in hostState.q + hostState.qd {
        hash = (hash ^ UInt64(value.bitPattern)) &* 0x0000_0100_0000_01b3
    }
    return String(hash, radix: 16)
}
let finalHash = stateHash()
let substeps = Double(workload.substeps)
let path: String
switch solver {
case .resident: path = "resident producer"
case .metal: path = "built-in contacts"
case .demo: path = "host producer feed"
}
let wallFrame = median(wall) * 1e3, gpuFrame = median(gpu) * 1e3
if json {
    let record: [String: Any] = [
        "scene": workload.name, "backend": backend.description, "worlds": worlds,
        "cadence": perSubstep ? "substep" : "frame", "substeps": workload.substeps,
        "iterations": workload.iterations, "path": path, "frames": wall.count,
        "wall_ms_per_frame": wallFrame, "gpu_ms_per_frame": gpuFrame,
        "wall_ms_per_step": wallFrame / substeps, "gpu_ms_per_step": gpuFrame / substeps,
        "wall_ms_per_frame_p10": percentile(wall, 0.1) * 1e3, "wall_ms_per_frame_p90": percentile(wall, 0.9) * 1e3,
        "dofs_per_world": workload.model.dofCount / workload.model.worldCount,
        "bodies_per_world": workload.model.bodyCount / workload.model.worldCount,
        "rows_per_world": capacity.maxRowsPerWorld, "state_hash": finalHash,
    ]
    let data = try! JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
} else {
    print("scene       \(workload.name)  backend \(backend)  worlds \(worlds)  path \(path)")
    let cadence: String
    if case .resident(let r) = solver { cadence = "\(r.contactCadence)" }
    else if case .metal(let m) = solver { cadence = "\(m.contactCadence)" } else { cadence = "every substep (host feed)" }
    print("contacts    \(workload.contacts == nil ? "built-in narrow phase" : "SteelCollision producer") "
          + "(requested: \(contactSource.rawValue); the automatic rule takes the producer above 64 shaped bodies "
          + "or for geometry the built-in phase cannot hold), detection cadence \(cadence)")
    print("schedule    \(workload.substeps) substeps of \(workload.dt) s, iterations \(workload.iterations), "
          + "cadence \(perSubstep ? "one advance per substep" : "one advance per frame"), rows/world \(capacity.maxRowsPerWorld)")
    print(String(format: "frame       wall %.3f ms (p10 %.3f, p90 %.3f)  GPU %.3f ms   [%d frames]",
                 wallFrame, percentile(wall, 0.1) * 1e3, percentile(wall, 0.9) * 1e3, gpuFrame, wall.count))
    print(String(format: "step        wall %.3f ms  GPU %.3f ms", wallFrame / substeps, gpuFrame / substeps))
    print("state       hash \(finalHash) after \(warmup + repeats * frames) frames")
}

if profile {
    var frames: [[SteelDispatchTiming]] = []
    do {
        for _ in 0..<profileFrames {
            switch solver {
            case .resident(let r):
                r.profileDispatchesNextRun = true
                try r.run(steps: workload.substeps, dt: workload.dt)
                frames.append(r.lastDispatchProfile)
            case .metal(let m):
                m.profileDispatchesNextRun = true
                try m.run(steps: workload.substeps, dt: workload.dt)
                frames.append(m.lastDispatchProfile)
            case .demo:
                fail("--profile: not available on the host contact feed")
            }
        }
    } catch { fail("profile: \(error)") }
    // Per kernel: calls and summed time per frame, median over the profiled frames.
    var perFrame: [String: [Double]] = [:]
    var calls: [String: Int] = [:], shape: [String: String] = [:], order: [String: Int] = [:]
    for (f, timings) in frames.enumerated() {
        var sums: [String: Double] = [:]
        for (i, t) in timings.enumerated() {
            sums[t.kernel, default: 0] += t.seconds
            if f == 0 {
                calls[t.kernel, default: 0] += 1
                if order[t.kernel] == nil { order[t.kernel] = i }
                shape[t.kernel] = t.indirect ? "indirect x \(t.threadsPerThreadgroup)"
                    : "\(t.threadgroups ?? 0) x \(t.threadsPerThreadgroup)"
            }
        }
        for (k, v) in sums { perFrame[k, default: []].append(v) }
    }
    let medians = perFrame.mapValues { median($0) * 1e3 }
    let total = medians.values.reduce(0, +)
    let encoders = Set(frames.first?.map(\.encoder) ?? []).count
    print(String(format: "profile     %d dispatches per frame (%d labelled encoders), %.3f ms GPU summed over dispatches, median of %d instrumented frames",
                 frames.first?.count ?? 0, encoders, total, frames.count))
    print("  kernel                                   calls   ms/frame  share  groups x threads (first call)")
    for (kernel, ms) in medians.sorted(by: { $0.value > $1.value }) {
        print("  " + kernel.padding(toLength: 40, withPad: " ", startingAt: 0)
              + String(format: " %5d %10.3f %5.1f%%  ", calls[kernel] ?? 0, ms, 100 * ms / max(total, 1e-12)) + (shape[kernel] ?? ""))
    }
}

