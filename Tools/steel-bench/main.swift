// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Collision
import Foundation
import Metal
import simd
import Solver
import Scene
import Assets

let usage = """
    usage: steel-bench <Newton scene folder> [options]
           steel-bench --heterogeneous [procedural | <folder:count>...] [--worlds N] [--mode serial|colored]
           steel-bench --mode colored <scene folder>... [options]   (its options: run it without a folder)
      --mode <m>         serial (default) or colored. Use --mode colored --response immediate
                         for ordered colors on the same compiled scene. Colored propagation
                         has its own options (run with --mode colored alone to see them).
      --memory           list the largest GPU buffers by name
      --rows-per-world <n>, --contact-pairs-per-world <n>
                         the serial solver's capacities for a world (default: the scene
                         compiler's, 60 rows a body and as many pairs); overflow fails the run
      --touching-pairs-per-body <n>
                         the resident contact producer's room for pairs with contacts (default 12)
      --pairs-per-body <n>  the resident contact producer's capacity, in body pairs per body
      --task             scene folders: time the whole baked joint path from the start, once, and
                         check each world against the scene's `info` (the tracked body ends
                         at `placement_target` after rising 0.25 m)
      --dump-state <f>   write the final coordinates then velocities as float32 to <f>
      --reduction <all|support|spatial>  choose the witnesses used to build constraints
      --reduce-contacts  reduce contacts by body pair (SteelOptions.contactReduction, off by default)
      --rows             after the run, the first world's rows by type and their Jacobian nonzeros
      --placement x,y,z  the tracked body's target, for scenes whose `info` names none
      --response <r>     immediate or propagation. Serial defaults to immediate. Colored uses
                         the folder's colored response or propagation unless loops require immediate.
      --max-hull-vertices <n>  serial scene folder hull vertex budget (at least 8; default retains all vertices)
      --contacts <c>     scene folders: automatic (default, as the viewer), producer or builtin
      --no-sleep         turn free-body sleeping off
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
      --mass-matrix-interval <n>  refresh the serial mass matrix every n physics substeps
      --iterations <n>   override the position iterations of the scene
      --convergence-epsilon <x>
                         stop PGS sweeps early once max velocity delta <= x (default 0: off)
      --substeps <n>     override the substeps of a frame (the frame keeps its length)
      --contacts-every-substep   collide before every substep (the historical cadence) instead of
                         once per frame
      --json             one JSON line instead of text
    """

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

var arguments = Array(CommandLine.arguments.dropFirst())
// Resolve both selectors before choosing the benchmark driver, regardless
// of their position relative to the scene path. Keep each driver's defaults.
func takeSelector<T: RawRepresentable>(_ flag: String, as type: T.Type, choices: String) -> T?
where T.RawValue == String {
    guard let index = arguments.firstIndex(of: flag) else { return nil }
    guard index + 1 < arguments.count, let value = T(rawValue: arguments[index + 1]) else {
        fail("\(flag) expects \(choices)")
    }
    arguments.removeSubrange(index...index + 1)
    if arguments.contains(flag) { fail("\(flag) may only be supplied once") }
    return value
}
let mode = takeSelector("--mode", as: SteelSolveMode.self, choices: "serial or colored") ?? .serial
let requestedResponse = takeSelector("--response", as: SteelArticulatedContactResponse.self, choices: "immediate or propagation")
if let heteroIdx = arguments.firstIndex(of: "--heterogeneous") {
    arguments.remove(at: heteroIdx)
    let resolvedResp = requestedResponse ?? (mode == .colored ? .propagation : .immediate)
    runHeterogeneousBench(arguments, mode: mode, response: resolvedResp)
}
var prefetchedScene: SteelScene?
if mode == .colored, requestedResponse == nil, let path = arguments.first, !path.hasPrefix("-") {
    do { prefetchedScene = try SteelScene.load(from: URL(fileURLWithPath: path)) }
    catch { fail("load: \(error)") }
}
let response = requestedResponse ?? prefetchedScene?.coloredResponse ?? (mode == .colored ? .propagation : .immediate)
if mode == .colored && response == .propagation {
    runColoredBench(arguments, firstScene: prefetchedScene, responseOverride: requestedResponse)
}
guard let target = arguments.first, !target.hasPrefix("-") else { fail(usage) }
arguments.removeFirst()
var frames = 120, warmup = 30, repeats = 3, worlds = 1
var profileFrames = 0
var idleMilliseconds = 0, pipelined = false
var contactSource = SceneContactSource.automatic
var hullVertexBudget = SceneCompiler.defaultMaxHullVertices
var massMatrixInterval: Int?
var capturePath: String?, captureStep = 60, everySubstep = false, iterationOverride: Int?, substepOverride: Int?
var convergenceEpsilon: Float?
var sleepMotionThreshold: Float?
var sleepQuietTime: Float?
var perSubstep = false, profile = false, json = false, noSleep = false, reuseStationary = false
var runsTask = false
var pairsPerBody = RigidContactBinding.defaultMaxPairsPerBody, touchingPairsPerBody = 12
var rowsPerWorld: Int?, contactPairsPerWorld: Int?
var showsMemory = false
var showsRows = false
func reductionPolicy(_ name: String) -> SteelContactReductionPolicy {
    switch name {
    case "all": return .allWitnesses
    case "support": return .supportPolygon
    case "spatial": return .spatialExtremes
    default: fail("--reduction expects all, support or spatial")
    }
}
var reduction: SteelContactReductionPolicy?
/// Where to write the final coordinates and velocities (float32, q then qd).
var dumpPath: String?
/// Where the tracked body should end, for scenes that name a tracked body and no placement target.
var placement: SIMD3<Float>?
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
    case "--no-sleep": noSleep = true
    case "--reuse-stationary-contacts": reuseStationary = true
    case "--sleep-motion-threshold":
        guard let m = Float(value()), m.isFinite, m >= 0 else { fail("--sleep-motion-threshold needs a nonnegative number") }
        sleepMotionThreshold = m
    case "--sleep-quiet-time":
        guard let t = Float(value()), t.isFinite, t >= 0 else { fail("--sleep-quiet-time needs a nonnegative number") }
        sleepQuietTime = t
    case "--task": runsTask = true
    case "--pairs-per-body": pairsPerBody = max(1, int())
    case "--touching-pairs-per-body": touchingPairsPerBody = max(1, int())
    case "--memory": showsMemory = true
    case "--rows": showsRows = true
    case "--reduce-contacts": reduction = .supportPolygon
    case "--reduction": reduction = reductionPolicy(value())
    case "--dump-state": dumpPath = value()
    case "--placement":
        let parts = value().split(separator: ",").compactMap { Float($0) }
        guard parts.count == 3 else { fail("--placement: x,y,z") }
        placement = SIMD3(parts[0], parts[1], parts[2])
    case "--rows-per-world": rowsPerWorld = max(1, int())
    case "--contact-pairs-per-world": contactPairsPerWorld = max(1, int())
    case "--max-hull-vertices":
        let count = int()
        guard (8...SceneCompiler.defaultMaxHullVertices).contains(count) else {
            fail("--max-hull-vertices must be in 8...\(SceneCompiler.defaultMaxHullVertices)")
        }
        hullVertexBudget = count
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
    case "--mass-matrix-interval":
        let interval = int()
        guard interval >= 1 else { fail("--mass-matrix-interval must be positive") }
        massMatrixInterval = interval
    case "--iterations": iterationOverride = max(1, int())
    case "--convergence-epsilon":
        guard let eps = Float(value()), eps.isFinite, eps >= 0 else {
            fail("--convergence-epsilon needs a nonnegative number")
        }
        convergenceEpsilon = eps
    case "--substeps": substepOverride = max(1, int())
    case "--contacts-every-substep": everySubstep = true
    case "--idle": idleMilliseconds = int()
    case "--pipelined": pipelined = true
    case "--cadence":
        switch value() {
        case "frame": perSubstep = false
        case "substep": perSubstep = true
        default: fail("--cadence: frame or substep")
        }
    case "--profile":
        profileFrames = max(1, int())
        profile = true
    case "--json": json = true
    default: fail("unknown option \(flag)\n\(usage)")
    }
}

/// What the bench steps: the solver inputs of a compiled scene folder.
struct Workload {
    var name: String
    var model: SteelModel
    var state: SteelState
    var options: SteelOptions
    var capacity: SteelCapacity
    var contacts: RigidContactBinding?
    var substeps: Int
    var dt: Float
    /// Runs once a frame: a scene folder's baked joint targets.
    var controller: Controller?
    var pathFrames = 0
    /// The scene's task: the index in a world's coordinates of the tracked body's position, and
    /// where the body is to end.
    var task: (coordinate: Int, target: SIMD3<Float>)?
}

/// Refuses a scene whose `drive_cycle` the bench would ignore. The viewer samples a drive_cycle
/// every substep; no mode of this bench does, so each would time a different motion.
func refuseDriveCycle(_ scene: SteelScene) throws {
    guard scene.document.control?["type"]?.stringValue == "drive_cycle" else { return }
    throw ControlError.invalid(
        controller: "drive_cycle",
        "steel-bench does not run this control (the viewer samples it every substep), so it would time "
            + "a different motion; remove `control` from scene.json to time the scene undriven")
}

func load() throws -> Workload {
    let url = URL(fileURLWithPath: target)
    // The viewer's Newton folder path (NewtonSceneFolderLoader + SimulationContent.description).
    let scene = try prefetchedScene ?? SteelScene.load(from: url)
    try refuseDriveCycle(scene)
    let converted = try NewtonSceneConversion.description(of: scene, lenient: true, acceptsColoredSolveMode: true)
    var description = converted.description
    description.solver.solveMode = mode
    description.solver.articulatedContactResponse = response
    for issue in converted.issues { FileHandle.standardError.write(Data("note: \(issue)\n".utf8)) }
    let replicated = worlds > 1 ? try description.replicated(worlds: worlds) : description
    let compiled = try SceneCompiler.compile(
        replicated, options: SceneCompileOptions(lenient: true, contacts: contactSource, maxHullVertices: hullVertexBudget))
    var workload = Workload(
        name: url.lastPathComponent, model: compiled.model, state: compiled.initialState,
        options: compiled.options, capacity: compiled.capacity,
        contacts: compiled.contacts,
        substeps: compiled.substeps, dt: Float(compiled.dt))
    if let jr = try JumpRopePolicyController.load(scene, compiled: compiled) {
        workload.controller = jr
    } else if !scene.targets.isEmpty {
        workload.controller = try BakedTargetPlayback(scene: scene, compiled: compiled)
        workload.pathFrames = scene.targets.frames
    }
    if case .number(let body)? = scene.document.info?["tracked_body"],
        let joint = scene.joints.child.firstIndex(of: Int(body))
    {
        var target = placement
        if target == nil, case .array(let values)? = scene.document.info?["placement_target"], values.count == 3 {
            let numbers = values.map { value -> Float in
                if case .number(let number) = value { return Float(number) }
                return .nan
            }
            target = SIMD3(numbers[0], numbers[1], numbers[2])
        }
        if let target {
            workload.task = (compiled.steelCoordOfSceneCoord[scene.joints.qStart[joint]], target)
        }
    }
    for issue in compiled.issues { FileHandle.standardError.write(Data("note: \(issue)\n".utf8)) }
    return workload
}

func median(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return .nan }
    let sorted = values.sorted()
    return sorted.count % 2 == 1
        ? sorted[sorted.count / 2] : 0.5 * (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2])
}

func percentile(_ values: [Double], _ p: Double) -> Double {
    guard !values.isEmpty else { return .nan }
    let sorted = values.sorted()
    return sorted[min(sorted.count - 1, Int((Double(sorted.count - 1) * p).rounded()))]
}

func seconds(_ d: Duration) -> Double {
    Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
}

var workload: Workload
do { workload = try load() } catch { fail("load: \(error)") }
if let substepOverride {
    // The same frame in other substeps.
    workload.dt *= Float(workload.substeps) / Float(substepOverride)
    workload.substeps = substepOverride
}

var capacity = workload.capacity
if rowsPerWorld != nil || contactPairsPerWorld != nil {
    capacity = SteelCapacity(
        maxRowsPerWorld: rowsPerWorld ?? capacity.maxRowsPerWorld,
        maxContactPairsPerWorld: contactPairsPerWorld ?? capacity.maxContactPairsPerWorld)
}
// The most rows and contact pairs any world asked for in a timed frame.
var peakRows = 0, peakContactPairs = 0
var hostState = workload.state
var options = workload.options
if let massMatrixInterval { options.massMatrixInterval = massMatrixInterval }
if noSleep { options.sleepEnabled = false }
if let sleepMotionThreshold {
    options.sleepEnabled = true
    options.sleepMotionThreshold = sleepMotionThreshold
}
if let sleepQuietTime { options.sleepQuietTime = sleepQuietTime }
if let iterationOverride { options.iterations = iterationOverride }
if let convergenceEpsilon { options.convergenceEpsilon = convergenceEpsilon }
if let reduction { options.contactReductionPolicy = reduction }
let reportedIterations = "\(options.iterations)+\(options.velocityIterations)"

enum Stepper {
    case resident(SteelResidentSolver)
    case metal(SteelMetalSolver)

    var worldLayout: String {
        switch self {
        case .resident(let r): return r.worldLayout
        case .metal(let m): return m.worldLayout
        }
    }
}

func makeSolver() throws -> Stepper {
    let configuration = SteelSolverConfiguration(solveMode: mode, articulatedContactResponse: response)
    if let contacts = workload.contacts {
        let producer = try contacts.makeGPUProducer(
            maxPairsPerBody: pairsPerBody, maxContactPairsPerBody: touchingPairsPerBody,
            reuseStationaryContacts: reuseStationary)
        if let count = producer.precomputedPairCount {
            print("broad phase precomputed \(count) topology-allowed collider pairs")
        }
        let resident = try SteelResidentSolver(
            model: workload.model, initialState: hostState, producer: producer,
            bodyTargets: contacts.bodyTargets, worldOrigins: contacts.worldOrigins, options: options,
            capacity: capacity, configuration: configuration)
        if everySubstep { resident.contactCadence = .everySubstep }
        return .resident(resident)
    }
    let solver = try SteelMetalSolver(
        model: workload.model, options: options, configuration: configuration, capacity: capacity)
    if everySubstep { solver.contactCadence = .everySubstep }
    try solver.uploadChecked(hostState, resetSolverHistory: true)
    return .metal(solver)
}
let solver: Stepper
do { solver = try autoreleasepool { try makeSolver() } } catch { fail("solver: \(error)") }

func advance(_ steps: Int) throws -> Double {
    switch solver {
    case .resident(let r):
        try r.run(steps: steps, dt: workload.dt)
        return r.lastGPUTime
    case .metal(let m):
        try m.run(steps: steps, dt: workload.dt)
        return m.lastGPUTime
    }
}

func download() throws {
    switch solver {
    case .resident(let r): try r.download(into: &hostState)
    case .metal(let m): m.download(into: &hostState)
    }
}

/// One frame as the viewer steps it; returns (wall seconds, GPU seconds).
var framesRun = 0
let controlLayout = ControlLayout(model: workload.model)
do { try workload.controller?.prepare(for: controlLayout) } catch { fail("controller: \(error)") }
func frame() throws -> (Double, Double) {
    let clock = ContinuousClock()
    let start = clock.now
    var gpu = 0.0
    if let controller = workload.controller {
        let period = Double(workload.dt) * Double(workload.substeps)
        controller.control(
            ControlTime(time: Double(framesRun) * period, step: framesRun, period: period), state: &hostState,
            layout: controlLayout)
        switch solver {
        case .resident(let r): try r.uploadControls(hostState)
        case .metal(let m): m.uploadControls(hostState)
        }
    }
    if perSubstep {
        for _ in 0..<workload.substeps {
            gpu += try autoreleasepool { try advance(1) }
            try download()
        }
    } else {
        gpu = try autoreleasepool { try advance(workload.substeps) }
        try download()
    }
    framesRun += 1
    return (seconds(clock.now - start), gpu)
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
        print(
            String(
                format: "capture     frame %d of %@ -> %@ (wall %.3f ms, GPU %.3f ms under capture)",
                captureStep, workload.name, capturePath, wallSeconds * 1e3, gpuSeconds * 1e3))
        var rows = 0, pairs = "n/a"
        switch solver {
        case .resident(let r):
            rows = r.lastRunRowDemand.max() ?? 0
            pairs = "\(r.lastRunContactPairDemand.max() ?? 0)"
        case .metal(let m):
            rows = m.rowCapacityUsage.map(\.demanded).max() ?? 0
        }
        print(
            "step stats  substeps \(workload.substeps), iterations \(options.iterations)+\(options.velocityIterations), "
                + "bodies \(workload.model.bodyCount / workload.model.worldCount), dofs \(workload.model.dofCount / workload.model.worldCount), "
                + "rows used \(rows) of \(capacity.maxRowsPerWorld), contact pairs \(pairs)")
    } catch { fail("capture: \(error)") }
    exit(0)
}

if runsTask {
    guard workload.pathFrames > 0 else { fail("--task: \(workload.name) has no baked joint path") }
    (warmup, repeats, frames) = (0, 1, workload.pathFrames)
}
// The tracked body's greatest height and last position in every world.
let coordinatesPerWorld = workload.state.q.count / workload.model.worldCount
var trackedStart: [Float] = [], trackedPeak: [Float] = []
func trackedPosition(_ world: Int) -> SIMD3<Float> {
    let at = world * coordinatesPerWorld + workload.task!.coordinate
    return SIMD3(hostState.q[at], hostState.q[at + 1], hostState.q[at + 2])
}
if workload.task != nil {
    trackedStart = (0..<workload.model.worldCount).map { trackedPosition($0).z }
    trackedPeak = trackedStart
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
            try download()
            let perFrame = seconds(clock.now - start) / Double(frames)
            peakRows = max(peakRows, r.lastRunRowDemand.max() ?? 0)
            peakContactPairs = max(peakContactPairs, r.lastRunContactPairDemand.max() ?? 0)
            wall += Array(repeating: perFrame, count: frames)
            gpu += Array(repeating: .nan, count: frames)
            continue
        }
        for _ in 0..<frames {
            if idleMilliseconds > 0 { usleep(useconds_t(idleMilliseconds * 1000)) }
            let (w, g) = try frame()
            wall.append(w)
            gpu.append(g)
            for world in trackedPeak.indices { trackedPeak[world] = max(trackedPeak[world], trackedPosition(world).z) }
            if case .resident(let r) = solver {
                peakRows = max(peakRows, r.lastRunRowDemand.max() ?? 0)
                peakContactPairs = max(peakContactPairs, r.lastRunContactPairDemand.max() ?? 0)
            }
        }
    }
} catch {
    fail("step: frame \(framesRun): \(error)")
}

/// FNV-1a over the bits of q and qd after the timed frames: equal hashes mean bitwise-equal
/// final states (subject to hash collisions).
func stateHash() -> String {
    try? download()
    var hash: UInt64 = 0xcbf2_9ce4_8422_2325
    for value in hostState.q + hostState.qd {
        hash = (hash ^ UInt64(value.bitPattern)) &* 0x0000_0100_0000_01b3
    }
    return String(hash, radix: 16)
}
let finalHash = stateHash()
// The scene's task, world by world: the tracked body within 35 mm of its place after rising 0.25 m
// (Newton's check of the placement; `--task` runs the whole path this is meant for).
var taskPassed = 0, taskLifted = 0, taskWorstError: Float = 0, taskLeastRise = Float.infinity
var taskErrors: [Float] = []
if let task = workload.task {
    for world in trackedPeak.indices {
        let error = simd_length(trackedPosition(world) - task.target), rise = trackedPeak[world] - trackedStart[world]
        taskWorstError = max(taskWorstError, error.isFinite ? error : .infinity)
        taskLeastRise = min(taskLeastRise, rise)
        if error < 0.035 && rise > 0.25 { taskPassed += 1 }
        if rise > 0.25 { taskLifted += 1 }
        taskErrors.append(error)
    }
}
let substeps = Double(workload.substeps)
let path: String
switch solver {
case .resident: path = "resident producer"
case .metal: path = "built-in contacts"
}
let wallFrame = median(wall) * 1e3, gpuFrame = median(gpu) * 1e3
if json {
    var record: [String: Any] = [
        "scene": workload.name, "mode": mode.rawValue, "response": "\(response)", "backend": "metal",
        "worlds": worlds, "layout": solver.worldLayout, "nesterov": options.nesterovMomentum,
        "cadence": perSubstep ? "substep" : "frame", "substeps": workload.substeps,
        "massMatrixInterval": options.massMatrixInterval, "iterations": reportedIterations, "path": path, "frames": wall.count,
        "wall_ms_per_frame": wallFrame, "gpu_ms_per_frame": gpuFrame,
        "wall_ms_per_step": wallFrame / substeps, "gpu_ms_per_step": gpuFrame / substeps,
        "wall_ms_per_frame_p10": percentile(wall, 0.1) * 1e3, "wall_ms_per_frame_p90": percentile(wall, 0.9) * 1e3,
        "dofs_per_world": workload.model.dofCount / workload.model.worldCount,
        "bodies_per_world": workload.model.bodyCount / workload.model.worldCount,
        "rows_per_world": capacity.maxRowsPerWorld, "state_hash": finalHash,
        "plays_joint_path": workload.controller != nil, "sleeping": options.sleepEnabled,
    ]
    if workload.task != nil {
        record["task_worlds_passed"] = taskPassed
        record["task_worlds_lifted"] = taskLifted
        // Infinite when a world's state is not finite: JSON has no such number.
        record["task_worst_error_m"] = taskWorstError.isFinite ? Double(taskWorstError) : -1
        record["task_least_rise_m"] = taskLeastRise.isFinite ? Double(taskLeastRise) : -1
    }
    let data = try! JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
} else {
    print(
        "scene       \(workload.name)  mode \(mode.rawValue) (\(response))  backend metal  worlds \(worlds)  path \(path)"
    )
    let cadence: String
    switch solver {
    case .resident(let r):
        cadence = options.sleepEnabled || !workload.model.kinematicRotations.isEmpty
            ? "every substep" : "\(r.contactCadence)"
    case .metal(let m):
        cadence = options.sleepEnabled ? "every substep" : "\(m.contactCadence)"
    }
    print(
        "contacts    \(workload.contacts == nil ? "built-in narrow phase" : "SteelCollision producer") "
            + "(requested: \(contactSource.rawValue); the automatic rule takes the producer above 64 shaped bodies "
            + "or for geometry the built-in phase cannot hold), detection cadence \(cadence)")
    print(
        "schedule    \(workload.substeps) substeps of \(workload.dt) s, iterations \(reportedIterations), mass matrix every \(options.massMatrixInterval) substep(s), "
            + "cadence \(perSubstep ? "one advance per substep" : "one advance per frame"), rows/world \(capacity.maxRowsPerWorld)"
    )
    print(
        String(
            format: "frame       wall %.3f ms (p10 %.3f, p90 %.3f)  GPU %.3f ms   [%d frames]",
            wallFrame, percentile(wall, 0.1) * 1e3, percentile(wall, 0.9) * 1e3, gpuFrame, wall.count))
    print(String(format: "step        wall %.3f ms  GPU %.3f ms", wallFrame / substeps, gpuFrame / substeps))
    // Throughput over every timed frame (a task path's frames differ: the median is not its rate).
    let meanWall = wall.reduce(0, +) / Double(max(wall.count, 1))
    print(
        String(
            format: "throughput  mean frame %.3f ms: %.0f world-frames/s, %.0f world-substeps/s",
            meanWall * 1e3, Double(worlds) / meanWall, Double(worlds * workload.substeps) / meanWall))
    if let device = MTLCreateSystemDefaultDevice() {
        let megabytes = Double(device.currentAllocatedSize) / 1_048_576
        print(
            String(
                format:
                    "memory      %.0f MB allocated on the GPU, %.2f MB a world (the device recommends at most %.0f MB)",
                megabytes, megabytes / Double(worlds), Double(device.recommendedMaxWorkingSetSize) / 1_048_576))
        if showsMemory {
            for entry in BufferLedger.entries.prefix(24) {
                print(
                    String(
                        format: "            %8.1f MB  %7.3f MB a world  %@", Double(entry.bytes) / 1_048_576,
                        Double(entry.bytes) / 1_048_576 / Double(worlds), entry.name))
            }
        }
        print("layout      \(solver.worldLayout)")
        print(
            "capacity    a world holds \(capacity.maxRowsPerWorld) rows and \(capacity.maxContactPairsPerWorld) contact pairs; "
                + "the most any world asked for was \(peakRows) rows and \(peakContactPairs) pairs")
    }
    if showsRows {
        let snapshot: SteelDebugSnapshot?
        switch solver {
        case .resident(let r): snapshot = r.debugSnapshot()
        case .metal(let m): snapshot = m.debugSnapshot()
        }
        if let snapshot {
            let names = [0: "contact", 2: "friction", 3: "joint limit", 4: "velocity limit", 5: "bilateral",
                         8: "drive", 9: "rotor", 10: "joint friction",
                         11: "rolling", 12: "spin"]
            var byType: [Int32: (rows: Int, nonzeros: Int, width: Int)] = [:]
            for row in 0..<snapshot.rowCount {
                let entries = snapshot.jacobian[(row * snapshot.dofCount)..<((row + 1) * snapshot.dofCount)]
                let nonzeros = entries.filter { $0 != 0 }.count
                let width = Int(snapshot.rowBlockWidths[row].x + snapshot.rowBlockWidths[row].y)
                let t = snapshot.rowTypes[row]
                let old = byType[t] ?? (0, 0, 0)
                byType[t] = (old.rows + 1, old.nonzeros + nonzeros, old.width + width)
            }
            print("rows        world 0: \(snapshot.rowCount) rows over \(snapshot.dofCount) dofs")
            for (t, v) in byType.sorted(by: { $0.key < $1.key }) {
                print(String(format: "            %-15@ %4d rows, %5.1f nonzeros and %5.1f stored a row",
                             names[Int(t)] ?? "type \(t)", v.rows, Double(v.nonzeros) / Double(v.rows),
                             Double(v.width) / Double(v.rows)))
            }
        }
    }
    if let dumpPath {
        let values = hostState.q + hostState.qd
        let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
        do { try data.write(to: URL(fileURLWithPath: dumpPath)) } catch { fail("--dump-state: \(error)") }
    }
    if ProcessInfo.processInfo.environment["STEEL_COUNT_RESIDENT"] == "1" {
        switch solver {
        case .resident(let r): print("resident    the row solve had at most \(r.residentSolveGroupPeak) SIMD groups executing at once")
        case .metal(let m): print("resident    the row solve had at most \(m.residentSolveGroupPeak) SIMD groups executing at once")
        }
    }
    let fastest = hostState.qd.map { $0.magnitude }.max() ?? 0
    // Worlds are copies of one scene: how far the others' coordinates are from the first world's.
    var apart: Float = 0
    for world in 1..<max(worlds, 1) {
        for k in 0..<coordinatesPerWorld {
            apart = max(apart, (hostState.q[world * coordinatesPerWorld + k] - hostState.q[k]).magnitude)
        }
    }
    print(
        "state       hash \(finalHash) after \(warmup + repeats * frames) frames, "
            + (hostState.q.allSatisfy(\.isFinite) ? "finite" : "NOT FINITE") + ", fastest dof \(fastest)"
            + (worlds > 1 ? ", worlds differ from the first by at most \(apart)" : ""))
    if workload.task != nil {
        print(
            String(
                format:
                    "task        %d of %d worlds lifted the tracked body 0.25 m, %d placed it (worst error %.3f m, least rise %.3f m)",
                taskLifted, worlds, taskPassed, taskWorstError, taskLeastRise))
        if taskPassed < worlds {
            print(
                "            error by world [m]: "
                    + taskErrors.map { String(format: "%.3f", $0) }.joined(separator: " "))
            let places = (0..<min(worlds, 8)).map { world -> String in
                let p = trackedPosition(world)
                return String(format: "(%.3f %.3f %.3f)", p.x, p.y, p.z)
            }
            print("            ends at: " + places.joined(separator: " "))
        }
    }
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
                shape[t.kernel] =
                    t.indirect
                    ? "indirect x \(t.threadsPerThreadgroup)"
                    : "\(t.threadgroups ?? 0) x \(t.threadsPerThreadgroup)"
            }
        }
        for (k, v) in sums { perFrame[k, default: []].append(v) }
    }
    let medians = perFrame.mapValues { median($0) * 1e3 }
    let total = medians.values.reduce(0, +)
    let encoders = Set(frames.first?.map(\.encoder) ?? []).count
    print(
        String(
            format:
                "profile     %d dispatches per frame (%d labelled encoders), %.3f ms GPU summed over dispatches, median of %d instrumented frames",
            frames.first?.count ?? 0, encoders, total, frames.count))
    print("  kernel                                   calls   ms/frame  share  groups x threads (first call)")
    for (kernel, ms) in medians.sorted(by: { $0.value > $1.value }) {
        print(
            "  " + kernel.padding(toLength: 40, withPad: " ", startingAt: 0)
                + String(format: " %5d %10.3f %5.1f%%  ", calls[kernel] ?? 0, ms, 100 * ms / max(total, 1e-12))
                + (shape[kernel] ?? ""))
    }
}
