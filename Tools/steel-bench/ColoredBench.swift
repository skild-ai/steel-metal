// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Solver
import Assets
import simd

// steel-bench --mode colored: scene folders on the colored step, with the simulation's GPU time
// per frame (median, 99th percentile, worst, frames over 5 ms). See Documentation/Performance.md.

let coloredUsage = """
    usage: steel-bench --mode colored <scene folder>... [options]
      --reduction <all|support|spatial>  choose the witnesses used to build constraints
      --frames <n>            timed frames (default 240)
      --profile-parts <n>     n more frames timed dispatch by dispatch inside the stages a large
                              scene sequences (prepare, solve, the reduction, the coloring)
      --task                  time the whole baked joint path from the start and check each copy
                              against the scene's `info` (the tracked body ends at
                              `placement_target` after rising 0.25 m)
      --instances <n>         n separate solvers of the scene, each its own command queue, a frame of
                              every one submitted before any is waited for: what the GPU gives
                              worlds that share nothing
      --worlds <n>            replicas, automatically batched when their layout permits
      --spacing <m>           metres between the copies (default: the scene's extent plus 2)
      --warmup <n>            untimed frames first (default 120)
      --pace <hz>             submit one frame per display interval, as a viewer does, instead of
                              back to back
      --no-keep-warm          let the GPU clock down between paced frames, to measure what that costs
      --contacts-every-substep
                              rebuild collision candidates at every substep
      --collision-interval <n>
                              detect contacts every n substeps (N_col; default: once per frame)
      --mass-interval <n>     refresh articulation mass matrix every n substeps (N_mass; default: 1)
      --prepare-interval <n>  freeze prepare across n micro-steps with linear gap advance (N_prep; default: 1)
      --detection-slack <x>   detect contacts again within a frame when a body strays x bounding
                              radii from its assumed path (default: once per frame only)
      --convergence-epsilon <x>
                              stop PGS sweeps early once max velocity delta <= x (default 0: off)
      --profile <n>           then step n more frames one dispatch at a time and print each stage's
                              share
      --poses <file>          write the final body poses (8 floats per body) of the last scene
      --track <body> <file>   write that body's pose after every frame of the last scene
    """

func runColoredBench(
    _ commandLine: [String], firstScene: SteelScene?, responseOverride: SteelArticulatedContactResponse?
) -> Never {
    func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data("steel-bench: \(message)\n".utf8))
        exit(2)
    }
    var arguments = commandLine
    var folders: [String] = [], frames = 240, warmup = 120
    var pace: Double?, posesPath: String?, keepWarm = true, profiled = 0, profiledParts = 0
    var reduction: SteelContactReductionPolicy?
    var detectionSlack: Float?
    var convergenceEpsilon: Float?
    var sleepMotionThreshold: Double?
    var sleepQuietTime: Double?
    var forceSleep = false
    var detectsContactsEverySubstep = false
    var collisionInterval: Int?
    var massInterval: Int?
    var prepareInterval: Int?
    var worlds = 1, spacing: Double?, runsTask = false, instances = 0
    var tracked: (body: Int, path: String)?
    while !arguments.isEmpty {
        let argument = arguments.removeFirst()
        func value() -> String {
            guard !arguments.isEmpty else { fail("\(argument) needs a value") }
            return arguments.removeFirst()
        }
        switch argument {
        case "--frames":
            guard let count = Int(value()), count > 0 else { fail("--frames must be positive") }
            frames = count
        case "--reduce-contacts": reduction = .supportPolygon
        case "--reduction": reduction = reductionPolicy(value())
        case "--task": runsTask = true
        case "--instances":
            guard let count = Int(value()), count >= 1 else { fail("--instances needs a whole number from 1") }
            instances = count
        case "--worlds":
            guard let count = Int(value()), count >= 1 else { fail("--worlds needs a whole number from 1") }
            worlds = count
        case "--spacing":
            guard let metres = Double(value()), metres.isFinite, metres > 0 else { fail("--spacing needs metres") }
            spacing = metres
        case "--warmup":
            guard let count = Int(value()), count >= 0 else { fail("--warmup must be nonnegative") }
            warmup = count
        case "--pace":
            guard let rate = Double(value()), rate.isFinite, rate > 0 else { fail("--pace needs a rate in hertz") }
            pace = rate
        case "--poses": posesPath = value()
        case "--track":
            guard let body = Int(value()) else { fail("--track needs a body index and a file") }
            tracked = (body, value())
        case "--no-keep-warm": keepWarm = false
        case "--contacts-every-substep": detectsContactsEverySubstep = true
        case "--collision-interval":
            guard let n = Int(value()), n >= 1 else { fail("--collision-interval must be >= 1") }
            collisionInterval = n
        case "--mass-interval":
            guard let n = Int(value()), n >= 1 else { fail("--mass-interval must be >= 1") }
            massInterval = n
        case "--prepare-interval":
            guard let n = Int(value()), n >= 1 else { fail("--prepare-interval must be >= 1") }
            prepareInterval = n
        case "--detection-slack":
            guard let slack = Float(value()), slack.isFinite, slack > 0 else { fail("--detection-slack needs a positive number") }
            detectionSlack = slack
        case "--convergence-epsilon":
            guard let eps = Float(value()), eps.isFinite, eps >= 0 else { fail("--convergence-epsilon needs a nonnegative number") }
            convergenceEpsilon = eps
        case "--sleep":
            forceSleep = true
        case "--sleep-motion-threshold":
            guard let m = Double(value()), m.isFinite, m >= 0 else { fail("--sleep-motion-threshold needs a nonnegative number") }
            sleepMotionThreshold = m
        case "--sleep-quiet-time":
            guard let t = Double(value()), t.isFinite, t >= 0 else { fail("--sleep-quiet-time needs a nonnegative number") }
            sleepQuietTime = t
        case "--profile-parts":
            guard let count = Int(value()), count > 0 else { fail("--profile-parts must be positive") }
            profiledParts = count
        case "--profile":
            guard let count = Int(value()), count > 0 else { fail("--profile must be positive") }
            profiled = count
        default:
            if argument.hasPrefix("--") { fail("unknown option \(argument)") }
            folders.append(argument)
        }
    }
    guard !folders.isEmpty else { fail(coloredUsage) }
    if instances > 0 && (runsTask || posesPath != nil || tracked != nil || pace != nil || profiled > 0 || profiledParts > 0) {
        fail("--instances measures back-to-back throughput and does not support task, export, pacing or profiling options")
    }
    guard let device = MTLCreateSystemDefaultDevice() else { fail("no Metal device") }

    let detectionCadence = detectsContactsEverySubstep ? "every substep"
        : detectionSlack.map { "once per frame and on a stray of \($0) radii" } ?? "once per frame"
    print(
        "colored step on \(device.name), \(pace.map { "paced at \($0) Hz" } ?? "back to back"), keep-warm \(keepWarm && instances == 0 ? "on" : "off"), contacts \(detectionCadence); sim GPU time per frame over \(frames) frames after \(warmup): median, 99th percentile, worst, frames over 5 ms"
    )
    func reportMemory() {
        print(String(format: "allocated_mib=%.3f recommended_working_set_mib=%.3f",
                     Double(device.currentAllocatedSize) / 1048576,
                     Double(device.recommendedMaxWorkingSetSize) / 1048576))
    }
    for (index, folder) in folders.enumerated() {
        do {
            let source = try (index == 0 ? firstScene : nil) ?? SteelScene.load(from: URL(fileURLWithPath: folder))
            try refuseDriveCycle(source)
            var input = try ColoredSceneInput(newtonScene: source, responseOverride: responseOverride)
            for issue in input.issues { FileHandle.standardError.write(Data("note: \(issue)\n".utf8)) }
            if let reduction { input.options.contactReductionPolicy = reduction }
            if let convergenceEpsilon { input.options.convergenceEpsilon = Double(convergenceEpsilon) }
            if let massInterval { input.options.massMatrixInterval = massInterval }
            if let prepareInterval { input.options.prepareInterval = prepareInterval }
            if forceSleep { input.options.sleeping = true }
            if let sleepMotionThreshold {
                input.options.sleeping = true
                input.options.sleepMotionThreshold = sleepMotionThreshold
            }
            if let sleepQuietTime { input.options.sleepQuietTime = sleepQuietTime }
            let (scene, batch) = try ColoredScenePacker.packReplicas(
                input, worlds: worlds, spacing: spacing,
                sharedLayout: instances > 0)
            let independent = batch > 1
            print("colored layout: \(batch) independent buffer plane(s)")
            if instances > 0 {
                // Independent worlds: every solver's frame is committed, then all are waited for.
                let solvers = try (0..<instances).map { _ in
                    let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false)
                    solver.detectionSlack = detectionSlack
                    solver.detectsContactsEverySubstep = detectsContactsEverySubstep
                    solver.collisionInterval = collisionInterval
                    if let prepareInterval { solver.prepareInterval = prepareInterval }
                    return solver
                }
                reportMemory()
                let clock = ContinuousClock()
                var wall = 0.0
                for index in 0..<(warmup + frames) {
                    let start = clock.now
                    let pending = try solvers.map { try $0.step() }
                    for commands in pending {
                        commands.waitUntilCompleted()
                        if let error = commands.error { throw error }
                    }
                    if index >= warmup {
                        let elapsed = (clock.now - start).components
                        wall += Double(elapsed.seconds) + Double(elapsed.attoseconds) * 1e-18
                    }
                }
                for solver in solvers {
                    try solver.checkCapacity()
                    guard solver.bodyPoses(world: 0).allSatisfy(\.isFinite) else { fail("\(scene.name) has nonfinite final poses") }
                }
                print(String(format: "wall_mean_ms=%.6f", wall * 1000 / Double(frames)))
                let steps = Double(instances) * Double(worlds) * Double(frames) * Double(scene.substeps) / wall
                print(
                    String(
                        format: "%@ x%d solvers  %.2f ms a frame of all, %.0f world-steps a second (%d bodies each)",
                        scene.name, instances, wall * 1000 / Double(frames), steps, scene.bodyCount))
                continue
            }
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: keepWarm, batchWorlds: batch)
            reportMemory()
            solver.detectionSlack = detectionSlack
            solver.detectsContactsEverySubstep = detectsContactsEverySubstep
            solver.collisionInterval = collisionInterval
            if let prepareInterval { solver.prepareInterval = prepareInterval }
            var times: [Double] = [], track = Data()
            // The scene's task: where the tracked body of each copy starts, how high it gets.
            let document = source.document
            var task: (body: Int, target: SIMD3<Float>)?
            if case .number(let body)? = document.info?["tracked_body"],
                case .array(let target)? = document.info?["placement_target"], target.count == 3
            {
                let numbers = target.map { value -> Float in
                    if case .number(let number) = value { return Float(number) }
                    return .nan
                }
                if let index = Int(exactly: body), (0..<(independent ? scene.bodyCount : scene.bodyCount / worlds)).contains(index), numbers.allSatisfy(\.isFinite) {
                    task = (index, SIMD3(numbers[0], numbers[1], numbers[2]))
                }
            }
            var frames = frames, warmup = warmup
            if runsTask {
                guard task != nil, document.targetFrames > 0 else {
                    fail("--task: \(scene.name) has no baked joint path or no tracked body")
                }
                (warmup, frames) = (0, document.targetFrames)
            }
            let copyBodies = scene.bodyCount / worlds
            func trackedPositions() -> [SIMD3<Float>] {
                guard let task else { return [] }
                return (0..<worlds).map { world in
                    solver.bodyFrame(independent ? task.body : world * copyBodies + task.body,
                                     world: independent ? world : 0).position
                }
            }
            let trackedStart = trackedPositions()
            var trackedPeak = trackedStart.map(\.z)
            var wall = 0.0
            let clock = ContinuousClock()
            let bodyCount = scene.bodyCount * batch
            if let tracked, !(0..<bodyCount).contains(tracked.body) {
                fail("--track: \(scene.name) has \(bodyCount) bodies")
            }
            for index in 0..<(warmup + frames) {
                if let pace { Thread.sleep(forTimeInterval: 1 / pace) }
                let start = clock.now
                let commands = try solver.step()
                commands.waitUntilCompleted()
                if index >= warmup {
                    let elapsed = (clock.now - start).components
                    wall += Double(elapsed.seconds) + Double(elapsed.attoseconds) * 1e-18
                }
                if runsTask {
                    for (copy, position) in trackedPositions().enumerated() {
                        trackedPeak[copy] = max(trackedPeak[copy], position.z)
                    }
                }
                if let error = commands.error {
                    fail("\(scene.name): frame \(index) failed: \(error.localizedDescription)")
                }
                if index >= warmup { times.append((commands.gpuEndTime - commands.gpuStartTime) * 1000) }
                if let tracked {
                    track.append(poseRecords(of: solver, scene: scene, bodies: tracked.body..<tracked.body + 1))
                }
            }
            try solver.checkCapacity()
            times.sort()
            let finite = (0..<batch).allSatisfy { solver.bodyPoses(world: $0).allSatisfy(\.isFinite) }
            guard finite else { fail("\(scene.name) has nonfinite final poses") }
            let statistics = solver.statistics
            let name = scene.name.padding(toLength: 16, withPad: " ", startingAt: 0)
            let over = times.filter { $0 > 5 }.count
            print(
                String(
                    format:
                        "%@ %6.2f ms  (99%% %6.2f, worst %6.2f, %3d over 5)  %4d bodies  %5d contacts  %2d colors  %3d asleep  %@",
                    name,
                    times[times.count / 2], times[min(times.count - 1, times.count * 99 / 100)], times[times.count - 1],
                    over,
                    scene.bodyCount, statistics.contacts, statistics.colors, statistics.sleepingNodes,
                    finite ? "" : "NOT FINITE"))
            print(
                String(
                    format: "    wall %.2f ms per frame over %d frames, %.0f world-frames per second",
                    wall * 1000 / Double(frames), frames, Double(worlds * frames) / wall))
            print(String(format: "wall_mean_ms=%.6f", wall * 1000 / Double(frames)))
            if runsTask, let task {
                var passed = 0, lifted = 0, worstError: Float = 0, leastRise = Float.infinity
                for (copy, position) in trackedPositions().enumerated() {
                    // A copy stands where its tracked body started, relative to the first copy's.
                    let origin = trackedStart[copy] - trackedStart[0]
                    let error = simd_length(position - origin - task.target),
                        rise = trackedPeak[copy] - trackedStart[copy].z
                    worstError = max(worstError, error.isFinite ? error : .infinity)
                    leastRise = min(leastRise, rise)
                    if error < 0.035 && rise > 0.25 { passed += 1 }
                    if rise > 0.25 { lifted += 1 }
                }
                print(
                    String(
                        format:
                            "    task: %d of %d copies lifted the tracked body 0.25 m, %d placed it (worst error %.3f m, least rise %.3f m)",
                        lifted, worlds, passed, worstError, leastRise))
                if passed != worlds { fail("placement task failed") }
            }
            if let tracked, folder == folders.last { try track.write(to: URL(fileURLWithPath: tracked.path)) }
            if let posesPath, folder == folders.last {
                try poseRecords(of: solver, scene: scene, bodies: 0..<bodyCount).write(
                    to: URL(fileURLWithPath: posesPath))
            }
            if profiled > 0 {
                print(
                    String(
                        format: "    %7d  shapes tested against every shape at most (of %d)",
                        statistics.peakLargeShapes, scene.shapeCount))
                for (name, peak, capacity, key) in statistics.peaks(against: scene.capacity) {
                    print(String(format: "    %7d of %7d  %@ (solver.%@)", peak, capacity, name, key))
                }
                var seconds: [ColoredStage: Double] = [:]
                for _ in 0..<profiled {
                    for (stage, time) in try solver.stepProfiled() { seconds[stage, default: 0] += time }
                }
                let total = seconds.values.reduce(0, +)
                for stage in solver.stages {
                    let time = seconds[stage] ?? 0
                    print(
                        String(
                            format: "    %6.3f ms  %5.1f%%  %@", time * 1000 / Double(profiled), 100 * time / total,
                            stage.rawValue))
                }
            }
            if profiledParts > 0 {
                var parts: [String: (seconds: Double, dispatches: Int)] = [:]
                for _ in 0..<profiledParts {
                    for (name, part) in try solver.stepProfiledParts() {
                        parts[name, default: (0, 0)].seconds += part.seconds
                        parts[name]!.dispatches += part.dispatches
                    }
                }
                let total = parts.values.map(\.seconds).reduce(0, +)
                for (name, part) in parts.sorted(by: { $0.value.seconds > $1.value.seconds }) {
                    print(
                        String(
                            format: "  %8.3f ms  %5.1f%%  %5d dispatches  %@",
                            part.seconds * 1e3 / Double(profiledParts), 100 * part.seconds / total,
                            part.dispatches / profiledParts, name))
                }
            }
        } catch {
            fail("\(folder): \(error)")
        }
    }
    exit(0)
}

/// Body poses as the bench writes them: per body, its origin's position (x, y, z, 0) and its
/// orientation (x, y, z, w), eight floats.
func poseRecords(of solver: ColoredSolver, scene: ColoredPackedScene, bodies: Range<Int>) -> Data {
    var data = Data(capacity: bodies.count * 32)
    for index in bodies {
        let frame = solver.bodyFrame(index % scene.bodyCount, world: index / scene.bodyCount)
        let position = SIMD4(frame.position, 0)
        withUnsafeBytes(of: position) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: frame.orientation) { data.append(contentsOf: $0) }
    }
    return data
}
