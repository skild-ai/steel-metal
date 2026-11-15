import Foundation
import Metal
import SteelMetal
import SteelNewtonScene

// steel-bench --mode colored: scene folders on the colored step, with the simulation's GPU time
// per frame (median, 99th percentile, worst, frames over 5 ms). See Documentation/Colored.md.

let coloredUsage = """
    usage: steel-bench --mode colored <scene folder>... [options]
      --frames <n>            timed frames (default 240)
      --profile-parts <n>     n more frames timed dispatch by dispatch inside the stages a large
                              scene sequences (prepare, solve, the reduction, the coloring)
      --worlds <n>            copies of the scene side by side, solved as one colored system
      --spacing <m>           metres between the copies (default: the scene's extent plus 2)
      --warmup <n>            untimed frames first (default 120)
      --pace <hz>             submit one frame per display interval, as a viewer does, instead of
                              back to back
      --no-keep-warm          let the GPU clock down between paced frames, to measure what that costs
      --detection-slack <x>   detect contacts again within a frame when a body strays x bounding
                              radii from its assumed path (default: once per frame only)
      --profile <n>           then step n more frames one dispatch at a time and print each stage's
                              share
      --poses <file>          write the final body poses (8 floats per body) of the last scene
      --track <body> <file>   write that body's pose after every frame of the last scene
    """

func runColoredBench(_ commandLine: [String]) -> Never {
    func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data("steel-bench: \(message)\n".utf8))
        exit(2)
    }
    var arguments = commandLine
    var folders: [String] = [], frames = 240, warmup = 120
    var pace: Double?, posesPath: String?, keepWarm = true, profiled = 0, profiledParts = 0
    var detectionSlack: Float?
    var worlds = 1, spacing: Double?
    var tracked: (body: Int, path: String)?
    while !arguments.isEmpty {
        let argument = arguments.removeFirst()
        func value() -> String {
            guard !arguments.isEmpty else { fail("\(argument) needs a value") }
            return arguments.removeFirst()
        }
        switch argument {
        case "--frames":
            guard let count = Int(value()) else { fail("--frames needs a whole number") }
            frames = count
        case "--worlds":
            guard let count = Int(value()), count >= 1 else { fail("--worlds needs a whole number from 1") }
            worlds = count
        case "--spacing":
            guard let metres = Double(value()), metres > 0 else { fail("--spacing needs metres") }
            spacing = metres
        case "--warmup":
            guard let count = Int(value()) else { fail("--warmup needs a whole number") }
            warmup = count
        case "--pace":
            guard let rate = Double(value()) else { fail("--pace needs a rate in hertz") }
            pace = rate
        case "--poses": posesPath = value()
        case "--track":
            guard let body = Int(value()) else { fail("--track needs a body index and a file") }
            tracked = (body, value())
        case "--no-keep-warm": keepWarm = false
        case "--detection-slack":
            guard let slack = Float(value()), slack > 0 else { fail("--detection-slack needs a positive number") }
            detectionSlack = slack
        case "--profile-parts":
            guard let count = Int(value()) else { fail("--profile-parts needs a whole number") }
            profiledParts = count
        case "--profile":
            guard let count = Int(value()) else { fail("--profile needs a whole number") }
            profiled = count
        default:
            if argument.hasPrefix("--") { fail("unknown option \(argument)") }
            folders.append(argument)
        }
    }
    guard !folders.isEmpty else { fail(coloredUsage) }
    guard let device = MTLCreateSystemDefaultDevice() else { fail("no Metal device") }

    print(
        "colored step on \(device.name), \(pace.map { "paced at \(Int($0)) Hz" } ?? "back to back"), keep-warm \(keepWarm ? "on" : "off"), contacts \(detectionSlack.map { "once per frame and on a stray of \($0) radii" } ?? "once per frame"); sim GPU time per frame over \(frames) frames after \(warmup): median, 99th percentile, worst, frames over 5 ms"
    )
    for folder in folders {
        do {
            let scene = try ColoredScenePacker.pack(
                sceneFolder: URL(fileURLWithPath: folder), worlds: worlds, spacing: spacing)
            let solver = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: keepWarm)
            solver.detectionSlack = detectionSlack
            var times: [Double] = [], track = Data()
            if let tracked, tracked.body >= scene.bodyCount {
                fail("--track: \(scene.name) has \(scene.bodyCount) bodies")
            }
            for index in 0..<(warmup + frames) {
                if let pace { Thread.sleep(forTimeInterval: 1 / pace) }
                let commands = try solver.step()
                commands.waitUntilCompleted()
                if let error = commands.error {
                    fail("\(scene.name): frame \(index) failed: \(error.localizedDescription)")
                }
                if index >= warmup { times.append((commands.gpuEndTime - commands.gpuStartTime) * 1000) }
                if let tracked {
                    track.append(poseRecords(of: solver, scene: scene, bodies: tracked.body..<tracked.body + 1))
                }
            }
            times.sort()
            let poses = poseRecords(of: solver, scene: scene, bodies: 0..<scene.bodyCount)
            let finite = poses.withUnsafeBytes { $0.bindMemory(to: Float.self).allSatisfy(\.isFinite) }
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
            solver.requireCapacity()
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
            if let tracked, folder == folders.last { try track.write(to: URL(fileURLWithPath: tracked.path)) }
            if let posesPath, folder == folders.last {
                try poseRecords(of: solver, scene: scene, bodies: 0..<scene.bodyCount).write(
                    to: URL(fileURLWithPath: posesPath))
            }
        } catch {
            print("\(URL(fileURLWithPath: folder).lastPathComponent): \(error)")
        }
    }
    exit(0)
}

/// Body poses as the bench writes them: per body, its origin's position (x, y, z, 0) and its
/// orientation (x, y, z, w), eight floats.
func poseRecords(of solver: ColoredSolver, scene: ColoredPackedScene, bodies: Range<Int>) -> Data {
    let bytes = max(scene.bodyCount * 16, 16)
    guard let positions = solver.device.makeBuffer(length: bytes, options: .storageModeShared),
        let rotations = solver.device.makeBuffer(length: bytes, options: .storageModeShared)
    else { return Data() }
    solver.publishPoses(
        into: SteelPoseTarget(positions: positions, rotations: rotations, posesPerWorld: scene.bodyCount))
    let p = positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    let r = rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    var data = Data()
    for body in bodies {
        for value in [p[body], r[body]] { withUnsafeBytes(of: value) { data.append(contentsOf: $0) } }
    }
    return data
}
