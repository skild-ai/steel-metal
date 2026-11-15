import Foundation
import Metal
import SteelMetal
import SteelNewtonScene

// steel-bench --mode colored: scene folders on the colored step, with the simulation's GPU time
// per frame (median, 99th percentile, worst, frames over 5 ms). See Documentation/Colored.md.

let coloredUsage = """
    usage: steel-bench --mode colored <scene folder>... [options]
      --frames <n>            timed frames (default 240)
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
    var pace: Double?, posesPath: String?, keepWarm = true, profiled = 0
    var detectionSlack: Float?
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
            let scene = try ColoredScenePacker.pack(sceneFolder: URL(fileURLWithPath: folder))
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
                if let tracked { track.append(Data(bytes: solver.poses.contents() + tracked.body * 32, count: 32)) }
            }
            times.sort()
            let floats = solver.poses.contents().bindMemory(to: Float.self, capacity: scene.bodyCount * 8)
            let finite = (0..<scene.bodyCount * 8).allSatisfy { floats[$0].isFinite }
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
                        statistics.peakLargeShapes, Int(scene.constants["NS"] ?? 0)))
                for (name, peak, capacity, key) in statistics.peaks(against: scene.capacity) {
                    print(String(format: "    %7d of %7d  %@ (solver.%@)", peak, capacity, name, key))
                }
                var seconds: [ColoredStage: Double] = [:]
                for _ in 0..<profiled {
                    for (stage, time) in try solver.stepProfiled() { seconds[stage, default: 0] += time }
                }
                let total = seconds.values.reduce(0, +)
                for stage in ColoredStage.stages(constants: scene.constants).encoded {
                    let time = seconds[stage] ?? 0
                    print(
                        String(
                            format: "    %6.3f ms  %5.1f%%  %@", time * 1000 / Double(profiled), 100 * time / total,
                            stage.rawValue))
                }
            }
            if let tracked, folder == folders.last { try track.write(to: URL(fileURLWithPath: tracked.path)) }
            if let posesPath, folder == folders.last {
                try Data(bytes: solver.poses.contents(), count: scene.bodyCount * 32).write(
                    to: URL(fileURLWithPath: posesPath))
            }
        } catch {
            print("\(URL(fileURLWithPath: folder).lastPathComponent): \(error)")
        }
    }
    exit(0)
}
