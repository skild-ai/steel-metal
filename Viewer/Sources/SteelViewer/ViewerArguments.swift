// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Solver
import SteelViewerRender

/// The `steel-viewer` command line.
public struct ViewerArguments {
    public enum Command: Equatable {
        case help
        case edit(URL?)
        /// A file or folder opened by the loader registered for the command (`ContentLoaders`).
        case load(String, URL)
        /// The scene folders listed in a directory's `index.json`, as cards that open in the
        /// same window (`SceneGallery`).
        case gallery(URL)
    }

    /// Offscreen rendering instead of a window.
    public struct Headless: Equatable {
        public var frames = 120
        /// A `.png` file (the last frame) or a directory (every frame).
        public var output: URL
        public var width = 1280
        public var height = 720
    }

    public var command: Command
    public var mode: SteelSolveMode = .serial
    public var backend: SteelBackend = .metal
    public var worlds = 1
    public var runsController = true
    public var paused = false
    /// Nil selects the drawing from the asset.
    public var drawsCollision: Bool?
    public var headless: Headless?
    /// Window diagnostics: `--quit-after`, `--capture-gputrace`, `--capture-frames`.
    public var window = WindowOptions()
    /// Fixed or floating root for loaded files (`--fixed`, `--floating`).
    public var base: ContentLoadRequest.Base = .asAuthored

    /// The request for a `.load` command.
    public var loadRequest: ContentLoadRequest? {
        guard case .load(_, let url) = command else { return nil }
        var request = ContentLoadRequest(url: url)
        request.worlds = worlds
        request.base = base
        request.runsController = runsController
        return request
    }

    public static var usage: String {
        let backends = SteelBackend.allCases.map(\.description).joined(separator: ", ")
        let loaders = ContentLoaders.entries.map {
            "  steel-viewer \($0.command) <path> [options]".padding(toLength: 46, withPad: " ", startingAt: 0)
                + $0.summary
        }
        .joined(separator: "\n")
        return """
            usage:
            \(loaders)
              steel-viewer edit [robot.xml]               start an empty editor with an optional MJCF catalog entry
              steel-viewer gallery <directory>            the scenes listed in <directory>/index.json

            options:
              --mode <m>          serial (default): the solver for batches of worlds; colored: one world
                                  as fast as a frame can go, for files and scene folders (on Metal)
              --backend <b>       \(backends) (default metal)
              --geometry <view>   auto (default), visual, or collision
              --paused            open paused (space plays, right arrow steps one frame)
              --no-controller     disable baked target playback for scene folders
              --worlds <n>        batched copies, drawn on a grid (default 1)
            file options:
              --fixed, --floating weld the root to the world, or put it on a free joint
            headless rendering (no window):
              --headless          render offscreen instead of opening a window
              --frames <n>        frames to simulate (default 120)
              --output <path>     a .png file for the last frame, or a directory for
                                  every frame (frame_0000.png is the initial state)
              --size <w>x<h>      image size (default 1280x720)
            window diagnostics:
              --quit-after <s>    close the window after s seconds (for xctrace record --launch)
              --capture-gputrace <path.gputrace>
                                  after 3 s, capture the next drawn frame (renderer and
                                  simulation command buffers) into a GPU trace for Xcode
              --capture-frames <n>  frames to capture (default 1)

            In the window: drag a body to pull it, drag elsewhere to orbit, right-drag or
            shift-drag to pan, scroll or pinch to zoom; space plays and pauses, right arrow
            steps, R resets, C resets the camera. In a scene opened from the gallery, Menu
            shows the cards again (the scene pauses); Close or Escape returns to it.
            """
    }

    /// Parses the arguments after the program name. Throws `ViewerError.invalidArgument`.
    public static func parse(_ arguments: [String]) throws -> ViewerArguments {
        var rest = arguments[...]
        func fail(_ message: String) -> ViewerError { .invalidArgument(message) }
        guard let command = rest.popFirst() else { return ViewerArguments(command: .help) }
        var parsed: ViewerArguments
        switch command {
        case "help", "--help", "-h": return ViewerArguments(command: .help)
        case "edit":
            guard rest.count <= 1, rest.first?.hasPrefix("-") != true else {
                throw fail("edit accepts one optional MJCF robot path")
            }
            return ViewerArguments(command: .edit(rest.first.map { URL(fileURLWithPath: $0) }))
        case "gallery":
            guard let target = rest.popFirst(), !target.hasPrefix("-"), rest.isEmpty else {
                throw fail("gallery requires one scene catalog directory")
            }
            return ViewerArguments(command: .gallery(URL(fileURLWithPath: target)))
        default:
            guard ContentLoaders.entry(command) != nil else { throw fail("unknown command \(command)") }
            guard let target = rest.popFirst(), !target.hasPrefix("-") else { throw fail("\(command) needs a path") }
            parsed = ViewerArguments(command: .load(command, URL(fileURLWithPath: target)))
        }
        var headless = false
        var frames: Int?, output: URL?, size: (Int, Int)?
        func value(_ flag: String) throws -> String {
            guard let next = rest.popFirst() else { throw fail("\(flag) needs a value") }
            return next
        }
        func integer(_ flag: String, minimum: Int) throws -> Int {
            let text = try value(flag)
            guard let number = Int(text), number >= minimum else {
                throw fail("\(flag) expects an integer >= \(minimum), got \(text)")
            }
            return number
        }
        while let flag = rest.popFirst() {
            switch flag {
            case "--backend":
                let text = try value(flag)
                guard let backend = SteelBackend(name: text) else {
                    throw fail("unknown backend \(text); the colored step is --mode colored")
                }
                parsed.backend = backend
            case "--mode":
                let text = try value(flag)
                guard let mode = SteelSolveMode(rawValue: text) else {
                    throw fail("--mode: serial or colored, got \(text)")
                }
                parsed.mode = mode
            case "--geometry":
                switch try value(flag) {
                case "auto": parsed.drawsCollision = nil
                case "visual": parsed.drawsCollision = false
                case "collision": parsed.drawsCollision = true
                default: throw fail("--geometry expects auto, visual, or collision")
                }
            case "--paused": parsed.paused = true
            case "--no-controller":
                parsed.runsController = false
            case "--worlds":
                parsed.worlds = try integer(flag, minimum: 1)
            case "--fixed":
                parsed.base = .fixed
            case "--floating":
                parsed.base = .floating
            case "--quit-after":
                let text = try value(flag)
                guard let seconds = Double(text), seconds > 0 else {
                    throw fail("--quit-after expects positive seconds, got \(text)")
                }
                parsed.window.quitAfter = seconds
            case "--capture-gputrace":
                let path = try value(flag)
                guard path.hasSuffix(".gputrace") else {
                    throw fail("--capture-gputrace expects a path ending in .gputrace")
                }
                parsed.window.gpuTrace = URL(fileURLWithPath: path)
            case "--capture-frames": parsed.window.captureFrames = try integer(flag, minimum: 1)
            case "--headless": headless = true
            case "--frames": frames = try integer(flag, minimum: 0)
            case "--output": output = URL(fileURLWithPath: try value(flag))
            case "--size":
                let text = try value(flag)
                let parts = text.lowercased().split(separator: "x").compactMap { Int($0) }
                guard parts.count == 2, parts.allSatisfy({ $0 >= 16 && $0 <= 8192 }) else {
                    throw fail("--size expects <width>x<height>, got \(text)")
                }
                size = (parts[0], parts[1])
            default: throw fail("unknown option \(flag)")
            }
        }
        if headless, parsed.window != WindowOptions() {
            throw fail("--quit-after and --capture-gputrace apply to the window, not --headless")
        }
        if headless {
            guard let output else { throw fail("--headless needs --output <file.png or directory>") }
            var options = Headless(output: output)
            if let frames { options.frames = frames }
            if let size { (options.width, options.height) = size }
            parsed.headless = options
        } else if frames != nil || output != nil || size != nil {
            throw fail("--frames, --output and --size need --headless")
        }
        return parsed
    }
}
