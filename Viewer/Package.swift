// swift-tools-version: 5.10
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import PackageDescription

// steel-viewer: the one place where steel-metal's simulation and metal-sim-renderer meet.
// The root package stays simulation-only.
//
// Set METAL_SIM_RENDERER_PATH to point at a local metal-sim-renderer checkout during development.
// Resolve the parent from this manifest so SwiftPM identifies it correctly in renamed checkouts.
// STEEL_METAL_PATH can still point at a different checkout during development.
let environment = ProcessInfo.processInfo.environment
let steelMetalPath =
    environment["STEEL_METAL_PATH"]
    ?? URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().path
let rendererDependency: Package.Dependency =
    if let localPath = environment["METAL_SIM_RENDERER_PATH"], !localPath.isEmpty {
        .package(name: "metal-sim-renderer", path: localPath)
    } else {
        .package(url: "https://github.com/LuckyIYI/metal-sim-renderer.git", branch: "main")
    }

let package = Package(
    name: "steel-viewer",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "SteelViewer", targets: ["SteelViewer"]),
        .executable(name: "steel-viewer", targets: ["steel-viewer"]),
    ],
    dependencies: [
        .package(name: "steel-metal", path: steelMetalPath),
        rendererDependency,
    ],
    targets: [
        // Drawing and the window, with no solver: visuals, the pose scene, players, camera, UI,
        // headless capture.
        .target(
            name: "SteelViewerRender",
            dependencies: [
                .product(name: "Scene", package: "steel-metal"),
                .product(name: "MetalSimRenderer", package: "metal-sim-renderer"),
            ]),
        // Simulation sessions for imported scenes, and what steel-viewer needs on top.
        .target(
            name: "SteelViewer",
            dependencies: [
                "SteelViewerRender",
                .product(name: "MetalSimRenderer", package: "metal-sim-renderer"),
                .product(name: "Scene", package: "steel-metal"),
                .product(name: "Collision", package: "steel-metal"),
                .product(name: "Solver", package: "steel-metal"),
                .product(name: "Assets", package: "steel-metal"),
            ]),
        .target(
            name: "SteelViewerEditor",
            dependencies: [
                "SteelViewer",
                .product(name: "Solver", package: "steel-metal"),
                .product(name: "Scene", package: "steel-metal"),
                .product(name: "Assets", package: "steel-metal"),
            ], resources: [.copy("Resources/Robots")]),
        .executableTarget(name: "steel-viewer", dependencies: ["SteelViewer", "SteelViewerEditor"]),
        .testTarget(
            name: "SteelViewerTests",
            dependencies: [
                "SteelViewer", "SteelViewerRender", "SteelViewerEditor",
                .product(name: "Scene", package: "steel-metal"),
                .product(name: "Solver", package: "steel-metal"),
                .product(name: "Assets", package: "steel-metal"),
            ]),
    ],
    swiftLanguageVersions: [.v5]
)
