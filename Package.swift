// swift-tools-version: 5.10
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import PackageDescription

// steel-metal: the Steel rigid-body solver on Metal. Simulation only: no renderer, no learning code.
let package = Package(
    name: "steel-metal",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "Utils", targets: ["Utils"]),
        .library(name: "Geometry", targets: ["Geometry"]),
        .library(name: "SteelCore", targets: ["SteelCore"]),
        .library(name: "SteelMetal", targets: ["SteelMetal"]),
        .library(name: "SteelSceneIO", targets: ["SteelSceneIO"]),
        // C ABI for the Python package (python/steel_metal): libSteelC.dylib.
        .library(name: "SteelC", type: .dynamic, targets: ["SteelC"]),
        .executable(name: "steel-bench", targets: ["steel-bench"]),
        .library(name: "SteelScene", targets: ["SteelScene"]),
        .library(name: "SteelCollision", targets: ["SteelCollision"]),
        // Controller protocol and access to solver state.
        .library(name: "SteelControl", targets: ["SteelControl"]),
        // Importers: URDF, MJCF and USD (USDA text) files to a SceneDescription.
        .library(name: "SteelAssets", targets: ["SteelAssets"]),
        // Optional Newton interop: scene folders (SteelSceneIO) to a SceneDescription.
        .library(name: "SteelNewtonScene", targets: ["SteelNewtonScene"]),
    ],
    targets: [
        .target(name: "Utils"),
        .target(name: "Geometry", dependencies: ["Utils"]),
        .testTarget(name: "GeometryTests", dependencies: ["Utils", "Geometry"]),
        .target(name: "SteelCore", dependencies: ["Utils", "Geometry"]),
        .target(name: "SteelMetal", dependencies: ["SteelCore", "SteelCollision"], resources: [.copy("Shaders")]),
        // Reads the scene folders (scene.json + scene.bin) that Newton exports for steel-webgpu.
        .target(name: "SteelSceneIO"),
        // Per-step and per-frame timing of Newton scene folders, on either solve mode
        // (Documentation/Performance.md).
        .executableTarget(
            name: "steel-bench",
            dependencies: [
                "SteelCore", "SteelMetal", "SteelCollision", "SteelScene",
                "SteelSceneIO", "SteelNewtonScene", "SteelControl",
            ],
            path: "Tools/steel-bench"),
        // The native scene description and its compiler to the Steel model and the contact producer
        // (Documentation/Assets.md).
        .target(name: "SteelScene", dependencies: ["SteelCore", "SteelMetal", "SteelCollision"]),
        .target(name: "SteelAssets", dependencies: ["SteelScene", "SteelCore"]),
        .testTarget(
            name: "SteelAssetsTests",
            dependencies: ["SteelAssets", "SteelScene", "SteelCore", "SteelMetal"],
            resources: [.copy("Fixtures")]),
        // Newton interop, separable from the rest (Documentation/Assets.md, "Newton scene folders"):
        // SteelSceneIO reads the folders, SteelNewtonScene converts them to a SceneDescription and
        // plays their baked targets. SteelNewtonSceneTests exercises the external scene corpus.
        .target(
            name: "SteelNewtonScene",
            dependencies: ["SteelSceneIO", "SteelScene", "SteelControl", "SteelMetal", "SteelCore"]),
        .testTarget(
            name: "SteelNewtonSceneTests",
            dependencies: [
                "SteelNewtonScene", "SteelSceneIO", "SteelScene", "SteelCore",
                "SteelMetal", "SteelControl",
            ]),
        .testTarget(name: "SteelCoreTests", dependencies: ["SteelCore"], exclude: ["Fixtures"]),
        .testTarget(
            name: "SteelMetalTests", dependencies: ["SteelCore", "SteelMetal", "SteelCollision"]),
        .testTarget(name: "SteelSceneIOTests", dependencies: ["SteelSceneIO"], resources: [.copy("Fixtures")]),
        // The C ABI: CSteel holds the public header (steel.h), SteelC implements it in Swift.
        .target(name: "CSteel", path: "Sources/SteelC/CSteel"),
        .target(
            name: "SteelC",
            dependencies: ["CSteel", "SteelCore", "SteelMetal", "SteelCollision", "SteelScene", "SteelAssets", "SteelSceneIO", "SteelNewtonScene"],
            path: "Sources/SteelC/Swift"),
        // Compiler tests on native descriptions.
        .testTarget(
            name: "SteelSceneTests",
            dependencies: ["SteelScene", "SteelCore", "SteelMetal", "SteelCollision"]),
        // Broad and narrow phase producing the solver's contact stream on the CPU and on Metal
        // (Documentation/Collision.md). Depends on SteelCore's contact ABI only, not on the solver.
        .target(name: "SteelCollision", dependencies: ["Utils", "Geometry", "SteelCore"], resources: [.copy("Shaders")]),
        .testTarget(
            name: "SteelCollisionTests", dependencies: ["SteelCore", "SteelCollision"],
            resources: [.copy("Fixtures")]),
        // Simulation controller interface.
        .target(name: "SteelControl", dependencies: ["SteelMetal"]),
    ],
    swiftLanguageVersions: [.v5]
)
