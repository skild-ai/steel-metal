// swift-tools-version: 5.10
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import PackageDescription

// The editor's fast build keeps mesh import responsive on detailed robot models.
let editorGeometrySettings: [SwiftSetting] =
    ProcessInfo.processInfo.environment["STEEL_EDITOR_BUILD"] == "1"
    ? [.unsafeFlags(["-O"], .when(configuration: .debug))] : []

// steel-metal: the Steel rigid-body solver on Metal. Simulation only: no renderer, no learning code.
let package = Package(
    name: "steel-metal",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "SteelRef", targets: ["SteelRefBase", "SteelRefCollision", "SteelRefSolver"]),
        .library(name: "SteelRefTools", targets: ["SteelRefTools", "SolverTools"]),
        .library(name: "Utils", targets: ["Utils"]),
        .library(name: "Geometry", targets: ["Geometry"]),
        .library(name: "Scene", targets: ["Scene"]),
        .library(name: "Collision", targets: ["Collision"]),
        .library(name: "Solver", targets: ["Solver"]),
        // Importers: URDF, MJCF, USD (USDA text), and Newton scene folders.
        .library(name: "Assets", targets: ["Assets"]),
        // C ABI for the Python package (python/steel_metal): libSteelC.dylib.
        .library(name: "SteelC", type: .dynamic, targets: ["SteelC"]),
        .executable(name: "steel-bench", targets: ["steel-bench"]),
    ],
    targets: [
        // Unified C/C++20 CPU reference with compiler-enforced layering matching Metal:
        // SteelRefBase (math + canonical contact ABI) -> SteelRefCollision -> SteelRefSolver,
        // plus optional SteelRefTools (symbolic tracing, codegen, specialization injection).
        .target(
            name: "SteelRefBase",
            path: "Sources/SteelRef/base",
            publicHeadersPath: "include"),
        .target(
            name: "SteelRefCollision",
            dependencies: ["SteelRefBase"],
            path: "Sources/SteelRef/collision",
            publicHeadersPath: "include"),
        .target(
            name: "SteelRefSolver",
            dependencies: ["SteelRefBase", "SteelRefCollision"],
            path: "Sources/SteelRef/solver",
            publicHeadersPath: "include"),
        .target(
            name: "SteelRefTools",
            dependencies: ["SteelRefBase", "SteelRefSolver"],
            path: "Sources/SteelRef/tools",
            publicHeadersPath: "include"),
        .target(name: "Utils"),
        .target(name: "Geometry", dependencies: ["Utils"], swiftSettings: editorGeometrySettings),
        .target(name: "Scene", dependencies: ["Utils", "Geometry"]),
        // Broad and narrow phase producing the solver's contact stream on the CPU and on Metal
        // (Documentation/Collision.md). Depends on Base + Collision only, never on the solver.
        .target(
            name: "Collision",
            dependencies: ["SteelRefBase", "SteelRefCollision", "Utils", "Geometry", "Scene"],
            resources: [.copy("Shaders")]),
        .target(
            name: "Solver",
            dependencies: ["SteelRefBase", "SteelRefCollision", "SteelRefSolver", "Utils", "Geometry", "Scene", "Collision"],
            resources: [.copy("Shaders")]),
        .target(
            name: "SolverTools",
            dependencies: ["Solver", "SteelRefBase", "SteelRefSolver", "SteelRefTools"]),
        .target(name: "Assets", dependencies: ["Utils", "Geometry", "Scene", "Solver"]),
        // The C ABI: CSteel holds the public header (steel.h), SteelC implements it in Swift.
        .target(name: "CSteel", path: "Sources/SteelC/CSteel"),
        .target(
            name: "SteelC",
            dependencies: ["CSteel", "Utils", "Geometry", "Scene", "Collision", "Solver", "SolverTools", "Assets"],
            path: "Sources/SteelC/Swift"),
        // Per-step and per-frame timing of Newton scene folders, on either solve mode
        // (Documentation/Performance.md).
        .executableTarget(
            name: "steel-bench",
            dependencies: ["Utils", "Geometry", "Scene", "Collision", "Solver", "Assets"],
            path: "Tools/steel-bench"),
        .testTarget(name: "GeometryTests", dependencies: ["Utils", "Geometry", "Scene"], exclude: ["Fixtures"]),
        .testTarget(name: "SceneTests", dependencies: ["Scene"]),
        .testTarget(
            name: "CollisionTests", dependencies: ["Scene", "Collision"],
            resources: [.copy("Fixtures")]),
        .testTarget(
            name: "SolverTests", dependencies: ["Scene", "Collision", "Solver", "SolverTools"]),
        .testTarget(
            name: "AssetsTests",
            dependencies: ["Assets", "Scene", "Solver"],
            resources: [.copy("Fixtures")]),
        .testTarget(
            name: "SteelCTests",
            dependencies: ["CSteel", "SteelC"]),
    ],
    swiftLanguageVersions: [.v5],
    cxxLanguageStandard: .cxx20
)
