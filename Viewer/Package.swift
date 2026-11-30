// swift-tools-version: 5.10
import Foundation
import PackageDescription

// steel-viewer: the one place where steel-metal's simulation and metal-sim-renderer meet.
// The root package stays simulation-only.
//
// The renderer is a local checkout next to this repository until it has a remote; then this
// becomes a URL dependency. Two environment variables help in git worktrees:
// METAL_SIM_RENDERER_PATH when the renderer is not a sibling of the checkout, and STEEL_METAL_PATH
// when the checkout's folder is not named steel-metal: SwiftPM names a path dependency after its
// folder, and a folder named like this package's ("viewer") would read as a dependency cycle.
let environment = ProcessInfo.processInfo.environment
let rendererPath = environment["METAL_SIM_RENDERER_PATH"] ?? "../../metal-sim-renderer"
let steelMetalPath = environment["STEEL_METAL_PATH"] ?? ".."

let package = Package(
    name: "steel-viewer",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "SteelViewer", targets: ["SteelViewer"]),
        .executable(name: "steel-viewer", targets: ["steel-viewer"]),
        // C ABI for the Python viewer hook (python/steel_metal/viewer.py): libSteelViewerC.dylib.
        .library(name: "SteelViewerC", type: .dynamic, targets: ["SteelViewerC"]),
    ],
    dependencies: [
        .package(name: "steel-metal", path: steelMetalPath),
        .package(name: "MetalSimRenderer", path: rendererPath),
    ],
    targets: [
        // Drawing and the window, with no solver: visuals, the pose scene, players, camera, UI,
        // headless capture. The Python hook links only this, next to Python's own libSteelC.
        .target(
            name: "SteelViewerRender",
            dependencies: [
                .product(name: "SteelCore", package: "steel-metal"),
                .product(name: "MetalSimRenderer", package: "MetalSimRenderer"),
            ]),
        // Simulation sessions for imported scenes, and what steel-viewer needs on top.
        .target(
            name: "SteelViewer",
            dependencies: [
                "SteelViewerRender",
                .product(name: "MetalSimRenderer", package: "MetalSimRenderer"),
                .product(name: "SteelCore", package: "steel-metal"),
                .product(name: "SteelMetal", package: "steel-metal"),
                .product(name: "SteelScene", package: "steel-metal"),
                .product(name: "SteelAssets", package: "steel-metal"),
                .product(name: "SteelControl", package: "steel-metal"),
                .product(name: "SteelCollision", package: "steel-metal"),
                .product(name: "SteelSceneIO", package: "steel-metal"),
                .product(name: "SteelNewtonScene", package: "steel-metal"),
            ]),
        .executableTarget(name: "steel-viewer", dependencies: ["SteelViewer"]),
        // CSteelViewer holds the public header (steel_viewer.h); SteelViewerC implements it.
        .target(name: "CSteelViewer", path: "Sources/SteelViewerC/CSteelViewer"),
        .target(
            name: "SteelViewerC", dependencies: ["CSteelViewer", "SteelViewerRender"],
            path: "Sources/SteelViewerC/Swift"),
        .testTarget(
            name: "SteelViewerTests",
            dependencies: [
                "SteelViewer", "SteelViewerRender",
                .product(name: "SteelMetal", package: "steel-metal"),
                .product(name: "SteelAssets", package: "steel-metal"),
                .product(name: "SteelScene", package: "steel-metal"),
                .product(name: "SteelControl", package: "steel-metal"),
                .product(name: "SteelCore", package: "steel-metal"),
                .product(name: "SteelSceneIO", package: "steel-metal"),
                .product(name: "SteelNewtonScene", package: "steel-metal"),
            ]),
    ],
    swiftLanguageVersions: [.v5]
)
