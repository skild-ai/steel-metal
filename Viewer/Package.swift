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
        // Simulation sessions for demos and scene folders, and what steel-viewer needs on top.
        .target(
            name: "SteelViewer",
            dependencies: [
                "SteelViewerRender",
                .product(name: "SteelCore", package: "steel-metal"),
                .product(name: "SteelMetal", package: "steel-metal"),
                .product(name: "SteelScene", package: "steel-metal"),
                .product(name: "SteelAssets", package: "steel-metal"),
                .product(name: "SteelControl", package: "steel-metal"),
                .product(name: "SteelDemos", package: "steel-metal"),
            ], resources: [.copy("SkildExamples")]),
        // `steel-viewer scene <folder>`: the Newton scene-folder adapter, registered by the
        // executable. The only viewer target that depends on the Newton interop.
        .target(
            name: "SteelViewerNewton",
            dependencies: [
                "SteelViewer",
                .product(name: "SteelNewtonScene", package: "steel-metal"),
                .product(name: "SteelControl", package: "steel-metal"),
                .product(name: "SteelSceneIO", package: "steel-metal"),
                .product(name: "SteelScene", package: "steel-metal"),
            ]),
        .executableTarget(name: "steel-viewer", dependencies: ["SteelViewer", "SteelViewerNewton"]),
        // A scripted arm pushing a box: URDF import plus a controller addressing joints by name.
        .executableTarget(
            name: "arm-push-box",
            dependencies: [
                "SteelViewer",
                .product(name: "SteelAssets", package: "steel-metal"),
                .product(name: "SteelControl", package: "steel-metal"),
                .product(name: "SteelScene", package: "steel-metal"),
            ], path: "Examples/ArmPushBox",
            resources: [.copy("arm.urdf")]),
        // CSteelViewer holds the public header (steel_viewer.h); SteelViewerC implements it.
        .target(name: "CSteelViewer", path: "Sources/SteelViewerC/CSteelViewer"),
        .target(
            name: "SteelViewerC", dependencies: ["CSteelViewer", "SteelViewerRender"],
            path: "Sources/SteelViewerC/Swift"),
        .testTarget(
            name: "SteelViewerTests",
            dependencies: [
                "SteelViewer", "SteelViewerRender",
                .product(name: "SteelAssets", package: "steel-metal"),
                .product(name: "SteelScene", package: "steel-metal"),
                .product(name: "SteelControl", package: "steel-metal"),
            ]),
        .testTarget(
            name: "SteelViewerNewtonTests",
            dependencies: [
                "SteelViewerNewton", "SteelViewer", "SteelViewerRender",
                .product(name: "SteelCore", package: "steel-metal"),
                .product(name: "SteelSceneIO", package: "steel-metal"),
                .product(name: "SteelNewtonScene", package: "steel-metal"),
            ]),
    ],
    swiftLanguageVersions: [.v5]
)
