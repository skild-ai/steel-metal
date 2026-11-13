// swift-tools-version: 5.10
import PackageDescription

// steel-metal: the Steel rigid-body solver on Metal. Simulation only: no renderer, no demos, no learning code.
let package = Package(
    name: "steel-metal",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "SteelCore", targets: ["SteelCore"]),
        .library(name: "SteelMetal", targets: ["SteelMetal"]),
        .library(name: "SteelSceneIO", targets: ["SteelSceneIO"]),
        .library(name: "SteelScene", targets: ["SteelScene"]),
    ],
    targets: [
        .target(name: "SteelCore"),
        .target(name: "SteelMetal", dependencies: ["SteelCore"], resources: [.copy("Shaders")]),
        // Reads the scene folders (scene.json + scene.bin) that Newton exports for steel-webgpu.
        .target(name: "SteelSceneIO"),
        // Compiles a loaded scene folder into the FPGS solver model (Documentation/SceneToModel.md).
        .target(name: "SteelScene", dependencies: ["SteelSceneIO", "SteelCore", "SteelMetal"]),
        .testTarget(name: "SteelCoreTests", dependencies: ["SteelCore"], exclude: ["Fixtures"]),
        .testTarget(name: "SteelMetalTests", dependencies: ["SteelCore", "SteelMetal"]),
        .testTarget(name: "SteelSceneIOTests", dependencies: ["SteelSceneIO"], resources: [.copy("Fixtures")]),
        // Compiler tests and the Newton golden replays (goldens are read in place from Conformance/golden).
        .testTarget(name: "SteelSceneTests", dependencies: ["SteelScene", "SteelSceneIO", "SteelCore", "SteelMetal"]),
    ],
    swiftLanguageVersions: [.v5]
)
