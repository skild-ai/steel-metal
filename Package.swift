// swift-tools-version: 5.10
import PackageDescription

// steel-metal: the Steel rigid-body solver on Metal. Simulation only: no renderer, no demos, no learning code.
let package = Package(
    name: "steel-metal",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "SimCore", targets: ["SimCore"]),
        .library(name: "PhysicsFPGS", targets: ["PhysicsFPGS"]),
        .library(name: "SteelSceneIO", targets: ["SteelSceneIO"]),
    ],
    targets: [
        .target(name: "SimCore"),
        .target(name: "PhysicsFPGS", dependencies: ["SimCore"], resources: [.copy("Shaders")]),
        // Reads the scene folders (scene.json + scene.bin) that Newton exports for steel-webgpu.
        .target(name: "SteelSceneIO"),
        .testTarget(name: "SteelSceneIOTests", dependencies: ["SteelSceneIO"], resources: [.copy("Fixtures")]),
    ],
    swiftLanguageVersions: [.v5]
)
