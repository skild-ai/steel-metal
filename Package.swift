// swift-tools-version: 5.10
import PackageDescription

// steel-metal: the Steel rigid-body solver on Metal. Simulation only: no renderer, no learning code;
// the demo scenes in SteelDemos are headless.
let package = Package(
    name: "steel-metal",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "SteelCore", targets: ["SteelCore"]),
        .library(name: "SteelMetal", targets: ["SteelMetal"]),
        .library(name: "SteelSceneIO", targets: ["SteelSceneIO"]),
        // C ABI for the Python package (python/steel_metal): libSteelC.dylib.
        .library(name: "SteelC", type: .dynamic, targets: ["SteelC"]),
        .library(name: "SteelDemos", targets: ["SteelDemos"]),
        .executable(name: "steel-demo", targets: ["steel-demo"]),
    ],
    targets: [
        .target(name: "SteelCore"),
        .target(name: "SteelMetal", dependencies: ["SteelCore"], resources: [.copy("Shaders")]),
        // Reads the scene folders (scene.json + scene.bin) that Newton exports for steel-webgpu.
        .target(name: "SteelSceneIO"),
        // Headless demo scenes ported from avbd-metal's GPUSimDemos (rigid subset).
        .target(name: "SteelDemos", dependencies: ["SteelCore", "SteelMetal"]),
        .executableTarget(name: "steel-demo", dependencies: ["SteelCore", "SteelMetal", "SteelDemos"]),
        .testTarget(name: "SteelCoreTests", dependencies: ["SteelCore"], exclude: ["Fixtures"]),
        .testTarget(name: "SteelMetalTests", dependencies: ["SteelCore", "SteelMetal", "SteelDemos"]),
        .testTarget(name: "SteelDemosTests", dependencies: ["SteelCore", "SteelMetal", "SteelDemos"]),
        .testTarget(name: "SteelSceneIOTests", dependencies: ["SteelSceneIO"], resources: [.copy("Fixtures")]),
        // The C ABI: CSteel holds the public header (steel.h), SteelC implements it in Swift.
        .target(name: "CSteel", path: "Sources/SteelC/CSteel"),
        .target(name: "SteelC", dependencies: ["CSteel", "SteelCore", "SteelMetal"], path: "Sources/SteelC/Swift"),
    ],
    swiftLanguageVersions: [.v5]
)
