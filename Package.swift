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
        // C ABI for the Python package (python/steel_metal): libSteelC.dylib.
        .library(name: "SteelC", type: .dynamic, targets: ["SteelC"]),
    ],
    targets: [
        .target(name: "SimCore"),
        .target(name: "PhysicsFPGS", dependencies: ["SimCore"], resources: [.copy("Shaders")]),
        // Reads the scene folders (scene.json + scene.bin) that Newton exports for steel-webgpu.
        .target(name: "SteelSceneIO"),
        .testTarget(name: "SteelSceneIOTests", dependencies: ["SteelSceneIO"]),
        // The C ABI: CSteel holds the public header (steel.h), SteelC implements it in Swift.
        .target(name: "CSteel", path: "Sources/SteelC/CSteel"),
        .target(name: "SteelC", dependencies: ["CSteel", "SimCore", "PhysicsFPGS"], path: "Sources/SteelC/Swift"),
    ],
    swiftLanguageVersions: [.v5]
)
