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
        .library(name: "SteelScene", targets: ["SteelScene"]),
        .library(name: "SteelCollision", targets: ["SteelCollision"]),
        // The control seam: controllers that read state and write drive targets once per control step.
        .library(name: "SteelControl", targets: ["SteelControl"]),
    ],
    targets: [
        .target(name: "SteelCore"),
        .target(name: "SteelMetal", dependencies: ["SteelCore"], resources: [.copy("Shaders")]),
        // Reads the scene folders (scene.json + scene.bin) that Newton exports for steel-webgpu.
        .target(name: "SteelSceneIO"),
        // Headless demo scenes ported from avbd-metal's GPUSimDemos (rigid subset).
        .target(name: "SteelDemos", dependencies: ["SteelCore", "SteelMetal", "SteelControl", "SteelCollision"]),
        .executableTarget(name: "steel-demo", dependencies: ["SteelCore", "SteelMetal", "SteelDemos"]),
        // Compiles a loaded scene folder into the FPGS solver model (Documentation/SceneToModel.md).
        .target(name: "SteelScene", dependencies: ["SteelSceneIO", "SteelCore", "SteelMetal"]),
        .testTarget(name: "SteelCoreTests", dependencies: ["SteelCore"], exclude: ["Fixtures"]),
        .testTarget(name: "SteelMetalTests", dependencies: ["SteelCore", "SteelMetal", "SteelDemos", "SteelCollision"]),
        .testTarget(name: "SteelDemosTests", dependencies: ["SteelCore", "SteelMetal", "SteelDemos"]),
        .testTarget(name: "SteelSceneIOTests", dependencies: ["SteelSceneIO"], resources: [.copy("Fixtures")]),
        // The C ABI: CSteel holds the public header (steel.h), SteelC implements it in Swift.
        .target(name: "CSteel", path: "Sources/SteelC/CSteel"),
        .target(name: "SteelC", dependencies: ["CSteel", "SteelCore", "SteelMetal", "SteelCollision"], path: "Sources/SteelC/Swift"),
        // Compiler tests and the Newton golden replays (goldens are read in place from Conformance/golden).
        .testTarget(name: "SteelSceneTests", dependencies: ["SteelScene", "SteelSceneIO", "SteelCore", "SteelMetal"]),
        // Broad and narrow phase producing the solver's contact stream on the CPU and on Metal
        // (Documentation/Collision.md). Depends on SteelCore's contact ABI only, not on the solver.
        .target(name: "SteelCollision", dependencies: ["SteelCore"], resources: [.copy("Shaders")]),
        .testTarget(name: "SteelCollisionTests", dependencies: ["SteelCore", "SteelCollision"],
                    resources: [.copy("Fixtures")]),
        // Controllers (Documentation/Control.md): set-points, keyframes, baked-target playback, closures.
        .target(name: "SteelControl", dependencies: ["SteelMetal", "SteelScene", "SteelSceneIO"]),
        .testTarget(name: "SteelControlTests", dependencies: ["SteelControl", "SteelCore", "SteelMetal", "SteelScene", "SteelSceneIO"]),
    ],
    swiftLanguageVersions: [.v5]
)
