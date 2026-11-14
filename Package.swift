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
        .library(name: "SteelColored", targets: ["SteelColored"]),
        .library(name: "SteelSceneIO", targets: ["SteelSceneIO"]),
        // C ABI for the Python package (python/steel_metal): libSteelC.dylib.
        .library(name: "SteelC", type: .dynamic, targets: ["SteelC"]),
        .library(name: "SteelDemos", targets: ["SteelDemos"]),
        .executable(name: "steel-demo", targets: ["steel-demo"]),
        .executable(name: "steel-bench", targets: ["steel-bench"]),
        .executable(name: "steel-colored", targets: ["steel-colored"]),
        .library(name: "SteelScene", targets: ["SteelScene"]),
        .library(name: "SteelCollision", targets: ["SteelCollision"]),
        // The control seam: controllers that read state and write drive targets once per control step.
        .library(name: "SteelControl", targets: ["SteelControl"]),
        // Importers: URDF, MJCF and USD (USDA text) files to a SceneDescription.
        .library(name: "SteelAssets", targets: ["SteelAssets"]),
        // Optional Newton interop: scene folders (SteelSceneIO) to a SceneDescription.
        .library(name: "SteelNewtonScene", targets: ["SteelNewtonScene"]),
    ],
    targets: [
        .target(name: "SteelCore"),
        .target(name: "SteelMetal", dependencies: ["SteelCore"], resources: [.copy("Shaders")]),
        // The single-world latency step, in progress: its own kernels and data layout.
        .target(name: "SteelColored", resources: [.copy("Shaders")]),
        .executableTarget(name: "steel-colored", dependencies: ["SteelColored"]),
        .testTarget(name: "SteelColoredTests", dependencies: ["SteelColored"], resources: [.copy("Fixtures")]),
        // Reads the scene folders (scene.json + scene.bin) that Newton exports for steel-webgpu.
        .target(name: "SteelSceneIO"),
        // Headless demo scenes ported from avbd-metal's GPUSimDemos (rigid subset).
        .target(name: "SteelDemos", dependencies: ["SteelCore", "SteelMetal", "SteelControl", "SteelCollision", "SteelScene"]),
        .executableTarget(name: "steel-demo", dependencies: ["SteelCore", "SteelMetal", "SteelDemos"]),
        // Per-step and per-frame timing of demos and Newton scene folders (Documentation/Performance.md).
        .executableTarget(name: "steel-bench", dependencies: ["SteelCore", "SteelMetal", "SteelDemos", "SteelScene",
                                                              "SteelSceneIO", "SteelNewtonScene"],
                          path: "Tools/SteelBench"),
        // The native scene description and its compiler to the Steel model and the contact producer
        // (Documentation/Assets.md).
        .target(name: "SteelScene", dependencies: ["SteelCore", "SteelMetal", "SteelCollision"]),
        .target(name: "SteelAssets", dependencies: ["SteelScene", "SteelCore"]),
        .testTarget(name: "SteelAssetsTests", dependencies: ["SteelAssets", "SteelScene", "SteelCore", "SteelMetal", "SteelDemos"],
                    resources: [.copy("Fixtures")]),
        // Newton interop, separable from the rest (Documentation/Assets.md, "Newton scene folders"):
        // SteelSceneIO reads the folders, SteelNewtonScene converts them to a SceneDescription and
        // plays their baked targets; SteelNewtonSceneTests holds the golden replays and the
        // 42-scene coverage. Nothing outside these depends on them.
        .target(name: "SteelNewtonScene", dependencies: ["SteelSceneIO", "SteelScene", "SteelControl", "SteelMetal", "SteelCore"]),
        .testTarget(name: "SteelNewtonSceneTests", dependencies: ["SteelNewtonScene", "SteelSceneIO", "SteelScene", "SteelCore",
                                                                  "SteelMetal", "SteelControl", "SteelDemos"]),
        .testTarget(name: "SteelCoreTests", dependencies: ["SteelCore"], exclude: ["Fixtures"]),
        .testTarget(name: "SteelMetalTests", dependencies: ["SteelCore", "SteelMetal", "SteelDemos", "SteelCollision"]),
        .testTarget(name: "SteelDemosTests", dependencies: ["SteelCore", "SteelMetal", "SteelDemos"]),
        .testTarget(name: "SteelSceneIOTests", dependencies: ["SteelSceneIO"], resources: [.copy("Fixtures")]),
        // The C ABI: CSteel holds the public header (steel.h), SteelC implements it in Swift.
        .target(name: "CSteel", path: "Sources/SteelC/CSteel"),
        .target(name: "SteelC", dependencies: ["CSteel", "SteelCore", "SteelMetal", "SteelCollision", "SteelScene", "SteelAssets"],
                path: "Sources/SteelC/Swift"),
        // Compiler tests on native descriptions.
        .testTarget(name: "SteelSceneTests", dependencies: ["SteelScene", "SteelCore", "SteelMetal", "SteelCollision", "SteelDemos"]),
        // Broad and narrow phase producing the solver's contact stream on the CPU and on Metal
        // (Documentation/Collision.md). Depends on SteelCore's contact ABI only, not on the solver.
        .target(name: "SteelCollision", dependencies: ["SteelCore"], resources: [.copy("Shaders")]),
        .testTarget(name: "SteelCollisionTests", dependencies: ["SteelCore", "SteelCollision"],
                    resources: [.copy("Fixtures")]),
        // Controllers (Documentation/Control.md): set-points, keyframes, closures.
        .target(name: "SteelControl", dependencies: ["SteelMetal"]),
        .testTarget(name: "SteelControlTests", dependencies: ["SteelControl", "SteelCore", "SteelMetal"]),
    ],
    swiftLanguageVersions: [.v5]
)
