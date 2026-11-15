import Foundation
import SteelAssets
import SteelControl
import SteelScene
import SteelViewer

// An arm pushing a box: import a URDF, add a box to the scene, script the joints by name.
//
//   swift run -c release --package-path Viewer arm-push-box
//   swift run -c release --package-path Viewer arm-push-box --headless /tmp/push.png
//
// Documentation/Assets.md walks through it.

// 1. The arm, welded to the world, with the importer's default position drives.
guard let urdf = Bundle.module.url(forResource: "arm", withExtension: "urdf") else { fatalError("arm.urdf missing") }
var asset = try URDFImporter().load(urdf)

// 2. A 0.5 kg box on the floor in front of the arm, on a free joint.
let box = asset.scene.bodies.count
asset.scene.bodies.append(.box(name: "box", mass: 0.5, halfExtents: SIMD3(repeating: 0.07)))
asset.scene.joints.append(.free("box", child: box, pose: .translation(0.45, -0.3, 0.07)))
asset.scene.shapes.append(.init(name: "box", body: box, geometry: .box(halfExtents: SIMD3(repeating: 0.07))))

// 3. Keyframes on the named joints: reach out to the left of the box, lower the paddle, sweep
//    right through the box, lift.
let content = try SimulationContent.asset(asset, name: "arm-push-box") { compiled in
    let names = ["yaw", "shoulder", "elbow"]
    let dofs = names.compactMap { compiled.dof(ofJoint: $0) }
    return try KeyframeController(
        dofs: dofs,
        keyframes: [
            JointKeyframe(time: 0.0, positions: [0.0, 0.0, 0.0]),
            JointKeyframe(time: 1.0, positions: [0.3, 0.6, 1.2]),
            JointKeyframe(time: 2.0, positions: [0.3, 1.0, 1.5]),
            JointKeyframe(time: 4.0, positions: [-1.0, 1.0, 1.5]),
            JointKeyframe(time: 5.0, positions: [-1.0, 0.3, 0.6]),
        ])
}

let arguments = CommandLine.arguments.dropFirst()
if arguments.first == "--headless", let output = arguments.dropFirst().first {
    try MainActor.assumeIsolated {
        let stage = try ViewerStage.session(content, backend: .metal, playing: false)
        let files = try HeadlessCapture(stage: stage, width: 1280, height: 720).capture(
            frames: 300, to: URL(fileURLWithPath: output))
        print("wrote \(files.map(\.path).joined(separator: ", "))")
    }
} else {
    MainActor.assumeIsolated {
        do {
            let stage = try ViewerStage.session(content, backend: .metal, playing: true, concurrent: true)
            ViewerWindow.run(stage: stage, title: "arm-push-box — steel-viewer")
        } catch {
            print("arm-push-box: \(error)")
        }
    }
}
