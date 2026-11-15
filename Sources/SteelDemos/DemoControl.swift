import SteelControl
import SteelCore
import SteelMetal

extension DemoCatalogEntry {
    /// The controller this demo runs with when nothing else drives it, or nil for a passive demo.
    ///
    /// Of the ported avbd-metal demos only `actuatorload` is actuated, by constant servo targets
    /// authored in the scene; its controller holds those same set-points, so it behaves exactly as
    /// authored while making the actuation replaceable. avbd-metal's only scripted demo (`meshgrasp`)
    /// was not ported. `armsweep` is a steel-metal addition that plays keyframes.
    ///
    /// - Parameters:
    ///   - scene: the scene `compiled` was built from (`makeScene`).
    ///   - compiled: the compiled model the controller will drive.
    public func makeDefaultController(scene: PhysicsScene, compiled: SteelCompiledScene) throws -> Controller? {
        let motors = scene.joints.filter { $0.motorTorque > 0 }
        switch name {
        case "actuatorload":
            return try SetPointController(
                dofs: try motors.map { try compiled.dof(driving: $0.bodyB) },
                positions: motors.map(\.motorTarget))
        case "armsweep":
            return try KeyframeController(
                dofs: try motors.map { try compiled.dof(driving: $0.bodyB) },
                keyframes: Demos.armSweepKeyframes, interpolation: .smooth, loops: true)
        default:
            return nil
        }
    }
}

extension SteelCompiledScene {
    /// The per-world dof of the single-dof joint that attaches scene body `sceneBody` to its parent.
    public func dof(driving sceneBody: Int) throws -> Int {
        guard let body = bodyMap.steelBodyOfSceneBody[sceneBody],
            let joint = model.jointChild.firstIndex(of: Int32(body))
        else {
            throw ControlError.invalid(
                controller: "demo controller", "scene body \(sceneBody) has no joint in the compiled model")
        }
        let start = Int(model.jointQdStart[joint]), end = Int(model.jointQdStart[joint + 1])
        guard end - start == 1 else {
            throw ControlError.invalid(
                controller: "demo controller", "the joint of scene body \(sceneBody) has \(end - start) dofs, not 1")
        }
        return start
    }
}
