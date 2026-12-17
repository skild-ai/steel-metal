// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

/// Continuous keyboard command for moving a robot arm's end-effector target and gripper.
public struct ArmControlInput: Equatable, Sendable {
    public static let zero = ArmControlInput()

    /// Desired world-space linear velocity of the end-effector target [m/s].
    public var linearVelocity: SIMD3<Float>
    /// Desired world-space angular velocity of the end-effector target [rad/s].
    public var angularVelocity: SIMD3<Float>
    /// Gripper closure rate in [-1, 1] (+1 squeezes/closes, -1 releases/opens).
    public var gripperVelocity: Float
    /// Precision modifier (Shift) scales velocities for fine positioning.
    public var precision: Bool

    public init(
        linearVelocity: SIMD3<Float> = .zero,
        angularVelocity: SIMD3<Float> = .zero,
        gripperVelocity: Float = 0,
        precision: Bool = false
    ) {
        self.linearVelocity = linearVelocity
        self.angularVelocity = angularVelocity
        self.gripperVelocity = gripperVelocity
        self.precision = precision
    }

    public var isZero: Bool {
        simd_length_squared(linearVelocity) == 0
            && simd_length_squared(angularVelocity) == 0
            && gripperVelocity == 0
    }
}

/// One-shot keyboard actions for the interactive arm controller.
public enum ArmControlAction: Equatable, Sendable {
    /// Toggle gripper between open and squeezed/closed (`G`).
    case toggleGripper
    /// Re-sync target pose to the arm's current end-effector pose (`X`).
    case resyncTarget
    /// Cycle to the next detected arm when multiple arms are present (`Tab`).
    case cycleArm
}

/// Snapshot of the viewer's interactive arm controller for HUD display.
public struct ArmControlStatus: Equatable, Sendable {
    public var armName: String
    public var armIndex: Int
    public var armCount: Int
    public var active: Bool
    public var hasGripper: Bool
    public var targetPosition: SIMD3<Float>
    /// Normalized gripper closure in [0, 1] (0 = open, 1 = squeezed/closed).
    public var gripperClosure: Float

    public init(
        armName: String,
        armIndex: Int,
        armCount: Int,
        active: Bool,
        hasGripper: Bool,
        targetPosition: SIMD3<Float>,
        gripperClosure: Float
    ) {
        self.armName = armName
        self.armIndex = armIndex
        self.armCount = armCount
        self.active = active
        self.hasGripper = hasGripper
        self.targetPosition = targetPosition
        self.gripperClosure = gripperClosure
    }
}

/// Pure key-to-command mapping for interactive arm teleoperation:
/// - `W`/`S`: end-effector forward / backward (camera horizontal plane)
/// - `A`/`D`: end-effector left / right (camera horizontal plane)
/// - `E`/`Q`: end-effector up / down (world Z)
/// - `F`/`R`: squeeze (close) / release (open) gripper
/// - `G`: toggle gripper open/closed
/// - `I`/`K`, `J`/`L`, `U`/`O`: end-effector pitch, yaw, roll
/// - `X`: re-sync target to current end-effector pose
/// - `Tab`: cycle active arm (when >1 arm is present)
/// - `Shift`: precision (slow) mode
public enum ArmKeyMapping {
    /// Default end-effector translation speed [m/s].
    public static let defaultLinearSpeed: Float = 0.35
    /// Default end-effector orientation speed [rad/s].
    public static let defaultAngularSpeed: Float = 1.4
    /// Default gripper closure speed [normalized units/s].
    public static let defaultGripperSpeed: Float = 1.5
    /// Precision scale when Shift is held.
    public static let precisionScale: Float = 0.3

    private static let movementKeys: Set<String> = [
        "w", "a", "s", "d", "q", "e",
        "r", "f",
        "i", "j", "k", "l", "u", "o",
    ]

    public static func isMovementKey(_ key: String) -> Bool {
        movementKeys.contains(key.lowercased())
    }

    /// Returns a one-shot action for `key` (lowercased characters) or `keyCode` (48 = Tab).
    public static func action(for key: String, keyCode: UInt16 = 0) -> ArmControlAction? {
        if keyCode == 48 || key == "\t" { return .cycleArm }
        switch key.lowercased() {
        case "g": return .toggleGripper
        case "x": return .resyncTarget
        default: return nil
        }
    }

    /// Maps currently held lowercase keys and the active camera orbit into a world-space `ArmControlInput`.
    public static func input(
        heldKeys: Set<String>,
        camera: VisualCamera,
        precision: Bool
    ) -> ArmControlInput {
        let viewForward = camera.target - camera.eye
        let rawHoriz = SIMD3<Float>(viewForward.x, viewForward.y, 0)
        let forward: SIMD3<Float> =
            simd_length_squared(rawHoriz) > 1e-6 ? simd_normalize(rawHoriz) : SIMD3(0, 1, 0)
        let up = SIMD3<Float>(0, 0, 1)
        let right = simd_normalize(simd_cross(forward, up))

        var linDir = SIMD3<Float>.zero
        if heldKeys.contains("w") { linDir += forward }
        if heldKeys.contains("s") { linDir -= forward }
        if heldKeys.contains("d") { linDir += right }
        if heldKeys.contains("a") { linDir -= right }
        if heldKeys.contains("e") { linDir += up }
        if heldKeys.contains("q") { linDir -= up }
        if simd_length_squared(linDir) > 1e-6 {
            linDir = simd_normalize(linDir)
        }

        var angDir = SIMD3<Float>.zero
        if heldKeys.contains("j") { angDir += up }
        if heldKeys.contains("l") { angDir -= up }
        if heldKeys.contains("i") { angDir += right }
        if heldKeys.contains("k") { angDir -= right }
        if heldKeys.contains("u") { angDir -= forward }
        if heldKeys.contains("o") { angDir += forward }
        if simd_length_squared(angDir) > 1e-6 {
            angDir = simd_normalize(angDir)
        }

        var grip: Float = 0
        if heldKeys.contains("f") { grip += 1 }
        if heldKeys.contains("r") { grip -= 1 }

        let scale: Float = precision ? precisionScale : 1
        return ArmControlInput(
            linearVelocity: linDir * (defaultLinearSpeed * scale),
            angularVelocity: angDir * (defaultAngularSpeed * scale),
            gripperVelocity: grip * (defaultGripperSpeed * scale),
            precision: precision
        )
    }
}
