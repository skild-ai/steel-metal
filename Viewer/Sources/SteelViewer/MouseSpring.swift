// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SteelCore
import SteelMetal
import SteelViewerRender

/// Which bodies the mouse spring may pull (the scene format's `mouse_drag`).
public enum DragPolicy: Equatable, Sendable {
    case none
    /// Free bodies and the links of articulations without drives.
    case undriven
    case all
}

/// A damped point spring pulling a body point towards a target, applied as joint-space forces
/// (`SteelCPUSolver.applyPointSpring`: J^T f at the grab point, including damping of its velocity).
///
/// It is re-evaluated before every solver substep while active. Gains follow avbd-metal's
/// explicit-spring stability bounds for the grabbed body's own mass m and the substep dt:
/// k = min(50 max(1, m), 0.2 m / dt^2), c = min(8 max(1, m), 0.5 m / dt), so light bodies do not
/// launch when grabbed.
public struct MouseSpring: Equatable, Sendable {
    /// Solver body (global index, world-major).
    public var body: Int
    /// Grab point in the body frame.
    public var localAnchor: F3
    /// Where the grab point is pulled, in the simulation frame.
    public var target: F3

    public init(body: Int, localAnchor: F3, target: F3) {
        self.body = body
        self.localAnchor = localAnchor
        self.target = target
    }

    /// The spring that pulls `pull`'s grab point towards its target.
    public init(_ pull: PointerPull) {
        self.init(body: pull.body, localAnchor: pull.localAnchor, target: pull.target)
    }

    /// Stiffness (N/m) and damping (N s/m) for a body of `mass` stepped with `dt`.
    public static func gains(mass: Float, dt: Float) -> (stiffness: Float, damping: Float) {
        (min(50 * max(1, mass), 0.2 * mass / (dt * dt)), min(8 * max(1, mass), 0.5 * mass / dt))
    }
}

extension SteelModel {
    /// Whether `policy` lets the mouse spring pull solver body `body`.
    func isDraggable(_ body: Int, policy: DragPolicy) -> Bool {
        guard (0..<bodyCount).contains(body), bodyMass[body] > 0 else { return false }
        switch policy {
        case .none: return false
        case .all: return true
        case .undriven:
            guard let joint = jointChild.firstIndex(of: Int32(body)) else { return false }
            let articulation = Int(jointArticulation[joint])
            let dofs = Int(articulationDofStart[articulation])..<Int(articulationDofStart[articulation + 1])
            return dofs.allSatisfy { targetKe[$0] == 0 && targetKd[$0] == 0 }
        }
    }
}
