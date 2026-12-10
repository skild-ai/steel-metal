// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene

extension SteelOptions {
    /// steel-metal's option values from before the defaults became Newton SolverSteel's,
    /// for tests that exercise those features (analytic impact targets, patch wrenches,
    /// warm starts, contact regularization). The integration is semi-implicit Euler either way.
    static var steelNative: SteelOptions {
        var o = SteelOptions()
        o.massMatrixRelativeLoad = 1.0e-5
        o.impactModel = .analyticTargets
        o.sleepRequiresPhysicalSupport = false
        o.sleepLinearSpeed = 0.004
        o.sleepAngularSpeed = 0.04
        o.sleepQuietTime = nil
        o.jointLimitActivationGap = .infinity
        o.jointLimitActivationSpeedScale = 0
        o.beta = 0.1
        o.contactRegularization = 0.01
        o.fuseJointVelocityLimits = false
        o.contactSpeculativeScale = 1.5
        o.velocityLimitActivationFraction = 0.9
        o.patchWrenchContacts = true
        o.maxDepenetrationVelocity = 1.0
        o.contactWarmStart = true
        o.frictionModel = .steelMetal
        return o
    }
}
