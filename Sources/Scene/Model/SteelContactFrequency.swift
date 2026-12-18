// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Frequency-based normal contact parameterization (critically damped by default).
///
/// Maps a physical contact natural frequency `hertz` [Hz] to a closed-contact Baumgarte gain
/// `beta` and PGS normal weight `weight = a / (1 + a)` (equivalent diagonal regularization
/// `g = (1 - w) / w = 1 / a`). The effective frequency is capped by:
/// - the per-step Nyquist limit (`pi`),
/// - two cycles per shared collision sample (`4 * pi / sampleSubsteps`), and
/// - the PGS slow-mode stability bound for the step's sweep budget.
public enum SteelContactFrequency {
    /// Critically damped contact spring (`zeta = 1.0`).
    public static let criticalDampingRatio: Double = 1.0

    public struct Weights: Equatable, Sendable {
        public let contactBeta: Float
        public let weight: Float
        public let regularization: Float

        public init(contactBeta: Float, weight: Float, regularization: Float) {
            self.contactBeta = contactBeta
            self.weight = weight
            self.regularization = regularization
        }
    }

    /// Compute closed-contact `(contactBeta, weight, regularization)` from `hertz` [Hz].
    ///
    /// When `hertz <= 0` (or non-finite), returns rigid contact weights using `fallbackBeta`.
    public static func weights(
        hertz: Double,
        dt: Double,
        iterations: Int,
        velocityIterations: Int = 0,
        dampingRatio: Double = criticalDampingRatio,
        sampleSubsteps: Int = 1,
        fallbackBeta: Float = 0.2
    ) -> Weights {
        guard hertz.isFinite, hertz > 0, dt.isFinite, dt > 0, iterations > 0 else {
            return Weights(contactBeta: fallbackBeta, weight: 1, regularization: 0)
        }
        let samples = Double(max(sampleSubsteps, 1))
        var lo = 0.0
        var hi = min(.pi, 4.0 * .pi / samples, 2.0 * .pi * hertz * dt)
        let damping = 2.0 * max(dampingRatio, 0.0)
        let relax = Double(max(velocityIterations, 0))
        var x = hi
        for _ in 0..<55 {
            let a = x * (damping + x)
            let w = a / (1.0 + a)
            let retained = pow(w, Double(iterations))
            if x * x * retained <= a * (1.0 - retained) + relax {
                lo = x
                if lo == hi { break }
            } else {
                hi = x
            }
            x = 0.5 * (lo + hi)
        }
        if lo == 0.0 {
            return Weights(contactBeta: 0, weight: 0, regularization: .greatestFiniteMagnitude)
        }
        let a = lo * (damping + lo)
        let beta = Float(lo / (damping + lo))
        let w = Float(a / (1.0 + a))
        // Keep regularization consistent with float32 weight: 1 / (1 + g) == w.
        let g = w < 1.0 ? Float(1.0 / a) : 0.0
        return Weights(contactBeta: beta, weight: w, regularization: g)
    }

    /// Convert a legacy dimensionless `contact_regularization` (`g > 0`) at substep `dt`
    /// and Baumgarte gain `beta` to the critically-damped contact frequency in Hz with the
    /// same resting compression (`g_grav / (2 * pi * f)^2 == (g / beta) * g_grav * dt^2`).
    public static func hertzFromLegacyRegularization(_ g: Double, dt: Double, beta: Double = 0.2) -> Double {
        guard g.isFinite, g > 0, dt.isFinite, dt > 0, beta.isFinite, beta > 0 else { return 0 }
        return (beta / g).squareRoot() / (2.0 * .pi * dt)
    }
}
