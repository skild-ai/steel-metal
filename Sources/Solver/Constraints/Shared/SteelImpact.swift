// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

/// Newton's restitution under `SteelImpactModel.steelBias` (kernels.py
/// `contact_rebound_velocity`, `contact_restitution_fires`): a contact
/// closing faster than the threshold at the start of the step must leave with
/// at least `-e * start`; the rebound replaces its bias when the contact
/// touches or the free-flight prediction reaches the surface within the step.
/// `start` and `incident` are relative normal velocities (negative closing),
/// at the step start and of the unconstrained prediction. Returns the rebound
/// speed, or nil. Metal: `steel_rebound`.
func steelSteelRebound(
    gap: Float, start: Float, incident: Float, restitution: Float,
    dt: Float, threshold: Float
) -> Float? {
    guard restitution > 0, start < -threshold else { return nil }
    let fires = gap <= SteelOptions.contactEndGapSlop || gap + dt * incident <= SteelOptions.contactEndGapSlop
    return fires ? -restitution * start : nil
}

struct SteelImpactTarget {
    let velocity: SIMD2<Float>
    let hasRebound: Bool
}

/// Normal displacement/time and terminal relative velocity for a collision
/// event. Freeze J and the free acceleration over this substep, solve the
/// quadratic gap trajectory, then advance only the remaining time after impact.
/// This is exact for constant-acceleration translation against a fixed plane;
/// articulation/contact-frame evolution retains the solver's local linearization.
func steelImpactTargets(
    gap: Float, start: Float, predicted: Float,
    restitution e: Float, dt: Float,
    threshold: Float
) -> SteelImpactTarget? {
    let phi = gap
    // A narrowphase may report the event one substep late. Reconstruct that
    // recent crossing, including its missed displacement, but do not turn
    // arbitrary initial overlap into an unbounded retroactive collision.
    if phi < 0 && start >= 0 { return nil }
    let a = (predicted - start) / dt
    let discriminant = start * start - 2 * a * phi
    guard discriminant >= 0 else { return nil }
    let speed = sqrt(discriminant)
    let denominator = speed - start
    let impactTime: Float
    if phi == 0 && start < 0 {
        impactTime = 0
    } else if denominator > 0 {
        impactTime = 2 * phi / denominator
    } else if a < 0 && start > 0 {
        impactTime = -2 * start / a
    } else {
        return nil
    }
    guard impactTime >= -dt, impactTime <= dt,
        start + a * impactTime < 0
    else { return nil }
    // The threshold suppresses rebound, not the event's terminal-velocity
    // correction. Plastic impacts also have different displacement/velocity.
    let restitution = speed > threshold ? e : 0
    // A plastic collision in an earlier step is now a persistent contact.
    // Its overlap uses the solver's bounded recovery, not a reconstructed kick.
    if restitution == 0 && impactTime < 0 { return nil }
    var remaining = dt - impactTime
    var bounce = restitution * speed
    // Repeated returns under a compressive acceleration can occur for small
    // restitution. Sum their geometric flight times analytically (including
    // the inelastic accumulation point), rather than retrying without a bound.
    if a < 0 && remaining > -2 * bounce / a {
        let flight = -2 * bounce / a
        if restitution >= 1 {
            remaining.formTruncatingRemainder(dividingBy: flight)
        } else {
            let total = flight / (1 - restitution)
            if remaining >= total {
                return SteelImpactTarget(velocity: SIMD2(-phi / dt, 0), hasRebound: restitution > 0)
            }
            let n = max(0, floor(log1p(-remaining / total) / log(restitution)))
            let scale = pow(restitution, n)
            remaining -= total * (1 - scale)
            bounce *= scale
        }
    }
    let endGap = max(0, bounce * remaining + 0.5 * a * remaining * remaining)
    return SteelImpactTarget(
        velocity: SIMD2((endGap - phi) / dt, bounce + a * remaining),
        hasRebound: restitution > 0)
}
