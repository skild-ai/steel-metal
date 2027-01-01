// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <optional>

namespace steel_ref {

/// Newton's restitution under `ImpactModel::SteelBias`:
/// A contact closing faster than `threshold` at the start of the step must leave
/// with at least `-restitution * start`; the rebound replaces its bias when the
/// contact touches or the free-flight prediction reaches the surface within the step.
/// `start` and `incident` are relative normal velocities (negative when closing).
inline std::optional<float> steel_rebound(
    float gap, float start, float incident, float restitution, float dt, float threshold
) noexcept {
    if (!(restitution > 0.0f) || !(start < -threshold)) {
        return std::nullopt;
    }
    const bool fires = (gap <= Options::kContactEndGapSlop) ||
                       (gap + dt * incident <= Options::kContactEndGapSlop);
    if (!fires) {
        return std::nullopt;
    }
    return -restitution * start;
}

/// Normal displacement/time (`pos_vel`) and terminal relative velocity (`end_vel`)
/// for an analytic collision event under `ImpactModel::AnalyticTargets`.
struct ImpactTarget {
    float pos_vel;
    float end_vel;
    bool has_rebound;
};

/// Exact mirror of `steelImpactTargets` in `SteelImpact.swift`.
/// Freezes J and the free acceleration over this substep, solves the quadratic
/// gap trajectory, sums any geometric bounce accumulation analytically under
/// compressive acceleration, and advances the remaining time after impact.
inline std::optional<ImpactTarget> impact_targets(
    float gap, float start, float predicted, float restitution, float dt, float threshold
) noexcept {
    const float phi = gap;
    // Do not turn arbitrary initial overlap into an unbounded retroactive collision.
    if (phi < 0.0f && start >= 0.0f) {
        return std::nullopt;
    }
    const float a = (predicted - start) / dt;
    const float discriminant = start * start - 2.0f * a * phi;
    if (!(discriminant >= 0.0f)) {
        return std::nullopt;
    }
    const float speed = std::sqrt(discriminant);
    const float denominator = speed - start;
    float impact_time = 0.0f;
    if (phi == 0.0f && start < 0.0f) {
        impact_time = 0.0f;
    } else if (denominator > 0.0f) {
        impact_time = 2.0f * phi / denominator;
    } else if (a < 0.0f && start > 0.0f) {
        impact_time = -2.0f * start / a;
    } else {
        return std::nullopt;
    }
    if (!(impact_time >= -dt && impact_time <= dt && (start + a * impact_time) < 0.0f)) {
        return std::nullopt;
    }
    // The threshold suppresses rebound, not the event's terminal-velocity correction.
    const float e = (speed > threshold) ? restitution : 0.0f;
    // A plastic collision in an earlier step is now a persistent contact.
    if (e == 0.0f && impact_time < 0.0f) {
        return std::nullopt;
    }
    float remaining = dt - impact_time;
    float bounce = e * speed;
    // Sum repeated returns under compressive acceleration analytically.
    if (a < 0.0f && remaining > -2.0f * bounce / a) {
        const float flight = -2.0f * bounce / a;
        if (e >= 1.0f) {
            remaining = std::fmod(remaining, flight);
        } else {
            const float total = flight / (1.0f - e);
            if (remaining >= total) {
                return ImpactTarget{-phi / dt, 0.0f, e > 0.0f};
            }
            const float n = std::max(0.0f, std::floor(std::log1p(-remaining / total) / std::log(e)));
            const float scale = std::pow(e, n);
            remaining -= total * (1.0f - scale);
            bounce *= scale;
        }
    }
    const float end_gap = std::max(0.0f, bounce * remaining + 0.5f * a * remaining * remaining);
    return ImpactTarget{
        (end_gap - phi) / dt,
        bounce + a * remaining,
        e > 0.0f,
    };
}

}  // namespace steel_ref
