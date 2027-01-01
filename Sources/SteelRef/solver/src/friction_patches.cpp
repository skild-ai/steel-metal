// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/constraints/friction_patches.hpp"
#include "steel_ref/constraints/row_assembly.hpp"
#include "runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace steel_ref {

namespace {

using detail::shape_table_offset;

inline bool friction_frame_flipped(int32_t body_a, int32_t body_b) noexcept {
    const int64_t key_a = body_a >= 0 ? static_cast<int64_t>(body_a)
                                      : std::numeric_limits<int64_t>::max();
    const int64_t key_b = body_b >= 0 ? static_cast<int64_t>(body_b)
                                      : std::numeric_limits<int64_t>::max();
    return key_a > key_b;
}

inline bool lexicographic_precedes(const Vec3f& p, const Vec3f& q) noexcept {
    return p.x < q.x || (p.x == q.x && (p.y < q.y || (p.y == q.y && p.z < q.z)));
}

/// Exact mirror of `projectedSquareAxis` in `SteelFrictionPatches.swift`.
/// A projected square's long axis is the intersection of the incident and tangent planes.
Vec3f projected_square_axis(
    const std::vector<Vec3f>& centers,
    const std::vector<float>& gaps,
    const std::vector<int32_t>& corners,
    const Vec3f& normal,
    const Vec3f& axis
) noexcept {
    const int32_t base = corners[0];
    const float ulp = std::numeric_limits<float>::epsilon();
    const float tolerance = 32.0f * ulp;
    constexpr float kSigns[2] = {0.5f, -0.5f};
    for (float sign : kSigns) {
        Vec3f edges[3];
        float lengths[3];
        int diagonal = 0;
        for (int i = 0; i < 3; ++i) {
            const int32_t ci = corners[static_cast<size_t>(i + 1)];
            edges[i] = centers[static_cast<size_t>(ci)] - centers[static_cast<size_t>(base)] +
                       (sign * (gaps[static_cast<size_t>(ci)] - gaps[static_cast<size_t>(base)])) * normal;
            lengths[i] = length_sq(edges[i]);
            if (lengths[i] > lengths[diagonal]) {
                diagonal = i;
            }
        }
        const Vec3f& u = edges[(diagonal + 1) % 3];
        const Vec3f& v = edges[(diagonal + 2) % 3];
        const float size = lengths[diagonal];
        if (!(size > 0.0f)) continue;
        if (length_sq(u + v - edges[diagonal]) > tolerance * tolerance * size) continue;
        if (std::fabs(dot(u, v)) > tolerance * size) continue;
        if (std::fabs(length_sq(u) - length_sq(v)) > tolerance * size) continue;
        const Vec3f direction = cross(cross(u, v), normal);
        if (!(length_sq(direction) > ulp * size * size)) continue;
        return normalized(direction) * (dot(direction, axis) < 0.0f ? -1.0f : 1.0f);
    }
    return axis;
}

struct LocalRegion {
    std::vector<int32_t> members;
    int32_t anchor_count = 0;
    int32_t anchor_contact[2] = {-1, -1};
    Vec3f anchor_location[2] = {Vec3f::zero(), Vec3f::zero()};
    bool carry_only = false;
};

float compute_body_patch_radius(
    const ModelData& m, const Workspace& ws, int32_t world, int32_t body, bool external
) noexcept {
    if (body < 0 || body >= m.body_count) {
        return 1.0e10f;
    }
    const size_t bi = static_cast<size_t>(body);
    auto with_non_colliding = [&](float r) noexcept -> float {
        if (bi < m.non_colliding_patch_radii.size()) {
            return std::max(r, m.non_colliding_patch_radii[bi]);
        }
        return r;
    };
    if (external) {
        if (bi < ws.external_patch_radii.size()) {
            return with_non_colliding(ws.external_patch_radii[bi]);
        }
        // Fallback when workspace external_patch_radii was not pre-populated.
        const size_t n_shapes = m.contact_body_of_shape.size();
        if (n_shapes > 0 && !m.contact_patch_leaves.empty()) {
            const int32_t per_world = m.contact_body_of_shape_is_global
                ? 0
                : (m.body_count / std::max(m.world_count, 1));
            const size_t base = (m.contact_body_of_shape_is_global ||
                                 m.contact_patch_leaves.size() == n_shapes)
                ? 0
                : static_cast<size_t>(world) * n_shapes;
            float max_r = 0.0f;
            for (size_t s = 0; s < n_shapes; ++s) {
                const int32_t owner = m.contact_body_of_shape[s];
                if (owner < 0) continue;
                const int32_t owner_global = m.contact_body_of_shape_is_global
                    ? owner
                    : (owner + world * per_world);
                if (owner_global != body) continue;
                const size_t leaf_idx = base + s;
                if (leaf_idx >= m.contact_patch_leaves.size()) continue;
                const auto& leaf = m.contact_patch_leaves[leaf_idx];
                if (leaf.radius > 0.0f) {
                    max_r = std::max(max_r, length(leaf.center) + leaf.radius);
                }
            }
            if (max_r > 0.0f) {
                return with_non_colliding(max_r);
            }
        }
    }
    if (bi < ws.body_radius.size()) {
        return with_non_colliding(ws.body_radius[bi]);
    }
    return with_non_colliding(bi < m.body_shape.size() ? m.body_shape[bi].patch_radius() : 0.0f);
}

}  // namespace

bool is_free_rigid_or_static(const ModelData& m, int32_t body) noexcept {
    return body < 0 || m.uses_free_rigid_route(body);
}

Vec2f free_rigid_angular_friction(const ModelData& m, const ContactPoint& c) noexcept {
    if (!is_free_rigid_or_static(m, c.body_a) || !is_free_rigid_or_static(m, c.body_b)) {
        return Vec2f::zero();
    }
    const size_t shape_count = m.contact_body_of_shape.size();
    const size_t ang_offset = shape_table_offset(
        m.contact_shape_angular_friction.size(), shape_count, c.world, m.world_count);

    auto side = [&](int32_t body, int32_t shape) noexcept -> Vec2f {
        if (c.external && shape >= 0 && !m.contact_shape_angular_friction.empty()) {
            const size_t idx = ang_offset + static_cast<size_t>(shape);
            if (idx < m.contact_shape_angular_friction.size()) {
                return m.contact_shape_angular_friction[idx];
            }
        }
        if (body >= 0 && static_cast<size_t>(body) < m.body_angular_friction.size()) {
            return m.body_angular_friction[static_cast<size_t>(body)];
        }
        if (body <= -2) {
            const size_t k = static_cast<size_t>(-2 - body);
            return k < m.static_angular_friction.size() ? m.static_angular_friction[k] : Vec2f::zero();
        }
        return m.ground_angular_friction;
    };

    const Vec2f sa = side(c.body_a, c.shape_a);
    const Vec2f sb = side(c.body_b, c.shape_b);
    return Vec2f(
        std::max(std::max(sa.x, sb.x), 0.0f),
        std::max(std::max(sa.y, sb.y), 0.0f));
}

FrictionPairKey make_friction_pair(
    const ModelData& m, const ContactPoint& c, bool& out_flipped
) noexcept {
    out_flipped = friction_frame_flipped(c.body_a, c.body_b);
    const int32_t a = out_flipped ? c.body_b : c.body_a;
    const int32_t b = out_flipped ? c.body_a : c.body_b;
    int32_t static_shape = -1;
    if (b < 0) {
        if (c.external) {
            static_shape = out_flipped ? c.shape_a : c.shape_b;
        } else {
            const int32_t s = out_flipped ? c.shape_a : c.shape_b;
            static_shape = (s >= 0) ? s : m.built_in_shape_id(b);
        }
    }
    return FrictionPairKey{c.world, a, b < 0 ? -1 : b, static_shape};
}

std::vector<FrictionPatchRegion> build_friction_patches(
    const ModelData& m, const Options& opt,
    const std::vector<ContactPoint>& contacts, Workspace& ws
) {
    using T = FrictionPatchTolerance;

    auto previous_patches = std::move(ws.friction_patch_history);
    ws.friction_patch_history.clear();

    std::vector<FrictionPatchRegion> out_regions;
    if (contacts.empty()) {
        return out_regions;
    }

    // Group contacts by canonical FrictionPairKey in deterministic first-seen order.
    std::unordered_map<FrictionPairKey, std::vector<int32_t>, FrictionPairKeyHash> groups;
    std::vector<FrictionPairKey> pair_order;
    groups.reserve(contacts.size());
    for (int32_t idx = 0; idx < static_cast<int32_t>(contacts.size()); ++idx) {
        bool flipped = false;
        const FrictionPairKey pair = make_friction_pair(m, contacts[static_cast<size_t>(idx)], flipped);
        auto it = groups.find(pair);
        if (it == groups.end()) {
            pair_order.push_back(pair);
            it = groups.emplace(pair, std::vector<int32_t>{}).first;
        }
        it->second.push_back(idx);
    }

    auto world_point = [&](int32_t body, const Vec3f& p) noexcept -> Vec3f {
        return body >= 0 ? ws.body_q[static_cast<size_t>(body)].point(p) : p;
    };
    auto local_point = [&](int32_t body, const Vec3f& p) noexcept -> Vec3f {
        return body >= 0 ? ws.body_q[static_cast<size_t>(body)].inv_point(p) : p;
    };
    auto world_vector = [&](int32_t body, const Vec3f& v) noexcept -> Vec3f {
        return body >= 0 ? ws.body_q[static_cast<size_t>(body)].vector(v) : v;
    };
    auto local_vector = [&](int32_t body, const Vec3f& v) noexcept -> Vec3f {
        return body >= 0 ? ws.body_q[static_cast<size_t>(body)].rot.act_inv(v) : v;
    };

    const FrictionPatchHistory empty_history{};
    const float support_gap_limit = std::max(opt.contact_margin, 0.0f);
    const size_t leaf_count = m.contact_body_of_shape.size();

    for (const FrictionPairKey& pair : pair_order) {
        const auto& pair_indices = groups[pair];
        const int32_t count = static_cast<int32_t>(pair_indices.size());
        const bool external = contacts[static_cast<size_t>(pair_indices[0])].external;
        const int32_t a = pair.body_a;
        const int32_t b = pair.body_b;

        const float r = std::max(
            std::min(
                compute_body_patch_radius(m, ws, pair.world, a, external),
                compute_body_patch_radius(m, ws, pair.world, b, external)),
            T::kMinimumRadius);

        const size_t leaf_base =
            (leaf_count > 0 && m.contact_patch_leaves.size() == leaf_count)
                ? 0
                : static_cast<size_t>(pair.world) * leaf_count;

        auto get_leaf = [&](int32_t shape) noexcept -> const ContactPatchLeaf* {
            if (shape < 0 || leaf_count == 0) return nullptr;
            const size_t idx = leaf_base + static_cast<size_t>(shape);
            if (idx >= m.contact_patch_leaves.size()) return nullptr;
            return &m.contact_patch_leaves[idx];
        };

        auto side_adjacent = [&](int32_t x, int32_t y, int32_t body) noexcept -> bool {
            if (x == y) return true;
            if (body < 0) return false;
            const ContactPatchLeaf* lp = get_leaf(x);
            const ContactPatchLeaf* lq = get_leaf(y);
            if (!lp || !lq) return false;
            const float sum = lp->radius + lq->radius;
            return length_sq(lp->center - lq->center) <= (1.0f + 1.0e-5f) * sum * sum;
        };

        auto shapes_adjacent = [&](bool has_l, int32_t lx, int32_t ly,
                                   bool has_r, int32_t rx, int32_t ry) noexcept -> bool {
            if (!has_l || !has_r) return has_l == has_r;
            return side_adjacent(lx, rx, a) && side_adjacent(ly, ry, b);
        };

        std::vector<uint8_t> flipped(static_cast<size_t>(count), 0);
        std::vector<uint8_t> has_shapes(static_cast<size_t>(count), 0);
        std::vector<int32_t> shape_x(static_cast<size_t>(count), -1);
        std::vector<int32_t> shape_y(static_cast<size_t>(count), -1);
        std::vector<Vec2f> material(static_cast<size_t>(count), Vec2f::zero());
        std::vector<Vec2f> angular(static_cast<size_t>(count), Vec2f::zero());
        std::vector<Vec3f> normals(static_cast<size_t>(count), Vec3f::zero());
        std::vector<Vec3f> centers(static_cast<size_t>(count), Vec3f::zero());
        std::vector<Vec3f> witness_a(static_cast<size_t>(count), Vec3f::zero());
        std::vector<Vec3f> witness_b(static_cast<size_t>(count), Vec3f::zero());
        std::vector<float> gaps(static_cast<size_t>(count), 0.0f);
        std::vector<float> mus(static_cast<size_t>(count), 0.0f);

        float min_gap = std::numeric_limits<float>::infinity();
        for (int32_t c = 0; c < count; ++c) {
            const size_t cu = static_cast<size_t>(c);
            const ContactPoint& cp = contacts[static_cast<size_t>(pair_indices[cu])];
            const bool fl = friction_frame_flipped(cp.body_a, cp.body_b);
            flipped[cu] = fl ? 1 : 0;
            if (cp.external) {
                has_shapes[cu] = 1;
                shape_x[cu] = fl ? cp.shape_b : cp.shape_a;
                shape_y[cu] = fl ? cp.shape_a : cp.shape_b;
            }
            Vec2f mat(cp.mu, cp.mu);
            if (has_shapes[cu]) {
                const ContactPatchLeaf* lx = get_leaf(shape_x[cu]);
                const ContactPatchLeaf* ly = get_leaf(shape_y[cu]);
                if (lx && ly) {
                    mat = Vec2f(lx->dynamic_friction, ly->dynamic_friction);
                }
            }
            material[cu] = mat;
            angular[cu] = free_rigid_angular_friction(m, cp);
            normals[cu] = fl ? cp.normal : -cp.normal;
            centers[cu] = 0.5f * (cp.point_a + cp.point_b);
            witness_a[cu] = fl ? cp.point_b : cp.point_a;
            witness_b[cu] = fl ? cp.point_a : cp.point_b;
            gaps[cu] = dot(-cp.normal, cp.point_a - cp.point_b);
            mus[cu] = cp.mu;
            if (gaps[cu] < min_gap) {
                min_gap = gaps[cu];
            }
        }

        const float anchor_gap = std::max(count > 0 ? min_gap : 0.0f, 0.0f) + 0.01f * r;
        std::vector<uint8_t> eligible(static_cast<size_t>(count), 0);
        for (int32_t c = 0; c < count; ++c) {
            eligible[static_cast<size_t>(c)] = (gaps[static_cast<size_t>(c)] <= anchor_gap) ? 1 : 0;
        }

        // Partition contacts into compatible regions (`steelFrictionRegions`).
        auto compatible = [&](int32_t seed, int32_t c) noexcept -> bool {
            const size_t su = static_cast<size_t>(seed);
            const size_t cu = static_cast<size_t>(c);
            const Vec3f d = centers[cu] - centers[su];
            if (dot(normals[su], normals[cu]) < T::kNormalCosine) return false;
            if (mus[su] != mus[cu]) return false;
            if (external) {
                if (material[su].x != material[cu].x || material[su].y != material[cu].y ||
                    angular[su].x != angular[cu].x || angular[su].y != angular[cu].y) {
                    return false;
                }
            }
            if (std::fabs(dot(d, normals[su])) > T::kPlaneOffset * r) return false;
            if (length_sq(d) > T::kRegionRadiusSquared * r * r) return false;
            return true;
        };

        std::vector<int32_t> owner(static_cast<size_t>(count), -1);
        std::vector<LocalRegion> local_regions;
        for (int32_t seed = 0; seed < count; ++seed) {
            if (owner[static_cast<size_t>(seed)] >= 0) continue;
            owner[static_cast<size_t>(seed)] = seed;
            std::vector<int32_t> members{seed};
            if (external) {
                std::vector<int32_t> candidates;
                for (int32_t c = seed + 1; c < count; ++c) {
                    if (owner[static_cast<size_t>(c)] < 0 && compatible(seed, c)) {
                        candidates.push_back(c);
                    }
                }
                size_t cursor = 0;
                while (cursor < members.size()) {
                    const int32_t src = members[cursor++];
                    const size_t sru = static_cast<size_t>(src);
                    for (int32_t c : candidates) {
                        const size_t cu = static_cast<size_t>(c);
                        if (owner[cu] < 0 &&
                            shapes_adjacent(has_shapes[sru] != 0, shape_x[sru], shape_y[sru],
                                            has_shapes[cu] != 0, shape_x[cu], shape_y[cu])) {
                            owner[cu] = seed;
                            members.push_back(c);
                        }
                    }
                }
                std::sort(members.begin(), members.end());
            } else {
                for (int32_t c = seed + 1; c < count; ++c) {
                    if (owner[static_cast<size_t>(c)] < 0 && compatible(seed, c)) {
                        owner[static_cast<size_t>(c)] = seed;
                        members.push_back(c);
                    }
                }
            }

            std::vector<int32_t> eligible_members;
            for (int32_t c : members) {
                if (eligible[static_cast<size_t>(c)]) {
                    eligible_members.push_back(c);
                }
            }
            const bool carry_only = eligible_members.empty();
            const auto& footprint = carry_only ? members : eligible_members;

            int32_t first = seed;
            if (!carry_only) {
                first = footprint[0];
                for (size_t i = 1; i < footprint.size(); ++i) {
                    if (lexicographic_precedes(
                            centers[static_cast<size_t>(footprint[i])],
                            centers[static_cast<size_t>(first)])) {
                        first = footprint[i];
                    }
                }
            }
            int32_t second = first;
            float separation = 0.0f;
            for (int32_t c : footprint) {
                const float dist = length_sq(
                    centers[static_cast<size_t>(c)] - centers[static_cast<size_t>(first)]);
                if (dist > separation) {
                    separation = dist;
                    second = c;
                }
            }
            const int32_t anchor_count =
                (separation > T::kTwoAnchorSeparation * r * r) ? 2 : 1;
            Vec3f location0 = centers[static_cast<size_t>(first)];
            Vec3f location1 = centers[static_cast<size_t>(second)];

            if (anchor_count == 2 && !carry_only) {
                const Vec3f origin = location0;
                const Vec3f normal = normals[static_cast<size_t>(seed)];
                Vec3f t0, t1;
                newton_tangent_basis(normal, t0, t1);
                double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, syy = 0.0;
                Vec3d sum_center = Vec3d::zero();
                for (int32_t c : footprint) {
                    const Vec3f& cp_center = centers[static_cast<size_t>(c)];
                    const Vec3f offset = cp_center - origin;
                    const double x = static_cast<double>(dot(offset, t0));
                    const double y = static_cast<double>(dot(offset, t1));
                    sx += x;
                    sy += y;
                    sxx += x * x;
                    sxy += x * y;
                    syy += y * y;
                    sum_center += Vec3d(cp_center.x, cp_center.y, cp_center.z);
                }
                const double n_d = static_cast<double>(footprint.size());
                const float xx = static_cast<float>(sxx - sx * sx / n_d);
                const float xy = static_cast<float>(sxy - sx * sy / n_d);
                const float yy = static_cast<float>(syy - sy * sy / n_d);
                const float spread = std::sqrt((xx - yy) * (xx - yy) + 4.0f * xy * xy);
                if (spread > T::kIsotropicSpread * (xx + yy)) {
                    const float largest = 0.5f * (xx + yy + spread);
                    Vec2f axis2 = (xx >= yy) ? Vec2f(largest - yy, xy) : Vec2f(xy, largest - xx);
                    const float axis2_len = length(axis2);
                    if (axis2_len > 0.0f) {
                        axis2 = axis2 * (1.0f / axis2_len);
                    }
                    Vec3f axis = axis2.x * t0 + axis2.y * t1;
                    if (footprint.size() == 4 &&
                        spread < std::sqrt(std::numeric_limits<float>::epsilon()) * (xx + yy)) {
                        axis = projected_square_axis(centers, gaps, footprint, normal, axis);
                    }
                    float low = 1.0e30f;
                    float high = -1.0e30f;
                    for (int32_t c : footprint) {
                        const float proj = dot(centers[static_cast<size_t>(c)] - origin, axis);
                        if (proj < low) {
                            low = proj;
                            first = c;
                        }
                        if (proj > high) {
                            high = proj;
                            second = c;
                        }
                    }
                    const Vec3f centroid(
                        static_cast<float>(sum_center.x / n_d),
                        static_cast<float>(sum_center.y / n_d),
                        static_cast<float>(sum_center.z / n_d));
                    location0 = centroid + dot(centers[static_cast<size_t>(first)] - centroid, axis) * axis;
                    location1 = centroid + dot(centers[static_cast<size_t>(second)] - centroid, axis) * axis;
                    Vec3f across = cross(normal, axis);
                    across = normalized(across - axis * dot(across, axis));
                    Vec3d sum0 = Vec3d::zero();
                    Vec3d sum1 = Vec3d::zero();
                    int32_t count0 = 0;
                    int32_t count1 = 0;
                    const float tol = std::max(
                        T::kSupportEdgeMinimum * r,
                        T::kSupportEdgeFraction * (high - low));
                    for (int32_t c : footprint) {
                        const Vec3f& cp_center = centers[static_cast<size_t>(c)];
                        const float proj = dot(cp_center - origin, axis);
                        if (proj <= low + tol) {
                            sum0 += Vec3d(cp_center.x, cp_center.y, cp_center.z);
                            ++count0;
                        }
                        if (proj >= high - tol) {
                            sum1 += Vec3d(cp_center.x, cp_center.y, cp_center.z);
                            ++count1;
                        }
                    }
                    const Vec3f end0(
                        static_cast<float>(sum0.x / static_cast<double>(count0)),
                        static_cast<float>(sum0.y / static_cast<double>(count0)),
                        static_cast<float>(sum0.z / static_cast<double>(count0)));
                    const Vec3f end1(
                        static_cast<float>(sum1.x / static_cast<double>(count1)),
                        static_cast<float>(sum1.y / static_cast<double>(count1)),
                        static_cast<float>(sum1.z / static_cast<double>(count1)));
                    location0 += dot(end0 - centroid, across) * across;
                    location1 += dot(end1 - centroid, across) * across;
                    location0 += dot(end0 - centroid, normal) * normal;
                    location1 += dot(end1 - centroid, normal) * normal;
                }
            }

            LocalRegion lr;
            lr.members = std::move(members);
            lr.anchor_count = anchor_count;
            lr.anchor_contact[0] = first;
            lr.anchor_location[0] = location0;
            if (anchor_count == 2) {
                lr.anchor_contact[1] = second;
                lr.anchor_location[1] = location1;
            }
            lr.carry_only = carry_only;
            local_regions.push_back(std::move(lr));
        }

        // Match anchors against previous step's history for this pair.
        const auto prev_it = previous_patches.find(pair);
        const bool has_previous =
            (prev_it != previous_patches.end() && prev_it->second.step == ws.step_counter - 1);
        const FrictionPatchHistory& previous = has_previous ? prev_it->second : empty_history;
        std::vector<uint8_t> used(previous.records.size(), 0);

        auto motion_at = [&](const Vec3f& point) noexcept -> Vec3f {
            if (!has_previous) return Vec3f::zero();
            Vec3f delta = Vec3f::zero();
            if (a >= 0) {
                delta += pose_motion(ws.body_q[static_cast<size_t>(a)], previous.pose_a, point);
            }
            if (b >= 0) {
                delta -= pose_motion(ws.body_q[static_cast<size_t>(b)], previous.pose_b, point);
            }
            return delta;
        };

        auto carried = [&](size_t p, const Vec3f& normal) noexcept -> Vec3f {
            return carried_displacement(
                world_vector(a, previous.records[p].displacement),
                world_vector(a, previous.records[p].normal),
                normal);
        };

        auto support_gap = [&](size_t p, const Vec3f& normal) noexcept -> float {
            return dot(
                world_point(a, previous.records[p].surface_a) -
                    world_point(b, previous.records[p].surface_b),
                normal);
        };

        FrictionPatchHistory current;
        current.pose_a = a >= 0 ? ws.body_q[static_cast<size_t>(a)] : Transformf::identity();
        current.pose_b = b >= 0 ? ws.body_q[static_cast<size_t>(b)] : Transformf::identity();
        current.step = ws.step_counter;
        current.radius = r;
        current.records.assign(static_cast<size_t>(count), FrictionAnchorRecord{});

        for (const auto& lr : local_regions) {
            const int32_t region_id = static_cast<int32_t>(out_regions.size());
            const int32_t seed = lr.members[0];
            const ContactPoint& seed_cp = contacts[static_cast<size_t>(pair_indices[static_cast<size_t>(seed)])];

            FrictionPatchRegion reg;
            reg.world = pair.world;
            reg.pair = pair;
            reg.body_a = seed_cp.body_a;
            reg.body_b = seed_cp.body_b;
            reg.contact_indices.reserve(lr.members.size());
            float max_torsion_radius = 0.0f;
            for (int32_t m_idx : lr.members) {
                const int32_t global_idx = pair_indices[static_cast<size_t>(m_idx)];
                reg.contact_indices.push_back(global_idx);
                max_torsion_radius = std::max(
                    max_torsion_radius,
                    contacts[static_cast<size_t>(global_idx)].torsion_radius);
            }
            reg.normal = seed_cp.normal;
            reg.mu = seed_cp.mu;
            reg.static_mu = seed_cp.static_mu;
            reg.angular_friction = angular[static_cast<size_t>(seed)];
            reg.torsion_radius = max_torsion_radius;
            reg.carry_only = lr.carry_only;
            reg.anchor_count = lr.anchor_count;
            reg.flipped = flipped[static_cast<size_t>(seed)] != 0;
            reg.shape_a = seed_cp.shape_a;
            reg.shape_b = seed_cp.shape_b;
            reg.motion_a = seed_cp.motion_a;
            reg.motion_b = seed_cp.motion_b;

            for (int32_t k = 0; k < lr.anchor_count; ++k) {
                const int32_t c = lr.anchor_contact[k];
                const size_t cu = static_cast<size_t>(c);
                const Vec3f& location = lr.anchor_location[k];
                const Vec3f& n = normals[cu];
                const Vec3f surface_a = local_point(a, witness_a[cu]);
                const Vec3f surface_b = local_point(b, witness_b[cu]);
                const float current_gap = dot(witness_a[cu] - witness_b[cu], n);
                const float envelope = std::max(current_gap, support_gap_limit) + T::kSupportGapSlack * r;
                const Vec3f pair_motion = motion_at(location);

                int32_t chosen = -1;
                float nearest = 1.0e30f;
                for (size_t p = 0; p < previous.records.size(); ++p) {
                    const auto& prev_rec = previous.records[p];
                    if (!prev_rec.valid || used[p]) continue;
                    if (prev_rec.mu != mus[cu]) continue;
                    if (prev_rec.material.x != material[cu].x ||
                        prev_rec.material.y != material[cu].y) {
                        continue;
                    }
                    if (external) {
                        const bool old_has_shapes = (prev_rec.shape_a >= 0 || prev_rec.shape_b >= 0);
                        bool adj = shapes_adjacent(
                            old_has_shapes, prev_rec.shape_a, prev_rec.shape_b,
                            has_shapes[cu] != 0, shape_x[cu], shape_y[cu]);
                        if (!adj) {
                            for (int32_t m_idx : lr.members) {
                                const size_t mu_idx = static_cast<size_t>(m_idx);
                                if (shapes_adjacent(
                                        old_has_shapes, prev_rec.shape_a, prev_rec.shape_b,
                                        has_shapes[mu_idx] != 0, shape_x[mu_idx], shape_y[mu_idx])) {
                                    adj = true;
                                    break;
                                }
                            }
                        }
                        if (!adj) continue;
                    }
                    const Vec3f old_normal = world_vector(a, prev_rec.normal);
                    if (dot(old_normal, n) < T::kNormalCosine) continue;
                    const Vec3f pa = world_point(a, prev_rec.anchor_a);
                    const Vec3f pb = world_point(b, prev_rec.anchor_b);
                    const Vec3f delta = pa - pb;
                    const Vec3f offset = 0.5f * (pa + pb) - location;
                    const float distance = length_sq(offset);
                    const float support = support_gap(p, n);
                    if (lr.carry_only && current_gap > 0.01f * r &&
                        support < current_gap - T::kSupportGapSlack * r) {
                        continue;
                    }
                    if (!(distance < nearest &&
                          distance <= T::kRegionRadiusSquared * r * r &&
                          std::fabs(dot(delta, n)) <= T::kAnchorNormalSeparation * r &&
                          std::fabs(dot(offset, n)) <= T::kAnchorPlaneOffset * r &&
                          support <= envelope)) {
                        continue;
                    }
                    const Vec3f err = carried(p, n) + pair_motion;
                    const Vec3f tangential = err - n * dot(err, n);
                    if (length_sq(tangential) > T::kCarriedSlipSquared * r * r) continue;
                    chosen = static_cast<int32_t>(p);
                    nearest = distance;
                }

                Vec3f error = Vec3f::zero();
                if (chosen >= 0) {
                    const size_t ch = static_cast<size_t>(chosen);
                    used[ch] = 1;
                    error = carried(ch, n);
                    const Vec3f old_center = 0.5f * (
                        world_point(a, previous.records[ch].anchor_a) +
                        world_point(b, previous.records[ch].anchor_b));
                    // Two carried samples describe a planar rigid displacement field;
                    // resample that field at the new anchor location.
                    for (size_t partner = 0; partner < previous.records.size(); ++partner) {
                        if (partner == ch) continue;
                        const auto& prec = previous.records[partner];
                        if (!prec.valid || prec.owner != previous.records[ch].owner) continue;
                        const Vec3f other_normal = world_vector(a, prec.normal);
                        if (dot(other_normal, n) < T::kNormalCosine ||
                            support_gap(partner, n) > envelope) {
                            break;
                        }
                        const Vec3f other_center = 0.5f * (
                            world_point(a, prec.anchor_a) +
                            world_point(b, prec.anchor_b));
                        Vec3f span = other_center - old_center;
                        span -= n * dot(span, n);
                        const float span_sq = length_sq(span);
                        if (span_sq > T::kPartnerSpanSquared * r * r) {
                            const Vec3f other_error = carried(partner, n);
                            const float spin = dot(other_error - error, cross(n, span)) / span_sq;
                            error = 0.5f * (error + other_error) +
                                    spin * cross(n, location - 0.5f * (old_center + other_center));
                        }
                        break;
                    }
                    error += pair_motion;
                    error -= n * dot(error, n);
                }

                reg.anchor_locations[k] = location;
                reg.anchor_displacements[k] = flipped[cu] ? -error : error;
                reg.anchor_matched[k] = (chosen >= 0);
                reg.anchor_warm_impulse[k] =
                    (chosen >= 0) ? previous.records[static_cast<size_t>(chosen)].tangent_impulse
                                  : Vec3f::zero();
                reg.history_record_idx[k] = c;

                if (lr.carry_only && chosen < 0) {
                    continue;
                }

                FrictionAnchorRecord rec;
                rec.anchor_a = local_point(a, location);
                rec.anchor_b = local_point(b, location);
                rec.surface_a = surface_a;
                rec.surface_b = surface_b;
                rec.normal = local_vector(a, n);
                rec.displacement = local_vector(a, error);
                rec.tangent_impulse = reg.anchor_warm_impulse[k];
                rec.matched = (chosen >= 0);
                rec.support_row_start = 0;
                rec.support_row_end = 0;
                rec.mu = mus[cu];
                rec.material = material[cu];
                rec.shape_a = has_shapes[cu] ? shape_x[cu] : -1;
                rec.shape_b = has_shapes[cu] ? shape_y[cu] : -1;
                rec.flipped = flipped[cu] != 0;
                rec.owner = seed;
                rec.valid = true;
                rec.row = -1;
                rec.anchor_index = k;
                rec.region_id = region_id;
                current.records[cu] = rec;
            }

            out_regions.push_back(std::move(reg));
        }

        ws.friction_patch_history[pair] = std::move(current);
    }

    return out_regions;
}

void seed_friction_patch_impulses(
    const ModelData& /*m*/, const Options& opt, float dt,
    Workspace& ws, RowStorage& rows
) {
    if (!opt.contact_warmstart || opt.friction_model != FrictionModel::Patch) {
        return;
    }

    const float prev_dt = (ws.previous_warm_dt > 0.0f) ? ws.previous_warm_dt : dt;
    const float scale = opt.contact_warmstart_decay * dt / prev_dt;

    for (const auto& [pair, history] : ws.friction_patch_history) {
        if (history.step != ws.step_counter) continue;
        if (pair.world < 0 || static_cast<size_t>(pair.world) >= rows.worlds.size()) continue;
        WorldRows& r = rows.worlds[static_cast<size_t>(pair.world)];
        for (const auto& record : history.records) {
            if (!record.valid || record.row < 0) continue;
            const int32_t first = record.row;
            if (first + 1 >= r.count) continue;
            const size_t f0 = static_cast<size_t>(first);
            const size_t f1 = static_cast<size_t>(first + 1);
            Vec2f seed(r.lambda[f0], r.lambda[f1]);
            if (record.matched) {
                const float sign = record.flipped ? -1.0f : 1.0f;
                Vec3f u, v;
                tangent_basis(sign * history.pose_a.vector(record.normal), u, v);
                const Vec3f world_impulse = history.pose_a.vector(record.tangent_impulse);
                const Vec3f impulse = (sign * scale) * world_impulse;
                seed = Vec2f(dot(u, impulse), dot(v, impulse));
            }
            const float radius = std::max(0.0f, r.mu[f0] * friction_normal_load(r, first));
            const float magnitude = length(seed);
            if (magnitude > radius && magnitude > 0.0f) {
                seed *= (radius / magnitude);
            }
            r.lambda[f0] = seed.x;
            r.lambda[f1] = seed.y;
        }
    }
}

void finish_friction_patches(
    const ModelData& /*m*/, const Options& opt,
    const float* velocity, float dt,
    Workspace& ws, const RowStorage& rows
) {
    using T = FrictionPatchTolerance;

    for (auto& [pair, history] : ws.friction_patch_history) {
        if (history.step != ws.step_counter) continue;
        if (pair.world < 0 || static_cast<size_t>(pair.world) >= rows.worlds.size()) continue;
        const WorldRows& r = rows.worlds[static_cast<size_t>(pair.world)];
        for (auto& record : history.records) {
            if (!record.valid) continue;
            if (record.row < 0) {
                if (patch_normal_load(r, record.support_row_start, record.support_row_end) <= 0.0f) {
                    record.valid = false;
                }
                continue;
            }
            const int32_t first = record.row;
            if (first + 1 >= r.count) {
                record.valid = false;
                continue;
            }
            const float load = friction_normal_load(r, first);
            if (load <= 0.0f) {
                record.valid = false;
                continue;
            }
            const size_t f0 = static_cast<size_t>(first);
            const size_t f1 = static_cast<size_t>(first + 1);
            const float radius = std::max(r.mu[f0] * load, 0.0f);
            const Vec2f tangent(r.lambda[f0], r.lambda[f1]);
            if (opt.contact_warmstart) {
                const float sign = record.flipped ? -1.0f : 1.0f;
                Vec3f u, v;
                tangent_basis(sign * history.pose_a.vector(record.normal), u, v);
                record.tangent_impulse =
                    history.pose_a.rot.inverse().act(sign * (u * tangent.x + v * tangent.y));
            }
            const Vec2f slip(
                row_dot_velocity(r, first, velocity) - r.target_velocity[f0],
                row_dot_velocity(r, first + 1, velocity) - r.target_velocity[f1]);
            if (radius > 0.0f &&
                length(tangent) >= (1.0f - T::kSlipSaturation) * radius &&
                dot(slip, tangent) < -radius * (T::kSlipSpeed * history.radius / dt)) {
                record.valid = false;
            }
        }
    }
}

}  // namespace steel_ref
