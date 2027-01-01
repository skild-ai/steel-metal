// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/collision/broadphase.hpp"
#include "steel_ref/collision/filtering.hpp"
#include "steel_ref/collision/mesh_sdf.hpp"
#include "steel_ref/collision/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace steel_ref::collision {

namespace {

inline void set_error(std::string* err, std::string msg) {
    if (err != nullptr) {
        *err = std::move(msg);
    }
}

inline uint64_t pack_pair_u32(int32_t a, int32_t b) noexcept {
    const uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
    const uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

inline bool contains_pair_u32(const std::vector<PairKeyU32>& sorted, PairKeyU32 key) noexcept {
    size_t lo = 0;
    size_t hi = sorted.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const PairKeyU32 e = sorted[mid];
        if (e.a < key.a || (e.a == key.a && e.b < key.b)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < sorted.size() && sorted[lo].a == key.a && sorted[lo].b == key.b;
}

inline uint64_t pack_identity_key(const ShapeIdentity& id) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(id.shape)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(id.world));
}

inline bool prepare_hull_bounds(
    const std::vector<Vec3f>& vertices,
    Vec3f& out_min,
    Vec3f& out_max,
    Vec3f& out_center,
    float& out_bounding_radius,
    Vec3f& out_support_center,
    float& out_support_radius
) noexcept {
    if (vertices.empty()) return false;
    Vec3f lo = vertices[0];
    Vec3f hi = vertices[0];
    for (const Vec3f& v : vertices) {
        if (!is_finite_vec(v)) return false;
        lo = cwise_min(lo, v);
        hi = cwise_max(hi, v);
    }
    const Vec3f center = (lo + hi) * 0.5f;
    float br = 0.0f;
    for (const Vec3f& v : vertices) {
        br = std::max(br, length(v - center));
    }
    const Vec3f sc = stable_convex_support_center(vertices.data(), vertices.size());
    if (!is_finite_vec(sc)) return false;
    float sr = 0.0f;
    for (const Vec3f& v : vertices) {
        sr = std::max(sr, length(v - sc));
    }
    out_min = lo;
    out_max = hi;
    out_center = center;
    out_bounding_radius = br;
    out_support_center = sc;
    out_support_radius = sr;
    return true;
}

}  // namespace

// ── Scene Validation & Bounds Preparation ──────────────────────────────────

Status validate_and_prepare_scene(CollisionScene& scene, std::string* err) {
    if (!std::isfinite(scene.settings.collision_margin) || scene.settings.collision_margin < 0.0f) {
        set_error(err, "collision margin must be finite and nonnegative");
        return Status::InvalidArgument;
    }
    if (!std::isfinite(scene.settings.dt) || scene.settings.dt < 0.0f) {
        set_error(err, "collision settings dt must be finite and nonnegative");
        return Status::InvalidArgument;
    }
    if (!std::isfinite(scene.settings.speculative_contact_gap_max)) {
        set_error(err, "speculative contact gap max must be finite");
        return Status::InvalidArgument;
    }

    // Prepare runtime geometry bounds on every convex asset.
    std::vector<float> asset_support_radii(scene.convex_assets.size(), 0.0f);
    for (size_t i = 0; i < scene.convex_assets.size(); ++i) {
        ConvexHullAssetData& asset = scene.convex_assets[i];
        if (asset.vertices.empty()) continue;
        Vec3f center = Vec3f::zero();
        if (!prepare_hull_bounds(
                asset.vertices, asset.bounds_min, asset.bounds_max, center,
                asset.bounding_radius, asset.support_center, asset_support_radii[i])) {
            set_error(err, "convex asset " + std::to_string(i) + " contains a non-finite vertex");
            return Status::InvalidGeometry;
        }
    }

    const int32_t body_count = static_cast<int32_t>(scene.bodies.size());
    const int32_t asset_count = static_cast<int32_t>(scene.convex_assets.size());

    for (size_t i = 0; i < scene.colliders.size(); ++i) {
        ColliderDesc& col = scene.colliders[i];
        if (col.shape == ShapeKind::InfinitePlane) {
            col.is_infinite_plane = true;
        }

        if (is_curved_convex(col.shape) && !valid_curved_size(col.shape, col.size)) {
            set_error(err, "collider " + std::to_string(i) + " has invalid curved dimensions");
            return Status::InvalidGeometry;
        }
        if (!std::isfinite(col.surface_margin)) {
            set_error(err, "collider " + std::to_string(i) + " surface margin and gap must be finite");
            return Status::InvalidGeometry;
        }
        if (!std::isnan(col.contact_gap) && !std::isfinite(col.contact_gap)) {
            set_error(err, "collider " + std::to_string(i) + " surface margin and gap must be finite");
            return Status::InvalidGeometry;
        }
        if (col.body < 0 || col.body >= body_count) {
            set_error(
                err, "collider " + std::to_string(i) + " has invalid body owner " +
                         std::to_string(col.body));
            return Status::InvalidGeometry;
        }
        if (!is_finite_vec(col.local_position)) {
            set_error(err, "collider " + std::to_string(i) + " has non-finite local position");
            return Status::InvalidGeometry;
        }
        const float rot_norm_sq = col.local_rotation.norm_sq();
        if (!std::isfinite(rot_norm_sq) || !(rot_norm_sq > 1e-12f)) {
            set_error(err, "collider " + std::to_string(i) + " has non-finite or zero-norm local rotation");
            return Status::InvalidGeometry;
        }
        col.local_rotation = col.local_rotation.normalized();

        if (col.mesh_sdf != nullptr) {
            if (col.is_infinite_plane || col.convex_asset_id >= 0 ||
                !col.convex_hull_vertices.empty() || col.shape == ShapeKind::ConvexHull) {
                set_error(
                    err, "collider " + std::to_string(i) +
                             " supplies multiple collision geometry sources");
                return Status::InvalidGeometry;
            }
            std::string sdf_err;
            if (!validate_mesh_sdf_data(*col.mesh_sdf, &sdf_err)) {
                set_error(err, "collider " + std::to_string(i) + " has invalid MeshSDF: " + sdf_err);
                return Status::InvalidGeometry;
            }
        } else if (col.shape == ShapeKind::MeshSDF) {
            set_error(err, "collider " + std::to_string(i) + " has MeshSDF shape without mesh data");
            return Status::InvalidGeometry;
        }

        if (col.is_infinite_plane &&
            (col.convex_asset_id >= 0 || !col.convex_hull_vertices.empty() ||
             col.shape == ShapeKind::ConvexHull)) {
            set_error(
                err, "collider " + std::to_string(i) +
                         " supplies multiple collision geometry sources");
            return Status::InvalidGeometry;
        }

        if (col.convex_asset_id >= 0) {
            if (!col.convex_hull_vertices.empty()) {
                set_error(
                    err, "collider " + std::to_string(i) +
                             " supplies multiple collision geometry sources");
                return Status::InvalidGeometry;
            }
            if (col.convex_asset_id >= asset_count) {
                set_error(
                    err, "collider " + std::to_string(i) + " references missing convex asset " +
                             std::to_string(col.convex_asset_id));
                return Status::InvalidGeometry;
            }
            const ConvexHullAssetData& asset =
                scene.convex_assets[static_cast<size_t>(col.convex_asset_id)];
            if (asset.vertices.empty()) {
                set_error(
                    err, "convex asset " + std::to_string(col.convex_asset_id) +
                             " has no vertices");
                return Status::InvalidGeometry;
            }
            col.local_bounds_center = (asset.bounds_min + asset.bounds_max) * 0.5f;
            col.local_bounds_half = (asset.bounds_max - asset.bounds_min) * 0.5f;
            col.bounding_radius = asset.bounding_radius;
            col.prediction_center = col.local_position + col.local_rotation.act(asset.support_center);
            col.prediction_radius = asset_support_radii[static_cast<size_t>(col.convex_asset_id)];
        } else if (!col.convex_hull_vertices.empty()) {
            Vec3f lo = Vec3f::zero();
            Vec3f hi = Vec3f::zero();
            Vec3f center = Vec3f::zero();
            Vec3f support_center = Vec3f::zero();
            float br = 0.0f;
            float sr = 0.0f;
            if (!prepare_hull_bounds(
                    col.convex_hull_vertices, lo, hi, center, br, support_center, sr)) {
                set_error(
                    err, "collider " + std::to_string(i) +
                             " inline convex hull contains a non-finite vertex");
                return Status::InvalidGeometry;
            }
            col.local_bounds_center = center;
            col.local_bounds_half = (hi - lo) * 0.5f;
            col.bounding_radius = br;
            col.prediction_center = col.local_position + col.local_rotation.act(support_center);
            col.prediction_radius = sr;
        } else if (col.shape == ShapeKind::ConvexHull) {
            set_error(err, "collider " + std::to_string(i) + " has ConvexHull shape without vertices");
            return Status::InvalidGeometry;
        } else if (col.is_infinite_plane) {
            col.local_bounds_center = Vec3f::zero();
            col.local_bounds_half = Vec3f::zero();
            col.bounding_radius = 0.0f;
            col.prediction_center = col.local_position;
            col.prediction_radius = 0.0f;
        } else if (col.mesh_sdf != nullptr) {
            if (col.size.x == 0.0f && col.size.y == 0.0f && col.size.z == 0.0f) {
                col.size = col.mesh_sdf->size;
            }
            if (!is_finite_vec(col.size) || col.size.x < 0.0f || col.size.y < 0.0f || col.size.z < 0.0f) {
                set_error(err, "collider " + std::to_string(i) + " has invalid MeshSDF bounds size");
                return Status::InvalidGeometry;
            }
            col.local_bounds_center = Vec3f::zero();
            col.local_bounds_half = col.size * 0.5f;
            col.bounding_radius = length(col.local_bounds_half);
            col.prediction_center = col.local_position;
            col.prediction_radius = col.bounding_radius;
        } else {
            col.local_bounds_center = Vec3f::zero();
            col.prediction_center = col.local_position;
            switch (col.shape) {
                case ShapeKind::Box:
                    if (!is_finite_vec(col.size) ||
                        col.size.x < 0.0f || col.size.y < 0.0f || col.size.z < 0.0f) {
                        set_error(err, "collider " + std::to_string(i) + " has invalid box dimensions");
                        return Status::InvalidGeometry;
                    }
                    col.local_bounds_half = col.size * 0.5f;
                    col.bounding_radius = length(col.local_bounds_half);
                    col.prediction_radius = col.bounding_radius;
                    break;
                case ShapeKind::Sphere: {
                    if (!is_finite_vec(col.size) ||
                        col.size.x < 0.0f || col.size.y < 0.0f || col.size.z < 0.0f) {
                        set_error(err, "collider " + std::to_string(i) + " has invalid sphere dimensions");
                        return Status::InvalidGeometry;
                    }
                    const float r = col.size.x * 0.5f;
                    col.local_bounds_half = Vec3f::splat(r);
                    col.bounding_radius = r;
                    col.prediction_radius = r;
                    break;
                }
                case ShapeKind::Capsule: {
                    if (!is_finite_vec(col.size) ||
                        col.size.x < 0.0f || col.size.y < 0.0f || col.size.z < 0.0f) {
                        set_error(err, "collider " + std::to_string(i) + " has invalid capsule dimensions");
                        return Status::InvalidGeometry;
                    }
                    const float hz = col.size.x * 0.5f + col.size.y;
                    col.local_bounds_half = Vec3f(col.size.y, col.size.y, hz);
                    col.bounding_radius = hz;
                    col.prediction_radius = hz;
                    break;
                }
                case ShapeKind::Cylinder:
                case ShapeKind::Cone:
                case ShapeKind::Ellipsoid:
                    col.local_bounds_half = curved_bounds_half(col.shape, col.size);
                    col.bounding_radius = curved_bounding_radius(col.shape, col.size);
                    col.prediction_radius = col.bounding_radius;
                    break;
                case ShapeKind::ConvexHull:
                case ShapeKind::InfinitePlane:
                case ShapeKind::MeshSDF:
                    break;
            }
        }
    }

    return Status::Ok;
}

// ── PairPolicy (CollisionFiltering.swift) ──────────────────────────────────

Status PairPolicy::build(const CollisionScene& scene, const CollisionFilter& filter, std::string* err) {
    const size_t n_col = scene.colliders.size();

    if (filter.group_rule == GroupRuleKind::Scene) {
        newton_groups = false;
        groups.resize(n_col);
        for (size_t i = 0; i < n_col; ++i) {
            groups[i] = static_cast<int32_t>(scene.colliders[i].collision_group);
        }
    } else {
        if (filter.newton_groups.size() != n_col) {
            set_error(
                err, "invalid collision configuration: Newton groups need one entry per collider (" +
                         std::to_string(filter.newton_groups.size()) + " for " +
                         std::to_string(n_col) + ")");
            return Status::InvalidLayout;
        }
        newton_groups = true;
        groups = filter.newton_groups;
    }

    shared_geometry.resize(n_col);
    for (size_t i = 0; i < n_col; ++i) {
        shared_geometry[i] = scene.colliders[i].collides_with_shared_geometry ? 1u : 0u;
    }
    worlds.assign(n_col, -1);

    std::vector<uint64_t> body_keys;
    body_keys.reserve(scene.excluded_body_pairs.size());
    for (const PairIndex& p : scene.excluded_body_pairs) {
        if (p.a < 0 || p.b < 0) continue;
        body_keys.push_back(pack_pair_u32(p.a, p.b));
    }
    std::sort(body_keys.begin(), body_keys.end());
    body_keys.erase(std::unique(body_keys.begin(), body_keys.end()), body_keys.end());
    excluded_body_pairs.clear();
    excluded_body_pairs.reserve(body_keys.size());
    for (uint64_t k : body_keys) {
        excluded_body_pairs.push_back(
            PairKeyU32{static_cast<uint32_t>(k >> 32), static_cast<uint32_t>(k & 0xFFFFFFFFu)});
    }

    std::vector<uint64_t> shape_keys;
    shape_keys.reserve(filter.excluded_shape_pairs.size());
    const int32_t col_count = static_cast<int32_t>(n_col);
    for (const PairIndex& p : filter.excluded_shape_pairs) {
        if (p.a < 0 || p.a >= col_count || p.b < 0 || p.b >= col_count || p.a == p.b) {
            set_error(
                err, "invalid collision configuration: shape filter pair (" +
                         std::to_string(p.a) + ", " + std::to_string(p.b) + ") is out of range");
            return Status::InvalidLayout;
        }
        shape_keys.push_back(pack_pair_u32(p.a, p.b));
    }
    std::sort(shape_keys.begin(), shape_keys.end());
    shape_keys.erase(std::unique(shape_keys.begin(), shape_keys.end()), shape_keys.end());
    excluded_shape_pairs.clear();
    excluded_shape_pairs.reserve(shape_keys.size());
    for (uint64_t k : shape_keys) {
        excluded_shape_pairs.push_back(
            PairKeyU32{static_cast<uint32_t>(k >> 32), static_cast<uint32_t>(k & 0xFFFFFFFFu)});
    }

    return Status::Ok;
}

bool PairPolicy::groups_collide(int32_t a, int32_t b) const noexcept {
    const int32_t ga = groups[static_cast<size_t>(a)];
    const int32_t gb = groups[static_cast<size_t>(b)];
    if (newton_groups) {
        if (ga == 0 || gb == 0) return false;
        return ga > 0 ? (ga == gb || gb < 0) : (ga != gb);
    }
    if (ga != 0 && gb != 0 && ga != gb) return false;
    if (ga == 0 && gb != 0) return shared_geometry[static_cast<size_t>(b)] != 0;
    if (gb == 0 && ga != 0) return shared_geometry[static_cast<size_t>(a)] != 0;
    return true;
}

bool PairPolicy::worlds_meet(int32_t a, int32_t b) const noexcept {
    const int32_t wa = worlds[static_cast<size_t>(a)];
    const int32_t wb = worlds[static_cast<size_t>(b)];
    return wa < 0 || wb < 0 || wa == wb;
}

bool PairPolicy::bodies_excluded(int32_t body_a, int32_t body_b) const noexcept {
    if (body_a < 0 || body_b < 0 || excluded_body_pairs.empty()) return false;
    const PairKeyU32 key{
        static_cast<uint32_t>(body_a < body_b ? body_a : body_b),
        static_cast<uint32_t>(body_a < body_b ? body_b : body_a)};
    return contains_pair_u32(excluded_body_pairs, key);
}

bool PairPolicy::shapes_excluded(int32_t col_a, int32_t col_b) const noexcept {
    if (col_a < 0 || col_b < 0 || excluded_shape_pairs.empty()) return false;
    const PairKeyU32 key{
        static_cast<uint32_t>(col_a < col_b ? col_a : col_b),
        static_cast<uint32_t>(col_a < col_b ? col_b : col_a)};
    return contains_pair_u32(excluded_shape_pairs, key);
}

// ── ExportLayout (CollisionFiltering.swift) ────────────────────────────────

ExportLayout ExportLayout::identity_layout(int32_t collider_count) {
    ExportLayout out{};
    const int32_t count = collider_count > 0 ? collider_count : 0;
    out.identities.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        out.identities.push_back(ShapeIdentity{i, 0});
    }
    out.world_origins = {Vec3f::zero()};
    out.configured = false;
    return out;
}

Status ExportLayout::configure(
    const CollisionScene& scene,
    const std::vector<ShapeIdentity>& shapes,
    const std::vector<Vec3f>& origins,
    std::string* err
) {
    if (shapes.size() != scene.colliders.size() || origins.empty()) {
        set_error(
            err, "invalid collision configuration: supply every collider and finite world origins");
        return Status::InvalidLayout;
    }
    for (const Vec3f& o : origins) {
        if (!is_finite_vec(o)) {
            set_error(
                err, "invalid collision configuration: supply every collider and finite world origins");
            return Status::InvalidLayout;
        }
    }

    const int32_t world_count = static_cast<int32_t>(origins.size());
    const int32_t body_count = static_cast<int32_t>(scene.bodies.size());

    std::unordered_set<uint64_t> seen;
    seen.reserve(shapes.size());
    std::unordered_set<int32_t> shared;
    std::unordered_set<int32_t> local;
    std::unordered_map<int32_t, int32_t> body_world;

    for (size_t col = 0; col < shapes.size(); ++col) {
        const ShapeIdentity& id = shapes[col];
        const bool disabled = !scene.colliders[col].collision_enabled;
        const bool inserted = seen.insert(pack_identity_key(id)).second;
        if (id.shape < 0 || id.world < -1 || id.world >= world_count || !(inserted || disabled)) {
            set_error(
                err, "invalid collision configuration: invalid or duplicate identity at collider " +
                         std::to_string(col));
            return Status::InvalidLayout;
        }
        const int32_t owner = scene.colliders[col].body;
        if (owner < 0 || owner >= body_count) {
            set_error(
                err, "invalid collision configuration: collider " + std::to_string(col) +
                         " has invalid body owner " + std::to_string(owner));
            return Status::InvalidLayout;
        }
        auto it = body_world.find(owner);
        if (it != body_world.end() && it->second != id.world) {
            set_error(
                err, "invalid collision configuration: colliders on body " +
                         std::to_string(owner) + " belong to different worlds");
            return Status::InvalidLayout;
        }
        body_world[owner] = id.world;
        if (id.world == -1) {
            if (scene.bodies[static_cast<size_t>(owner)].is_dynamic) {
                set_error(
                    err, "invalid collision configuration: shared collider " +
                             std::to_string(col) + " must be static");
                return Status::InvalidLayout;
            }
            shared.insert(id.shape);
        } else {
            local.insert(id.shape);
        }
    }

    for (int32_t s : shared) {
        if (local.find(s) != local.end()) {
            set_error(err, "invalid collision configuration: shared and per-world shape IDs overlap");
            return Status::InvalidLayout;
        }
    }

    identities = shapes;
    world_origins = origins;
    configured = true;
    return Status::Ok;
}

Status ExportLayout::map_pair(
    int32_t a, int32_t b, int32_t pair_idx, MappedPairIdentity& out, std::string* err
) const {
    if (a < 0 || static_cast<size_t>(a) >= identities.size() ||
        b < 0 || static_cast<size_t>(b) >= identities.size()) {
        set_error(err, "invalid collision configuration: collider index out of range in map_pair");
        return Status::InvalidLayout;
    }
    const ShapeIdentity& ia = identities[static_cast<size_t>(a)];
    const ShapeIdentity& ib = identities[static_cast<size_t>(b)];
    const int32_t world = ia.world == -1 ? ib.world : ia.world;
    if (world < 0 || static_cast<size_t>(world) >= world_origins.size() ||
        (ib.world != -1 && ib.world != world)) {
        set_error(err, "contact pair " + std::to_string(pair_idx) + " does not belong to one world");
        return Status::CrossWorldPair;
    }
    out.shape_a = ia.shape;
    out.shape_b = ib.shape;
    out.world = world;
    out.origin = world_origins[static_cast<size_t>(world)];
    return Status::Ok;
}

// ── Broadphase: World AABB, 1D X-SAP, Adaptive Timestep, Initial Estimate ──

WorldAABB collider_world_bounds(const ColliderDesc& c, const Transformf& body_pose) noexcept {
    if (c.is_infinite_plane || c.shape == ShapeKind::InfinitePlane) {
        const float inf = std::numeric_limits<float>::infinity();
        return WorldAABB{Vec3f::splat(-inf), Vec3f::splat(inf)};
    }
    const Transformf pose = collider_world_pose(c, body_pose);
    const Vec3f center = pose.pos + pose.rot.act(c.local_bounds_center);
    const Vec3f axis_x = cwise_abs(pose.rot.act(Vec3f(1.0f, 0.0f, 0.0f)));
    const Vec3f axis_y = cwise_abs(pose.rot.act(Vec3f(0.0f, 1.0f, 0.0f)));
    const Vec3f axis_z = cwise_abs(pose.rot.act(Vec3f(0.0f, 0.0f, 1.0f)));
    const Vec3f half =
        axis_x * c.local_bounds_half.x +
        axis_y * c.local_bounds_half.y +
        axis_z * c.local_bounds_half.z;
    return WorldAABB{center - half, center + half};
}

void broadphase_sap_1d(
    const BroadphaseContext& ctx, std::vector<CandidatePair>& out_pairs, void*
) {
    out_pairs.clear();
    if (ctx.active_count <= 1 || ctx.active_collider_indices == nullptr || ctx.aabbs == nullptr) {
        return;
    }

    const int32_t n = ctx.active_count;
    std::vector<int32_t> order(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;

    std::sort(order.begin(), order.end(), [&](int32_t lhs, int32_t rhs) {
        const float ax = ctx.aabbs[lhs].min.x;
        const float bx = ctx.aabbs[rhs].min.x;
        if (ax == bx) {
            return ctx.active_collider_indices[lhs] < ctx.active_collider_indices[rhs];
        }
        return ax < bx;
    });

    const float margin = ctx.broad_margin;
    for (int32_t left = 0; left < n; ++left) {
        const int32_t pa = order[static_cast<size_t>(left)];
        const WorldAABB& ba = ctx.aabbs[pa];
        const int32_t col_a = ctx.active_collider_indices[pa];
        const int32_t body_a = ctx.scene.colliders[static_cast<size_t>(col_a)].body;
        const bool dyn_a = ctx.scene.bodies[static_cast<size_t>(body_a)].is_dynamic;

        for (int32_t right = left + 1; right < n; ++right) {
            const int32_t pb = order[static_cast<size_t>(right)];
            const WorldAABB& bb = ctx.aabbs[pb];
            if (bb.min.x > ba.max.x + margin) break;
            if (!(ba.min.y <= bb.max.y + margin &&
                  bb.min.y <= ba.max.y + margin &&
                  ba.min.z <= bb.max.z + margin &&
                  bb.min.z <= ba.max.z + margin)) {
                continue;
            }
            const int32_t col_b = ctx.active_collider_indices[pb];
            const int32_t body_b = ctx.scene.colliders[static_cast<size_t>(col_b)].body;
            if (body_a == body_b) continue;
            if (!dyn_a && !ctx.scene.bodies[static_cast<size_t>(body_b)].is_dynamic) continue;
            if (!ctx.policy.pair_allowed(col_a, col_b, body_a, body_b)) continue;

            // Canonical collider order (shape_a < shape_b) for deterministic narrowphase.
            if (col_a < col_b) {
                out_pairs.push_back(CandidatePair{pa, pb});
            } else {
                out_pairs.push_back(CandidatePair{pb, pa});
            }
        }
    }
}

float broadphase_adaptive_timestep(
    const CollisionScene& scene,
    const PairPolicy& policy,
    const int32_t* active_collider_indices,
    int32_t active_count,
    const WorldAABB* aabbs,
    const Vec3f* body_lin_vel,
    const float* body_ang_speed,
    float contact_margin,
    float max_time_step
) {
    if (!(contact_margin > 0.0f) || active_count <= 1 ||
        active_collider_indices == nullptr || aabbs == nullptr ||
        body_lin_vel == nullptr || body_ang_speed == nullptr) {
        return max_time_step;
    }

    const int32_t n = active_count;
    std::vector<float> rotation_speed(static_cast<size_t>(n), 0.0f);
    std::vector<float> speed(static_cast<size_t>(n), 0.0f);
    std::vector<int32_t> order(static_cast<size_t>(n));
    float max_speed = 0.0f;

    for (int32_t i = 0; i < n; ++i) {
        order[static_cast<size_t>(i)] = i;
        const ColliderDesc& col = scene.colliders[static_cast<size_t>(active_collider_indices[i])];
        const int32_t body = col.body;
        const Vec3f local_center = col.local_position + col.local_rotation.act(col.local_bounds_center);
        const float rot_s = body_ang_speed[body] * (length(local_center) + col.bounding_radius);
        const float lin_s = length(body_lin_vel[body]);
        rotation_speed[static_cast<size_t>(i)] = rot_s;
        speed[static_cast<size_t>(i)] = lin_s + rot_s;
        max_speed = std::max(max_speed, speed[static_cast<size_t>(i)]);
    }

    std::sort(order.begin(), order.end(), [&](int32_t lhs, int32_t rhs) {
        const float ax = aabbs[lhs].min.x;
        const float bx = aabbs[rhs].min.x;
        if (ax == bx) {
            return active_collider_indices[lhs] < active_collider_indices[rhs];
        }
        return ax < bx;
    });

    float step = max_time_step;
    for (int32_t left = 0; left < n; ++left) {
        const int32_t pa = order[static_cast<size_t>(left)];
        const WorldAABB& ba = aabbs[pa];
        const int32_t col_a = active_collider_indices[pa];
        const int32_t body_a = scene.colliders[static_cast<size_t>(col_a)].body;
        const bool dyn_a = scene.bodies[static_cast<size_t>(body_a)].is_dynamic;
        const float reach = (speed[static_cast<size_t>(pa)] + max_speed) * max_time_step + contact_margin;

        for (int32_t right = left + 1; right < n; ++right) {
            const int32_t pb = order[static_cast<size_t>(right)];
            const WorldAABB& bb = aabbs[pb];
            if (bb.min.x > ba.max.x + reach) break;
            const int32_t col_b = active_collider_indices[pb];
            const int32_t body_b = scene.colliders[static_cast<size_t>(col_b)].body;
            if (body_a == body_b ||
                (!dyn_a && !scene.bodies[static_cast<size_t>(body_b)].is_dynamic) ||
                !policy.pair_allowed(col_a, col_b, body_a, body_b)) {
                continue;
            }
            const float closing_bound =
                length(body_lin_vel[body_a] - body_lin_vel[body_b]) +
                rotation_speed[static_cast<size_t>(pa)] +
                rotation_speed[static_cast<size_t>(pb)];
            if (!(closing_bound > 0.0f)) continue;
            const Vec3f sep = cwise_max(Vec3f::zero(), cwise_max(ba.min - bb.max, bb.min - ba.max));
            const float gap = length(sep);
            step = std::min(step, 0.5f * std::max(gap, contact_margin) / closing_bound);
        }
    }
    return step;
}

int32_t estimate_initial_manifold_points(
    const CollisionScene& scene,
    const PairPolicy& policy,
    const int32_t* active_collider_indices,
    int32_t active_count,
    float broad_margin
) {
    constexpr int32_t kFaceManifoldPoints = 4;
    if (active_count <= 1 || active_collider_indices == nullptr) return 0;

    const int32_t n = active_count;
    std::vector<WorldAABB> aabbs(static_cast<size_t>(n));
    std::vector<int32_t> order(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        order[static_cast<size_t>(i)] = i;
        const ColliderDesc& col = scene.colliders[static_cast<size_t>(active_collider_indices[i])];
        const BodyDesc& body = scene.bodies[static_cast<size_t>(col.body)];
        const Transformf pose(body.initial_position, body.initial_rotation.normalized());
        aabbs[static_cast<size_t>(i)] = collider_world_bounds(col, pose);
    }

    std::sort(order.begin(), order.end(), [&](int32_t lhs, int32_t rhs) {
        const float ax = aabbs[static_cast<size_t>(lhs)].min.x;
        const float bx = aabbs[static_cast<size_t>(rhs)].min.x;
        if (ax == bx) {
            return active_collider_indices[lhs] < active_collider_indices[rhs];
        }
        return ax < bx;
    });

    int32_t points = 0;
    for (int32_t left = 0; left < n; ++left) {
        const int32_t pa = order[static_cast<size_t>(left)];
        const WorldAABB& ba = aabbs[static_cast<size_t>(pa)];
        const int32_t col_a = active_collider_indices[pa];
        const ColliderDesc& ca = scene.colliders[static_cast<size_t>(col_a)];
        const int32_t owner_a = ca.body;
        const bool dyn_a = scene.bodies[static_cast<size_t>(owner_a)].is_dynamic;
        const bool round_a = (ca.shape == ShapeKind::Sphere && !ca.has_convex_hull());

        for (int32_t right = left + 1; right < n; ++right) {
            const int32_t pb = order[static_cast<size_t>(right)];
            const WorldAABB& bb = aabbs[static_cast<size_t>(pb)];
            if (bb.min.x > ba.max.x + broad_margin) break;
            if (ba.min.y > bb.max.y + broad_margin || bb.min.y > ba.max.y + broad_margin ||
                ba.min.z > bb.max.z + broad_margin || bb.min.z > ba.max.z + broad_margin) {
                continue;
            }
            const int32_t col_b = active_collider_indices[pb];
            const ColliderDesc& cb = scene.colliders[static_cast<size_t>(col_b)];
            const int32_t owner_b = cb.body;
            if (owner_a == owner_b ||
                (!dyn_a && !scene.bodies[static_cast<size_t>(owner_b)].is_dynamic) ||
                !policy.pair_allowed(col_a, col_b, owner_a, owner_b)) {
                continue;
            }
            const bool round = round_a || (cb.shape == ShapeKind::Sphere && !cb.has_convex_hull());
            points += round ? 1 : kFaceManifoldPoints;
        }
    }
    return points;
}

}  // namespace steel_ref::collision
