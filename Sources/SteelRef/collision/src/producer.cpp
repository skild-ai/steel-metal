// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/collision/producer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace steel_ref::collision {

namespace {

inline void set_error(std::string* err, std::string msg) {
    if (err != nullptr) {
        *err = std::move(msg);
    }
}

inline ShapeKind effective_shape_kind(const ColliderDesc& col) noexcept {
    if (col.mesh_sdf != nullptr) return ShapeKind::MeshSDF;
    if (col.is_infinite_plane || col.shape == ShapeKind::InfinitePlane) return ShapeKind::InfinitePlane;
    if (col.has_convex_hull()) return ShapeKind::ConvexHull;
    return col.shape;
}

inline uint64_t pack_canonical_pair(int32_t col_a, int32_t col_b) noexcept {
    const uint32_t lo = static_cast<uint32_t>(col_a < col_b ? col_a : col_b);
    const uint32_t hi = static_cast<uint32_t>(col_a < col_b ? col_b : col_a);
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

struct WorldWitness {
    Vec3f surface_a = Vec3f::zero();
    Vec3f surface_b = Vec3f::zero();
    Vec3f normal_ab = Vec3f::zero();
    int32_t feature_key = 0;
};

}  // namespace

Status CollisionProducer::create(
    CollisionScene scene,
    CollisionFilter filter,
    std::unique_ptr<CollisionProducer>& out,
    CollisionHooks* hooks,
    std::string* err
) {
    out.reset();

    Status st = validate_and_prepare_scene(scene, err);
    if (st != Status::Ok) return st;

    PairPolicy policy{};
    st = policy.build(scene, filter, err);
    if (st != Status::Ok) return st;

    std::unique_ptr<CollisionProducer> prod(new CollisionProducer());
    prod->scene_ = std::move(scene);
    prod->policy_ = std::move(policy);
    prod->layout_ = ExportLayout::identity_layout(static_cast<int32_t>(prod->scene_.colliders.size()));
    prod->hooks_ = hooks;
    prod->registry_ = nullptr;

    float max_surf = 0.0f;
    float max_authored = 0.0f;
    if (!prod->scene_.colliders.empty()) {
        max_authored = -std::numeric_limits<float>::infinity();
        for (const ColliderDesc& col : prod->scene_.colliders) {
            max_surf = std::max(max_surf, col.surface_margin);
            const float cg = std::isnan(col.contact_gap)
                ? (prod->scene_.settings.collision_margin * 0.5f)
                : col.contact_gap;
            max_authored = std::max(max_authored, cg + col.surface_margin);
        }
    }
    prod->largest_surface_margin_ = max_surf;
    prod->largest_authored_gap_ = max_authored;

    const size_t n_bodies = prod->scene_.bodies.size();
    prod->body_poses_.resize(n_bodies);
    prod->body_velocities_.assign(n_bodies, BodyVelocity{});
    prod->pose_seen_generation_.assign(n_bodies, 0u);
    prod->pose_generation_ = 0u;

    for (size_t i = 0; i < n_bodies; ++i) {
        const BodyDesc& b = prod->scene_.bodies[i];
        prod->body_poses_[i] = Transformf(b.initial_position, b.initial_rotation.normalized());
        if (b.is_dynamic) {
            prod->dynamic_bodies_.push_back(static_cast<int32_t>(i));
        }
    }

    const size_t n_colliders = prod->scene_.colliders.size();
    prod->active_collider_indices_.reserve(n_colliders);
    for (size_t i = 0; i < n_colliders; ++i) {
        const int32_t idx = static_cast<int32_t>(i);
        if (prod->scene_.colliders[i].collision_enabled && prod->policy_.participates(idx)) {
            prod->active_collider_indices_.push_back(idx);
        }
    }

    prod->aabbs_.resize(prod->active_collider_indices_.size());
    prod->exported_.reserve(n_colliders * 4);
    prod->last_world_contact_demand_.assign(prod->layout_.world_origins.size(), 0);

    out = std::move(prod);
    return Status::Ok;
}

Status CollisionProducer::create(
    CollisionScene scene,
    CollisionFilter filter,
    std::unique_ptr<CollisionProducer>& out,
    Registry* reg,
    std::string* err
) {
    const Status st = create(std::move(scene), std::move(filter), out, find_collision_hooks_mut(reg), err);
    if (st == Status::Ok && out != nullptr) {
        out->registry_ = reg;
    }
    return st;
}

Status CollisionProducer::configure_export(
    const std::vector<ShapeIdentity>& shapes,
    const std::vector<Vec3f>& world_origins,
    std::string* err
) {
    ExportLayout next_layout{};
    const Status st = next_layout.configure(scene_, shapes, world_origins, err);
    if (st != Status::Ok) return st;

    PairPolicy next_policy = policy_;
    next_policy.worlds.resize(next_layout.identities.size());
    for (size_t i = 0; i < next_layout.identities.size(); ++i) {
        next_policy.worlds[i] = next_layout.identities[i].world;
    }

    layout_ = std::move(next_layout);
    policy_ = std::move(next_policy);
    last_world_contact_demand_.assign(layout_.world_origins.size(), 0);
    return Status::Ok;
}

int32_t CollisionProducer::initial_manifold_point_estimate() const {
    const float spec_broad = (scene_.settings.speculative_contact_gap_max >= 0.0f)
        ? (scene_.settings.speculative_contact_gap_max + 2.0f * largest_surface_margin_)
        : 0.0f;
    const float broad_margin = std::max(
        std::max(scene_.settings.collision_margin + 2.0f * largest_surface_margin_,
                 2.0f * largest_authored_gap_),
        spec_broad);
    return estimate_initial_manifold_points(
        scene_,
        policy_,
        active_collider_indices_.empty() ? nullptr : active_collider_indices_.data(),
        static_cast<int32_t>(active_collider_indices_.size()),
        broad_margin);
}

CollisionProxy CollisionProducer::make_owner_proxy(int32_t body) const noexcept {
    const size_t idx = static_cast<size_t>(body);
    CollisionProxy p{};
    p.position = body_poses_[idx].pos;
    p.rotation = body_poses_[idx].rot;
    p.velocity_lin = body_velocities_[idx].linear;
    p.velocity_ang = body_velocities_[idx].angular;
    return p;
}

Vec3f CollisionProducer::witness_world(const Vec3f& stored, const ColliderDesc& col) const noexcept {
    const Transformf& pose = body_poses_[static_cast<size_t>(col.body)];
    return pose.pos + (col.uses_world_space_round_anchor ? stored : pose.rot.act(stored));
}

Vec3f CollisionProducer::witness_storage(
    const Vec3f& world, int32_t owner, const Vec3f& origin
) const noexcept {
    const size_t idx = static_cast<size_t>(owner);
    if (!scene_.bodies[idx].is_dynamic) {
        return world - origin;
    }
    return body_poses_[idx].inverse().point(world);
}

Status CollisionProducer::run_default_narrowphase(
    const NarrowphasePairContext& ctx,
    NarrowphasePairOutput& out,
    std::string* err
) {
    out.contacts.clear();
    out.basis_n = Vec3f::zero();
    out.basis_t1 = Vec3f::zero();
    out.basis_t2 = Vec3f::zero();

    const ColliderDesc& col_a = ctx.scene.colliders[static_cast<size_t>(ctx.collider_a)];
    const ColliderDesc& col_b = ctx.scene.colliders[static_cast<size_t>(ctx.collider_b)];

    // 1. MeshSDF pairs (includes MeshSDF vs InfinitePlane, MeshSDF vs MeshSDF, MeshSDF vs Convex/Analytic).
    if (col_a.mesh_sdf != nullptr || col_b.mesh_sdf != nullptr) {
        collide_mesh_sdf(
            ctx.scene, col_a, ctx.body_a, col_b, ctx.body_b,
            ctx.margin, ctx.surface_margins, out.contacts);
        return Status::Ok;
    }

    // 2. Infinite plane vs non-MeshSDF shapes.
    if (col_a.is_infinite_plane || col_b.is_infinite_plane ||
        col_a.shape == ShapeKind::InfinitePlane || col_b.shape == ShapeKind::InfinitePlane) {
        collide_infinite_plane(
            ctx.scene, col_a, ctx.body_a, col_b, ctx.body_b,
            ctx.margin, out.contacts, out.basis_n, out.basis_t1, out.basis_t2);
        return Status::Ok;
    }

    // 3. Convex hull or curved convex (cylinder, cone, ellipsoid).
    if (col_a.has_convex_hull() || col_b.has_convex_hull() ||
        is_curved_convex(col_a.shape) || is_curved_convex(col_b.shape)) {
        const Transformf pose_a = collider_world_pose(col_a, Transformf(ctx.body_a.position, ctx.body_a.rotation));
        const Transformf pose_b = collider_world_pose(col_b, Transformf(ctx.body_b.position, ctx.body_b.rotation));
        const ConvexShapeDesc shape_a = collider_to_convex_shape(ctx.scene, col_a);
        const ConvexShapeDesc shape_b = collider_to_convex_shape(ctx.scene, col_b);
        ConvexQueryOptions opt{};
        opt.contact_threshold = ctx.margin;

        ConvexManifold manifold{};
        ConvexFailure fail{};
        if (!convex_query(shape_a, pose_a, shape_b, pose_b, opt, manifold, &fail)) {
            set_error(
                err, "convex query failed for colliders " + std::to_string(ctx.collider_a) +
                         " and " + std::to_string(ctx.collider_b) + ": " + fail.detail);
            return Status::ConvexQueryFailed;
        }
        if (!(manifold.signed_distance <= ctx.margin)) {
            out.contacts.clear();
            return Status::Ok;
        }

        // ConvexNarrowPhase reports normal A -> B; basis_n convention is B -> A.
        out.basis_n = -manifold.normal_a_to_b;
        orthonormal_basis(out.basis_n, out.basis_t1, out.basis_t2);
        out.contacts.reserve(manifold.contacts.size());
        for (const ConvexContact& src : manifold.contacts) {
            RawContactPoint cp{};
            cp.feature_key = static_cast<int32_t>(src.sort_key);
            cp.r_a = owner_anchor(src.point_a, ctx.body_a, col_a);
            cp.r_b = owner_anchor(src.point_b, ctx.body_b, col_b);
            cp.has_normal_ab = false;
            out.contacts.push_back(cp);
        }
        return Status::Ok;
    }

    // 4. Pure analytic primitive pair (sphere / box / capsule).
    const CollisionProxy proxy_a = make_collider_proxy(col_a, ctx.body_a);
    const CollisionProxy proxy_b = make_collider_proxy(col_b, ctx.body_b);
    const int32_t count = collide_analytic_proxies(
        proxy_a, proxy_b, ctx.margin, out.contacts,
        out.basis_n, out.basis_t1, out.basis_t2);
    for (int32_t i = 0; i < count; ++i) {
        const Vec3f pt_a = proxy_anchor_world(proxy_a, out.contacts[static_cast<size_t>(i)].r_a);
        const Vec3f pt_b = proxy_anchor_world(proxy_b, out.contacts[static_cast<size_t>(i)].r_b);
        out.contacts[static_cast<size_t>(i)].r_a = owner_anchor(pt_a, ctx.body_a, col_a);
        out.contacts[static_cast<size_t>(i)].r_b = owner_anchor(pt_b, ctx.body_b, col_b);
    }
    return Status::Ok;
}

Status CollisionProducer::verify_broadphase(
    CollisionHooks& hooks,
    const BroadphaseContext& ctx,
    const std::vector<CandidatePair>& actual_pairs,
    std::string* err
) const {
    std::vector<CandidatePair> ref_pairs;
    broadphase_sap_1d(ctx, ref_pairs, nullptr);

    auto canonical_keys = [&](const std::vector<CandidatePair>& pairs, bool& valid_indices) {
        std::vector<uint64_t> keys;
        keys.reserve(pairs.size());
        for (const CandidatePair& p : pairs) {
            if (p.proxy_a < 0 || p.proxy_a >= ctx.active_count ||
                p.proxy_b < 0 || p.proxy_b >= ctx.active_count ||
                p.proxy_a == p.proxy_b) {
                valid_indices = false;
                continue;
            }
            const int32_t col_a = ctx.active_collider_indices[p.proxy_a];
            const int32_t col_b = ctx.active_collider_indices[p.proxy_b];
            keys.push_back(pack_canonical_pair(col_a, col_b));
        }
        std::sort(keys.begin(), keys.end());
        return keys;
    };

    bool actual_valid = true;
    bool ref_valid = true;
    const std::vector<uint64_t> actual_keys = canonical_keys(actual_pairs, actual_valid);
    const std::vector<uint64_t> ref_keys = canonical_keys(ref_pairs, ref_valid);

    CollisionVerificationReport report{};
    report.hook_name = "broadphase";
    report.collider_a = -1;
    report.collider_b = -1;
    report.expected_count = static_cast<int32_t>(ref_keys.size());
    report.actual_count = static_cast<int32_t>(actual_keys.size());
    report.passed = actual_valid && ref_valid && (actual_keys == ref_keys);
    if (!report.passed) {
        report.message = "broadphase pair set mismatch (expected " +
            std::to_string(report.expected_count) + ", actual " +
            std::to_string(report.actual_count) + ")";
    } else {
        report.message = "ok";
    }

    if (hooks.verifier.reports != nullptr) {
        std::lock_guard<std::mutex> lock(hooks.verifier_mutex);
        hooks.verifier.reports->push_back(report);
    }
    if (!report.passed && hooks.verifier.abort_on_failure) {
        set_error(err, "verifier failed: " + report.message);
        return Status::InvalidGeometry;
    }
    return Status::Ok;
}

Status CollisionProducer::verify_narrowphase(
    CollisionHooks& hooks,
    const CollisionHooks::HookEntry& hook,
    const NarrowphasePairContext& ctx,
    const NarrowphasePairOutput& actual_out,
    std::string* err
) const {
    NarrowphasePairOutput ref_out{};
    std::string ref_err;
    const Status ref_st = run_default_narrowphase(ctx, ref_out, &ref_err);

    CollisionVerificationReport report{};
    report.hook_name = hook.name.empty() ? "narrowphase" : hook.name;
    report.collider_a = ctx.collider_a;
    report.collider_b = ctx.collider_b;

    if (ref_st != Status::Ok) {
        report.passed = false;
        report.message = "reference narrowphase failed: " + ref_err;
        if (hooks.verifier.reports != nullptr) {
            hooks.verifier.reports->push_back(report);
        }
        if (hooks.verifier.abort_on_failure) {
            set_error(err, "verifier failed: " + report.message);
            return ref_st;
        }
        return Status::Ok;
    }

    const ColliderDesc& col_a = scene_.colliders[static_cast<size_t>(ctx.collider_a)];
    const ColliderDesc& col_b = scene_.colliders[static_cast<size_t>(ctx.collider_b)];

    auto to_world_witnesses = [&](const NarrowphasePairOutput& np) {
        std::vector<WorldWitness> w;
        w.reserve(np.contacts.size());
        for (const RawContactPoint& c : np.contacts) {
            WorldWitness item{};
            item.surface_a = witness_world(c.r_a, col_a);
            item.surface_b = witness_world(c.r_b, col_b);
            item.normal_ab = c.has_normal_ab ? c.normal_ab : -np.basis_n;
            item.feature_key = c.feature_key;
            w.push_back(item);
        }
        return w;
    };

    const std::vector<WorldWitness> ref_w = to_world_witnesses(ref_out);
    const std::vector<WorldWitness> act_w = to_world_witnesses(actual_out);

    report.expected_count = static_cast<int32_t>(ref_w.size());
    report.actual_count = static_cast<int32_t>(act_w.size());

    if (ref_w.size() != act_w.size()) {
        report.passed = false;
        report.message = "narrowphase contact count mismatch (expected " +
            std::to_string(report.expected_count) + ", actual " +
            std::to_string(report.actual_count) + ")";
    } else if (ref_w.empty()) {
        report.passed = true;
        report.message = "ok";
    } else {
        // Match witnesses up to permutation via greedy global minimum distance
        // (preferring matching feature keys on ties).
        struct MatchEdge {
            size_t r;
            size_t a;
            double point_err;
            double normal_err;
            double cost;
            int key_mismatch;
        };
        const size_t n = ref_w.size();
        std::vector<MatchEdge> edges;
        edges.reserve(n * n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                const double err_a = static_cast<double>(length(ref_w[i].surface_a - act_w[j].surface_a));
                const double err_b = static_cast<double>(length(ref_w[i].surface_b - act_w[j].surface_b));
                const double pt_err = std::max(err_a, err_b);
                const double n_err = static_cast<double>(length(ref_w[i].normal_ab - act_w[j].normal_ab));
                const int km = (ref_w[i].feature_key == act_w[j].feature_key) ? 0 : 1;
                edges.push_back(MatchEdge{i, j, pt_err, n_err, pt_err + n_err, km});
            }
        }
        std::sort(edges.begin(), edges.end(), [](const MatchEdge& x, const MatchEdge& y) {
            const bool xf = std::isfinite(x.cost);
            const bool yf = std::isfinite(y.cost);
            if (xf != yf) return xf;
            if (x.cost != y.cost) return x.cost < y.cost;
            if (x.key_mismatch != y.key_mismatch) return x.key_mismatch < y.key_mismatch;
            if (x.r != y.r) return x.r < y.r;
            return x.a < y.a;
        });

        std::vector<uint8_t> used_r(n, 0);
        std::vector<uint8_t> used_a(n, 0);
        double max_pt = 0.0;
        double max_n = 0.0;
        size_t matched = 0;
        for (const MatchEdge& e : edges) {
            if (used_r[e.r] || used_a[e.a]) continue;
            used_r[e.r] = 1;
            used_a[e.a] = 1;
            if (!std::isfinite(e.point_err) || !std::isfinite(e.normal_err)) {
                max_pt = std::numeric_limits<double>::infinity();
                max_n = std::numeric_limits<double>::infinity();
            } else {
                max_pt = std::max(max_pt, e.point_err);
                max_n = std::max(max_n, e.normal_err);
            }
            if (++matched == n) break;
        }

        report.max_point_err = max_pt;
        report.max_normal_err = max_n;
        report.passed =
            matched == n &&
            std::isfinite(max_pt) &&
            std::isfinite(max_n) &&
            max_pt <= hooks.verifier.point_tol &&
            max_n <= hooks.verifier.normal_tol;
        if (!report.passed) {
            report.message = "narrowphase witness/normal mismatch (point_err=" +
                std::to_string(max_pt) + ", normal_err=" + std::to_string(max_n) + ")";
        } else {
            report.message = "ok";
        }
    }

    if (hooks.verifier.reports != nullptr) {
        std::lock_guard<std::mutex> lock(hooks.verifier_mutex);
        hooks.verifier.reports->push_back(report);
    }
    if (!report.passed && hooks.verifier.abort_on_failure) {
        set_error(err, "verifier failed for " + report.hook_name + " (" +
                  std::to_string(ctx.collider_a) + ", " + std::to_string(ctx.collider_b) + "): " +
                  report.message);
        return Status::InvalidGeometry;
    }
    return Status::Ok;
}

Status CollisionProducer::detect(
    const BodyPoseRecord* poses,
    int32_t pose_count,
    int32_t capacity,
    float margin_override,
    float prediction_horizon_override,
    ContactStream& out,
    std::string* err
) {
    out.clear();

    if (capacity < 0) {
        set_error(err, "contact capacity must be nonnegative, got " + std::to_string(capacity));
        return Status::InvalidArgument;
    }
    if (pose_count < 0 || (pose_count > 0 && poses == nullptr)) {
        set_error(err, "invalid body-pose buffer");
        return Status::InvalidArgument;
    }

    const float contact_margin = std::isnan(margin_override)
        ? scene_.settings.collision_margin
        : margin_override;
    if (!std::isfinite(contact_margin) || contact_margin < 0.0f) {
        set_error(err, "contact margin must be finite and nonnegative");
        return Status::InvalidArgument;
    }

    const bool has_speculative_cap = scene_.settings.speculative_contact_gap_max >= 0.0f;
    const float speculative_cap = scene_.settings.speculative_contact_gap_max;
    const float horizon = std::isnan(prediction_horizon_override)
        ? scene_.settings.dt
        : prediction_horizon_override;
    if (has_speculative_cap && (!std::isfinite(horizon) || horizon < 0.0f)) {
        set_error(err, "contact prediction horizon must be finite and nonnegative");
        return Status::InvalidTimeStep;
    }

    const float broad_margin = std::max(
        std::max(contact_margin + 2.0f * largest_surface_margin_,
                 2.0f * largest_authored_gap_),
        has_speculative_cap ? (speculative_cap + 2.0f * largest_surface_margin_) : 0.0f);

    ++pose_generation_;
    if (pose_generation_ == 0u) {
        std::fill(pose_seen_generation_.begin(), pose_seen_generation_.end(), 0u);
        pose_generation_ = 1u;
    }

    const int32_t body_count = static_cast<int32_t>(scene_.bodies.size());
    for (int32_t i = 0; i < pose_count; ++i) {
        const BodyPoseRecord& record = poses[i];
        if (record.body < 0 || record.body >= body_count) {
            set_error(err, "body-pose stream contains an invalid pose for body " + std::to_string(record.body));
            return Status::InvalidPose;
        }
        const size_t bidx = static_cast<size_t>(record.body);
        if (pose_seen_generation_[bidx] == pose_generation_) {
            set_error(err, "body-pose stream contains body " + std::to_string(record.body) + " more than once");
            return Status::DuplicateBodyPose;
        }
        const float norm_sq = record.rotation.norm_sq();
        if (!is_finite_vec(record.position) || !std::isfinite(norm_sq) || !(norm_sq > 1e-12f) ||
            !is_finite_vec(record.linear_velocity) || !is_finite_vec(record.angular_velocity)) {
            set_error(err, "body-pose stream contains an invalid pose for body " + std::to_string(record.body));
            return Status::InvalidPose;
        }
        pose_seen_generation_[bidx] = pose_generation_;
        body_poses_[bidx] = Transformf(record.position, record.rotation.normalized());
        body_velocities_[bidx] = BodyVelocity{record.linear_velocity, record.angular_velocity};
    }

    for (int32_t body : dynamic_bodies_) {
        if (pose_seen_generation_[static_cast<size_t>(body)] != pose_generation_) {
            set_error(err, "body-pose stream is missing dynamic scene body " + std::to_string(body));
            return Status::MissingBodyPose;
        }
    }

    const int32_t active_count = static_cast<int32_t>(active_collider_indices_.size());
    aabbs_.resize(static_cast<size_t>(active_count));
    for (int32_t i = 0; i < active_count; ++i) {
        const int32_t col_idx = active_collider_indices_[static_cast<size_t>(i)];
        const ColliderDesc& col = scene_.colliders[static_cast<size_t>(col_idx)];
        aabbs_[static_cast<size_t>(i)] = collider_world_bounds(col, body_poses_[static_cast<size_t>(col.body)]);
    }

    const BroadphaseContext bp_ctx{
        scene_,
        policy_,
        active_collider_indices_.empty() ? nullptr : active_collider_indices_.data(),
        active_count,
        aabbs_.empty() ? nullptr : aabbs_.data(),
        broad_margin};

    CollisionHooks* const hooks = active_hooks();

    candidate_pairs_.clear();
    if (hooks != nullptr && hooks->broadphase_fn != nullptr) {
        hooks->broadphase_fn(bp_ctx, candidate_pairs_, hooks->broadphase_ctx);
        if (hooks->verifier.enabled) {
            const Status vst = verify_broadphase(*hooks, bp_ctx, candidate_pairs_, err);
            if (vst != Status::Ok) return vst;
        }
    } else {
        broadphase_sap_1d(bp_ctx, candidate_pairs_, nullptr);
    }

    exported_.clear();
    NarrowphasePairOutput np_out{};
    np_out.contacts.reserve(8);
    int32_t pair_index = 0;

    for (const CandidatePair& raw_pair : candidate_pairs_) {
        if (raw_pair.proxy_a < 0 || raw_pair.proxy_a >= active_count ||
            raw_pair.proxy_b < 0 || raw_pair.proxy_b >= active_count ||
            raw_pair.proxy_a == raw_pair.proxy_b) {
            continue;
        }
        int32_t col_a_idx = active_collider_indices_[static_cast<size_t>(raw_pair.proxy_a)];
        int32_t col_b_idx = active_collider_indices_[static_cast<size_t>(raw_pair.proxy_b)];
        if (col_a_idx > col_b_idx) {
            std::swap(col_a_idx, col_b_idx);
        }

        const ColliderDesc& col_a = scene_.colliders[static_cast<size_t>(col_a_idx)];
        const ColliderDesc& col_b = scene_.colliders[static_cast<size_t>(col_b_idx)];
        const int32_t owner_a = col_a.body;
        const int32_t owner_b = col_b.body;
        if (col_a_idx == col_b_idx || owner_a == owner_b) {
            continue;
        }
        if (!scene_.bodies[static_cast<size_t>(owner_a)].is_dynamic &&
            !scene_.bodies[static_cast<size_t>(owner_b)].is_dynamic) {
            continue;
        }
        if (!policy_.pair_allowed(col_a_idx, col_b_idx, owner_a, owner_b)) {
            continue;
        }

        const float gap_a = std::isnan(col_a.contact_gap) ? (contact_margin * 0.5f) : col_a.contact_gap;
        const float gap_b = std::isnan(col_b.contact_gap) ? (contact_margin * 0.5f) : col_b.contact_gap;
        const float base_gap = gap_a + gap_b;
        float reach = base_gap;

        if (has_speculative_cap) {
            const Transformf& pose_a = body_poses_[static_cast<size_t>(owner_a)];
            const Transformf& pose_b = body_poses_[static_cast<size_t>(owner_b)];
            const BodyVelocity& va = body_velocities_[static_cast<size_t>(owner_a)];
            const BodyVelocity& vb = body_velocities_[static_cast<size_t>(owner_b)];
            const Vec3f center_a = pose_a.pos + pose_a.rot.act(col_a.prediction_center);
            const Vec3f center_b = pose_b.pos + pose_b.rot.act(col_b.prediction_center);
            const Vec3f vel_a = va.linear + cross(va.angular, center_a - pose_a.pos);
            const Vec3f vel_b = vb.linear + cross(vb.angular, center_b - pose_b.pos);
            const float speed =
                length(vel_b - vel_a) +
                length(va.angular) * col_a.prediction_radius +
                length(vb.angular) * col_b.prediction_radius;
            const float raw_reach = std::max(base_gap, std::min(speculative_cap, speed * horizon));
            reach = std::nextafter(raw_reach, std::numeric_limits<float>::infinity());
        }

        const float surface_margins = col_a.surface_margin + col_b.surface_margin;
        const float pair_margin = std::max(0.0f, reach + surface_margins);

        const CollisionProxy proxy_owner_a = make_owner_proxy(owner_a);
        const CollisionProxy proxy_owner_b = make_owner_proxy(owner_b);
        const NarrowphasePairContext np_ctx{
            scene_,
            col_a_idx,
            col_b_idx,
            proxy_owner_a,
            proxy_owner_b,
            pair_margin,
            surface_margins};

        const CollisionHooks::HookEntry* hook = nullptr;
        if (hooks != nullptr) {
            hook = hooks->find_narrowphase(
                col_a_idx, col_b_idx, effective_shape_kind(col_a), effective_shape_kind(col_b));
        }

        const bool used_custom_hook = (hook != nullptr && hook->fn != nullptr);
        Status np_st = Status::Ok;
        if (used_custom_hook) {
            np_out.contacts.clear();
            np_out.basis_n = Vec3f::zero();
            np_out.basis_t1 = Vec3f::zero();
            np_out.basis_t2 = Vec3f::zero();
            np_st = hook->fn(np_ctx, np_out, hook->ctx);
            if (np_st != Status::Ok) {
                set_error(err, "specialized narrowphase hook failed for colliders " +
                          std::to_string(col_a_idx) + " and " + std::to_string(col_b_idx));
                return np_st;
            }
            if (hooks->verifier.enabled) {
                const Status vst = verify_narrowphase(*hooks, *hook, np_ctx, np_out, err);
                if (vst != Status::Ok) return vst;
            }
        } else {
            np_st = run_default_narrowphase(np_ctx, np_out, err);
            if (np_st != Status::Ok) return np_st;
        }

        if (np_out.contacts.empty()) continue;

        MappedPairIdentity identity{};
        const Status map_st = layout_.map_pair(col_a_idx, col_b_idx, pair_index, identity, err);
        if (map_st != Status::Ok) return map_st;
        ++pair_index;

        const float friction = combine_friction(
            col_a.dynamic_friction, col_b.dynamic_friction, scene_.settings.friction_combine);
        const float static_friction = combine_friction(
            col_a.friction, col_b.friction, scene_.settings.friction_combine);
        const float restitution = combine_restitution(
            col_a.restitution, col_b.restitution, scene_.settings.restitution_combine);

        const float radius_a = col_a.contact_core_radius();
        const float radius_b = col_b.contact_core_radius();

        for (const RawContactPoint& contact : np_out.contacts) {
            const Vec3f raw_normal = contact.has_normal_ab ? contact.normal_ab : -np_out.basis_n;
            const float normal_len_sq = length_sq(raw_normal);
            if (!std::isfinite(normal_len_sq) || !(normal_len_sq > 1e-12f)) {
                set_error(err, "contact manifold for colliders " + std::to_string(col_a_idx) +
                          "/" + std::to_string(col_b_idx) + " has a non-finite or zero normal");
                return Status::InvalidContactNormal;
            }
            const Vec3f normal =
                (used_custom_hook || std::fabs(normal_len_sq - 1.0f) > 1e-6f)
                    ? (raw_normal * (1.0f / std::sqrt(normal_len_sq)))
                    : raw_normal;

            const Vec3f surface_a = witness_world(contact.r_a, col_a);
            const Vec3f surface_b = witness_world(contact.r_b, col_b);
            const Vec3f world_a = surface_a + normal * col_a.surface_margin;
            const Vec3f world_b = surface_b - normal * col_b.surface_margin;

            if (!has_speculative_cap &&
                dot(normal, world_b - world_a) > base_gap &&
                base_gap + surface_margins < 0.0f) {
                continue;
            }
            if (has_speculative_cap) {
                const BodyVelocity& va = body_velocities_[static_cast<size_t>(owner_a)];
                const BodyVelocity& vb = body_velocities_[static_cast<size_t>(owner_b)];
                const Vec3f vel_a = va.linear + cross(va.angular, surface_a - body_poses_[static_cast<size_t>(owner_a)].pos);
                const Vec3f vel_b = vb.linear + cross(vb.angular, surface_b - body_poses_[static_cast<size_t>(owner_b)].pos);
                const float predicted = std::min(speculative_cap, std::max(0.0f, dot(normal, vel_a - vel_b)) * horizon);
                if (dot(normal, world_b - world_a) > std::max(base_gap, predicted)) {
                    continue;
                }
            }

            const Vec3f stored_a = witness_storage(surface_a - normal * radius_a, owner_a, identity.origin);
            const Vec3f stored_b = witness_storage(surface_b + normal * radius_b, owner_b, identity.origin);

            ExportedContact ec{};
            ec.record = make_contact_record();
            ec.record.shape_a = identity.shape_a;
            ec.record.shape_b = identity.shape_b;
            ec.record.world_index = identity.world;
            ec.record.feature = contact.feature_key;
            ec.record.point_a[0] = stored_a.x;
            ec.record.point_a[1] = stored_a.y;
            ec.record.point_a[2] = stored_a.z;
            ec.record.thickness_a = radius_a + col_a.surface_margin;
            ec.record.point_b[0] = stored_b.x;
            ec.record.point_b[1] = stored_b.y;
            ec.record.point_b[2] = stored_b.z;
            ec.record.thickness_b = radius_b + col_b.surface_margin;
            ec.record.normal[0] = normal.x;
            ec.record.normal[1] = normal.y;
            ec.record.normal[2] = normal.z;
            ec.record.friction = friction;
            ec.material = make_contact_material(restitution, static_friction);
            exported_.push_back(ec);
        }
    }

    std::stable_sort(exported_.begin(), exported_.end(), [](const ExportedContact& lhs, const ExportedContact& rhs) {
        const ContactRecord& a = lhs.record;
        const ContactRecord& b = rhs.record;
        if (a.world_index != b.world_index) return a.world_index < b.world_index;
        if (a.shape_a != b.shape_a) return a.shape_a < b.shape_a;
        if (a.shape_b != b.shape_b) return a.shape_b < b.shape_b;
        return a.feature < b.feature;
    });

    last_world_contact_demand_.assign(layout_.world_origins.size(), 0);
    for (const ExportedContact& ec : exported_) {
        if (ec.record.world_index >= 0 &&
            static_cast<size_t>(ec.record.world_index) < last_world_contact_demand_.size()) {
            last_world_contact_demand_[static_cast<size_t>(ec.record.world_index)] += 1;
        }
    }

    const int32_t candidate_count = static_cast<int32_t>(exported_.size());
    const int32_t keep = std::min(capacity, candidate_count);
    out.clear(keep);
    out.candidate_count = candidate_count;
    out.count = keep;
    for (int32_t i = 0; i < keep; ++i) {
        out.records.push_back(exported_[static_cast<size_t>(i)].record);
        out.materials.push_back(exported_[static_cast<size_t>(i)].material);
    }

    if (hooks != nullptr && hooks->reduction_fn != nullptr) {
        hooks->reduction_fn(out, hooks->reduction_ctx);
    }

    return Status::Ok;
}

Status CollisionProducer::detect_adaptive(
    const BodyPoseRecord* poses,
    int32_t pose_count,
    int32_t capacity,
    float max_time_step,
    float margin_override,
    ContactStream& out,
    float& out_time_step,
    std::string* err
) {
    if (!std::isfinite(max_time_step) || !(max_time_step > 0.0f)) {
        set_error(err, "contact refresh step must be finite and positive");
        return Status::InvalidTimeStep;
    }

    const Status st = detect(poses, pose_count, capacity, margin_override, max_time_step, out, err);
    if (st != Status::Ok) return st;

    const float contact_margin = std::isnan(margin_override)
        ? scene_.settings.collision_margin
        : margin_override;
    if (!(contact_margin > 0.0f)) {
        out_time_step = max_time_step;
        return Status::Ok;
    }

    const size_t n_bodies = scene_.bodies.size();
    std::vector<Vec3f> linear(n_bodies, Vec3f::zero());
    std::vector<float> angular(n_bodies, 0.0f);
    for (int32_t i = 0; i < pose_count; ++i) {
        const BodyPoseRecord& pose = poses[i];
        const float speed = length(pose.linear_velocity) + length(pose.angular_velocity);
        if (!std::isfinite(speed)) {
            set_error(err, "body-pose stream contains an invalid pose for body " + std::to_string(pose.body));
            return Status::InvalidPose;
        }
        const size_t bidx = static_cast<size_t>(pose.body);
        linear[bidx] = pose.linear_velocity;
        angular[bidx] = length(pose.angular_velocity);
    }

    const float step = broadphase_adaptive_timestep(
        scene_,
        policy_,
        active_collider_indices_.empty() ? nullptr : active_collider_indices_.data(),
        static_cast<int32_t>(active_collider_indices_.size()),
        aabbs_.empty() ? nullptr : aabbs_.data(),
        linear.empty() ? nullptr : linear.data(),
        angular.empty() ? nullptr : angular.data(),
        contact_margin,
        max_time_step);

    if (!std::isfinite(step) || !(step > 0.0f)) {
        set_error(err, "contact refresh step must be finite and positive");
        return Status::InvalidTimeStep;
    }

    out_time_step = step;
    return Status::Ok;
}

}  // namespace steel_ref::collision
