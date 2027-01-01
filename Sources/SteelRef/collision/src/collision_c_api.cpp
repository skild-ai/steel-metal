// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref_collision.h"

#include "steel_ref/abi/registry.hpp"
#include "steel_ref/abi/stream_types.hpp"
#include "steel_ref/collision/analytic.hpp"
#include "steel_ref/collision/broadphase.hpp"
#include "steel_ref/collision/convex.hpp"
#include "steel_ref/collision/filtering.hpp"
#include "steel_ref/collision/hooks.hpp"
#include "steel_ref/collision/mesh_sdf.hpp"
#include "steel_ref/collision/producer.hpp"
#include "steel_ref/collision/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace steel_ref;
using namespace steel_ref::collision;

// ── ABI Layout Static Assertions ───────────────────────────────────────────

static_assert(std::is_same_v<ContactRecord, ::steel_ref_contact_record>,
              "ContactRecord must be identical to steel_ref_contact_record");
static_assert(std::is_same_v<ContactMaterial, ::steel_ref_contact_material>,
              "ContactMaterial must be identical to steel_ref_contact_material");
static_assert(sizeof(steel_ref_col_shape_identity) == sizeof(ShapeIdentity), "ShapeIdentity ABI mismatch");
static_assert(sizeof(steel_ref_col_pair_index) == sizeof(PairIndex), "PairIndex ABI mismatch");
static_assert(sizeof(steel_ref_col_mesh_feature_edge) == sizeof(MeshFeatureEdge), "MeshFeatureEdge ABI mismatch");
static_assert(sizeof(steel_ref_col_world_aabb) == sizeof(WorldAABB), "WorldAABB ABI mismatch");
static_assert(sizeof(steel_ref_col_candidate_pair) == sizeof(CandidatePair), "CandidatePair ABI mismatch");
static_assert(sizeof(steel_ref_col_proxy) == sizeof(CollisionProxy), "CollisionProxy ABI mismatch");

// ── Opaque Handle Definitions ──────────────────────────────────────────────

struct steel_ref_col_scene {
    CollisionScene data;
};

struct steel_ref_col_mesh_sdf {
    std::shared_ptr<MeshSDFData> data;
};

struct steel_ref_col_convex_shape {
    ValidatedConvexShape shape;
};

struct steel_ref_col_producer {
    std::unique_ptr<CollisionProducer> impl;
    ContactStream scratch_stream;
    std::vector<BodyPoseRecord> scratch_poses;
};

namespace {

struct CNarrowphaseTrampolineCtx {
    steel_ref_col_narrowphase_pair_fn fn = nullptr;
    void* user_ctx = nullptr;
};

struct CCollisionRegistryState {
    std::vector<CollisionVerificationReport> reports;
    std::unordered_map<uint64_t, std::unique_ptr<CNarrowphaseTrampolineCtx>> shape_pair_hooks;
};

inline uint64_t pack_shape_pair_key(int32_t kind_a, int32_t kind_b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(kind_a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(kind_b));
}

CCollisionRegistryState& ensure_c_state(steel_ref_registry* reg) {
    if (!reg->reg.collision_c_state) {
        auto state = std::make_shared<CCollisionRegistryState>();
        reg->reg.collision_c_state = state;
        collision_hooks(reg->reg).verifier.reports = &state->reports;
    }
    return *static_cast<CCollisionRegistryState*>(reg->reg.collision_c_state.get());
}

const CCollisionRegistryState* find_c_state(const steel_ref_registry* reg) noexcept {
    if (reg == nullptr || !reg->reg.collision_c_state) return nullptr;
    return static_cast<const CCollisionRegistryState*>(reg->reg.collision_c_state.get());
}

void clear_err(steel_ref_error* err) noexcept {
    if (err == nullptr) return;
    err->code = STEEL_REF_OK;
    err->message[0] = '\0';
}

void set_err(steel_ref_error* err, int32_t code, const std::string& msg) noexcept {
    if (err == nullptr) return;
    err->code = code;
    const size_t n = std::min(msg.size(), static_cast<size_t>(STEEL_REF_ERROR_MESSAGE_CAPACITY - 1));
    if (n > 0) std::memcpy(err->message, msg.data(), n);
    err->message[n] = '\0';
}

inline steel_ref_col_proxy to_c_proxy(const CollisionProxy& p) noexcept {
    steel_ref_col_proxy out{};
    out.position = to_c_vec3(p.position);
    out.rotation = to_c_quat(p.rotation);
    out.size = to_c_vec3(p.size);
    out.shape = static_cast<int32_t>(p.shape);
    out.velocity_lin = to_c_vec3(p.velocity_lin);
    out.velocity_ang = to_c_vec3(p.velocity_ang);
    return out;
}

inline steel_ref_col_collider_desc to_c_collider_desc(
    const ColliderDesc& c,
    std::vector<steel_ref_vec3>& hull_storage
) {
    hull_storage.resize(c.convex_hull_vertices.size());
    for (size_t i = 0; i < c.convex_hull_vertices.size(); ++i) {
        hull_storage[i] = to_c_vec3(c.convex_hull_vertices[i]);
    }
    steel_ref_col_collider_desc d{};
    d.body = c.body;
    d.shape = static_cast<int32_t>(c.shape);
    d.size = to_c_vec3(c.size);
    d.local_position = to_c_vec3(c.local_position);
    d.local_rotation = to_c_quat(c.local_rotation);
    d.friction = c.friction;
    d.dynamic_friction = c.dynamic_friction;
    d.restitution = c.restitution;
    d.collision_group = c.collision_group;
    d.collides_with_shared_geometry = c.collides_with_shared_geometry;
    d.collision_enabled = c.collision_enabled;
    d.is_infinite_plane = c.is_infinite_plane;
    d.uses_world_space_round_anchor = c.uses_world_space_round_anchor;
    d.surface_margin = c.surface_margin;
    d.contact_gap = c.contact_gap;
    d.convex_asset_id = c.convex_asset_id;
    d.convex_hull_vertices = hull_storage.empty() ? nullptr : hull_storage.data();
    d.convex_hull_vertex_count = hull_storage.size();
    d.mesh_sdf = nullptr;
    return d;
}

inline ConvexShapeDesc from_c_convex_desc(
    const steel_ref_col_convex_shape_desc& d,
    std::vector<Vec3f>& hull_storage
) {
    ConvexShapeDesc out{};
    out.kind = static_cast<ConvexShapeKind>(d.kind);
    out.size = from_c_vec3(d.size);
    if (d.hull_vertices != nullptr && d.hull_vertex_count > 0) {
        hull_storage.resize(d.hull_vertex_count);
        for (size_t i = 0; i < d.hull_vertex_count; ++i) {
            hull_storage[i] = from_c_vec3(d.hull_vertices[i]);
        }
        out.hull_vertices = hull_storage.data();
        out.hull_vertex_count = hull_storage.size();
    } else {
        hull_storage.clear();
        out.hull_vertices = nullptr;
        out.hull_vertex_count = d.hull_vertex_count;
    }
    return out;
}

inline ConvexQueryOptions from_c_convex_opt(const steel_ref_col_convex_options* opt) noexcept {
    ConvexQueryOptions out{};
    if (opt != nullptr) {
        out.margin_a = opt->margin_a;
        out.margin_b = opt->margin_b;
        out.contact_threshold = opt->contact_threshold;
        out.max_iterations = opt->max_iterations;
    }
    return out;
}

inline void write_convex_manifold(const ConvexManifold& src, steel_ref_col_convex_manifold* dst) noexcept {
    if (dst == nullptr) return;
    dst->algorithm = static_cast<int32_t>(src.algorithm);
    dst->normal_a_to_b = to_c_vec3(src.normal_a_to_b);
    dst->signed_distance = src.signed_distance;
    const int32_t count = static_cast<int32_t>(
        std::min<size_t>(src.contacts.size(), static_cast<size_t>(STEEL_REF_COL_MAX_CONVEX_CONTACTS)));
    dst->contact_count = count;
    for (int32_t i = 0; i < count; ++i) {
        const ConvexContact& c = src.contacts[static_cast<size_t>(i)];
        dst->contacts[i].point_a = to_c_vec3(c.point_a);
        dst->contacts[i].point_b = to_c_vec3(c.point_b);
        dst->contacts[i].normal_a_to_b = to_c_vec3(c.normal_a_to_b);
        dst->contacts[i].signed_distance = c.signed_distance;
        dst->contacts[i].sort_key = c.sort_key;
    }
}

inline const BodyPoseRecord* convert_c_poses(
    const steel_ref_body_pose* poses,
    int32_t pose_count,
    std::vector<BodyPoseRecord>& storage
) {
    if (pose_count <= 0 || poses == nullptr) {
        storage.clear();
        return nullptr;
    }
    storage.resize(static_cast<size_t>(pose_count));
    for (int32_t i = 0; i < pose_count; ++i) {
        const steel_ref_body_pose& src = poses[i];
        BodyPoseRecord& dst = storage[static_cast<size_t>(i)];
        dst.body = src.body;
        dst.position = from_c_vec3(src.position);
        dst.rotation = from_c_quat(src.rotation);
        dst.linear_velocity = from_c_vec3(src.linear_velocity);
        dst.angular_velocity = from_c_vec3(src.angular_velocity);
    }
    return storage.data();
}

Status c_narrowphase_trampoline(
    const NarrowphasePairContext& ctx, NarrowphasePairOutput& out, void* user_ctx
) {
    auto* hook = static_cast<CNarrowphaseTrampolineCtx*>(user_ctx);
    if (hook == nullptr || hook->fn == nullptr) {
        return Status::InvalidArgument;
    }

    std::vector<steel_ref_vec3> hull_a;
    std::vector<steel_ref_vec3> hull_b;

    steel_ref_col_narrowphase_view view{};
    view.collider_a = ctx.collider_a;
    view.collider_b = ctx.collider_b;
    view.body_a = to_c_proxy(ctx.body_a);
    view.body_b = to_c_proxy(ctx.body_b);
    view.desc_a = to_c_collider_desc(ctx.scene.colliders[static_cast<size_t>(ctx.collider_a)], hull_a);
    view.desc_b = to_c_collider_desc(ctx.scene.colliders[static_cast<size_t>(ctx.collider_b)], hull_b);
    view.margin = ctx.margin;
    view.surface_margins = ctx.surface_margins;

    constexpr int32_t kMaxCContacts = 256;
    steel_ref_col_raw_contact raw_buf[kMaxCContacts];
    steel_ref_col_narrowphase_output c_out{};
    c_out.contacts = raw_buf;
    c_out.max_contacts = kMaxCContacts;
    c_out.contact_count = 0;

    const int32_t st = hook->fn(&view, &c_out, hook->user_ctx);
    if (st != STEEL_REF_OK) {
        return static_cast<Status>(st);
    }

    out.basis_n = from_c_vec3(c_out.basis_n);
    out.basis_t1 = from_c_vec3(c_out.basis_t1);
    out.basis_t2 = from_c_vec3(c_out.basis_t2);
    const int32_t count = std::max<int32_t>(0, std::min<int32_t>(c_out.contact_count, kMaxCContacts));
    out.contacts.clear();
    out.contacts.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        RawContactPoint cp{};
        cp.feature_key = raw_buf[i].feature_key;
        cp.r_a = from_c_vec3(raw_buf[i].r_a);
        cp.r_b = from_c_vec3(raw_buf[i].r_b);
        cp.has_normal_ab = raw_buf[i].has_normal_ab;
        cp.normal_ab = from_c_vec3(raw_buf[i].normal_ab);
        out.contacts.push_back(cp);
    }
    return Status::Ok;
}

}  // namespace

// ── Defaults Initializers ──────────────────────────────────────────────────

extern "C" {

void steel_ref_col_settings_init(steel_ref_col_settings* settings) {
    if (settings == nullptr) return;
    ProducerSettings def{};
    settings->collision_margin = def.collision_margin;
    settings->dt = def.dt;
    settings->speculative_contact_gap_max = def.speculative_contact_gap_max;
    settings->friction_combine = static_cast<uint32_t>(def.friction_combine);
    settings->restitution_combine = static_cast<uint32_t>(def.restitution_combine);
}

void steel_ref_col_collider_desc_init(steel_ref_col_collider_desc* desc) {
    if (desc == nullptr) return;
    ColliderDesc def{};
    desc->body = def.body;
    desc->shape = static_cast<int32_t>(def.shape);
    desc->size = to_c_vec3(def.size);
    desc->local_position = to_c_vec3(def.local_position);
    desc->local_rotation = to_c_quat(def.local_rotation);
    desc->friction = def.friction;
    desc->dynamic_friction = def.dynamic_friction;
    desc->restitution = def.restitution;
    desc->collision_group = def.collision_group;
    desc->collides_with_shared_geometry = def.collides_with_shared_geometry;
    desc->collision_enabled = def.collision_enabled;
    desc->is_infinite_plane = def.is_infinite_plane;
    desc->uses_world_space_round_anchor = def.uses_world_space_round_anchor;
    desc->surface_margin = def.surface_margin;
    desc->contact_gap = def.contact_gap;
    desc->convex_asset_id = def.convex_asset_id;
    desc->convex_hull_vertices = nullptr;
    desc->convex_hull_vertex_count = 0;
    desc->mesh_sdf = nullptr;
}

void steel_ref_col_convex_options_init(steel_ref_col_convex_options* opt) {
    if (opt == nullptr) return;
    ConvexQueryOptions def{};
    opt->margin_a = def.margin_a;
    opt->margin_b = def.margin_b;
    opt->contact_threshold = def.contact_threshold;
    opt->max_iterations = def.max_iterations;
}

// ── Scene & MeshSDF Construction ───────────────────────────────────────────

steel_ref_col_scene* steel_ref_col_scene_create(void) {
    try {
        return new steel_ref_col_scene{};
    } catch (...) {
        return nullptr;
    }
}

void steel_ref_col_scene_destroy(steel_ref_col_scene* scene) {
    delete scene;
}

int32_t steel_ref_col_scene_set_settings(
    steel_ref_col_scene* scene, const steel_ref_col_settings* settings
) {
    if (scene == nullptr || settings == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    scene->data.settings.collision_margin = settings->collision_margin;
    scene->data.settings.dt = settings->dt;
    scene->data.settings.speculative_contact_gap_max = settings->speculative_contact_gap_max;
    scene->data.settings.friction_combine = static_cast<FrictionCombineMode>(settings->friction_combine);
    scene->data.settings.restitution_combine = static_cast<RestitutionCombineMode>(settings->restitution_combine);
    return STEEL_REF_OK;
}

int32_t steel_ref_col_scene_add_body(
    steel_ref_col_scene* scene,
    bool is_dynamic,
    steel_ref_vec3 initial_position,
    steel_ref_quat initial_rotation
) {
    if (scene == nullptr) return -1;
    BodyDesc b{};
    b.is_dynamic = is_dynamic;
    b.initial_position = from_c_vec3(initial_position);
    b.initial_rotation = from_c_quat(initial_rotation);
    const int32_t idx = static_cast<int32_t>(scene->data.bodies.size());
    scene->data.bodies.push_back(b);
    return idx;
}

int32_t steel_ref_col_scene_add_convex_asset(
    steel_ref_col_scene* scene,
    const steel_ref_vec3* vertices,
    size_t vertex_count
) {
    if (scene == nullptr || (vertex_count > 0 && vertices == nullptr)) return -1;
    ConvexHullAssetData asset{};
    asset.vertices.resize(vertex_count);
    for (size_t i = 0; i < vertex_count; ++i) {
        asset.vertices[i] = from_c_vec3(vertices[i]);
    }
    const int32_t idx = static_cast<int32_t>(scene->data.convex_assets.size());
    scene->data.convex_assets.push_back(std::move(asset));
    return idx;
}

int32_t steel_ref_col_scene_add_excluded_body_pair(
    steel_ref_col_scene* scene, int32_t body_a, int32_t body_b
) {
    if (scene == nullptr || body_a < 0 || body_b < 0) return STEEL_REF_INVALID_ARGUMENT;
    scene->data.excluded_body_pairs.push_back(PairIndex{body_a, body_b});
    return STEEL_REF_OK;
}

steel_ref_col_mesh_sdf* steel_ref_col_mesh_sdf_create(
    steel_ref_vec3 center,
    steel_ref_vec3 size,
    steel_ref_vec3 origin,
    float voxel_size,
    steel_ref_vec3 cell_size,
    const int32_t dims[3],
    const int32_t brick_dims[3],
    const int32_t coarse_dims[3],
    const float* coarse_distances,
    size_t coarse_distance_count,
    const uint32_t* brick_table,
    size_t brick_table_count,
    const float* brick_distances,
    size_t brick_distance_count,
    const steel_ref_vec3* vertices,
    size_t vertex_count,
    const uint32_t* triangles,
    size_t triangle_index_count,
    const int32_t* support_vertex_indices,
    size_t support_vertex_count,
    const steel_ref_col_mesh_feature_edge* contact_edges,
    size_t contact_edge_count
) {
    if (dims == nullptr || brick_dims == nullptr || coarse_dims == nullptr) return nullptr;
    if (coarse_distance_count > 0 && coarse_distances == nullptr) return nullptr;
    if (brick_table_count > 0 && brick_table == nullptr) return nullptr;
    if (brick_distance_count > 0 && brick_distances == nullptr) return nullptr;
    if (vertex_count > 0 && vertices == nullptr) return nullptr;
    if (triangle_index_count > 0 && triangles == nullptr) return nullptr;
    if (support_vertex_count > 0 && support_vertex_indices == nullptr) return nullptr;
    if (contact_edge_count > 0 && contact_edges == nullptr) return nullptr;

    try {
        auto sdf = std::make_shared<MeshSDFData>();
        sdf->center = from_c_vec3(center);
        sdf->size = from_c_vec3(size);
        sdf->origin = from_c_vec3(origin);
        sdf->voxel_size = voxel_size;
        sdf->cell_size = from_c_vec3(cell_size);
        for (int i = 0; i < 3; ++i) {
            sdf->dims[i] = dims[i];
            sdf->brick_dims[i] = brick_dims[i];
            sdf->coarse_dims[i] = coarse_dims[i];
        }
        if (coarse_distance_count > 0) {
            sdf->coarse_distances.assign(coarse_distances, coarse_distances + coarse_distance_count);
        }
        if (brick_table_count > 0) {
            sdf->brick_table.assign(brick_table, brick_table + brick_table_count);
        }
        if (brick_distance_count > 0) {
            sdf->brick_distances.assign(brick_distances, brick_distances + brick_distance_count);
        }
        sdf->vertices.resize(vertex_count);
        for (size_t i = 0; i < vertex_count; ++i) {
            sdf->vertices[i] = from_c_vec3(vertices[i]);
        }
        if (triangle_index_count > 0) {
            sdf->triangles.assign(triangles, triangles + triangle_index_count);
        }
        if (support_vertex_count > 0) {
            sdf->support_vertex_indices.assign(
                support_vertex_indices, support_vertex_indices + support_vertex_count);
        }
        sdf->contact_edges.resize(contact_edge_count);
        for (size_t i = 0; i < contact_edge_count; ++i) {
            sdf->contact_edges[i].v0 = from_c_vec3(contact_edges[i].v0);
            sdf->contact_edges[i].v1 = from_c_vec3(contact_edges[i].v1);
            sdf->contact_edges[i].owned = contact_edges[i].owned;
        }

        if (!validate_mesh_sdf_data(*sdf)) {
            return nullptr;
        }

        auto* handle = new steel_ref_col_mesh_sdf{};
        handle->data = std::move(sdf);
        return handle;
    } catch (...) {
        return nullptr;
    }
}

void steel_ref_col_mesh_sdf_destroy(steel_ref_col_mesh_sdf* sdf) {
    delete sdf;
}

int32_t steel_ref_col_scene_add_collider(
    steel_ref_col_scene* scene, const steel_ref_col_collider_desc* desc
) {
    if (scene == nullptr || desc == nullptr) return -1;
    if (desc->convex_hull_vertex_count > 0 && desc->convex_hull_vertices == nullptr) return -1;

    ColliderDesc c{};
    c.body = desc->body;
    c.shape = static_cast<ShapeKind>(desc->shape);
    c.size = from_c_vec3(desc->size);
    c.local_position = from_c_vec3(desc->local_position);
    c.local_rotation = from_c_quat(desc->local_rotation);
    c.friction = desc->friction;
    c.dynamic_friction = desc->dynamic_friction;
    c.restitution = desc->restitution;
    c.collision_group = desc->collision_group;
    c.collides_with_shared_geometry = desc->collides_with_shared_geometry;
    c.collision_enabled = desc->collision_enabled;
    c.is_infinite_plane = desc->is_infinite_plane;
    c.uses_world_space_round_anchor = desc->uses_world_space_round_anchor;
    c.surface_margin = desc->surface_margin;
    c.contact_gap = desc->contact_gap;
    c.convex_asset_id = desc->convex_asset_id;
    if (desc->convex_hull_vertex_count > 0) {
        c.convex_hull_vertices.resize(desc->convex_hull_vertex_count);
        for (size_t i = 0; i < desc->convex_hull_vertex_count; ++i) {
            c.convex_hull_vertices[i] = from_c_vec3(desc->convex_hull_vertices[i]);
        }
    }
    if (desc->mesh_sdf != nullptr) {
        c.mesh_sdf = desc->mesh_sdf->data;
    }

    const int32_t idx = static_cast<int32_t>(scene->data.colliders.size());
    scene->data.colliders.push_back(std::move(c));
    return idx;
}

// ── Producer Lifecycle & Detection ─────────────────────────────────────────

steel_ref_col_producer* steel_ref_col_producer_create(
    const steel_ref_col_scene* scene,
    int32_t group_rule,
    const int32_t* newton_groups,
    size_t newton_group_count,
    const steel_ref_col_pair_index* excluded_shape_pairs,
    size_t excluded_shape_pair_count,
    steel_ref_registry* registry,
    steel_ref_error* err
) {
    clear_err(err);
    if (scene == nullptr) {
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "scene must not be null");
        return nullptr;
    }
    if ((newton_group_count > 0 && newton_groups == nullptr) ||
        (excluded_shape_pair_count > 0 && excluded_shape_pairs == nullptr)) {
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "null filter array with non-zero count");
        return nullptr;
    }

    try {
        CollisionFilter filter{};
        filter.group_rule = static_cast<GroupRuleKind>(group_rule);
        if (newton_group_count > 0) {
            filter.newton_groups.assign(newton_groups, newton_groups + newton_group_count);
        }
        if (excluded_shape_pair_count > 0) {
            filter.excluded_shape_pairs.resize(excluded_shape_pair_count);
            for (size_t i = 0; i < excluded_shape_pair_count; ++i) {
                filter.excluded_shape_pairs[i] = PairIndex{excluded_shape_pairs[i].a, excluded_shape_pairs[i].b};
            }
        }

        std::unique_ptr<CollisionProducer> impl;
        std::string err_msg;
        const Status st = CollisionProducer::create(
            scene->data,
            std::move(filter),
            impl,
            registry != nullptr ? &registry->reg : nullptr,
            &err_msg);
        if (st != Status::Ok) {
            set_err(err, static_cast<int32_t>(st), err_msg);
            return nullptr;
        }

        auto* handle = new steel_ref_col_producer{};
        handle->impl = std::move(impl);
        return handle;
    } catch (...) {
        set_err(err, STEEL_REF_CAPACITY_EXCEEDED, "out of memory creating collision producer");
        return nullptr;
    }
}

void steel_ref_col_producer_destroy(steel_ref_col_producer* producer) {
    delete producer;
}

int32_t steel_ref_col_producer_configure_export(
    steel_ref_col_producer* producer,
    const steel_ref_col_shape_identity* shapes,
    size_t shape_count,
    const steel_ref_vec3* world_origins,
    size_t world_count,
    steel_ref_error* err
) {
    clear_err(err);
    if (producer == nullptr || producer->impl == nullptr) {
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "producer must not be null");
        return STEEL_REF_INVALID_ARGUMENT;
    }
    if ((shape_count > 0 && shapes == nullptr) || (world_count > 0 && world_origins == nullptr)) {
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "null export layout buffer");
        return STEEL_REF_INVALID_ARGUMENT;
    }

    std::vector<ShapeIdentity> svec(shape_count);
    for (size_t i = 0; i < shape_count; ++i) {
        svec[i] = ShapeIdentity{shapes[i].shape, shapes[i].world};
    }
    std::vector<Vec3f> ovec(world_count);
    for (size_t i = 0; i < world_count; ++i) {
        ovec[i] = from_c_vec3(world_origins[i]);
    }

    std::string err_msg;
    const Status st = producer->impl->configure_export(svec, ovec, &err_msg);
    if (st != Status::Ok) set_err(err, static_cast<int32_t>(st), err_msg);
    return static_cast<int32_t>(st);
}

int32_t steel_ref_col_producer_detect(
    steel_ref_col_producer* producer,
    const steel_ref_body_pose* poses,
    int32_t pose_count,
    int32_t capacity,
    float margin_override,
    float prediction_horizon_override,
    steel_ref_contact_record* out_records,
    steel_ref_contact_material* out_materials,
    int32_t* out_count,
    int32_t* out_candidate_count,
    steel_ref_error* err
) {
    clear_err(err);
    if (producer == nullptr || producer->impl == nullptr) {
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "producer must not be null");
        return STEEL_REF_INVALID_ARGUMENT;
    }
    if (capacity > 0 && out_records == nullptr) {
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "out_records must not be null when capacity > 0");
        return STEEL_REF_INVALID_ARGUMENT;
    }

    const BodyPoseRecord* cpp_poses = convert_c_poses(poses, pose_count, producer->scratch_poses);
    std::string err_msg;
    const Status st = producer->impl->detect(
        cpp_poses,
        pose_count,
        capacity,
        margin_override,
        prediction_horizon_override,
        producer->scratch_stream,
        &err_msg);
    if (st != Status::Ok) {
        set_err(err, static_cast<int32_t>(st), err_msg);
        return static_cast<int32_t>(st);
    }

    const int32_t count = producer->scratch_stream.count;
    if (count > 0) {
        std::copy_n(producer->scratch_stream.records.data(), static_cast<size_t>(count), out_records);
        if (out_materials != nullptr) {
            std::copy_n(producer->scratch_stream.materials.data(), static_cast<size_t>(count), out_materials);
        }
    }
    if (out_count != nullptr) *out_count = count;
    if (out_candidate_count != nullptr) *out_candidate_count = producer->scratch_stream.candidate_count;
    return STEEL_REF_OK;
}

int32_t steel_ref_col_producer_detect_adaptive(
    steel_ref_col_producer* producer,
    const steel_ref_body_pose* poses,
    int32_t pose_count,
    int32_t capacity,
    float max_time_step,
    float margin_override,
    steel_ref_contact_record* out_records,
    steel_ref_contact_material* out_materials,
    int32_t* out_count,
    int32_t* out_candidate_count,
    float* out_time_step,
    steel_ref_error* err
) {
    clear_err(err);
    if (producer == nullptr || producer->impl == nullptr) {
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "producer must not be null");
        return STEEL_REF_INVALID_ARGUMENT;
    }
    if (capacity > 0 && out_records == nullptr) {
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "out_records must not be null when capacity > 0");
        return STEEL_REF_INVALID_ARGUMENT;
    }

    const BodyPoseRecord* cpp_poses = convert_c_poses(poses, pose_count, producer->scratch_poses);
    std::string err_msg;
    float step = max_time_step;
    const Status st = producer->impl->detect_adaptive(
        cpp_poses,
        pose_count,
        capacity,
        max_time_step,
        margin_override,
        producer->scratch_stream,
        step,
        &err_msg);
    if (st != Status::Ok) {
        set_err(err, static_cast<int32_t>(st), err_msg);
        return static_cast<int32_t>(st);
    }

    const int32_t count = producer->scratch_stream.count;
    if (count > 0) {
        std::copy_n(producer->scratch_stream.records.data(), static_cast<size_t>(count), out_records);
        if (out_materials != nullptr) {
            std::copy_n(producer->scratch_stream.materials.data(), static_cast<size_t>(count), out_materials);
        }
    }
    if (out_count != nullptr) *out_count = count;
    if (out_candidate_count != nullptr) *out_candidate_count = producer->scratch_stream.candidate_count;
    if (out_time_step != nullptr) *out_time_step = step;
    return STEEL_REF_OK;
}

int32_t steel_ref_col_producer_last_world_demand(
    const steel_ref_col_producer* producer,
    int32_t* out_demand,
    int32_t max_worlds
) {
    if (producer == nullptr || producer->impl == nullptr) return 0;
    const auto& demand = producer->impl->last_world_contact_demand();
    const int32_t total = static_cast<int32_t>(demand.size());
    if (out_demand != nullptr && max_worlds > 0) {
        const int32_t n = std::min(total, max_worlds);
        for (int32_t i = 0; i < n; ++i) {
            out_demand[i] = demand[static_cast<size_t>(i)];
        }
    }
    return total;
}

int32_t steel_ref_col_producer_initial_manifold_point_estimate(
    const steel_ref_col_producer* producer
) {
    if (producer == nullptr || producer->impl == nullptr) return 0;
    return producer->impl->initial_manifold_point_estimate();
}

void steel_ref_col_producer_set_registry(
    steel_ref_col_producer* producer,
    steel_ref_registry* registry
) {
    if (producer == nullptr || producer->impl == nullptr) return;
    producer->impl->set_registry(registry != nullptr ? &registry->reg : nullptr);
}

// ── Standalone ConvexNarrowPhase ───────────────────────────────────────────

steel_ref_col_convex_shape* steel_ref_col_convex_validate(
    const steel_ref_col_convex_shape_desc* desc,
    int32_t operand,
    int32_t* out_failure_kind,
    steel_ref_error* err
) {
    clear_err(err);
    if (desc == nullptr) {
        if (out_failure_kind != nullptr) *out_failure_kind = STEEL_REF_COL_CONVEX_FAIL_NON_FINITE_PARAMETER;
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "convex shape descriptor must not be null");
        return nullptr;
    }

    std::vector<Vec3f> hull_storage;
    ValidatedConvexShape validated{};
    ConvexFailure fail{};
    if (!convex_validate(from_c_convex_desc(*desc, hull_storage), operand, validated, &fail)) {
        if (out_failure_kind != nullptr) *out_failure_kind = static_cast<int32_t>(fail.kind);
        set_err(err, STEEL_REF_CONVEX_QUERY_FAILED, fail.detail);
        return nullptr;
    }
    if (out_failure_kind != nullptr) *out_failure_kind = STEEL_REF_COL_CONVEX_FAIL_NONE;

    auto* handle = new steel_ref_col_convex_shape{};
    handle->shape = std::move(validated);
    return handle;
}

void steel_ref_col_convex_shape_destroy(steel_ref_col_convex_shape* shape) {
    delete shape;
}

bool steel_ref_col_convex_query(
    const steel_ref_col_convex_shape_desc* a,
    steel_ref_transform pose_a,
    const steel_ref_col_convex_shape_desc* b,
    steel_ref_transform pose_b,
    const steel_ref_col_convex_options* opt,
    steel_ref_col_convex_manifold* out_manifold,
    int32_t* out_failure_kind,
    steel_ref_error* err
) {
    clear_err(err);
    if (a == nullptr || b == nullptr) {
        if (out_failure_kind != nullptr) *out_failure_kind = STEEL_REF_COL_CONVEX_FAIL_NON_FINITE_PARAMETER;
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "convex shape descriptors must not be null");
        return false;
    }

    std::vector<Vec3f> hull_a;
    std::vector<Vec3f> hull_b;
    ConvexManifold manifold{};
    ConvexFailure fail{};
    const bool ok = convex_query(
        from_c_convex_desc(*a, hull_a),
        from_c_transform(pose_a),
        from_c_convex_desc(*b, hull_b),
        from_c_transform(pose_b),
        from_c_convex_opt(opt),
        manifold,
        &fail);
    if (!ok) {
        if (out_failure_kind != nullptr) *out_failure_kind = static_cast<int32_t>(fail.kind);
        set_err(err, STEEL_REF_CONVEX_QUERY_FAILED, fail.detail);
        return false;
    }
    if (out_failure_kind != nullptr) *out_failure_kind = STEEL_REF_COL_CONVEX_FAIL_NONE;
    write_convex_manifold(manifold, out_manifold);
    return true;
}

bool steel_ref_col_convex_query_validated(
    const steel_ref_col_convex_shape* a,
    steel_ref_transform pose_a,
    const steel_ref_col_convex_shape* b,
    steel_ref_transform pose_b,
    const steel_ref_col_convex_options* opt,
    steel_ref_col_convex_manifold* out_manifold,
    int32_t* out_failure_kind,
    steel_ref_error* err
) {
    clear_err(err);
    if (a == nullptr || b == nullptr) {
        if (out_failure_kind != nullptr) *out_failure_kind = STEEL_REF_COL_CONVEX_FAIL_NON_FINITE_PARAMETER;
        set_err(err, STEEL_REF_INVALID_ARGUMENT, "validated convex shapes must not be null");
        return false;
    }

    ConvexManifold manifold{};
    ConvexFailure fail{};
    const bool ok = convex_query_validated(
        a->shape,
        from_c_transform(pose_a),
        b->shape,
        from_c_transform(pose_b),
        from_c_convex_opt(opt),
        manifold,
        &fail);
    if (!ok) {
        if (out_failure_kind != nullptr) *out_failure_kind = static_cast<int32_t>(fail.kind);
        set_err(err, STEEL_REF_CONVEX_QUERY_FAILED, fail.detail);
        return false;
    }
    if (out_failure_kind != nullptr) *out_failure_kind = STEEL_REF_COL_CONVEX_FAIL_NONE;
    write_convex_manifold(manifold, out_manifold);
    return true;
}

bool steel_ref_col_convex_point_distance(
    const steel_ref_col_convex_shape* shape,
    steel_ref_vec3 local_point,
    float* out_distance,
    steel_ref_vec3* out_gradient
) {
    if (shape == nullptr) return false;
    float dist = 0.0f;
    Vec3f grad = Vec3f::zero();
    if (!convex_point_distance(shape->shape, from_c_vec3(local_point), dist, grad)) {
        return false;
    }
    if (out_distance != nullptr) *out_distance = dist;
    if (out_gradient != nullptr) *out_gradient = to_c_vec3(grad);
    return true;
}

steel_ref_vec3 steel_ref_col_stable_convex_support_center(
    const steel_ref_vec3* vertices,
    size_t vertex_count
) {
    if (vertices == nullptr || vertex_count == 0) {
        return to_c_vec3(Vec3f::zero());
    }
    const Vec3f base = from_c_vec3(vertices[0]);
    Vec3f sum = Vec3f::zero();
    for (size_t i = 1; i < vertex_count; ++i) {
        sum += from_c_vec3(vertices[i]) - base;
    }
    return to_c_vec3(base + sum / static_cast<float>(vertex_count));
}

// ── Collision Registry Hooks & Verifier (on shared steel_ref_registry) ─────

int32_t steel_ref_col_registry_register_shape_pair(
    steel_ref_registry* reg,
    int32_t kind_a,
    int32_t kind_b,
    steel_ref_col_narrowphase_pair_fn fn,
    void* user_ctx,
    const char* name
) {
    if (reg == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        CCollisionRegistryState& state = ensure_c_state(reg);
        CollisionHooks& hooks = collision_hooks(reg->reg);
        std::lock_guard<std::mutex> lock(hooks.verifier_mutex);
        const uint64_t key = pack_shape_pair_key(kind_a, kind_b);
        if (fn == nullptr) {
            hooks.register_shape_pair(
                static_cast<ShapeKind>(kind_a),
                static_cast<ShapeKind>(kind_b),
                nullptr,
                nullptr);
            state.shape_pair_hooks.erase(key);
            return STEEL_REF_OK;
        }
        auto& slot = state.shape_pair_hooks[key];
        if (!slot) {
            slot = std::make_unique<CNarrowphaseTrampolineCtx>();
        }
        slot->fn = fn;
        slot->user_ctx = user_ctx;
        hooks.register_shape_pair(
            static_cast<ShapeKind>(kind_a),
            static_cast<ShapeKind>(kind_b),
            c_narrowphase_trampoline,
            slot.get(),
            name != nullptr ? std::string(name) : std::string("shape_pair"));
        return STEEL_REF_OK;
    } catch (...) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    }
}

void steel_ref_col_registry_enable_verifier(
    steel_ref_registry* reg,
    bool enabled,
    double point_tol,
    double normal_tol,
    bool abort_on_failure
) {
    if (reg == nullptr) return;
    CCollisionRegistryState& state = ensure_c_state(reg);
    CollisionHooks& hooks = collision_hooks(reg->reg);
    std::lock_guard<std::mutex> lock(hooks.verifier_mutex);
    hooks.verifier.enabled = enabled;
    hooks.verifier.point_tol = point_tol;
    hooks.verifier.normal_tol = normal_tol;
    hooks.verifier.abort_on_failure = abort_on_failure;
    hooks.verifier.reports = &state.reports;
    if (enabled) {
        state.reports.clear();
    }
}

size_t steel_ref_col_registry_verifier_report_count(const steel_ref_registry* reg) {
    if (reg == nullptr) return 0;
    const CollisionHooks* hooks = find_collision_hooks(&reg->reg);
    if (hooks != nullptr) {
        std::lock_guard<std::mutex> lock(hooks->verifier_mutex);
        if (const CCollisionRegistryState* state = find_c_state(reg)) {
            return state->reports.size();
        }
        if (hooks->verifier.reports != nullptr) {
            return hooks->verifier.reports->size();
        }
        return 0;
    }
    if (const CCollisionRegistryState* state = find_c_state(reg)) {
        return state->reports.size();
    }
    return 0;
}

size_t steel_ref_col_registry_verifier_failure_count(const steel_ref_registry* reg) {
    if (reg == nullptr) return 0;
    const CollisionHooks* hooks = find_collision_hooks(&reg->reg);
    auto count_failures = [](const std::vector<CollisionVerificationReport>* reports) -> size_t {
        if (reports == nullptr) return 0;
        size_t failures = 0;
        for (const CollisionVerificationReport& r : *reports) {
            if (!r.passed) ++failures;
        }
        return failures;
    };
    if (hooks != nullptr) {
        std::lock_guard<std::mutex> lock(hooks->verifier_mutex);
        if (const CCollisionRegistryState* state = find_c_state(reg)) {
            return count_failures(&state->reports);
        }
        return count_failures(hooks->verifier.reports);
    }
    if (const CCollisionRegistryState* state = find_c_state(reg)) {
        return count_failures(&state->reports);
    }
    return 0;
}

}  // extern "C"
