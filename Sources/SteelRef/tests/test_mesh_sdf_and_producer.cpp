// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/collision/mesh_sdf.hpp"
#include "steel_ref/collision/producer.hpp"
#include "steel_ref/collision/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace steel_ref;
using namespace steel_ref::collision;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                   \
    do {                                                                                        \
        const double _a = static_cast<double>(a);                                               \
        const double _b = static_cast<double>(b);                                               \
        if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) {           \
            std::fprintf(stderr, "CHECK_NEAR FAILED at %s:%d: %s=%.9g vs %s=%.9g (tol=%.3g)\n", \
                         __FILE__, __LINE__, #a, _a, #b, _b, static_cast<double>(tol));         \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

float exact_box_sdf(const Vec3f& p, const Vec3f& half) {
    const Vec3f q = cwise_abs(p) - half;
    const Vec3f outside = cwise_max(q, Vec3f::zero());
    return length(outside) + std::min(max_comp(q), 0.0f);
}

/// Build a procedural cube MeshSDFData with sparse 8x8x8 fine bricks (including an empty brick
/// to exercise fine interior, brick-to-empty seam, and 2x coarse fallback sampling).
std::shared_ptr<MeshSDFData> make_procedural_cube_sdf(Vec3f half = Vec3f::splat(0.5f)) {
    auto sdf = std::make_shared<MeshSDFData>();
    sdf->center = Vec3f::zero();
    sdf->size = half * 2.0f;

    // 17x17x17 fine grid spanning [-0.8, +0.8] -> cell_size = 0.1
    // Coarse 2x grid: 9x9x9 spanning [-0.8, +0.8] -> coarse step = 0.2
    // Brick grid: 3x3x3 bricks of 8x8x8 samples each (indices 0..7, 8..15, 16..23)
    sdf->origin = Vec3f(-0.8f, -0.8f, -0.8f);
    sdf->voxel_size = 0.1f;
    sdf->cell_size = Vec3f(0.1f, 0.1f, 0.1f);
    sdf->dims[0] = sdf->dims[1] = sdf->dims[2] = 17;
    sdf->coarse_dims[0] = sdf->coarse_dims[1] = sdf->coarse_dims[2] = 9;
    sdf->brick_dims[0] = sdf->brick_dims[1] = sdf->brick_dims[2] = 3;

    sdf->coarse_distances.resize(9u * 9u * 9u);
    for (int32_t cz = 0; cz < 9; ++cz) {
        for (int32_t cy = 0; cy < 9; ++cy) {
            for (int32_t cx = 0; cx < 9; ++cx) {
                const Vec3f pt = sdf->origin + Vec3f(
                    static_cast<float>(2 * cx) * sdf->cell_size.x,
                    static_cast<float>(2 * cy) * sdf->cell_size.y,
                    static_cast<float>(2 * cz) * sdf->cell_size.z);
                sdf->coarse_distances[static_cast<size_t>(cx + 9 * (cy + 9 * cz))] = exact_box_sdf(pt, half);
            }
        }
    }

    // Allocate bricks near the cube surface (bx,by,bz in {0,1}), leaving outer slice == 2 empty
    // so (lx==7) at brick (1,1,1) -> (2,1,1) exercises the active-to-empty seam fallback,
    // and brick (2,2,2) exercises pure coarse fallback!
    sdf->brick_table.assign(27u, 0xFFFFFFFFu);
    uint32_t next_brick = 0;
    for (int32_t bz = 0; bz < 2; ++bz) {
        for (int32_t by = 0; by < 2; ++by) {
            for (int32_t bx = 0; bx < 2; ++bx) {
                const size_t flat = static_cast<size_t>(bx + 3 * (by + 3 * bz));
                sdf->brick_table[flat] = next_brick++;
                const size_t base = sdf->brick_distances.size();
                sdf->brick_distances.resize(base + 512u);
                for (int32_t lz = 0; lz < 8; ++lz) {
                    for (int32_t ly = 0; ly < 8; ++ly) {
                        for (int32_t lx = 0; lx < 8; ++lx) {
                            const int32_t gx = bx * 8 + lx;
                            const int32_t gy = by * 8 + ly;
                            const int32_t gz = bz * 8 + lz;
                            const Vec3f pt = sdf->origin + Vec3f(
                                static_cast<float>(gx) * sdf->cell_size.x,
                                static_cast<float>(gy) * sdf->cell_size.y,
                                static_cast<float>(gz) * sdf->cell_size.z);
                            sdf->brick_distances[base + static_cast<size_t>(lx + 8 * (ly + 8 * lz))] =
                                exact_box_sdf(pt, half);
                        }
                    }
                }
            }
        }
    }

    // Cube 8 vertices
    for (int k = 0; k < 8; ++k) {
        sdf->vertices.emplace_back(
            (k & 1) ? half.x : -half.x,
            (k & 2) ? half.y : -half.y,
            (k & 4) ? half.z : -half.z);
        sdf->support_vertex_indices.push_back(k);
    }

    // 12 outward-wound triangles (CCW from outside)
    const uint32_t tris[36] = {
        0, 2, 3,  0, 3, 1,  // -Z
        4, 5, 7,  4, 7, 6,  // +Z
        0, 1, 5,  0, 5, 4,  // -Y
        2, 6, 7,  2, 7, 3,  // +Y
        0, 4, 6,  0, 6, 2,  // -X
        1, 3, 7,  1, 7, 5,  // +X
    };
    sdf->triangles.assign(tris, tris + 36);

    // 12 cube edges with endpoint ownership so each vertex is owned cleanly
    const int edge_pairs[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},  // X edges (own all 8 vertices via bit 0 & bit 1)
        {0, 2}, {1, 3}, {4, 6}, {5, 7},  // Y edges
        {0, 4}, {1, 5}, {2, 6}, {3, 7},  // Z edges
    };
    for (int e = 0; e < 12; ++e) {
        MeshFeatureEdge fe{};
        fe.v0 = sdf->vertices[static_cast<size_t>(edge_pairs[e][0])];
        fe.v1 = sdf->vertices[static_cast<size_t>(edge_pairs[e][1])];
        fe.owned = (e < 4) ? 3u : 0u;  // first 4 edges own all 8 endpoints
        sdf->contact_edges.push_back(fe);
    }

    return sdf;
}

void test_mesh_sdf_sampling_and_narrowphase() {
    const auto cube_sdf = make_procedural_cube_sdf(Vec3f::splat(0.5f));

    // 1. SparseGrid sampling: fine interior, brick-to-empty seam, coarse fallback, out-of-bounds
    float dist = 0.0f;
    Vec3f grad = Vec3f::zero();
    // Fine interior (brick (1,1,1), lx=5 -> gx=13, x=0.5 exact face)
    CHECK(mesh_sdf_sample(*cube_sdf, Vec3f(0.55f, 0.0f, 0.0f), dist, grad));
    CHECK_NEAR(dist, 0.05f, 1e-3);
    CHECK_NEAR(grad.x, 1.0f, 1e-2);

    // Seam across active brick (1,1,1) into empty brick (2,1,1): gx in [15, 16] => x in [0.7, 0.8]
    CHECK(mesh_sdf_sample(*cube_sdf, Vec3f(0.75f, 0.0f, 0.0f), dist, grad));
    CHECK_NEAR(dist, 0.25f, 1e-2);
    CHECK_NEAR(grad.x, 1.0f, 5e-2);

    // Clamped sampling outside [-0.8, 0.8]
    CHECK(!mesh_sdf_sample(*cube_sdf, Vec3f(1.5f, 0.0f, 0.0f), dist, grad));
    const float clamped = mesh_sdf_sample_clamped(*cube_sdf, Vec3f(1.5f, 0.0f, 0.0f));
    CHECK_NEAR(clamped, 1.0f, 2e-2);

    // Build a 25x25x25 SDF where all bricks are empty to directly hit the coarse-only branch
    {
        auto sparse = std::make_shared<MeshSDFData>();
        sparse->origin = Vec3f(-1.2f, -1.2f, -1.2f);
        sparse->voxel_size = 0.1f;
        sparse->cell_size = Vec3f(0.1f, 0.1f, 0.1f);
        sparse->dims[0] = sparse->dims[1] = sparse->dims[2] = 25;
        sparse->coarse_dims[0] = sparse->coarse_dims[1] = sparse->coarse_dims[2] = 13;
        sparse->brick_dims[0] = sparse->brick_dims[1] = sparse->brick_dims[2] = 4;
        sparse->coarse_distances.resize(13u * 13u * 13u);
        for (int32_t cz = 0; cz < 13; ++cz) {
            for (int32_t cy = 0; cy < 13; ++cy) {
                for (int32_t cx = 0; cx < 13; ++cx) {
                    const Vec3f pt = sparse->origin + Vec3f(
                        static_cast<float>(2 * cx) * 0.1f,
                        static_cast<float>(2 * cy) * 0.1f,
                        static_cast<float>(2 * cz) * 0.1f);
                    sparse->coarse_distances[static_cast<size_t>(cx + 13 * (cy + 13 * cz))] =
                        exact_box_sdf(pt, Vec3f::splat(0.5f));
                }
            }
        }
        sparse->brick_table.assign(64u, 0xFFFFFFFFu);  // all empty => coarse-only
        CHECK(mesh_sdf_sample(*sparse, Vec3f(0.95f, 0.0f, 0.0f), dist, grad));
        CHECK_NEAR(dist, 0.45f, 1e-2);
        CHECK_NEAR(grad.x, 1.0f, 1e-2);
    }

    // 2. Mesh vs InfinitePlane, Mesh vs Mesh (Brent edge search + MeshReduction), Mesh vs Convex
    CollisionScene scene{};
    scene.bodies.push_back(BodyDesc{false, Vec3f::zero(), Quatf::identity()});           // 0: static plane
    scene.bodies.push_back(BodyDesc{true, Vec3f(0, 0, 0.48f), Quatf::identity()});       // 1: mesh A
    scene.bodies.push_back(BodyDesc{true, Vec3f(0, 0, 1.44f), Quatf::identity()});       // 2: mesh B on top of A
    scene.bodies.push_back(BodyDesc{true, Vec3f(0.96f, 0, 0.48f), Quatf::identity()});   // 3: sphere touching mesh A

    ColliderDesc plane{};
    plane.body = 0;
    plane.shape = ShapeKind::InfinitePlane;
    plane.is_infinite_plane = true;

    ColliderDesc mesh_a{};
    mesh_a.body = 1;
    mesh_a.shape = ShapeKind::MeshSDF;
    mesh_a.mesh_sdf = cube_sdf;

    ColliderDesc mesh_b{};
    mesh_b.body = 2;
    mesh_b.shape = ShapeKind::MeshSDF;
    mesh_b.mesh_sdf = cube_sdf;

    ColliderDesc sph{};
    sph.body = 3;
    sph.shape = ShapeKind::Sphere;
    sph.size = Vec3f(1.0f, 0.0f, 0.0f);  // radius 0.5

    scene.colliders = {plane, mesh_a, mesh_b, sph};
    std::string err;
    CHECK(validate_and_prepare_scene(scene, &err) == Status::Ok);

    // Run through CollisionProducer (tests dispatch order: MeshSDF before InfinitePlane!)
    std::unique_ptr<CollisionProducer> prod;
    CHECK(CollisionProducer::create(scene, CollisionFilter{}, prod, nullptr, &err) == Status::Ok);

    BodyPoseRecord poses[3]{};
    poses[0].body = 1;
    poses[0].position = Vec3f(0, 0, 0.48f);
    poses[0].rotation = Quatf::identity();
    poses[1].body = 2;
    poses[1].position = Vec3f(0, 0, 1.44f);
    poses[1].rotation = Quatf::identity();
    poses[2].body = 3;
    poses[2].position = Vec3f(0.96f, 0, 0.48f);
    poses[2].rotation = Quatf::identity();

    ContactStream stream{};
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    CHECK(prod->detect(poses, 3, 256, nan_f, nan_f, stream, &err) == Status::Ok);

    int mesh_plane_count = 0;
    int mesh_mesh_count = 0;
    int mesh_sphere_count = 0;
    for (int32_t i = 0; i < stream.count; ++i) {
        const ContactRecord& r = stream.records[static_cast<size_t>(i)];
        if (r.shape_a == 0 && r.shape_b == 1) ++mesh_plane_count;
        if (r.shape_a == 1 && r.shape_b == 2) ++mesh_mesh_count;
        if (r.shape_a == 1 && r.shape_b == 3) ++mesh_sphere_count;
    }
    CHECK(mesh_plane_count >= 4);
    CHECK(mesh_mesh_count >= 4);
    CHECK(mesh_sphere_count >= 1);
}

void test_producer_multiworld_speculative_and_clipping() {
    // Shared static ground plane + 2 replica worlds with world_origins (0,0,0) and (20,0,0)
    CollisionScene scene{};
    scene.settings.collision_margin = 0.01f;
    scene.settings.dt = 0.01f;
    scene.settings.speculative_contact_gap_max = 0.25f;
    scene.settings.friction_combine = FrictionCombineMode::GeometricMean;
    scene.settings.restitution_combine = RestitutionCombineMode::Maximum;

    scene.bodies.push_back(BodyDesc{false, Vec3f::zero(), Quatf::identity()});             // 0: static plane
    scene.bodies.push_back(BodyDesc{true, Vec3f(0.0f, 0.0f, 0.6f), Quatf::identity()});    // 1: world 0 sphere
    scene.bodies.push_back(BodyDesc{true, Vec3f(20.0f, 0.0f, 0.49f), Quatf::identity()});  // 2: world 1 box

    ColliderDesc plane{};
    plane.body = 0;
    plane.shape = ShapeKind::InfinitePlane;
    plane.is_infinite_plane = true;
    plane.friction = 0.9f;
    plane.dynamic_friction = 0.8f;
    plane.restitution = 0.1f;

    ColliderDesc sph{};
    sph.body = 1;
    sph.shape = ShapeKind::Sphere;
    sph.size = Vec3f(1.0f, 0.0f, 0.0f);  // radius 0.5
    sph.friction = 0.4f;
    sph.dynamic_friction = 0.2f;
    sph.restitution = 0.5f;
    sph.surface_margin = 0.01f;

    ColliderDesc box{};
    box.body = 2;
    box.shape = ShapeKind::Box;
    box.size = Vec3f(1.0f, 1.0f, 1.0f);
    box.friction = 0.4f;
    box.dynamic_friction = 0.2f;
    box.restitution = 0.3f;

    scene.colliders = {plane, sph, box};

    std::unique_ptr<CollisionProducer> prod;
    std::string err;
    CHECK(CollisionProducer::create(scene, CollisionFilter{}, prod, nullptr, &err) == Status::Ok);

    const std::vector<ShapeIdentity> ids = {
        ShapeIdentity{99, -1},
        ShapeIdentity{0, 0},
        ShapeIdentity{0, 1},
    };
    const std::vector<Vec3f> origins = {Vec3f(0.0f, 0.0f, 0.0f), Vec3f(20.0f, 0.0f, 0.0f)};
    CHECK(prod->configure_export(ids, origins, &err) == Status::Ok);

    // Sphere in world 0 at z = 0.60 (gap = 0.10 - 0.01 surface_margin = 0.09).
    // Case A: moving UP (away from plane) -> speculative closing filter drops it!
    BodyPoseRecord poses[2]{};
    poses[0].body = 1;
    poses[0].position = Vec3f(0.0f, 0.0f, 0.60f);
    poses[0].rotation = Quatf::identity();
    poses[0].linear_velocity = Vec3f(0.0f, 0.0f, +15.0f);  // moving away!

    poses[1].body = 2;
    poses[1].position = Vec3f(20.0f, 0.0f, 0.49f);
    poses[1].rotation = Quatf::identity();
    poses[1].linear_velocity = Vec3f::zero();

    ContactStream stream{};
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    CHECK(prod->detect(poses, 2, 64, nan_f, nan_f, stream, &err) == Status::Ok);
    CHECK(prod->last_world_contact_demand().size() == 2);
    CHECK(prod->last_world_contact_demand()[0] == 0);
    CHECK(prod->last_world_contact_demand()[1] == 4);
    CHECK(stream.count == 4);
    // Verify static plane witness stored as world - origin (x near 0, not 20!)
    for (int32_t i = 0; i < stream.count; ++i) {
        const ContactRecord& r = stream.records[static_cast<size_t>(i)];
        CHECK(r.world_index == 1);
        CHECK(r.shape_a == 99 && r.shape_b == 0);
        CHECK(std::fabs(r.point_a[0]) < 0.6f);  // world 20 - origin 20 => [-0.5, 0.5]
        CHECK_NEAR(r.friction, std::sqrt(0.8f * 0.2f), 1e-5);
        CHECK_NEAR(stream.materials[static_cast<size_t>(i)].restitution, 0.3f, 1e-5);
        CHECK_NEAR(stream.materials[static_cast<size_t>(i)].static_friction, std::sqrt(0.9f * 0.4f), 1e-5);
    }

    // Case B: sphere moving DOWN at -15 m/s over dt=0.01 -> predicted closing = 0.15 > gap 0.09 -> kept!
    poses[0].linear_velocity = Vec3f(0.0f, 0.0f, -15.0f);
    CHECK(prod->detect(poses, 2, 64, nan_f, nan_f, stream, &err) == Status::Ok);
    CHECK(prod->last_world_contact_demand()[0] == 1);
    CHECK(prod->last_world_contact_demand()[1] == 4);
    CHECK(stream.count == 5);
    CHECK(stream.candidate_count == 5);

    // Check deterministic sort: world 0 contact first, then world 1 contacts sorted by feature
    CHECK(stream.records[0].world_index == 0);
    // Core-radius retraction on sphere (radius 0.5 + surface_margin 0.01):
    // point_b retracted to sphere local center (0, 0, 0), thickness_b = 0.51!
    CHECK_NEAR(stream.records[0].point_b[0], 0.0f, 1e-4);
    CHECK_NEAR(stream.records[0].point_b[1], 0.0f, 1e-4);
    CHECK_NEAR(stream.records[0].point_b[2], 0.0f, 1e-4);
    CHECK_NEAR(stream.records[0].thickness_b, 0.51f, 1e-5);
    for (int32_t i = 1; i < 4; ++i) {
        CHECK(stream.records[static_cast<size_t>(i)].world_index == 1);
        CHECK(stream.records[static_cast<size_t>(i)].feature <
              stream.records[static_cast<size_t>(i + 1)].feature);
    }

    // Capacity clipping: capacity=2 keeps 2 records, reports candidate_count=5 and full demand [1, 4]
    CHECK(prod->detect(poses, 2, 2, nan_f, nan_f, stream, &err) == Status::Ok);
    CHECK(stream.count == 2);
    CHECK(stream.candidate_count == 5);
    CHECK(prod->last_world_contact_demand()[0] == 1);
    CHECK(prod->last_world_contact_demand()[1] == 4);

    // Error handling: missing dynamic body pose, duplicate pose, invalid quaternion
    CHECK(prod->detect(poses, 1, 16, nan_f, nan_f, stream, &err) == Status::MissingBodyPose);
    BodyPoseRecord dup[2] = {poses[0], poses[0]};
    CHECK(prod->detect(dup, 2, 16, nan_f, nan_f, stream, &err) == Status::DuplicateBodyPose);
    BodyPoseRecord bad_q[2] = {poses[0], poses[1]};
    bad_q[0].rotation = Quatf(0.0f, 0.0f, 0.0f, 0.0f);
    CHECK(prod->detect(bad_q, 2, 16, nan_f, nan_f, stream, &err) == Status::InvalidPose);

    // P1.2: Non-finite linear_velocity or angular_velocity rejected
    BodyPoseRecord bad_lin[2] = {poses[0], poses[1]};
    bad_lin[0].linear_velocity = Vec3f(nan_f, 0.0f, 0.0f);
    CHECK(prod->detect(bad_lin, 2, 16, nan_f, nan_f, stream, &err) == Status::InvalidPose);

    BodyPoseRecord bad_ang[2] = {poses[0], poses[1]};
    bad_ang[1].angular_velocity = Vec3f(0.0f, std::numeric_limits<float>::infinity(), 0.0f);
    CHECK(prod->detect(bad_ang, 2, 16, nan_f, nan_f, stream, &err) == Status::InvalidPose);
}

void test_mesh_sdf_validation_regressions() {
    auto make_valid_sdf = []() {
        MeshSDFData d{};
        d.origin = Vec3f(0.0f, 0.0f, 0.0f);
        d.cell_size = Vec3f(1.0f, 1.0f, 1.0f);
        d.dims[0] = 2; d.dims[1] = 2; d.dims[2] = 2;
        d.coarse_dims[0] = 2; d.coarse_dims[1] = 2; d.coarse_dims[2] = 2;
        d.coarse_distances.assign(8u, 0.25f);
        d.vertices = {Vec3f(0.0f, 0.0f, 0.0f), Vec3f(1.0f, 0.0f, 0.0f), Vec3f(0.0f, 1.0f, 0.0f)};
        d.triangles = {0u, 1u, 2u};
        return d;
    };

    std::string err;
    MeshSDFData base = make_valid_sdf();
    CHECK(validate_mesh_sdf_data(base, &err));

    // Truncated coarse_distances
    {
        MeshSDFData bad = base;
        bad.coarse_distances.resize(4u);
        CHECK(!validate_mesh_sdf_data(bad, &err));
        float dist = 0.0f;
        Vec3f grad = Vec3f::zero();
        CHECK(!mesh_sdf_sample(bad, Vec3f(0.5f, 0.5f, 0.5f), dist, grad));
    }

    // Overflowing coarse_dims product
    {
        MeshSDFData bad = base;
        bad.coarse_dims[0] = 100000; bad.coarse_dims[1] = 100000; bad.coarse_dims[2] = 100000;
        CHECK(!validate_mesh_sdf_data(bad, &err));
    }

    // Non-positive cell_size
    {
        MeshSDFData bad = base;
        bad.cell_size = Vec3f(1.0f, 0.0f, 1.0f);
        CHECK(!validate_mesh_sdf_data(bad, &err));
        float dist = 0.0f;
        Vec3f grad = Vec3f::zero();
        CHECK(!mesh_sdf_sample(bad, Vec3f(0.5f, 0.5f, 0.5f), dist, grad));
    }

    // Brick_dims <= 0 when bricks exist, or OOB brick_id
    {
        MeshSDFData bad = base;
        bad.brick_table = {0u};
        bad.brick_dims[0] = 0; bad.brick_dims[1] = 1; bad.brick_dims[2] = 1;
        CHECK(!validate_mesh_sdf_data(bad, &err));

        bad.brick_dims[0] = 1; bad.brick_dims[1] = 1; bad.brick_dims[2] = 1;
        bad.brick_distances.assign(100u, 0.0f);  // < 512!
        CHECK(!validate_mesh_sdf_data(bad, &err));
        float dist = 0.0f;
        Vec3f grad = Vec3f::zero();
        CHECK(!mesh_sdf_sample(bad, Vec3f(0.5f, 0.5f, 0.5f), dist, grad));
    }

    // OOB triangle index
    {
        MeshSDFData bad = base;
        bad.triangles = {0u, 1u, 7u};
        CHECK(!validate_mesh_sdf_data(bad, &err));

        CollisionScene s{};
        s.bodies.push_back(BodyDesc{false, Vec3f::zero(), Quatf::identity()});
        ColliderDesc c{};
        c.body = 0;
        c.shape = ShapeKind::MeshSDF;
        c.size = Vec3f(1.0f, 1.0f, 1.0f);
        c.mesh_sdf = std::make_shared<MeshSDFData>(bad);
        s.colliders.push_back(c);
        std::unique_ptr<CollisionProducer> prod;
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::InvalidGeometry);
    }
}

}  // namespace

int main() {
    test_mesh_sdf_sampling_and_narrowphase();
    test_producer_multiworld_speculative_and_clipping();
    test_mesh_sdf_validation_regressions();
    std::printf("test_mesh_sdf_and_producer: PASS\n");
    return 0;
}
