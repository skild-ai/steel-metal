// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/// A scene-specialized Metal narrow-phase module injected into `RigidContactGPUProducer`.
///
/// The Metal source must define two inline functions in the pair narrow-phase library scope
/// (where `SerialPairScene`, `NPPair`, `q_rotate`, `q_mul`, `q_conj`, `rotate_inverse`, `hash`,
/// `SHAPE_*`, `geometry_*`, and `MAX_CONTACTS` are already in scope):
///
/// ```metal
/// inline bool steel_custom_is_pair(
///     uint2 pair, uint stA, uint stB,
///     device const float4* records,
///     device const uint* colliderHulls,
///     device const uint4* hulls);
///
/// inline void steel_custom_collide_pair(
///     thread SerialPairScene& scene,
///     uint2 pair, uint stA, uint stB,
///     thread const NPPair& p,
///     device const float4* records,
///     device const uint* colliderHulls,
///     device const uint4* hulls,
///     device const float4* vertices);
/// ```
///
/// Pairs for which `steel_custom_is_pair` returns `true` are routed 1-thread-per-pair through
/// `np_collide_pairs_solo`, emitting contacts via `scene.emit(sa, sb, midPoint, normalAB, phi, key)`
/// while reusing `RigidContactGPUProducer`'s spatial grid, BVH hierarchy, stationary contact cache,
/// Metal 4 sparse contact storage, and `RigidContactMetalBatch` export.
///
/// Note: mesh SDF pairs (`SHAPE_MESH_SDF`) are handled by `np_collide_mesh_sdf` and are not
/// passed to `steel_custom_is_pair`.
///
/// Note on differentiable physics: custom-handled pairs bypass MPR portal refinement and leave
/// `portalSlot = 0`, so convex-witness portal differentials (`record_portal_differentials`) are
/// not recorded for those pairs; backward passes treat custom-emitted contacts as fixed-witness
/// contacts.
public struct RigidContactCustomNarrowPhase: Hashable, Sendable {
    /// Stable cache identifier for this specialization (e.g. scene or asset specialization name).
    public let id: String
    /// Metal Shading Language source defining `steel_custom_is_pair` and `steel_custom_collide_pair`.
    public let metalSource: String

    public init(id: String, metalSource: String) {
        self.id = id
        self.metalSource = metalSource
    }
}
