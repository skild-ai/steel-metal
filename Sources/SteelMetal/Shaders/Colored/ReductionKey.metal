// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Select the reference origin and the material groups for the shared body-pair reduction.
static inline ReductionKey colored_reduction_key(const device float4* contacts,
                                                 const device float4* scene_f,
                                                 const device float4* poses,
                                                 uint contact) {
    const float4 c0 = contacts[contact * 5u], c1 = contacts[contact * 5u + 1u];
    const float4 c4 = contacts[contact * 5u + 4u];
    const auto ids = ManifoldContactIDs::from_storage(contacts[contact * 5u + 2u]);
    const int a = ids.a(), b = ids.b();
    const uint ga = uint(c4.z), gb = uint(c4.w);
    const int reference = a >= 0 ? a : b;
    float3 origin = float3(0);
    if (reference >= 0) {
        const float4 q = poses[P_BODY + uint(reference) * 2u + 1u];
        origin = poses[P_BODY + uint(reference) * 2u].xyz - rotate(q, Bodies{scene_f}.centre_local(reference));
    }
    ReductionKey key = contact_reduction_key(
        ManifoldWitness{c0, c1.xyz}, origin, ga, gb, contacts[MAXC * 5u + contact].z, F_BP_CELL);
#if TORS
    // The torsion budget uses the normal and sliding impulses across the patch.
    // Keep a footprint for each contributing collider pair, including adjacent
    // leaves that share a body and material but support the grasp in different places.
    if (contacts[contact * 5u + 3u].w > 0.0f) {
        constexpr uint colliderGroup = 1u << 31;
        key.group.x = colliderGroup | min(ids.words.y, ids.words.z);
        key.group.y = colliderGroup | max(ids.words.y, ids.words.z);
    }
#endif
    return key;
}

// Raw contacts are dead after sorting. Their buffer holds one key and a survivor flag per row.
static_assert(sizeof(ReductionKey) + sizeof(uint) <= 6u * sizeof(float4), "reduction scratch layout");
