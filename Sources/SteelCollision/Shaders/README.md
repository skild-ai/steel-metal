# SteelCollision shaders

`CollisionShaderLibrary` concatenates every `.metal` file here in filename order into one
translation unit, prepends one `#include <metal_stdlib>`, appends `static_assert`s that tie the
struct layouts to their Swift mirrors (`Metal/CollisionGPUTypes.swift`), and compiles it at
runtime with fast math. Each file keeps its own include so it reads standalone; later files use
what earlier files declare, so the numeric prefixes are the assembly order.

| File | Concern | Kernels |
| --- | --- | --- |
| `00_collision_types.metal` | Shared constants, quaternion and finiteness helpers, `CollisionParams`, `ContactManifold`, convex hull records, support-query types, counter slots | none |
| `10_scan.metal` | Exclusive prefix scan over `uint` (blocks, block sums, offsets) | `scan_blocks`, `scan_block_sums`, `scan_add_offsets` |
| `20_broadphase_grid.metal` | Spatial hash of broad-phase items, group/world/exclusion rules, deterministic pair generation | `bp_count`, `bp_scatter`, `bp_rank_cells`, `bp_count_pairs`, `bp_emit_pairs`, `bp_finalize_pairs` |
| `21_broadphase_hierarchy.metal` | Expansion of compound-body proxy pairs into collider pairs (body-local sphere BVH) | `bp_count_hierarchy_pairs`, `bp_emit_hierarchy_pairs`, `bp_finalize_hierarchy_pairs` |
| `30_box_features.metal` | Oriented-box SAT with speculative band, face clipping, supporting edges, segment closest points | none |
| `31_support_mapping.metal` | Support functions of box, sphere, capsule and hull; MPR (with enlargement) and GJK | none |
| `32_polyhedral_manifold.metal` | Polygon faces and edges of boxes and hulls, reference/incident clipping, manifold reduction, edge contacts | none |
| `33_polyhedral_separation.metal` | Complete polyhedral SAT witness (certified fallback), enlarged-portal support gap, query statistics | none |
| `34_round_shapes.metal` | Segment closest point, torus frame and spine projection | none |
| `40_pair_contacts.metal` | One contact routine per pair family: hull, capsule, torus, sphere, box | none |
| `41_narrowphase.metal` | Pair context, manifold writing, the two narrow-phase kernels | `np_collide_analytic`, `np_collide_convex` |
| `50_contact_export.metal` | Manifolds to the SteelCore contact ABI, batch header, per-world demand | `rigid_contact_export`, `rigid_contact_export_header` |

Dispatch order of one detection (`RigidContactGPUProducer.encodeDetection`):

1. clear counters, cell counts and per-world demand (blit);
2. `bp_count`, scan, `bp_scatter`, `bp_rank_cells`, `bp_count_pairs`, scan, `bp_emit_pairs`,
   `bp_finalize_pairs`;
3. for scenes with compound bodies: `bp_count_hierarchy_pairs`, scan, `bp_emit_hierarchy_pairs`
   (indirect), `bp_finalize_hierarchy_pairs`;
4. `np_collide_analytic` (indirect), and `np_collide_convex` (indirect) when a hull pair is possible;
5. `rigid_contact_export_header`, `rigid_contact_export` (indirect).

Provenance: everything here comes from avbd-metal's `Sources/PhysicsAVBD/Shaders`
(`00_common`, `10_scan`, `20_broadphase`, `21_hierarchy_broadphase`, `30_narrowphase`,
`31_optimized_convex_narrowphase`, `35_contact_export`) with the AVBD solver state, cloth, soft-body
and cable paths removed. Files 31 to 33 carry Newton's SPDX header (Apache-2.0, Jitter Physics 2 and
XenoCollide lineage); see `THIRD_PARTY_NOTICES.md` and `Documentation/Collision.md`.
