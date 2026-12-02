# Collision shaders

`CollisionShaderLibrary` concatenates the `.metal` files listed in
`CollisionShaderLibrary.orderedSourceFiles` into two translation units, prepends
one `#include <metal_stdlib>`, appends `static_assert`s that tie the struct
layouts to their Swift mirrors (`Upload/CollisionGPUTypes.swift`), and compiles
them at runtime with fast math. Each file keeps its own include so it reads
standalone; later files use what earlier files declare.

- The base library: the broad phase, the mesh SDF narrow phase, the export.
- The pair library (`pairLibraryFiles`): the shared pair narrow phase, compiled with the
  colored step's support-mapping switches (`NPC_GJK_PROVEN_SEPARATION 0`, `NPC_COLD inline`)
  so the serial producer and the colored step compute the same contacts.

| File | Concern | Kernels |
| --- | --- | --- |
| `CollisionTypes.metal` | Shared constants, quaternion and finiteness helpers, `CollisionParams`, `ContactManifold`, support-query types, counter slots | none |
| `Scan.metal` | Exclusive prefix scan over `uint` (blocks, block sums, offsets) | `scan_blocks`, `scan_block_sums`, `scan_add_offsets` |
| `BroadPhaseGrid.metal` | Spatial hash of broad-phase items, group/world/exclusion rules, deterministic pair generation | `bp_count`, `bp_scatter`, `bp_rank_cells`, `bp_count_pairs`, `bp_emit_pairs`, `bp_finalize_pairs` |
| `BroadPhaseHierarchy.metal` | Expansion of compound-body proxy pairs into collider pairs (body-local sphere BVH) | `bp_count_hierarchy_pairs`, `bp_emit_hierarchy_pairs`, `bp_finalize_hierarchy_pairs` |
| `SupportMapping.metal` | Support functions of every convex kind; MPR (with enlargement) and GJK | none (pair library, and the colored step's curved pairs) |
| `ManifoldWriter.metal` | A pair's context, its contact margin, and its `ContactManifold` | none |
| `MeshContacts.metal` | Mesh pairs after Newton: mesh vertices on a plane, feature-edge deepest points in the other mesh's field, the triangle midphase, each facing triangle against a convex shape as Newton does (portal refinement or GJK, then the manifold builder, one lane per triangle: `SOLO`), the pair's candidate blocks split over a threadgroup's SIMD groups, Newton's contact-reduction slots | Shared narrow-phase functions |
| `NarrowPhase.metal` | Mesh SDF pairs on the serial buffers | `np_collide_mesh_sdf` |
| `ContactExport.metal` | Manifolds to Scene's contact ABI, batch header, per-world demand, candidate order of extra rows | `rigid_contact_flag_pairs`, `rigid_contact_flag_extra_rows`, `rigid_contact_export`, `rigid_contact_export_header` |
| `PackedNarrowPhaseSupport.metal` | The colored step's quaternion helpers and hash, and the serial hull tables (`SerialHullTables`), for the serial libraries | none |
| `PackedNarrowPhase.metal` | The narrow phase of every ordinary pair (Newton's pipeline), over a solver's `Scene` accessor | none |
| `PairNarrowPhase.metal` | The serial producer's `Scene` and the pair kernel | `np_collide_pairs` |

`PackedNarrowPhase.metal` is the one narrow phase of ordinary pairs (planes, boxes, spheres,
capsules, cylinders, cones, ellipsoids, hulls) for both solvers: the colored step compiles it
after its packed layout with its own `Scene` (`ColoredPackedScene` in
`Sources/Solver/Shaders/Colored/NarrowPhase.metal`); the serial producer with `SerialPairScene`,
reading the shapes and hulls `Upload/PairGeometryUpload.swift` lays out as the colored packer
does. Producers without an enabled SDF collider omit the mesh shaders.

Dispatch order of one detection (`RigidContactGPUProducer.encodeDetection`):

1. clear counters, cell counts and per-world demand (blit);
2. `bp_count`, scan, `bp_scatter`, `bp_rank_cells`, `bp_count_pairs`, scan, `bp_emit_pairs`,
   `bp_finalize_pairs`;
3. for scenes with compound bodies: `bp_count_hierarchy_pairs`, scan, `bp_emit_hierarchy_pairs`
   (indirect), `bp_finalize_hierarchy_pairs`;
4. the indirect narrow-phase passes: `np_collide_pairs` (one 32-thread threadgroup per pair) takes
   every pair but those containing a mesh SDF (`np_collide_mesh_sdf`);
5. `rigid_contact_flag_pairs` and its scan (each pair's place); when the producer has extra rows,
   `rigid_contact_flag_extra_rows` and its scan (each wide pair's extra rows in candidate order,
   instead of the narrow phase's arrival order in the shared arena);
6. `rigid_contact_export_header`, `rigid_contact_export` (indirect).

Provenance: everything here comes from avbd-metal's `Sources/PhysicsAVBD/Shaders`
(`00_common`, `10_scan`, `20_broadphase`, `21_hierarchy_broadphase`, `30_narrowphase`,
`31_optimized_convex_narrowphase`, `35_contact_export`) with the AVBD solver state, cloth, soft-body
and cable paths removed. `SupportMapping.metal` and `PackedNarrowPhase.metal` carry Newton's SPDX
header (Apache-2.0, Jitter Physics 2 and XenoCollide lineage); see `Documentation/THIRD_PARTY_NOTICES.md` and
`Documentation/Collision.md`.
