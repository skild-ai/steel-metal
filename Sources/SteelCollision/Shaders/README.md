# SteelCollision shaders

`CollisionShaderLibrary` concatenates the `.metal` files listed in
`CollisionShaderLibrary.orderedSourceFiles` into one translation unit, prepends
one `#include <metal_stdlib>`, appends `static_assert`s that tie the struct
layouts to their Swift mirrors (`Metal/CollisionGPUTypes.swift`), and compiles
it at runtime with fast math. Each file keeps its own include so it reads
standalone; later files use what earlier files declare.

| File | Concern | Kernels |
| --- | --- | --- |
| `CollisionTypes.metal` | Shared constants, quaternion and finiteness helpers, `CollisionParams`, `ContactManifold`, convex hull records, support-query types, counter slots | none |
| `Scan.metal` | Exclusive prefix scan over `uint` (blocks, block sums, offsets) | `scan_blocks`, `scan_block_sums`, `scan_add_offsets` |
| `BroadPhaseGrid.metal` | Spatial hash of broad-phase items, group/world/exclusion rules, deterministic pair generation | `bp_count`, `bp_scatter`, `bp_rank_cells`, `bp_count_pairs`, `bp_emit_pairs`, `bp_finalize_pairs` |
| `BroadPhaseHierarchy.metal` | Expansion of compound-body proxy pairs into collider pairs (body-local sphere BVH) | `bp_count_hierarchy_pairs`, `bp_emit_hierarchy_pairs`, `bp_finalize_hierarchy_pairs` |
| `BoxFeatures.metal` | Oriented-box SAT with speculative band, face clipping, supporting edges, segment closest points | none |
| `SupportMapping.metal` | Support functions of box, sphere, capsule and hull; MPR (with enlargement) and GJK | none |
| `PolyhedralManifold.metal` | Polygon faces and edges of boxes and hulls, reference/incident clipping, manifold reduction, edge contacts | none |
| `PolyhedralSeparation.metal` | Complete polyhedral SAT witness (certified fallback), enlarged-portal support gap, query statistics | none |
| `RoundShapes.metal` | Segment closest point, torus frame and spine projection | none |
| `PairContacts.metal` | One contact routine per pair family: hull, capsule, torus, sphere, box | none |
| `MeshSDF.metal` | Mesh SDF sampling, analytic distance queries, per-point witnesses | Shared narrow-phase functions |
| `MeshSDFTranslation.metal` | First contact between translating triangle surfaces and their finite bearing footprints | Shared narrow-phase functions |
| `MeshSDFMotion.metal` | Current and swept contact selection for mesh pairs | Shared narrow-phase functions |
| `MeshNarrowPhaseWork.metal` | Optional tiled caches for the mesh query | none |
| `NarrowPhaseQuery.metal` | Ordinary geometry dispatch shared by both GPU producers | none |
| `NarrowPhase.metal` | Serial buffer adapter and manifold writing | `np_collide_analytic`, `np_collide_convex`, `np_collide_mesh_sdf` |
| `ContactExport.metal` | Manifolds to the SteelCore contact ABI, batch header, per-world demand | `rigid_contact_export`, `rigid_contact_export_header` |

The colored buffer adapter calls the same ordinary and mesh queries and exports
world-space witnesses to the colored solver. Producers without an enabled SDF
collider omit the mesh shader library.

Dispatch order of one detection (`RigidContactGPUProducer.encodeDetection`):

1. clear counters, cell counts and per-world demand (blit);
2. `bp_count`, scan, `bp_scatter`, `bp_rank_cells`, `bp_count_pairs`, scan, `bp_emit_pairs`,
   `bp_finalize_pairs`;
3. for scenes with compound bodies: `bp_count_hierarchy_pairs`, scan, `bp_emit_hierarchy_pairs`
   (indirect), `bp_finalize_hierarchy_pairs`;
4. Run the indirect narrow-phase passes. `np_collide_analytic` handles primitives,
   `np_collide_convex` handles hull pairs and `np_collide_mesh_sdf` handles pairs containing a mesh SDF.
5. `rigid_contact_export_header`, `rigid_contact_export` (indirect).

Provenance: everything here comes from avbd-metal's `Sources/PhysicsAVBD/Shaders`
(`00_common`, `10_scan`, `20_broadphase`, `21_hierarchy_broadphase`, `30_narrowphase`,
`31_optimized_convex_narrowphase`, `35_contact_export`) with the AVBD solver state, cloth, soft-body
and cable paths removed. Files 31 to 33 carry Newton's SPDX header (Apache-2.0, Jitter Physics 2 and
XenoCollide lineage); see `THIRD_PARTY_NOTICES.md` and `Documentation/Collision.md`.
