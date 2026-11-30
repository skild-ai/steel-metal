# SteelCollision shaders

`CollisionShaderLibrary` concatenates the `.metal` files listed in
`CollisionShaderLibrary.orderedSourceFiles` into two translation units, prepends
one `#include <metal_stdlib>`, appends `static_assert`s that tie the struct
layouts to their Swift mirrors (`Metal/CollisionGPUTypes.swift`), and compiles
them at runtime with fast math. Each file keeps its own include so it reads
standalone; later files use what earlier files declare.

- The base library: the broad phase, the mesh SDF and torus narrow phases, the export.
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
| `TorusContacts.metal` | Tori with spheres, boxes, capsules, tori and planes (Newton has no torus) | none |
| `MeshSDF.metal` | Mesh SDF sampling, analytic distance queries, per-point witnesses | Shared narrow-phase functions |
| `MeshSDFTranslation.metal` | First contact between translating triangle surfaces and their finite bearing footprints | Shared narrow-phase functions |
| `MeshSDFMotion.metal` | Current and swept contact selection for mesh pairs | Shared narrow-phase functions |
| `MeshNarrowPhaseWork.metal` | Optional tiled caches for the mesh query | none |
| `NarrowPhase.metal` | Mesh SDF and torus pairs on the serial buffers | `np_collide_torus`, `np_collide_mesh_sdf` |
| `ContactExport.metal` | Manifolds to the SteelCore contact ABI, batch header, per-world demand | `rigid_contact_export`, `rigid_contact_export_header` |
| `PackedNarrowPhaseSupport.metal` | The colored step's quaternion helpers and hash, for the pair library | none |
| `PackedNarrowPhase.metal` | The narrow phase of every ordinary pair (Newton's pipeline), over a solver's `Scene` accessor | none |
| `PairNarrowPhase.metal` | The serial producer's `Scene` and the pair kernel | `np_collide_pairs` |

`PackedNarrowPhase.metal` is the one narrow phase of ordinary pairs (planes, boxes, spheres,
capsules, cylinders, cones, ellipsoids, hulls) for both solvers: the colored step compiles it
after its packed layout with its own `Scene` (`ColoredPackedScene` in
`SteelMetal/Shaders/Colored/NarrowPhase.metal`); the serial producer with `SerialPairScene`,
reading the shapes and hulls `Geometry/PairGeometryUpload.swift` lays out as the colored packer
does. Producers without an enabled SDF collider omit the mesh shaders.

Dispatch order of one detection (`RigidContactGPUProducer.encodeDetection`):

1. clear counters, cell counts and per-world demand (blit);
2. `bp_count`, scan, `bp_scatter`, `bp_rank_cells`, `bp_count_pairs`, scan, `bp_emit_pairs`,
   `bp_finalize_pairs`;
3. for scenes with compound bodies: `bp_count_hierarchy_pairs`, scan, `bp_emit_hierarchy_pairs`
   (indirect), `bp_finalize_hierarchy_pairs`;
4. the indirect narrow-phase passes: `np_collide_pairs` (one 32-thread threadgroup per pair) takes
   every pair but tori (`np_collide_torus`) and pairs containing a mesh SDF (`np_collide_mesh_sdf`);
5. `rigid_contact_export_header`, `rigid_contact_export` (indirect).

Provenance: everything here comes from avbd-metal's `Sources/PhysicsAVBD/Shaders`
(`00_common`, `10_scan`, `20_broadphase`, `21_hierarchy_broadphase`, `30_narrowphase`,
`31_optimized_convex_narrowphase`, `35_contact_export`) with the AVBD solver state, cloth, soft-body
and cable paths removed. Files 31 to 33 carry Newton's SPDX header (Apache-2.0, Jitter Physics 2 and
XenoCollide lineage); see `THIRD_PARTY_NOTICES.md` and `Documentation/Collision.md`.
