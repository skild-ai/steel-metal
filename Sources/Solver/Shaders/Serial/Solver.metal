// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
#ifndef STEEL_COMPOUND_PATCH
#define STEEL_COMPOUND_PATCH 0
#endif
using namespace metal;


// Steel Metal backend — throughput-oriented batched pipeline.
//
// Design: batched RL workloads supply parallelism as thousands of
// independent worlds, so per-articulation serial work is FUSED into single
// thread-per-articulation kernels (zero inter-stage launches, state in
// registers). PGS uses one simdgroup per world (or one lane per world for
// packed narrow worlds). Numerics match SteelCPUSolver formula for formula;
// the CPU solver is the oracle.
//
// Capacities are compile-time (validated host-side):
//   MAX_DOFS       per-articulation DOF cap (Cholesky scratch)
//   MAX_ROWS       constraint rows per world
//   SLOTS_PER_PAIR staged contact slots per collision pair

#ifndef STEEL_SERIAL_WORLD_DOFS
#define STEEL_SERIAL_WORLD_DOFS 0
#endif

#ifndef STEEL_BLOCK_DOFS
#define STEEL_BLOCK_DOFS 32
#endif
// At least 8: a free body's block holds six coordinates.
constant constexpr int BLOCK_DOFS = STEEL_BLOCK_DOFS;
// Dynamics scratch follows articulation width, independent of factor-row width.
#ifndef STEEL_DYNAMICS_DOFS
#define STEEL_DYNAMICS_DOFS (STEEL_BLOCK_DOFS > 32 ? STEEL_BLOCK_DOFS : 32)
#endif
#ifndef STEEL_DYNAMICS_JOINTS
#define STEEL_DYNAMICS_JOINTS 32
#endif
#ifdef STEEL_LINKED_DOFS
constant constexpr int MAX_DOFS = STEEL_LINKED_DOFS;
#else
constant constexpr int MAX_DOFS = STEEL_DYNAMICS_DOFS;
#endif
// Row traversals unroll this compile-time width in 32-coordinate chunks.
// Small blocks need one masked visit per lane; 64-wide blocks need two.
// Keeping runtime min/loop control out of those visits matters for training.
constant constexpr int ROW_STRIDE = 2 * BLOCK_DOFS;
#ifndef STEEL_MAX_ROWS
#define STEEL_MAX_ROWS 64
#endif
#ifndef STEEL_HETEROGENEOUS_WORLDS
#define STEEL_HETEROGENEOUS_WORLDS 0
#endif
#ifndef STEEL_MAX_WORLD_DOFS
#define STEEL_MAX_WORLD_DOFS 1
#endif
#ifndef STEEL_MAX_WORLD_ARTS
#define STEEL_MAX_WORLD_ARTS 1
#endif
#ifndef STEEL_COMPACT_ROWS
#define STEEL_COMPACT_ROWS 0
#endif
#ifndef STEEL_DENSE_CAP
#define STEEL_DENSE_CAP STEEL_MAX_ROWS
#endif
constant constexpr int MAX_ROWS = STEEL_MAX_ROWS;

// Row-major (world-minor) physical slot for logical row index `gi = w * MAX_ROWS + row`.
// Keeps active rows `0 ..< mappedMaxRows` in a single contiguous prefix for Metal 4 sparse mapping.
inline uint steel_row_slot(uint gi, uint worlds) {
    uint w = gi / MAX_ROWS;
    return (gi - w * MAX_ROWS) * worlds + w;
}
inline uint steel_row_slot(uint w, uint row, uint worlds) {
    return row * worlds + w;
}
inline uint steel_pair_slot(uint id, uint pairsPerWorld, uint worlds) {
    if (pairsPerWorld == 0) return id;
    uint w = id / pairsPerWorld;
    return (id - w * pairsPerWorld) * worlds + w;
}
constant constexpr int SLOTS_PER_PAIR = 8;
constant constexpr int POINT_WARM_ROWS_PER_PAIR = SLOTS_PER_PAIR * 3;
constant constexpr int WARM_ROWS_PER_PAIR = POINT_WARM_ROWS_PER_PAIR + 6;

constant constexpr int JOINT_PRISMATIC = 0;
constant constexpr int JOINT_REVOLUTE = 1;
constant constexpr int JOINT_FIXED = 2;
constant constexpr int JOINT_FREE = 3;
constant constexpr int JOINT_BALL = 4;
constant constexpr int JOINT_D6 = 5;
constant constexpr int JOINT_CABLE = 6;

#ifndef STEEL_HAS_CABLES
#define STEEL_HAS_CABLES 0
#endif
#ifndef STEEL_HAS_CABLE_CLOSURES
#define STEEL_HAS_CABLE_CLOSURES 0
#endif

#if STEEL_HAS_CABLES
struct CableJointGPU {
    float4 restQ;      // structural rest quaternion (xyzw)
    float4 dahlParams; // x = epsMax, y = tau, z = 0, w = 0
};
#endif

inline bool steel_scalar_dofs(int type) {
#if STEEL_HAS_GENERAL_JOINTS
    return type == JOINT_PRISMATIC || type == JOINT_REVOLUTE || type == JOINT_D6;
#else
    return type == JOINT_PRISMATIC || type == JOINT_REVOLUTE;
#endif
}

inline int steel_scalar_end(int start, int end) {
#if STEEL_HAS_GENERAL_JOINTS
    return end;
#else
    return start + 1;
#endif
}

constant constexpr int ROW_CONTACT = 0;
constant constexpr int ROW_FRICTION = 2;
constant constexpr int ROW_JOINT_LIMIT = 3;
constant constexpr int ROW_VELOCITY_LIMIT = 4;
constant constexpr int ROW_BILATERAL = 5;
constant constexpr int ROW_DRIVE = 8;
constant constexpr int ROW_ROTOR = 9;
constant constexpr int ROW_JOINT_FRICTION = 10;
// Newton's free-rigid rolling pair and spin row (SteelCPUSolver.RowType).
constant constexpr int ROW_ROLLING = 11;
constant constexpr int ROW_SPIN = 12;
constant constexpr int ROW_MIMIC = 13;
constant constexpr int ROW_TORSION = 14;
// Row of the per-DOF parameter table (SteelMetalSolver dofParams) holding the
// dry joint friction.
constant constexpr int DOF_JOINT_FRICTION = 9;
constant constexpr int DOF_SPRING_REFERENCE = 10;
constant constexpr int DOF_FRICTION_LOAD = 11;
inline bool steel_closure_row(int type) {
#if STEEL_HAS_CLOSURE_ROTORS
    return type == ROW_BILATERAL || type == ROW_ROTOR;
#else
    return type == ROW_BILATERAL;
#endif
}
// Curvature corrects geometric displacement constraints. Actuators and
// speed bounds belong to the force/velocity clock, not position recovery.
inline bool steel_curvature_row(int type) {
    return type == ROW_CONTACT || type == ROW_FRICTION || type == ROW_JOINT_LIMIT || steel_closure_row(type);
}
constant constexpr uint CONTACT_INVALID_HISTORY = 1u << 1;
constant constexpr uint CONTACT_TIMED_TARGET = 1u << 2;
constant constexpr uint CONTACT_STARTED_SLIDING = 1u << 3;

constant constexpr int SHAPE_NONE = 0;
constant constexpr int SHAPE_SPHERE = 1;
constant constexpr int SHAPE_BOX = 2;
constant constexpr int SHAPE_CAPSULE = 3;

constant constexpr float END_GAP_SLOP = 1.0e-6f;
constant constexpr float STEEL_PATCH_ANCHOR_BETA = 0.2f;
struct Params {
    uint worldCount;
    uint articulationCount;
    uint bodyCount;
    uint jointCount;
    uint dofCount;
    uint pairCount; // global collision pair slots
    float dt;
    float gravityX, gravityY, gravityZ;
    float beta;
    float cfm;
    float omega;
    float angularDamping;
    float linearDamping;
    float jointAngularDamping;
    float restitutionThreshold;
    float velLimitActivationFraction;
    uint fuseVelocityLimits;
    float contactMargin;
    float contactGapGate;
    float predictiveMax;
    uint sleepSkipConstraints;
    uint iterations;
    uint velocityIterations;
    uint stepIndex;
    uint
        velocityPass; // 0: position, 1: velocity, 2: impact worlds only       // gs kernel: 0 = position rhs, 1 = unbiased rhs
    float maxDepenetrationVelocity;
    float closureCompliance;
    float closureMaxRecovery;
    float closureComplianceSoft;
    float closureSingularDiag;
    uint closureExtraIters;
    float contactSpecScale;
    uint refreshMass; // 0 reuse, 1 refresh inline, 2 refresh with the group factor for marked trees.
    float contactImpedance;
    float groundContactGap;
    float groundFriction;
    float groundRestitution;
    uint positionPhase; // 0: initial, 1: warm applied, 2: correction
    // Nonzero for articulated_contact_response="propagation": contact rows
    // record their body ids for the propagation sweep.
    uint propagation;
    // Relative diagonal load of the factored mass matrix (SteelOptions).
    float massLoad;
    // 0: Steel's bias only (no analytic impact targets, SteelImpactModel.steelBias).
    uint impactTargets;
    // Speed-aware joint-limit row gate: gap + speedScale * dt * |vHat|.
    float limitGap;
    float limitSpeedScale;
    // Nonzero for SteelFrictionModel.patch (persistent friction patches with beta = 0.2).
    uint useFrictionPatches;
    uint compoundPatchCapacity; // external pairs per world when preparing a compound patch
    float warmDecay;
    // SteelMaterialCombine of the built-in collision's coefficients.
    uint frictionCombine;
    uint restitutionCombine;

    // Free-rigid (torsional, adhesion, rolling) friction of the ground [m].
    float groundTorsional, groundAdhesion, groundRolling;
    uint nesterovMomentum;
    uint hasBodyWrenches;
    uint hasWorldGravity;
    uint posesPublished;
    uint hasPrescribedMotion;
    uint usesBodyCorrectionLimits, usesPassiveMaterial, prescalesJointVelocities, clampsDrivenVelocities;
    uint pinchBlocks;
    uint mappedMaxRows;
    uint pairSlotStride;
    uint mappedPairSlots;
    uint mappedTotalPairs;
    uint sparseGrowFlagAddrLo;
    uint sparseGrowFlagAddrHi;
    uint prepOverflowAddrLo;
    uint prepOverflowAddrHi;
    uint warmSlotStride;
    uint contactWarmStart;
    float convergenceEpsilon;
    uint closureEigenbasis;
    uint propagationInterval;
    float contactBeta;
    uint scaleDrives;
    uint mappedCompactYRows;
};

inline bool steel_sparse_aborted(constant Params& P) {
    ulong addr = ulong(P.sparseGrowFlagAddrLo) | (ulong(P.sparseGrowFlagAddrHi) << 32);
    return addr != 0 && (*(const device int*)addr) != 0;
}


struct SteelObservedRow {
    int4 ids; // bodies A and B, staged witness index, angular-only
    float4 direction, pointA, pointB;
};
#if STEEL_OBSERVE
// Append diagnostics after the existing row metadata without shifting its fast layout.
inline device SteelObservedRow* steel_observed_rows(constant Params& P, device int* meta) {
    const uint rows = P.worldCount * MAX_ROWS;
    return (device SteelObservedRow*)(meta + 8u * rows + STEEL_COMPOUND_PATCH * ((rows + 3u) & ~3u));
}
inline device int4* steel_observed_features(constant Params& P, device int* meta) {
    return (device int4*)(steel_observed_rows(P, meta) + P.worldCount * MAX_ROWS);
}
inline void steel_observe_row(constant Params& P, device int* meta, uint row,
                              int a, int b, float3 direction, float3 pa, float3 pb, bool angular) {
    steel_observed_rows(P, meta)[row] =
        SteelObservedRow{int4(a, b, -1, angular ? 1 : 0), float4(direction, 0), float4(pa, 0), float4(pb, 0)};
}
#endif

// Transforms stored as float8: [px py pz pad qx qy qz qw]
kernel void steel_device_contact_params(constant Params& input [[buffer(0)]],
                                        const device uint* pairCount [[buffer(1)]],
                                        device Params* output [[buffer(2)]],
                                        uint tid [[thread_position_in_grid]]) {
    if (tid)
        return;
    *output = input;
    output->pairCount = pairCount[0];
}

struct XForm {
    float4 p;
    float4 q;
};

inline float3 qrot(float4 q, float3 v) {
    float3 u = q.xyz;
    return 2.0f * dot(u, v) * u + (q.w * q.w - dot(u, u)) * v + 2.0f * q.w * cross(u, v);
}
inline float4 qmul(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
// The exponential of half the rotation vector has a finite linear term at
// rest. Use the same polynomial in the ordinary and differentiated kernels.
template <typename S, typename V, typename Q>
inline Q steel_exponential_rotation(Q rotation, V omega, float dt) {
    V halfStep = omega * (0.5f * dt);
    S square = dot(halfStep, halfStep);
    if (square < 1e-6f) {
        S sinc = 1.f + square * (-1.f / 6.f + square / 120.f);
        S cosine = 1.f + square * (-0.5f + square / 24.f);
        return normalize(qmul(Q(halfStep * sinc, cosine), rotation));
    }
    S speed = length(omega), halfAngle = (speed * dt) * 0.5f;
    return normalize(qmul(Q(omega / speed * sin(halfAngle), cos(halfAngle)), rotation));
}
inline float4 qconj(float4 q) {
    return float4(-q.xyz, q.w);
}
inline XForm xmul(XForm a, XForm b) {
    XForm r;
    r.p = float4(qrot(a.q, b.p.xyz) + a.p.xyz, 0);
    r.q = normalize(qmul(a.q, b.q));
    return r;
}
inline XForm xinv(XForm t) {
    XForm r;
    r.q = qconj(t.q);
    r.p = float4(qrot(r.q, -t.p.xyz), 0);
    return r;
}
inline float3 xpoint(XForm t, float3 p) {
    return qrot(t.q, p) + t.p.xyz;
}

// 64-byte composite inertia: float4 COM/mass and a COM-centered tensor.
// This replaces the 144-byte origin-centered matrix without changing CRBA's
// ancestor traversal or the generalized-coordinate contact representation.
struct CompositeInertia {
    float4 centerMass;
    float3x3 rotational;
};

inline CompositeInertia combineInertia(CompositeInertia a, CompositeInertia b) {
    float mass = a.centerMass.w + b.centerMass.w;
    float fraction = mass > 0 ? b.centerMass.w / mass : 0;
    float3 d = b.centerMass.xyz - a.centerMass.xyz;
    float3x3 shift = float3x3(float3(d.y * d.y + d.z * d.z, -d.x * d.y, -d.x * d.z),
                              float3(-d.x * d.y, d.x * d.x + d.z * d.z, -d.y * d.z),
                              float3(-d.x * d.z, -d.y * d.z, d.x * d.x + d.y * d.y));
    CompositeInertia result;
    result.centerMass = float4(a.centerMass.xyz + fraction * d, mass);
    result.rotational = a.rotational + b.rotational + (a.centerMass.w * fraction) * shift;
    return result;
}

// ════════════════════════════════════════════════════════════════════════
// K1 — fused per-articulation dynamics:
// FK → ID → backward tau → drives → CRBA → Cholesky → v̂
// One thread per articulation; batch width is the parallelism.
// ════════════════════════════════════════════════════════════════════════

// Packed topology: one int buffer, segment offsets fixed by construction:
// [artJointStart(A+1)][artDofStart(A+1)][artDofCount(A)][artRootIsFree(A)]
// [jointType(J)][jointParent(J)][jointChild(J)][jointAncestor(J)]
// [jointQStart(J+1)][jointQdStart(J+1)][artLStart(A)]
// Packed dof params: [armature][ke][kd][effort][velLimit], each dofCount.
// Packed controls: [targetPos][targetVel][appliedTau], each dofCount.
#define T_AJS(i) topo[(i)]
#define T_ADS(i) topo[(P.articulationCount + 1) + (i)]
#define T_ADC(i) topo[2 * (P.articulationCount + 1) + (i)]
#define T_ARF(i) topo[2 * (P.articulationCount + 1) + P.articulationCount + (i)]
#define T_JT(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + (i)]
#define T_JP(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + P.jointCount + (i)]
#define T_JC(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 2 * P.jointCount + (i)]
#define T_JA(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 3 * P.jointCount + (i)]
#define T_JQS(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 4 * P.jointCount + (i)]
#define T_JQD(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 5 * P.jointCount + 1 + (i)]
#define T_ALS(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 6 * P.jointCount + 2 + (i)]
#define D_ARM(i) dofParams[(i)]
#define D_KE(i) dofParams[P.dofCount + (i)]
#define D_KD(i) dofParams[2 * P.dofCount + (i)]
#define D_PK(i) dofParams[7 * P.dofCount + (i)]
#define D_PC(i) dofParams[8 * P.dofCount + (i)]
#define D_EFF(i) dofParams[3 * P.dofCount + (i)]
#define S_Q(i) q[(i)]
#define S_QD(i) qd[(i)]
#define S_TP(i) ctrlIn[(i)]
#define S_TV(i) ctrlIn[P.dofCount + (i)]
#define S_TAU(i) ctrlIn[2 * P.dofCount + (i)]

// Parent COM -> child COM from local joint geometry, preserving translation
// invariance without subtracting world-space positions for ordinary joints.
#if STEEL_HAS_GENERAL_JOINTS
inline float4 steel_axis_rotation(float3 axis, float angle) {
    float halfAngle = 0.5f * angle;
    return float4(axis * sin(halfAngle), cos(halfAngle));
}

inline float3 steel_general_translation(constant Params& P, const device int* topo,
    const device float4* axes, const device float* q, int j) {
    int cs = T_JQS(j), ds = T_JQD(j);
    float3 translation = 0;
    for (int k = 0; k < int(axes[j].w); ++k)
        translation += axes[P.jointCount + ds + k].xyz * q[cs + k];
    return translation;
}

// Relative twist about the translated child anchor. The angular axes of a
// D6 joint are intrinsic and rotate with the preceding angular coordinates.
inline void steel_general_motion(constant Params& P, const device int* topo,
    const device float4* axes, const device float* q, const device float* qd, int j,
    XForm frame, float3 origin, device float* motionSubspace,
    thread float3& linear, thread float3& angular, thread float3& slide, thread float3& angularBias) {
    int ds = T_JQD(j), de = T_JQD(j + 1), cs = T_JQS(j);
    int linearEnd = ds + int(axes[j].w);
    float3 pivot = frame.p.xyz - origin + qrot(frame.q, steel_general_translation(P, topo, axes, q, j));
    float4 rotation = frame.q;
    for (int d = ds; d < de; ++d) {
        float3 basis = axes[P.jointCount + d].xyz;
        float3 axis = qrot(rotation, basis);
        float3 a = 0, v = axis;
        if (d >= linearEnd) {
            a = axis;
            v = cross(a, -pivot);
            angularBias += cross(angular, axis * qd[d]);
            rotation = qmul(rotation, steel_axis_rotation(basis, q[cs + d - ds]));
            angular += a * qd[d];
        } else {
            slide += v * qd[d];
        }
        linear += v * qd[d];
        if (motionSubspace) {
            device float* S = motionSubspace + 6 * d;
            for (int x = 0; x < 3; ++x) {
                S[x] = v[x];
                S[3 + x] = a[x];
            }
        }
    }
}
#endif

inline float3 steel_child_com_offset(int j,
                                     constant Params& P,
                                     const device int* topo,
                                     const device XForm* xp,
                                     const device XForm* xc,
                                     const device float4* axes,
                                     const device float4* com,
                                     const device float* q,
                                     const device XForm* poses,
                                     const device float4* worldCom) {
    int parent = T_JP(j), child = T_JC(j), type = T_JT(j);
    if ((type == JOINT_FREE
#if STEEL_HAS_CABLES
         || (type == JOINT_CABLE && (T_JQD(j + 1) - T_JQD(j)) == 6)
#endif
        ) && parent >= 0)
        return worldCom[child].xyz - worldCom[parent].xyz;
    float3 arm = parent >= 0 ? qrot(poses[parent].q, xp[j].p.xyz - com[parent].xyz) : xp[j].p.xyz;
    float3 childArm = qrot(poses[child].q, com[child].xyz - xc[j].p.xyz);
    if (type == JOINT_PRISMATIC) {
        float4 rotation = parent >= 0 ? normalize(qmul(poses[parent].q, xp[j].q)) : xp[j].q;
        arm += qrot(rotation, axes[j].xyz) * q[T_JQS(j)];
    }
#if STEEL_HAS_GENERAL_JOINTS
    else if (type == JOINT_D6) {
        float4 rotation = parent >= 0 ? qmul(poses[parent].q, xp[j].q) : xp[j].q;
        arm += qrot(rotation, steel_general_translation(P, topo, axes, q, j));
    }
#endif
    return arm + childArm;
}

inline XForm steel_joint_pose(constant Params& P,
                              const device int* topo,
                              XForm xwpj,
                              const device XForm* jointXc,
                              const device float4* jointAxis,
                              const device float* q,
                              int j) {
    // joint transform
    XForm xj;
    xj.p = float4(0, 0, 0, 0);
    xj.q = float4(0, 0, 0, 1);
    int t = T_JT(j);
    int qs = T_JQS(j);
    if (t == JOINT_PRISMATIC) {
        xj.p = float4(jointAxis[j].xyz * S_Q(qs), 0);
    } else if (t == JOINT_REVOLUTE) {
        float ha = 0.5f * S_Q(qs);
        xj.q = float4(jointAxis[j].xyz * sin(ha), cos(ha));
    } else if (t == JOINT_BALL) {
        xj.q = float4(S_Q(qs), S_Q(qs + 1), S_Q(qs + 2), S_Q(qs + 3));
    } else if (t == JOINT_FREE) {
        xj.p = float4(S_Q(qs), S_Q(qs + 1), S_Q(qs + 2), 0);
        xj.q = float4(S_Q(qs + 3), S_Q(qs + 4), S_Q(qs + 5), S_Q(qs + 6));
    }
#if STEEL_HAS_CABLES
    else if (t == JOINT_CABLE) {
        if (T_JQD(j + 1) - T_JQD(j) == 3) {
            xj.q = float4(S_Q(qs), S_Q(qs + 1), S_Q(qs + 2), S_Q(qs + 3));
        } else {
            xj.p = float4(S_Q(qs), S_Q(qs + 1), S_Q(qs + 2), 0);
            xj.q = float4(S_Q(qs + 3), S_Q(qs + 4), S_Q(qs + 5), S_Q(qs + 6));
        }
    }
#endif
#if STEEL_HAS_GENERAL_JOINTS
    else if (t == JOINT_D6) {
        int ds = T_JQD(j);
        xj.p = float4(steel_general_translation(P, topo, jointAxis, q, j), 0);
        for (int d = ds + int(jointAxis[j].w); d < T_JQD(j + 1); ++d)
            xj.q = qmul(xj.q, steel_axis_rotation(jointAxis[P.jointCount + d].xyz, S_Q(qs + d - ds)));
    }
#endif
    return xmul(xmul(xwpj, xj), xinv(jointXc[j]));
}

inline void steel_forward_poses(constant Params& P,
                                const device int* topo,
                                const device XForm* jointXp,
                                const device XForm* jointXc,
                                const device float4* jointAxis,
                                const device float4* bodyCom,
                                const device float* q,
                                device XForm* bodyQ,
                                device float4* bodyComWorld,
                                uint art) {
    const int jStart = T_AJS(art), jEnd = T_AJS(art + 1);
    for (int j = jStart; j < jEnd; j++) {
        int parent = T_JP(j);
        int child = T_JC(j);
        XForm xwpj = jointXp[j];
        if (parent >= 0)
            xwpj = xmul(bodyQ[parent], xwpj);
        XForm pose = steel_joint_pose(P, topo, xwpj, jointXc, jointAxis, q, j);
        bodyQ[child] = pose;
        bodyComWorld[child] = float4(xpoint(pose, bodyCom[child].xyz), 0);
    }
}

inline float steel_drag_time(float rate, float dt) {
    float x = rate * dt;
    return x < 0.01f ? dt * (0.5f + x * (1.0f / 12 - x * x / 720)) : (x / (1 - exp(-x)) - 1) / rate;
}

// Both the ordinary reconstruction and the kinetic tangent use these frame
// and spatial momentum recurrences. Poses may reside in private or device
// scratch depending on the compiled articulation width.
template <typename V, typename Q, typename F, typename S, typename Poses, typename Nodes>
inline V steel_centroidal_frames(constant Params& P,
                                 const device int* topo,
                                 const device XForm* xp,
                                 const device XForm* xc,
                                 const device float4* axes,
                                 const device float4* com,
                                 const device float* mass,
                                 const device S* q,
                                 int start,
                                 int end,
                                 Poses poses,
                                 Nodes subtree) {
    V origin(0);
    for (int j = start; j < end; ++j) {
        int ancestor = T_JA(j), body = T_JC(j), type = T_JT(j), cs = T_JQS(j);
        F anchor = ancestor >= 0 ? xmul(poses[ancestor - start], xp[j]) : F(xp[j]);
        F joint;
        joint.p = Q(0);
        joint.q = Q(0, 0, 0, 1);
        if (type == JOINT_PRISMATIC)
            joint.p = Q(axes[j].xyz * q[cs], 0);
        else if (type == JOINT_REVOLUTE)
            joint.q = Q(axes[j].xyz * sin(q[cs] * 0.5f), cos(q[cs] * 0.5f));
        else if (type == JOINT_BALL)
            joint.q = normalize(Q(q[cs], q[cs + 1], q[cs + 2], q[cs + 3]));
        else if (type == JOINT_FREE) {
            joint.p = Q(q[cs], q[cs + 1], q[cs + 2], 0);
            joint.q = normalize(Q(q[cs + 3], q[cs + 4], q[cs + 5], q[cs + 6]));
        }
        poses[j - start] = xmul(xmul(anchor, joint), xinv(xc[j]));
        V center = xpoint(poses[j - start], com[body].xyz);
        if (j == start)
            origin = center;
        subtree[j - start] = Q(mass[body] * (center - origin), mass[body]);
    }
    for (int j = end - 1; j > start; --j)
        subtree[T_JA(j) - start] += subtree[j - start];
    return origin;
}

template <typename V, typename F>
inline void
steel_centroidal_axis(int type, int k, F anchor, float3 authoredAxis, V origin, thread V& linear, thread V& angular) {
    linear = V(0);
    angular = V(0);
    if (type == JOINT_PRISMATIC)
        linear = qrot(anchor.q, authoredAxis);
    else if (type == JOINT_REVOLUTE)
        angular = qrot(anchor.q, authoredAxis);
    else {
        V axis = qrot(anchor.q, V(k % 3 == 0, k % 3 == 1, k % 3 == 2));
        if (type == JOINT_FREE && k < 3)
            linear = axis;
        else
            angular = axis;
    }
    if (type == JOINT_REVOLUTE || type == JOINT_BALL)
        linear = cross(angular, origin - anchor.p.xyz);
}

template <typename V, typename Q, typename F, typename S, typename Poses, typename Nodes>
inline void steel_reconstruct_root(constant Params& P,
                                   const device int* topo,
                                   const device XForm* xp,
                                   const device XForm* xc,
                                   const device float4* axes,
                                   const device float4* com,
                                   const device float* mass,
                                   device S* q,
                                   device S* qd,
                                   int start,
                                   int end,
                                   V targetCenter,
                                   V targetMomentum,
                                   Poses poses,
                                   Nodes subtree) {
    V origin = steel_centroidal_frames<V, Q, F>(P, topo, xp, xc, axes, com, mass, q, start, end, poses, subtree);
    // Retain the completed aggregate before the Jacobian traversal. Reading
    // the private array again afterward loses its mass in the optimized M5
    // release shader; validation instrumentation masks that failure.
    const Q centerMass = subtree[0];
    V momentum(0);
    for (int j = start; j < end; ++j) {
        int ancestor = T_JA(j), type = T_JT(j), ds = T_JQD(j);
        F anchor = ancestor >= 0 ? xmul(poses[ancestor - start], xp[j]) : F(xp[j]);
        Q aggregate = subtree[j - start];
        for (int d = ds; d < T_JQD(j + 1); ++d) {
            V linear, angular;
            steel_centroidal_axis(type, d - ds, anchor, axes[j].xyz, origin, linear, angular);
            momentum += (aggregate.w * linear + cross(angular, aggregate.xyz)) * qd[d];
        }
    }
    V center = origin + centerMass.xyz / centerMass.w;
    V dp = qrot(qconj(xp[start].q), targetCenter - center);
    V dv = qrot(qconj(xp[start].q), (targetMomentum - momentum) / centerMass.w);
    int cs = T_JQS(start), ds = T_JQD(start);
    for (int k = 0; k < 3; ++k) {
        q[cs + k] += dp[k];
        qd[ds + k] += dv[k];
    }
}

#ifndef STEEL_LINKED_FLOW_LIBRARY
// The solver stores H = LᵀL. Eliminate translation from its 6×6 factor
// to obtain Newton's effective angular mass, including armature and pivot floors.
static inline float3x3 steel_free_angular_mass(const device float* L) {
    float3x3 linear(0.0f), coupling(0.0f), angular(0.0f);
    for (uint c = 0; c < 3; ++c) {
        for (uint r = c; r < 3; ++r) {
            linear[c][r] = L[r * 6 + c];
            angular[c][r] = L[(r + 3) * 6 + c + 3];
        }
        for (uint r = 0; r < 3; ++r)
            coupling[c][r] = L[(r + 3) * 6 + c];
    }
    float3x3 mass = transpose(angular) * angular;
    if (any(coupling[0] != 0) || any(coupling[1] != 0) || any(coupling[2] != 0)) {
        const float3x3 crossMass = transpose(coupling) * angular;
        const float3x3 linearMass = transpose(linear) * linear + transpose(coupling) * coupling;
        mass -= transpose(crossMass) * steel_gyro_inverse(linearMass) * crossMass;
    }
    return mass;
}

// Builds the lower mass rows of one joint. Each joint writes disjoint rows.
template<typename Matrix>
inline void steel_assemble_joint_mass(constant Params& P, const device int* topo,
                                      const device float* jointS, const device CompositeInertia* bodyIsBuf,
                                      int j, int dofBase, int n, Matrix H) {
    int childBody = T_JC(j);
    int ds = T_JQD(j), de = T_JQD(j + 1);
    for (int di = ds; di < de; di++) {
        CompositeInertia inertia = bodyIsBuf[childBody];
        const device float* Si = jointS + di * 6;
        float3 angular = float3(Si[3], Si[4], Si[5]);
        float3 linear = float3(Si[0], Si[1], Si[2]) + cross(angular, inertia.centerMass.xyz);
        float3 force = inertia.centerMass.w * linear;
        float3 torque = inertia.rotational * angular;
        int liD = di - dofBase;
        int a = j;
        while (a >= 0) {
            int as = T_JQD(a), ae = T_JQD(a + 1);
            // Cholesky below reads only the lower triangle. For
            // a multi-DOF joint, evaluate each pair once in that
            // same lower-row order; mirrored stores are never read.
            for (int dj = as; dj < min(ae, di + 1); dj++) {
                const device float* Sj = jointS + dj * 6;
                float3 angularJ = float3(Sj[3], Sj[4], Sj[5]);
                float3 linearJ = float3(Sj[0], Sj[1], Sj[2]) + cross(angularJ, inertia.centerMass.xyz);
                float s = dot(linearJ, force) + dot(angularJ, torque);
                int ljD = dj - dofBase;
                H[liD * n + ljD] = s;
            }
            a = T_JA(a);
        }
    }
}

kernel void steel_dynamics(constant Params& P [[buffer(0)]],
                           const device int* topo [[buffer(1)]],
                           const device float* dofParams [[buffer(2)]],
                           const device XForm* jointXp [[buffer(3)]],
                           const device XForm* jointXc [[buffer(4)]],
                           const device float4* jointAxis [[buffer(5)]],
                           const device float* bodyMass [[buffer(6)]],
                           const device float4* bodyInertia [[buffer(7)]],
                           const device float4* bodyCom [[buffer(8)]],
                           const device float* ctrlIn [[buffer(9)]],
                           const device float* q [[buffer(10)]],
                           const device float* qd [[buffer(11)]],
                           device XForm* bodyQ [[buffer(12)]],
                           device float4* bodyComWorld [[buffer(13)]],
                           device float4* artOrigin [[buffer(14)]],
                           device float* jointS [[buffer(15)]],               // dof*6
                           device CompositeInertia* bodyIsBuf [[buffer(16)]], // body*64 bytes
                           device float* qdWork [[buffer(17)]],
                           device float* vHat [[buffer(18)]],
                           device float* Lbuf [[buffer(19)]], // art: D*D
                           const device float* bodyRadius [[buffer(21)]],
                           device float* bodySpeed [[buffer(22)]],
#if STEEL_HAS_CLOSURE_ROTORS
                           device float4* closureMotion [[buffer(20)]],
#endif
                           const device uint* articulationOrder [[buffer(24)]],
#if STEEL_OBSERVE
                           device float* observationDt [[buffer(25)]],
#endif
                           const device int* articulationWorld [[buffer(26)]],
                           const device float4* worldGravity [[buffer(27)]],
#if STEEL_DEVICE_DYNAMICS_SCRATCH
                           device float* scratch [[buffer(28)]],
#endif
#if STEEL_PARENT_WRENCH
                           device float4* parentWrenchBodies [[buffer(29)]],
#endif
#if STEEL_HAS_CABLES
                           const device CableJointGPU* cableJoints [[buffer(23)]],
                           device float4* cableState [[buffer(30)]],
#endif
                           uint orderIndex [[thread_position_in_grid]]) {
    if (orderIndex >= P.articulationCount)
        return;
    // Articulations largest first (SteelMetalSolver.articulationOrder): a SIMD
    // group then runs articulations of one shape, not a 35-dof robot beside
    // two 6-dof boxes waiting on it.
    const uint rawOrder = articulationOrder[orderIndex];
    const uint art = rawOrder & 0x7fffffffu;
#if STEEL_OBSERVE
    const int observedWorld = articulationWorld[art];
    if (art == 0u || articulationWorld[art - 1u] != observedWorld)
        observationDt[observedWorld] = P.dt;
#endif
    const int jStart = T_AJS(art);
    const int jEnd = T_AJS(art + 1);
    const int dofBase = T_ADS(art);
    const int n = T_ADC(art);
    if ((rawOrder & 0x80000000u) != 0u) {
        artOrigin[art].w = -1.0f;
        for (int d = 0; d < n; d++) {
            qdWork[dofBase + d] = 0.0f;
            vHat[dofBase + d] = 0.0f;
        }
        return;
    }
    const float dt = P.dt;
    const float3 gravity = P.hasWorldGravity ? worldGravity[art].xyz : float3(P.gravityX, P.gravityY, P.gravityZ);
    // Common theta gives H+theta*C even when linear/body rates differ.
    // Newton's integrator damps the free root after integration, not in the solve.
    float dampingTime = steel_drag_time(max(P.linearDamping, P.jointAngularDamping), P.dt);

    // Preserve incoming momentum. Authored speed bounds participate in the
    // coupled constraint solve, including release of inactive limit impulses.
    for (int d = 0; d < n; d++) {
        int g = dofBase + d;
        qdWork[g] = S_QD(g);
    }

#if STEEL_PRESCALE_JOINT_VELOCITIES
    if (P.prescalesJointVelocities) {
        float ratio = 1;
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = jStart; j < jEnd; ++j) {
                int type = T_JT(j);
                if (type != JOINT_PRISMATIC && type != JOINT_REVOLUTE && type != JOINT_D6) continue;
                if (bodyCom[T_JC(j)].w != 0) continue;
                for (int d = T_JQD(j); d < T_JQD(j + 1); ++d) {
                    if (P.fuseVelocityLimits && isfinite(D_EFF(d)) && D_EFF(d) > 0 && D_KE(d) * dt + D_KD(d) > 0) continue;
                    if (pass == 0) {
                        float limit = dofParams[4 * P.dofCount + d], speed = abs(qdWork[d]);
                        if (limit > 0 && speed > limit) ratio = min(ratio, limit / speed);
                    } else qdWork[d] *= ratio;
                }
            }
            if (ratio == 1) break;
        }
    }
#endif
#if STEEL_PRESCALE_JOINT_VELOCITIES
    const device float* incomingRate = P.prescalesJointVelocities ? qdWork : qd;
#else
    const device float* incomingRate = qd;
#endif
    // An external contact pass on this substep just published these exact coordinates.
    if (!P.posesPublished)
        steel_forward_poses(P, topo, jointXp, jointXc, jointAxis, bodyCom, q, bodyQ, bodyComWorld, art);
    const float3 origin = bodyComWorld[T_JC(jStart)].xyz;
    artOrigin[art] = float4(origin, 0);

    // ── inverse dynamics: S, I_s, v, bias ───────────────────────────────
    // Scratch specializes to this model's articulation joint count;
    // spatial inertia goes straight to the device buffer, which the CRBA
    // section below then reuses IN PLACE for composite accumulation (nothing
    // reads I_s afterward — the unified row family needs only L).
#if STEEL_DEVICE_DYNAMICS_SCRATCH
    device float (*bodyV)[6] = reinterpret_cast<device float (*)[6]>(scratch) + jStart;
    device float (*bodyAacc)[6] = bodyV + P.jointCount;
    device float (*bias)[6] = bodyAacc + P.jointCount;
    device float (*subtreeForce)[6] = bias + P.jointCount;
#else
    float bodyV[STEEL_DYNAMICS_JOINTS][6];
    float bodyAacc[STEEL_DYNAMICS_JOINTS][6];
    float bias[STEEL_DYNAMICS_JOINTS][6];
#endif
    for (int j = jStart; j < jEnd; j++) {
        int li = j - jStart;
        int parent = T_JP(j);
        int child = T_JC(j);
        int t = T_JT(j);
        int ds = T_JQD(j);

        XForm xwpj = jointXp[j];
        if (parent >= 0)
            xwpj = xmul(bodyQ[parent], xwpj);
        float3 anchorLocal = xwpj.p.xyz - origin;
        float4 rot = xwpj.q;

        float vj[6] = {0, 0, 0, 0, 0, 0};
        if (t == JOINT_PRISMATIC) {
            float3 axis = qrot(rot, jointAxis[j].xyz);
            device float* S = jointS + ds * 6;
            S[0] = axis.x;
            S[1] = axis.y;
            S[2] = axis.z;
            S[3] = 0;
            S[4] = 0;
            S[5] = 0;
            for (int k = 0; k < 3; k++)
                vj[k] = axis[k] * qdWork[ds];
        } else if (t == JOINT_REVOLUTE) {
            float3 axis = qrot(rot, jointAxis[j].xyz);
            float3 lin = cross(axis, -anchorLocal);
            device float* S = jointS + ds * 6;
            S[0] = lin.x;
            S[1] = lin.y;
            S[2] = lin.z;
            S[3] = axis.x;
            S[4] = axis.y;
            S[5] = axis.z;
            for (int k = 0; k < 3; k++) {
                vj[k] = lin[k] * qdWork[ds];
                vj[3 + k] = axis[k] * qdWork[ds];
            }
        } else if (t == JOINT_BALL) {
            for (int a = 0; a < 3; a++) {
                float3 e = float3(a == 0, a == 1, a == 2);
                float3 axis = qrot(rot, e);
                float3 lin = cross(axis, -anchorLocal);
                device float* S = jointS + (ds + a) * 6;
                S[0] = lin.x;
                S[1] = lin.y;
                S[2] = lin.z;
                S[3] = axis.x;
                S[4] = axis.y;
                S[5] = axis.z;
                for (int k = 0; k < 3; k++) {
                    vj[k] += lin[k] * qdWork[ds + a];
                    vj[3 + k] += axis[k] * qdWork[ds + a];
                }
            }
        } else if (t == JOINT_FREE) {
            for (int a = 0; a < 3; a++) {
                float3 e = float3(a == 0, a == 1, a == 2);
                float3 axis = qrot(rot, e);
                device float* SL = jointS + (ds + a) * 6;
                SL[0] = axis.x;
                SL[1] = axis.y;
                SL[2] = axis.z;
                SL[3] = 0;
                SL[4] = 0;
                SL[5] = 0;
                device float* SA = jointS + (ds + 3 + a) * 6;
                SA[0] = 0;
                SA[1] = 0;
                SA[2] = 0;
                SA[3] = axis.x;
                SA[4] = axis.y;
                SA[5] = axis.z;
            }
            float3 vl = qrot(rot, float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]));
            float3 wl = qrot(rot, float3(qdWork[ds + 3], qdWork[ds + 4], qdWork[ds + 5]));
            vj[0] = vl.x;
            vj[1] = vl.y;
            vj[2] = vl.z;
            vj[3] = wl.x;
            vj[4] = wl.y;
            vj[5] = wl.z;
        }
#if STEEL_HAS_CABLES
        float3 cableRelV = float3(0.0f);
        bool isExtCable = (t == JOINT_CABLE && (T_JQD(j + 1) - ds) == 6);
        bool isInextCable = (t == JOINT_CABLE && (T_JQD(j + 1) - ds) == 3);
        if (isInextCable) {
            for (int a = 0; a < 3; a++) {
                float3 e = float3(a == 0, a == 1, a == 2);
                float3 axis = qrot(rot, e);
                float3 lin = cross(axis, -anchorLocal);
                device float* S = jointS + (ds + a) * 6;
                S[0] = lin.x;
                S[1] = lin.y;
                S[2] = lin.z;
                S[3] = axis.x;
                S[4] = axis.y;
                S[5] = axis.z;
                for (int k = 0; k < 3; k++) {
                    vj[k] += lin[k] * qdWork[ds + a];
                    vj[3 + k] += axis[k] * qdWork[ds + a];
                }
            }
        } else if (isExtCable) {
            float3 pivot = bodyComWorld[child].xyz - origin;
            for (int a = 0; a < 3; a++) {
                float3 e = float3(a == 0, a == 1, a == 2);
                float3 axis = qrot(rot, e);
                device float* SL = jointS + (ds + a) * 6;
                SL[0] = axis.x;
                SL[1] = axis.y;
                SL[2] = axis.z;
                SL[3] = 0;
                SL[4] = 0;
                SL[5] = 0;
                float3 lin = cross(axis, -pivot);
                device float* SA = jointS + (ds + 3 + a) * 6;
                SA[0] = lin.x;
                SA[1] = lin.y;
                SA[2] = lin.z;
                SA[3] = axis.x;
                SA[4] = axis.y;
                SA[5] = axis.z;
                for (int k = 0; k < 3; k++) {
                    vj[k] += SL[k] * qdWork[ds + a] + SA[k] * qdWork[ds + 3 + a];
                    vj[3 + k] += SA[3 + k] * qdWork[ds + 3 + a];
                }
            }
            cableRelV = qrot(rot, float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]));
        }
#endif

#if STEEL_HAS_GENERAL_JOINTS
        float3 slideVelocity = 0, angularBias = 0;
        if (t == JOINT_D6) {
            float3 vl = 0, wl = 0;
            steel_general_motion(P, topo, jointAxis, q, qdWork, j, xwpj, origin, jointS,
                vl, wl, slideVelocity, angularBias);
            for (int k = 0; k < 3; ++k) {
                vj[k] = vl[k];
                vj[3 + k] = wl[k];
            }
        }
#endif
        float vp[6] = {0, 0, 0, 0, 0, 0}, ap[6] = {0, 0, 0, 0, 0, 0};
        if (parent >= 0) {
            int lp = T_JA(j) - jStart;
            for (int k = 0; k < 6; k++) {
                vp[k] = bodyV[lp][k];
                ap[k] = bodyAacc[lp][k];
            }
        }
        float v[6], a[6];
        for (int k = 0; k < 6; k++)
            v[k] = vp[k] + vj[k];
        // Physical COM/angular bias accelerations. No cancellation of a
        // large omega x absolute-translation-velocity term is required.
        float3 vl = float3(v[0], v[1], v[2]), va = float3(v[3], v[4], v[5]);
        float3 jl = float3(vj[0], vj[1], vj[2]), ja = float3(vj[3], vj[4], vj[5]);
        float3 wp = float3(vp[3], vp[4], vp[5]), alphaP = float3(ap[3], ap[4], ap[5]);
        float3 linear, angular;
        if (t == JOINT_FREE
#if STEEL_HAS_CABLES
            || isExtCable
#endif
        ) {
            if (parent < 0 && t == JOINT_FREE) {
                linear = 0;
                angular = 0;
            } else {
                float3 pc = parent >= 0 ? (bodyComWorld[parent].xyz - origin) : float3(0);
                float3 cc = bodyComWorld[child].xyz - origin;
                float3 parentVelocity = parent >= 0 ? (float3(vp[0], vp[1], vp[2]) + cross(wp, pc)) : float3(0);
                float3 parentSpatial = parent >= 0 ? (float3(ap[0], ap[1], ap[2]) - cross(alphaP, pc) - cross(wp, parentVelocity)) : float3(0);
                float3 cAppLin = float3(0);
#if STEEL_HAS_CABLES
                if (isExtCable)
                    cAppLin = cross(cableRelV, ja);
#endif
                angular = alphaP + cross(va, ja);
                linear =
                    parentSpatial + cross(va, jl) + cross(vl, ja) + cAppLin + cross(angular, cc) + cross(va, vl + cross(va, cc));
            }
        } else {
            float3 r = steel_child_com_offset(j, P, topo, jointXp, jointXc, jointAxis, bodyCom, q, bodyQ, bodyComWorld);
            float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
            float3 relative = t == JOINT_PRISMATIC ? jl : cross(ja, childArm);
            linear = float3(ap[0], ap[1], ap[2]) + cross(alphaP, r) + cross(wp, cross(wp, r)) + 2 * cross(wp, relative)
                     + cross(ja, cross(ja, childArm));
            angular = alphaP + cross(wp, ja);
#if STEEL_HAS_GENERAL_JOINTS
            linear += 2 * cross(wp, slideVelocity) + cross(angularBias, childArm);
            angular += angularBias;
#endif
        }
        for (int k = 0; k < 3; ++k) {
            a[k] = linear[k];
            a[3 + k] = angular[k];
        }

        float3 comLocal = bodyComWorld[child].xyz - origin;
        float4 rotation = bodyQ[child].q;
        float3 principal = bodyInertia[child].xyz;
        float m = bodyMass[child];

        // Compute physical force at the COM, avoiding cancellation between
        // large origin-centered inertia/Coriolis terms on distant rotors.
        float3 vCom = vl + cross(va, comLocal);
        bodySpeed[child] = length(vCom) + length(va) * bodyRadius[child];
#if STEEL_PREDICT_CONTACTS
        device packed_float3* motion = (device packed_float3*)(bodySpeed + P.bodyCount);
        motion[2*child] = packed_float3(vCom);
        motion[2*child+1] = packed_float3(va);
#endif
        float3 aAngular = float3(a[3], a[4], a[5]);
        float3 aCom = float3(a[0], a[1], a[2]);
#if STEEL_HAS_CABLES
        if ((T_ARF(art) & 64) != 0) {
            // Pure 6-DOF spatial cable trees use world-COM inertial bias (gravity + gyroscopic only).
            aCom = float3(0.0f);
            aAngular = float3(0.0f);
        }
#endif
        float3 momentum = qrot(rotation, principal * qrot(qconj(rotation), va));
        float angularRate = max(P.jointAngularDamping, 0.0f);
        float angularScale = 1 + dampingTime * angularRate;
        float3 torque = qrot(rotation, principal * qrot(qconj(rotation), aAngular)) + cross(va, momentum);
        torque += angularRate * momentum;
        float linearScale = 1 + dampingTime * max(P.linearDamping, 0.0f);
        float drag = m * max(P.linearDamping, 0.0f);
        // Ordinary-gravity models retain the original arithmetic. Under fast
        // math even multiplication by a runtime 1 can change reassociation.
#if STEEL_HAS_SCALED_GRAVITY
        float3 force = m * (aCom - gravity * bodyInertia[child].w) + drag * vCom;
#else
        float3 force = m * (aCom - gravity) + drag * vCom;
#endif
#if STEEL_HAS_CABLES
        if ((T_ARF(art) & 128) != 0 && dt > 0.0f) {
            // Carried body momenta for inextensible 3-DOF cable chains:
            // cableState layout: [2*jointCount Dahl][2*bodyCount carried][articulationCount valid][coordCount+dofCount expected]
            const uint carriedBase = 2u * P.jointCount;
            const uint validBase = carriedBase + 4u * P.bodyCount;
            bool carriedOk = cableState[validBase + art].x != 0.0f;
            if (carriedOk && j == jStart) {
                const device float* expected = (const device float*)(cableState + validBase + P.articulationCount);
                for (int jj = jStart; jj < jEnd && carriedOk; ++jj) {
                    for (int cc = T_JQS(jj); cc < T_JQS(jj + 1); ++cc) {
                        if (q[cc] != expected[cc]) { carriedOk = false; break; }
                    }
                    const int totalCoords = T_JQS(P.jointCount);
                    for (int dd = T_JQD(jj); dd < T_JQD(jj + 1) && carriedOk; ++dd) {
                        if (qd[dd] != expected[totalCoords + dd]) { carriedOk = false; break; }
                    }
                }
                if (!carriedOk)
                    cableState[validBase + art].x = 0.0f;
            }
            if (carriedOk) {
                float3 cLin = cableState[carriedBase + 2u * uint(child)].xyz;
                float3 cAng = cableState[carriedBase + 2u * uint(child) + 1u].xyz;
                float invDt = 1.0f / dt;
                force -= (m * invDt) * (cLin - vCom);
                torque -= invDt * qrot(rotation, principal * qrot(qconj(rotation), cAng - va));
            }
        }
#endif
#if STEEL_PARENT_WRENCH
        float3 parentForceBias = force, parentTorqueBias = torque;
#endif
        if (P.hasBodyWrenches) {
            const device packed_float3* wrench = (const device packed_float3*)(ctrlIn + 3 * P.dofCount + 6 * child);
            force -= float3(wrench[0]);
            torque -= float3(wrench[1]);
#if STEEL_PARENT_WRENCH
            // Newton leaves a kinematic body's applied wrench out of its net wrench.
            if (bodyCom[child].w == 0) {
                parentForceBias = force;
                parentTorqueBias = torque;
            }
#endif
        }
        // Bias torque remains at the body COM throughout backward RNEA.
        float3x3 R =
            float3x3(qrot(rotation, float3(1, 0, 0)), qrot(rotation, float3(0, 1, 0)), qrot(rotation, float3(0, 0, 1)));
        bodyIsBuf[child].centerMass = float4(comLocal, m * linearScale);
        bodyIsBuf[child].rotational = float3x3(R[0] * (principal.x * angularScale), R[1] * (principal.y * angularScale),
                                               R[2] * (principal.z * angularScale))
                                      * transpose(R);
        for (int k = 0; k < 3; k++) {
            bias[li][k] = force[k];
            bias[li][3 + k] = torque[k];
            bodyV[li][k] = v[k];
            bodyV[li][3 + k] = v[3 + k];
            bodyAacc[li][k] = a[k];
            bodyAacc[li][3 + k] = a[3 + k];
        }
#if STEEL_HAS_CLOSURE_ROTORS
        closureMotion[child * 2] = float4(v[3], v[4], v[5], 0);
        closureMotion[child * 2 + 1] = float4(a[3], a[4], a[5], 0);
#endif
#if STEEL_PARENT_WRENCH
        // steel_parent_wrenches rebuilds each body's load from the start-of-substep bias,
        // pose and loaded inertia that this solve uses.
        device float4* record = parentWrenchBodies + 6 * child;
        record[0] = float4(parentForceBias, m * linearScale);
        record[1] = float4(parentTorqueBias, angularScale);
        record[2] = float4(comLocal, 0);
        record[3] = rotation;
#endif
    }

#if STEEL_HAS_KINEMATIC_BODIES
    if ((T_ARF(art) & 16) != 0) {
        for (int d = 0; d < n; ++d)
            vHat[dofBase + d] = qdWork[dofBase + d];
        // The dense response treats every column as inactive. Maintain a
        // finite identity in the shared factor buffer for these slots.
        device float* L = Lbuf + T_ALS(art);
        if (P.refreshMass)
            for (int r = 0; r < n; ++r)
                for (int c = 0; c <= r; ++c)
                    L[r * n + c] = r == c ? 1 : 0;
        return;
    }
#endif
    // ── backward RNEA + drives ─────────────────────────────────────────
#if STEEL_DEVICE_DYNAMICS_SCRATCH
    device float* tauLocal = scratch + 24u * P.jointCount + dofBase;
    device float* driveK = tauLocal + P.dofCount;
#else
    float tauLocal[MAX_DOFS];
    float driveK[MAX_DOFS];
#endif
    {
#if STEEL_DEVICE_DYNAMICS_SCRATCH
        device float (*ft)[6] = subtreeForce;
#elif !STEEL_HAS_JOINT_FRICTION_LOAD
        // bodyV is dead after the forward RNEA pass; reuse it for subtree forces
        // to avoid an extra 64x6 private stack allocation per thread.
        thread float (*ft)[6] = bodyV;
#else
        float ft[STEEL_DYNAMICS_JOINTS > 64 ? STEEL_DYNAMICS_JOINTS : 64][6];
#endif
        for (int li = 0; li < jEnd - jStart; li++)
            for (int k = 0; k < 6; k++)
                ft[li][k] = 0;
        for (int j = jEnd - 1; j >= jStart; j--) {
            int li = j - jStart;
            int parent = T_JP(j);
            float f[6];
            for (int k = 0; k < 6; k++)
                f[k] = bias[li][k] + ft[li][k];
            int ds = T_JQD(j), de = T_JQD(j + 1), child = T_JC(j), type = T_JT(j);
            float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
            float3 comLocal = bodyComWorld[child].xyz - origin;
            float3 force = float3(f[0], f[1], f[2]), torque = float3(f[3], f[4], f[5]);
            for (int d = ds; d < de; ++d) {
                const device float* S = jointS + d * 6;
                float3 angular = float3(S[3], S[4], S[5]);
                float3 linear = (type == JOINT_REVOLUTE || type == JOINT_BALL
#if STEEL_HAS_CABLES
                                 || (type == JOINT_CABLE && (de - ds) == 3)
#endif
                                ) ? cross(angular, childArm)
                                : (type == JOINT_FREE
#if STEEL_HAS_CABLES
                                   || (type == JOINT_CABLE && (de - ds) == 6)
#endif
                                  ) ? float3(S[0], S[1], S[2]) + cross(angular, comLocal)
                                    : float3(S[0], S[1], S[2]);
#if STEEL_HAS_GENERAL_JOINTS
                if (type == JOINT_D6)
                    linear += cross(angular, comLocal);
#endif
                tauLocal[d - dofBase] = -(dot(linear, force) + dot(angular, torque)) + S_TAU(d);
            }
            if (parent >= 0) {
                int lp = T_JA(j) - jStart;
                float3 shifted = torque
                                 + cross(steel_child_com_offset(j, P, topo, jointXp, jointXc, jointAxis, bodyCom, q,
                                                                bodyQ, bodyComWorld),
                                         force);
                for (int k = 0; k < 3; ++k) {
                    ft[lp][k] += force[k];
                    ft[lp][3 + k] += shifted[k];
                }
            }
        }
// Same passive material update as CPU: dt*C augments H; scalar springs act explicitly.
#if STEEL_HAS_PASSIVE_MATERIAL
        if (P.usesPassiveMaterial) {
            for (int d = 0; d < n; d++) {
                float k = D_PK(dofBase + d), c = max(D_PC(dofBase + d), 0.0f);
                // Newton integrates positive passive damping implicitly (dt*c on the mass diagonal)
                // and passive springs explicitly (newton-physics/newton#5010).
                driveK[d] = dt * c;
                tauLocal[d] -= c * incomingRate[dofBase + d];
            }
            for (int j = jStart; j < jEnd; j++) {
                if (T_JQD(j + 1) == T_JQD(j))
                    continue;
                // Newton integrates passive springs explicitly on scalar coordinates only.
                int d = T_JQD(j), c = T_JQS(j), t = T_JT(j);
                if (steel_scalar_dofs(t)) {
                    for (int k = d; k < steel_scalar_end(d, T_JQD(j + 1)); ++k)
                        tauLocal[k - dofBase] -= D_PK(k) * (S_Q(c + k - d) - dofParams[DOF_SPRING_REFERENCE * P.dofCount + k]);
                }
            }
        } else
#endif
        {
            for (int d = 0; d < n; d++) driveK[d] = 0;
        }
        for (int j = jStart; j < jEnd; j++) {
            int t = T_JT(j);
#if STEEL_HAS_CABLES
            if (t == JOINT_CABLE) {
                int ds = T_JQD(j), de = T_JQD(j + 1), cs = T_JQS(j);
                for (int d = ds; d < de; ++d) {
                    float c = max(D_PC(d), 0.0f);
                    driveK[d - dofBase] = 0.0f;
                    tauLocal[d - dofBase] += c * incomingRate[d];
                }
                float4 qRest = cableJoints[j].restQ;
                float dahlLimit = cableJoints[j].dahlParams.x;
                float dahlDecay = cableJoints[j].dahlParams.y;
                bool hasDahl = (dahlLimit > 0.0f && dahlDecay > 0.0f);
                if (de - ds == 3) {
                    float4 qj = float4(S_Q(cs), S_Q(cs + 1), S_Q(cs + 2), S_Q(cs + 3));
                    RodAngularMeasure ang = rod_angular_measure(qj);
                    RodAngularMeasure ref = rod_angular_measure(qRest);
                    float3 a0 = rod_angle_delta(ang.alpha, ref.alpha);
                    if (hasDahl && cableState[2 * j].w == 0.0f) {
                        cableState[2 * j] = float4(a0, 1.0f);
                        cableState[2 * j + 1] = float4(0.0f);
                    }
                    float3 delta0 = hasDahl ? rod_angle_delta(a0, cableState[2 * j].xyz) : float3(0.0f);
                    float3 prevStress = hasDahl ? cableState[2 * j + 1].xyz : float3(0.0f);
                    float3 w = float3(incomingRate[ds], incomingRate[ds + 1], incomingRate[ds + 2]);
                    float3 rate0 = float3(dot(ang.JwRow0, w), dot(ang.JwRow1, w), dot(ang.JwRow2, w));
                    float3 force0 = float3(0.0f);
                    for (int i = 0; i < 3; ++i) {
                        float k = D_PK(ds + i);
                        float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rate0[i]) : float2(0.0f);
                        float dEff = D_PC(ds + i) + dt * (k + dahl.y);
                        force0[i] = -(k * a0[i] + dahl.x + dEff * rate0[i]);
                    }
                    float3 load0 = ang.JwRow0 * force0.x + ang.JwRow1 * force0.y + ang.JwRow2 * force0.z;
                    tauLocal[ds - dofBase + 0] += load0.x;
                    tauLocal[ds - dofBase + 1] += load0.y;
                    tauLocal[ds - dofBase + 2] += load0.z;
                } else {
                    float3 p = float3(S_Q(cs), S_Q(cs + 1), S_Q(cs + 2));
                    float4 qj = float4(S_Q(cs + 3), S_Q(cs + 4), S_Q(cs + 5), S_Q(cs + 6));
                    RodAngularMeasure ang = rod_angular_measure(qj);
                    RodAngularMeasure ref = rod_angular_measure(qRest);
                    float3 a0 = rod_angle_delta(ang.alpha, ref.alpha);
                    if (hasDahl && cableState[2 * j].w == 0.0f) {
                        cableState[2 * j] = float4(a0, 1.0f);
                        cableState[2 * j + 1] = float4(0.0f);
                    }
                    float3 delta0 = hasDahl ? rod_angle_delta(a0, cableState[2 * j].xyz) : float3(0.0f);
                    float3 prevStress = hasDahl ? cableState[2 * j + 1].xyz : float3(0.0f);
                    int child = T_JC(j);
                    float3 lever = qrot(qj, xpoint(xinv(jointXc[j]), bodyCom[child].xyz));
                    float3 vCom = float3(incomingRate[ds], incomingRate[ds + 1], incomingRate[ds + 2]);
                    float3 w = float3(incomingRate[ds + 3], incomingRate[ds + 4], incomingRate[ds + 5]);
                    float3 rateLin = vCom + cross(lever, w);
                    float3 rateAng = float3(dot(ang.JwRow0, w), dot(ang.JwRow1, w), dot(ang.JwRow2, w));
                    float3 forceLin = float3(0.0f), forceAng = float3(0.0f);
                    for (int i = 0; i < 3; ++i) {
                        float k = D_PK(ds + i);
                        float dEff = D_PC(ds + i) + dt * k;
                        forceLin[i] = -(k * p[i] + dEff * rateLin[i]);
                    }
                    for (int i = 0; i < 3; ++i) {
                        float k = D_PK(ds + 3 + i);
                        float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rateAng[i]) : float2(0.0f);
                        float dEff = D_PC(ds + 3 + i) + dt * (k + dahl.y);
                        forceAng[i] = -(k * a0[i] + dahl.x + dEff * rateAng[i]);
                    }
                    float3 loadAng = cross(forceLin, lever) + ang.JwRow0 * forceAng.x + ang.JwRow1 * forceAng.y + ang.JwRow2 * forceAng.z;
                    tauLocal[ds - dofBase + 0] += forceLin.x;
                    tauLocal[ds - dofBase + 1] += forceLin.y;
                    tauLocal[ds - dofBase + 2] += forceLin.z;
                    tauLocal[ds - dofBase + 3] += loadAng.x;
                    tauLocal[ds - dofBase + 4] += loadAng.y;
                    tauLocal[ds - dofBase + 5] += loadAng.z;
                }
                continue;
            }
#endif
            if (!steel_scalar_dofs(t))
                continue;
            int ds = T_JQD(j), cs = T_JQS(j);
            for (int d = ds; d < steel_scalar_end(ds, T_JQD(j + 1)); ++d) {
                float ke = D_KE(d), kd = D_KD(d);
                float K = ke * dt * dt + kd * dt;
                float cap = D_EFF(d);
                if ((isfinite(cap) && cap >= 0) || K <= 0)
                    continue;
                float error = S_Q(cs + d - ds) - S_TP(d);
                if (t == JOINT_REVOLUTE && cap >= 0)
                    error -= 6.28318530718f * floor((error + 3.14159265359f) / 6.28318530718f);
                float effort = -(ke * (error + dt * incomingRate[d]) + kd * (incomingRate[d] - S_TV(d)));
                if (cap < 0 && isfinite(cap)) {
                    float lim = -cap;
                    if (P.scaleDrives != 0 && fabs(effort) > lim)
                        K *= lim / fabs(effort);
                    effort = clamp(effort, -lim, lim);
                }
                driveK[d - dofBase] += K;
                tauLocal[d - dofBase] += effort;
            }
        }
    }

    // ── CRBA: composite inertia accumulated IN PLACE in bodyIsBuf ──────
    // Skipped when the mass matrix is being reused: L persists in device
    // memory, and H(q) drifts slowly (Newton update_mass_matrix_interval).
    device float* L = Lbuf + T_ALS(art);
#if STEEL_DYNAMICS_DOFS > 64 || STEEL_SMALL_GROUP_MASS || STEEL_SPARSE_GROUP_MASS
    // These specializations already have a device factor buffer. Using it
    // for inline trees also avoids reserving a private matrix per lane.
    device float* H = L;
#else
    float H[MAX_DOFS * MAX_DOFS];
#endif
    if (P.refreshMass) {
        for (int j = jEnd - 1; j >= jStart; j--) {
            int anc = T_JA(j);
            if (anc >= 0) {
                int parentBody = T_JC(anc);
                int childBody = T_JC(j);
                bodyIsBuf[parentBody] = combineInertia(bodyIsBuf[parentBody], bodyIsBuf[childBody]);
            }
        }
#if STEEL_SMALL_GROUP_MASS || STEEL_SPARSE_GROUP_MASS
        if (P.refreshMass == 2 && (T_ARF(art) & 32) != 0) {
            for (int d = 0; d < n; ++d) {
                L[d * n + d] = D_ARM(dofBase + d) + driveK[d];
                vHat[dofBase + d] = tauLocal[d];
            }
#if STEEL_HAS_CABLES
            for (int j = jStart; j < jEnd; ++j) {
                if (T_JT(j) != JOINT_CABLE) continue;
                int ds = T_JQD(j), de = T_JQD(j + 1), cs = T_JQS(j);
                int ld = ds - dofBase, dc = de - ds;
                for (int r = 0; r < dc; ++r)
                    for (int c = 0; c < r; ++c)
                        L[(ld + r) * n + (ld + c)] = 0.0f;
                float4 qRest = cableJoints[j].restQ;
                float dahlLimit = cableJoints[j].dahlParams.x;
                float dahlDecay = cableJoints[j].dahlParams.y;
                bool hasDahl = (dahlLimit > 0.0f && dahlDecay > 0.0f);
                if (dc == 3) {
                    float4 qj = float4(S_Q(cs), S_Q(cs + 1), S_Q(cs + 2), S_Q(cs + 3));
                    RodAngularMeasure ang = rod_angular_measure(qj);
                    RodAngularMeasure ref = rod_angular_measure(qRest);
                    float3 a0 = rod_angle_delta(ang.alpha, ref.alpha);
                    float3 delta0 = hasDahl ? rod_angle_delta(a0, cableState[2 * j].xyz) : float3(0.0f);
                    float3 prevStress = hasDahl ? cableState[2 * j + 1].xyz : float3(0.0f);
                    float3 w = float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]);
                    float3 rate0 = float3(dot(ang.JwRow0, w), dot(ang.JwRow1, w), dot(ang.JwRow2, w));
                    float3 jwRows[3] = {ang.JwRow0, ang.JwRow1, ang.JwRow2};
                    for (int i = 0; i < 3; ++i) {
                        float k = D_PK(ds + i);
                        float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rate0[i]) : float2(0.0f);
                        float hd = dt * (D_PC(ds + i) + dt * (k + dahl.y));
                        float3 jr = jwRows[i];
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c <= r; ++c)
                                L[(ld + r) * n + (ld + c)] += hd * jr[r] * jr[c];
                    }
                } else {
                    float4 qj = float4(S_Q(cs + 3), S_Q(cs + 4), S_Q(cs + 5), S_Q(cs + 6));
                    RodAngularMeasure ang = rod_angular_measure(qj);
                    RodAngularMeasure ref = rod_angular_measure(qRest);
                    float3 a0 = rod_angle_delta(ang.alpha, ref.alpha);
                    float3 delta0 = hasDahl ? rod_angle_delta(a0, cableState[2 * j].xyz) : float3(0.0f);
                    float3 prevStress = hasDahl ? cableState[2 * j + 1].xyz : float3(0.0f);
                    int child = T_JC(j);
                    float3 lever = qrot(qj, xpoint(xinv(jointXc[j]), bodyCom[child].xyz));
                    float3 w = float3(qdWork[ds + 3], qdWork[ds + 4], qdWork[ds + 5]);
                    float3 rateAng = float3(dot(ang.JwRow0, w), dot(ang.JwRow1, w), dot(ang.JwRow2, w));
                    float3 skewRows[3] = {float3(0.0f, -lever.z, lever.y), float3(lever.z, 0.0f, -lever.x), float3(-lever.y, lever.x, 0.0f)};
                    for (int i = 0; i < 3; ++i) {
                        float k = D_PK(ds + i);
                        float hd = dt * (D_PC(ds + i) + dt * k);
                        float3 sr = skewRows[i];
                        L[(ld + i) * n + (ld + i)] += hd;
                        for (int r = 0; r < 3; ++r) {
                            L[(ld + 3 + r) * n + (ld + i)] += hd * sr[r];
                            for (int c = 0; c <= r; ++c)
                                L[(ld + 3 + r) * n + (ld + 3 + c)] += hd * sr[r] * sr[c];
                        }
                    }
                    float3 jwRows[3] = {ang.JwRow0, ang.JwRow1, ang.JwRow2};
                    for (int i = 0; i < 3; ++i) {
                        float k = D_PK(ds + 3 + i);
                        float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rateAng[i]) : float2(0.0f);
                        float hd = dt * (D_PC(ds + 3 + i) + dt * (k + dahl.y));
                        float3 jr = jwRows[i];
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c <= r; ++c)
                                L[(ld + 3 + r) * n + (ld + 3 + c)] += hd * jr[r] * jr[c];
                    }
                }
            }
#endif
            return;
        }
#endif
#if STEEL_DYNAMICS_DOFS > 64 || STEEL_SMALL_GROUP_MASS || STEEL_SPARSE_GROUP_MASS
        for (int r = 0; r < n; ++r)
            for (int c = 0; c <= r; ++c)
                H[r * n + c] = 0;
#else
        for (int i = 0; i < n * n; ++i)
            H[i] = 0;
#endif
        for (int j = jStart; j < jEnd; ++j)
            steel_assemble_joint_mass(P, topo, jointS, bodyIsBuf, j, dofBase, n, H);
        for (int d = 0; d < n; d++)
            H[d * n + d] += D_ARM(dofBase + d) + driveK[d];
#if STEEL_HAS_CABLES
        for (int j = jStart; j < jEnd; ++j) {
            if (T_JT(j) != JOINT_CABLE) continue;
            int ds = T_JQD(j), de = T_JQD(j + 1), cs = T_JQS(j);
            int ld = ds - dofBase, dc = de - ds;
            float4 qRest = cableJoints[j].restQ;
            float dahlLimit = cableJoints[j].dahlParams.x;
            float dahlDecay = cableJoints[j].dahlParams.y;
            bool hasDahl = (dahlLimit > 0.0f && dahlDecay > 0.0f);
            if (dc == 3) {
                float4 qj = float4(S_Q(cs), S_Q(cs + 1), S_Q(cs + 2), S_Q(cs + 3));
                RodAngularMeasure ang = rod_angular_measure(qj);
                RodAngularMeasure ref = rod_angular_measure(qRest);
                float3 a0 = rod_angle_delta(ang.alpha, ref.alpha);
                float3 delta0 = hasDahl ? rod_angle_delta(a0, cableState[2 * j].xyz) : float3(0.0f);
                float3 prevStress = hasDahl ? cableState[2 * j + 1].xyz : float3(0.0f);
                float3 w = float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]);
                float3 rate0 = float3(dot(ang.JwRow0, w), dot(ang.JwRow1, w), dot(ang.JwRow2, w));
                float3 jwRows[3] = {ang.JwRow0, ang.JwRow1, ang.JwRow2};
                for (int i = 0; i < 3; ++i) {
                    float k = D_PK(ds + i);
                    float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rate0[i]) : float2(0.0f);
                    float hd = dt * (D_PC(ds + i) + dt * (k + dahl.y));
                    float3 jr = jwRows[i];
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c <= r; ++c)
                            H[(ld + r) * n + (ld + c)] += hd * jr[r] * jr[c];
                }
            } else {
                float4 qj = float4(S_Q(cs + 3), S_Q(cs + 4), S_Q(cs + 5), S_Q(cs + 6));
                RodAngularMeasure ang = rod_angular_measure(qj);
                RodAngularMeasure ref = rod_angular_measure(qRest);
                float3 a0 = rod_angle_delta(ang.alpha, ref.alpha);
                float3 delta0 = hasDahl ? rod_angle_delta(a0, cableState[2 * j].xyz) : float3(0.0f);
                float3 prevStress = hasDahl ? cableState[2 * j + 1].xyz : float3(0.0f);
                int child = T_JC(j);
                float3 lever = qrot(qj, xpoint(xinv(jointXc[j]), bodyCom[child].xyz));
                float3 w = float3(qdWork[ds + 3], qdWork[ds + 4], qdWork[ds + 5]);
                float3 rateAng = float3(dot(ang.JwRow0, w), dot(ang.JwRow1, w), dot(ang.JwRow2, w));
                float3 skewRows[3] = {float3(0.0f, -lever.z, lever.y), float3(lever.z, 0.0f, -lever.x), float3(-lever.y, lever.x, 0.0f)};
                for (int i = 0; i < 3; ++i) {
                    float k = D_PK(ds + i);
                    float hd = dt * (D_PC(ds + i) + dt * k);
                    float3 sr = skewRows[i];
                    H[(ld + i) * n + (ld + i)] += hd;
                    for (int r = 0; r < 3; ++r) {
                        H[(ld + 3 + r) * n + (ld + i)] += hd * sr[r];
                        for (int c = 0; c <= r; ++c)
                            H[(ld + 3 + r) * n + (ld + 3 + c)] += hd * sr[r] * sr[c];
                    }
                }
                float3 jwRows[3] = {ang.JwRow0, ang.JwRow1, ang.JwRow2};
                for (int i = 0; i < 3; ++i) {
                    float k = D_PK(ds + 3 + i);
                    float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rateAng[i]) : float2(0.0f);
                    float hd = dt * (D_PC(ds + 3 + i) + dt * (k + dahl.y));
                    float3 jr = jwRows[i];
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c <= r; ++c)
                            H[(ld + 3 + r) * n + (ld + 3 + c)] += hd * jr[r] * jr[c];
                }
            }
        }
#endif
#if STEEL_DYNAMICS_DOFS > 64
        // The cooperative factor consumes the RHS here, then replaces it with
        // the predicted velocity before contact or response dispatches read it.
        if (P.refreshMass == 2 && (T_ARF(art) & 32) != 0) {
            for (int d = 0; d < n; ++d)
                vHat[dofBase + d] = tauLocal[d];
            return;
        }
#endif
    }

    // ── Factor + predictor ─────────────────────────────────────────────
    // H = L^T L with L lower triangular, eliminated from the last dof up
    // (Featherstone's LTL). Dofs are numbered parents first, so L[k][i] is
    // nonzero only where i is k's ancestor: a tree's zeros stay zero, and a
    // row in factor coordinates, Z = J L^-1, touches only the ancestors of
    // the dofs J touches (the solve's sparse rows rely on it).
    // Diagonally equilibrated: factor the unit-diagonal matrix, then store
    // the scaled factor of H; see the CPU oracle.
    if (P.refreshMass) {
#if STEEL_DEVICE_DYNAMICS_SCRATCH
        device float* factorScale = driveK;
#else
        float factorScale[MAX_DOFS];
#endif
        for (int jc = 0; jc < n; jc++)
            factorScale[jc] = sqrt(max(H[jc * n + jc], 1.0e-30f));
        for (int r = 0; r < n; r++) {
            float invScaleR = 1.0f / factorScale[r];
            for (int c = 0; c < r; c++)
                H[r * n + c] *= invScaleR / factorScale[c];
            // Relative diagonal loading mirrors the CPU oracle.
            H[r * n + r] = 1.0f + P.massLoad;
        }
        // Merely clamping a failed pivot would leave later Schur entries
        // indefinite; the floor keeps a near-free mode finite.
        constexpr float normalizedFloor = 1.0e-5f;
        for (int k = n - 1; k >= 0; k--) {
            float root = sqrt(max(H[k * n + k], normalizedFloor));
            H[k * n + k] = root;
            float invRoot = 1.0f / root;
            for (int i = 0; i < k; i++)
                H[k * n + i] *= invRoot;
            for (int i = 0; i < k; i++) {
                float lki = H[k * n + i];
                if (lki == 0)
                    continue;
                for (int j = 0; j <= i; j++)
                    H[i * n + j] -= lki * H[k * n + j];
            }
        }
        for (int r = 0; r < n; r++)
            for (int c = 0; c <= r; c++)
                L[r * n + c] = H[r * n + c] * factorScale[c];
    }
    // x = H^-1 tau = L^-1 L^-T tau.
#if STEEL_DEVICE_DYNAMICS_SCRATCH
    device float* x = tauLocal;
#else
    float x[MAX_DOFS];
    for (int d = 0; d < n; d++)
        x[d] = tauLocal[d];
#endif
    for (int k = n - 1; k >= 0; k--) {
        x[k] /= L[k * n + k];
        for (int i = 0; i < k; i++)
            x[i] -= L[k * n + i] * x[k];
    }
    for (int k = 0; k < n; k++) {
        float s = x[k];
        for (int i = 0; i < k; i++)
            s -= L[k * n + i] * x[i];
        x[k] = s / L[k * n + k];
    }
    for (int d = 0; d < n; d++) {
        int g = dofBase + d;
        vHat[g] = qdWork[g] + x[d] * dt;
    }
    // Newton corrects only a single responding FREE body, before contact impulses.
    if (n == 6 && jEnd == jStart + 1 && (T_ARF(art) & 1)) {
        const int body = T_JC(jStart);
        const float3 inertia = bodyInertia[body].xyz;
        const int d = dofBase + 3;
        const float3 w(qdWork[d], qdWork[d + 1], qdWork[d + 2]);
        const float3 predicted(vHat[d], vHat[d + 1], vHat[d + 2]);
        if (bodyCom[body].w == 0 && any(inertia != inertia.xxx) && (any(w != 0) || any(predicted != 0))) {
            const float4 frame = qmul(qconj(jointXp[jStart].q), bodyQ[body].q);
            const float3x3 basis(qrot(frame, float3(1,0,0)), qrot(frame, float3(0,1,0)), qrot(frame, float3(0,0,1)));
            const float3x3 effective = transpose(basis) * steel_free_angular_mass(L) * basis;
            const float3x3 physical(float3(inertia.x,0,0), float3(0,inertia.y,0), float3(0,0,inertia.z));
            const float3 omega = transpose(basis) * w;
            const float3 kick = transpose(basis) * predicted + dt * (steel_gyro_inverse(effective) * cross(omega, inertia * omega));
            const float3 corrected = basis * steel_gyroscopic_velocity(physical, effective, kick, dt);
            for (int k = 0; k < 3; ++k) vHat[d+k] = corrected[k];
        }
    }

#if STEEL_HAS_KINEMATIC_BODIES
    if (P.hasPrescribedMotion) for (int j = jStart; j < jEnd; ++j)
        if (bodyCom[T_JC(j)].w != 0)
            for (int d = T_JQD(j); d < T_JQD(j + 1); ++d) vHat[d] = qdWork[d];
#endif
#if STEEL_HAS_JOINT_FRICTION_LOAD
    // Recover the transmitted wrench at the child COM before contacts.
    // Reuse this dispatch's dead body-velocity and acceleration scratch.
    bool needsLoad = false;
    for (int d = dofBase; d < dofBase + n; ++d)
        needsLoad = needsLoad || dofParams[DOF_FRICTION_LOAD * P.dofCount + d] > 0;
    if (needsLoad) {
        for (int j = jStart; j < jEnd; ++j) {
            int li = j - jStart, ancestor = T_JA(j);
            for (int k = 0; k < 6; ++k) {
                bodyAacc[li][k] = ancestor >= 0 ? bodyAacc[ancestor - jStart][k] : 0;
                bodyV[li][k] = 0;
            }
            for (int d = T_JQD(j); d < T_JQD(j + 1); ++d)
                for (int k = 0; k < 6; ++k)
                    bodyAacc[li][k] += jointS[d * 6 + k] * x[d - dofBase];
        }
        for (int j = jEnd - 1; j >= jStart; --j) {
            int li = j - jStart, child = T_JC(j), ancestor = T_JA(j);
            float3 alpha = float3(bodyAacc[li][3], bodyAacc[li][4], bodyAacc[li][5]);
            float3 a = float3(bodyAacc[li][0], bodyAacc[li][1], bodyAacc[li][2]);
            float3 com = bodyComWorld[child].xyz - origin;
            float4 rotation = bodyQ[child].q;
            float3 force = bodyMass[child] * (a + cross(alpha, com));
            float3 torque = qrot(rotation, bodyInertia[child].xyz * qrot(qconj(rotation), alpha));
            for (int k = 0; k < 3; ++k) {
                force[k] += bias[li][k] + bodyV[li][k];
                torque[k] += bias[li][3 + k] + bodyV[li][3 + k];
            }
            float load = length(force) + length(torque);
            for (int d = T_JQD(j); d < T_JQD(j + 1); ++d)
                vHat[P.dofCount + d] = load;
            if (ancestor >= 0) {
                torque += cross(steel_child_com_offset(j, P, topo, jointXp, jointXc, jointAxis, bodyCom, q,
                                                        bodyQ, bodyComWorld), force);
                for (int k = 0; k < 3; ++k) {
                    bodyV[ancestor - jStart][k] += force[k];
                    bodyV[ancestor - jStart][3 + k] += torque[k];
                }
            }
        }
    }
#endif

}

#if (STEEL_SMALL_GROUP_MASS || STEEL_SPARSE_GROUP_MASS) && STEEL_DYNAMICS_JOINTS <= 64 && !STEEL_HAS_CABLES && !STEEL_HAS_JOINT_FRICTION_LOAD && !STEEL_HAS_GENERAL_JOINTS && !STEEL_HAS_CLOSURE_ROTORS && !STEEL_HAS_KINEMATIC_BODIES && !STEEL_PRESCALE_JOINT_VELOCITIES && !STEEL_OBSERVE && !STEEL_PARENT_WRENCH && !STEEL_DEVICE_DYNAMICS_SCRATCH
// Threadgroup level-parallel dynamics for multi-link articulations <= 64 joints
// whose mass matrix is factored by steel_sparse_mass_factor / steel_group_mass_factor.
// Eliminates private stack spill (bodyV/bodyAacc/bias) and parallelizes independent
// tree branches (e.g. Strandbeest's 8 legs) across 64 threads in on-chip TG SRAM.
kernel void steel_dynamics_tg(constant Params& P [[buffer(0)]],
                              const device int* topo [[buffer(1)]],
                              const device float* dofParams [[buffer(2)]],
                              const device XForm* jointXp [[buffer(3)]],
                              const device XForm* jointXc [[buffer(4)]],
                              const device float4* jointAxis [[buffer(5)]],
                              const device float* bodyMass [[buffer(6)]],
                              const device float4* bodyInertia [[buffer(7)]],
                              const device float4* bodyCom [[buffer(8)]],
                              const device float* ctrlIn [[buffer(9)]],
                              const device float* q [[buffer(10)]],
                              const device float* qd [[buffer(11)]],
                              device XForm* bodyQ [[buffer(12)]],
                              device float4* bodyComWorld [[buffer(13)]],
                              device float4* artOrigin [[buffer(14)]],
                              device float* jointS [[buffer(15)]],
                              device CompositeInertia* bodyIsBuf [[buffer(16)]],
                              device float* qdWork [[buffer(17)]],
                              device float* vHat [[buffer(18)]],
                              device float* Lbuf [[buffer(19)]],
                              const device int* jointDepth [[buffer(20)]],
                              const device float* bodyRadius [[buffer(21)]],
                              device float* bodySpeed [[buffer(22)]],
                              const device int* childCSR [[buffer(23)]],
                              const device uint* articulationOrder [[buffer(24)]],
                              const device int* articulationWorld [[buffer(26)]],
                              const device float4* worldGravity [[buffer(27)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    (void)articulationWorld;
    if (group >= P.articulationCount)
        return;
    const uint rawOrder = articulationOrder[group];
    const uint art = rawOrder & 0x7fffffffu;
    const int jStart = T_AJS(art);
    const int jEnd = T_AJS(art + 1);
    const int nJ = jEnd - jStart;
    const int dofBase = T_ADS(art);
    const int n = T_ADC(art);
    if ((rawOrder & 0x80000000u) != 0u) {
        if (lane == 0u) artOrigin[art].w = -1.0f;
        for (int d = int(lane); d < n; d += 32) {
            qdWork[dofBase + d] = 0.0f;
            vHat[dofBase + d] = 0.0f;
        }
        return;
    }
    const float dt = P.dt;
    const float3 gravity = P.hasWorldGravity ? worldGravity[art].xyz : float3(P.gravityX, P.gravityY, P.gravityZ);
    const float dampingTime = steel_drag_time(max(P.linearDamping, P.jointAngularDamping), dt);
    const float angularRate = max(P.jointAngularDamping, 0.0f);
    const float angularScale = 1.0f + dampingTime * angularRate;
    const float linearScale = 1.0f + dampingTime * max(P.linearDamping, 0.0f);

    // Fast path for single-joint articulations (e.g. free rigid blocks): lane 0 runs in registers.
    if (nJ == 1) {
        if (lane != 0u)
            return;
        for (int d = 0; d < n; d++) {
            int g = dofBase + d;
            qdWork[g] = S_QD(g);
        }
        if (!P.posesPublished)
            steel_forward_poses(P, topo, jointXp, jointXc, jointAxis, bodyCom, q, bodyQ, bodyComWorld, art);
        const int j = jStart;
        const int child = T_JC(j);
        const int t = T_JT(j);
        const int ds = T_JQD(j);
        const int de = T_JQD(j + 1);
        const float3 origin = bodyComWorld[child].xyz;
        artOrigin[art] = float4(origin, 0);

        XForm xwpj = jointXp[j];
        float3 anchorLocal = xwpj.p.xyz - origin;
        float4 rot = xwpj.q;
        float vj[6] = {0, 0, 0, 0, 0, 0};
        if (t == JOINT_PRISMATIC) {
            float3 axis = qrot(rot, jointAxis[j].xyz);
            device float* S = jointS + ds * 6;
            S[0] = axis.x; S[1] = axis.y; S[2] = axis.z; S[3] = 0; S[4] = 0; S[5] = 0;
            for (int k = 0; k < 3; k++) vj[k] = axis[k] * qdWork[ds];
        } else if (t == JOINT_REVOLUTE) {
            float3 axis = qrot(rot, jointAxis[j].xyz);
            float3 lin = cross(axis, -anchorLocal);
            device float* S = jointS + ds * 6;
            S[0] = lin.x; S[1] = lin.y; S[2] = lin.z; S[3] = axis.x; S[4] = axis.y; S[5] = axis.z;
            for (int k = 0; k < 3; k++) { vj[k] = lin[k] * qdWork[ds]; vj[3 + k] = axis[k] * qdWork[ds]; }
        } else if (t == JOINT_BALL) {
            for (int a = 0; a < 3; a++) {
                float3 axis = qrot(rot, float3(a == 0, a == 1, a == 2));
                float3 lin = cross(axis, -anchorLocal);
                device float* S = jointS + (ds + a) * 6;
                S[0] = lin.x; S[1] = lin.y; S[2] = lin.z; S[3] = axis.x; S[4] = axis.y; S[5] = axis.z;
                for (int k = 0; k < 3; k++) { vj[k] += lin[k] * qdWork[ds + a]; vj[3 + k] += axis[k] * qdWork[ds + a]; }
            }
        } else if (t == JOINT_FREE) {
            for (int a = 0; a < 3; a++) {
                float3 axis = qrot(rot, float3(a == 0, a == 1, a == 2));
                device float* SL = jointS + (ds + a) * 6;
                SL[0] = axis.x; SL[1] = axis.y; SL[2] = axis.z; SL[3] = 0; SL[4] = 0; SL[5] = 0;
                device float* SA = jointS + (ds + 3 + a) * 6;
                SA[0] = 0; SA[1] = 0; SA[2] = 0; SA[3] = axis.x; SA[4] = axis.y; SA[5] = axis.z;
            }
            float3 vl = qrot(rot, float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]));
            float3 wl = qrot(rot, float3(qdWork[ds + 3], qdWork[ds + 4], qdWork[ds + 5]));
            vj[0] = vl.x; vj[1] = vl.y; vj[2] = vl.z; vj[3] = wl.x; vj[4] = wl.y; vj[5] = wl.z;
        }
        float3 vl = float3(vj[0], vj[1], vj[2]), va = float3(vj[3], vj[4], vj[5]);
        float3 aCom = float3(0), aAngular = float3(0);
        if (t != JOINT_FREE) {
            float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
            aCom = cross(va, cross(va, childArm));
        }
        float4 rotation = bodyQ[child].q;
        float3 principal = bodyInertia[child].xyz;
        float m = bodyMass[child];
        bodySpeed[child] = length(vl) + length(va) * bodyRadius[child];
#if STEEL_PREDICT_CONTACTS
        device packed_float3* motion = (device packed_float3*)(bodySpeed + P.bodyCount);
        motion[2 * child] = packed_float3(vl);
        motion[2 * child + 1] = packed_float3(va);
#endif
        float3 momentum = qrot(rotation, principal * qrot(qconj(rotation), va));
        float3 torque = qrot(rotation, principal * qrot(qconj(rotation), aAngular)) + cross(va, momentum) + angularRate * momentum;
        float drag = m * max(P.linearDamping, 0.0f);
#if STEEL_HAS_SCALED_GRAVITY
        float3 force = m * (aCom - gravity * bodyInertia[child].w) + drag * vl;
#else
        float3 force = m * (aCom - gravity) + drag * vl;
#endif
        if (P.hasBodyWrenches) {
            const device packed_float3* wrench = (const device packed_float3*)(ctrlIn + 3 * P.dofCount + 6 * child);
            force -= float3(wrench[0]);
            torque -= float3(wrench[1]);
        }
        float3x3 R = float3x3(qrot(rotation, float3(1, 0, 0)), qrot(rotation, float3(0, 1, 0)), qrot(rotation, float3(0, 0, 1)));
        bodyIsBuf[child].centerMass = float4(0, 0, 0, m * linearScale);
        bodyIsBuf[child].rotational = float3x3(R[0] * (principal.x * angularScale), R[1] * (principal.y * angularScale),
                                               R[2] * (principal.z * angularScale)) * transpose(R);

        float tauLocal[6];
        float driveK[6];
        float3 childArm = qrot(rotation, bodyCom[child].xyz - jointXc[j].p.xyz);
        for (int d = ds; d < de; ++d) {
            const device float* S = jointS + d * 6;
            float3 ang = float3(S[3], S[4], S[5]);
            float3 lin = (t == JOINT_REVOLUTE || t == JOINT_BALL) ? cross(ang, childArm) : float3(S[0], S[1], S[2]);
            tauLocal[d - dofBase] = -(dot(lin, force) + dot(ang, torque)) + S_TAU(d);
            driveK[d - dofBase] = 0.0f;
        }
#if STEEL_HAS_PASSIVE_MATERIAL
        if (P.usesPassiveMaterial) {
            for (int d = 0; d < n; d++) {
                float c = max(D_PC(dofBase + d), 0.0f);
                driveK[d] = dt * c;
                tauLocal[d] -= c * qd[dofBase + d];
            }
            if (de > ds && steel_scalar_dofs(t)) {
                int cs = T_JQS(j);
                for (int k = ds; k < steel_scalar_end(ds, de); ++k)
                    tauLocal[k - dofBase] -= D_PK(k) * (S_Q(cs + k - ds) - dofParams[DOF_SPRING_REFERENCE * P.dofCount + k]);
            }
        }
#endif
        if (steel_scalar_dofs(t)) {
            int cs = T_JQS(j);
            for (int d = ds; d < steel_scalar_end(ds, de); ++d) {
                float ke = D_KE(d), kd = D_KD(d);
                float K = ke * dt * dt + kd * dt;
                float cap = D_EFF(d);
                if ((isfinite(cap) && cap >= 0) || K <= 0)
                    continue;
                float error = S_Q(cs + d - ds) - S_TP(d);
                if (t == JOINT_REVOLUTE && cap >= 0)
                    error -= 6.28318530718f * floor((error + 3.14159265359f) / 6.28318530718f);
                float effort = -(ke * (error + dt * qd[d]) + kd * (qd[d] - S_TV(d)));
                if (cap < 0 && isfinite(cap)) {
                    float lim = -cap;
                    if (P.scaleDrives != 0 && fabs(effort) > lim)
                        K *= lim / fabs(effort);
                    effort = clamp(effort, -lim, lim);
                }
                driveK[d - dofBase] += K;
                tauLocal[d - dofBase] += effort;
            }
        }
        device float* L = Lbuf + T_ALS(art);
        if (P.refreshMass == 2 && (T_ARF(art) & 32) != 0) {
            for (int d = 0; d < n; ++d) {
                L[d * n + d] = D_ARM(dofBase + d) + driveK[d];
                vHat[dofBase + d] = tauLocal[d];
            }
            return;
        }
        float H[36];
        for (int i = 0; i < n * n; ++i) H[i] = 0.0f;
        steel_assemble_joint_mass(P, topo, jointS, bodyIsBuf, j, dofBase, n, H);
        for (int d = 0; d < n; d++) H[d * n + d] += D_ARM(dofBase + d) + driveK[d];
        float factorScale[6];
        for (int jc = 0; jc < n; jc++) factorScale[jc] = sqrt(max(H[jc * n + jc], 1.0e-30f));
        for (int r = 0; r < n; r++) {
            float invScaleR = 1.0f / factorScale[r];
            for (int c = 0; c < r; c++) H[r * n + c] *= invScaleR / factorScale[c];
            H[r * n + r] = 1.0f + P.massLoad;
        }
        constexpr float normalizedFloor = 1.0e-5f;
        for (int k = n - 1; k >= 0; k--) {
            float root = sqrt(max(H[k * n + k], normalizedFloor));
            H[k * n + k] = root;
            float invRoot = 1.0f / root;
            for (int i = 0; i < k; i++) H[k * n + i] *= invRoot;
            for (int i = 0; i < k; i++) {
                float lki = H[k * n + i];
                if (lki == 0) continue;
                for (int c = 0; c <= i; c++) H[i * n + c] -= lki * H[k * n + c];
            }
        }
        for (int r = 0; r < n; r++)
            for (int c = 0; c <= r; c++) {
                float v = H[r * n + c] * factorScale[c];
                H[r * n + c] = v;
                L[r * n + c] = v;
            }
        float x[6];
        for (int d = 0; d < n; d++) x[d] = tauLocal[d];
        for (int k = n - 1; k >= 0; k--) {
            x[k] /= H[k * n + k];
            for (int i = 0; i < k; i++) x[i] -= H[k * n + i] * x[k];
        }
        for (int k = 0; k < n; k++) {
            float s = x[k];
            for (int i = 0; i < k; i++) s -= H[k * n + i] * x[i];
            x[k] = s / H[k * n + k];
        }
        for (int d = 0; d < n; d++) {
            int g = dofBase + d;
            vHat[g] = qdWork[g] + x[d] * dt;
        }
        if (n == 6 && (T_ARF(art) & 1)) {
            const float3 inertia = bodyInertia[child].xyz;
            const int d = dofBase + 3;
            const float3 w(qdWork[d], qdWork[d + 1], qdWork[d + 2]);
            const float3 predicted(vHat[d], vHat[d + 1], vHat[d + 2]);
            if (bodyCom[child].w == 0 && any(inertia != inertia.xxx) && (any(w != 0) || any(predicted != 0))) {
                const float4 frame = qmul(qconj(jointXp[jStart].q), bodyQ[child].q);
                const float3x3 basis(qrot(frame, float3(1, 0, 0)), qrot(frame, float3(0, 1, 0)), qrot(frame, float3(0, 0, 1)));
                const float3x3 effective = transpose(basis) * steel_free_angular_mass(L) * basis;
                const float3x3 physical(float3(inertia.x, 0, 0), float3(0, inertia.y, 0), float3(0, 0, inertia.z));
                const float3 omega = transpose(basis) * w;
                const float3 kick = transpose(basis) * predicted + dt * (steel_gyro_inverse(effective) * cross(omega, inertia * omega));
                const float3 corrected = basis * steel_gyroscopic_velocity(physical, effective, kick, dt);
                for (int k = 0; k < 3; ++k) vHat[d + k] = corrected[k];
            }
        }
        return;
    }

    // Multi-link articulation (nJ <= 64, grouped mass factor): level-parallel in TG SRAM.
    threadgroup float bodyV[64][6];
    threadgroup float bodyAacc[64][6];
    threadgroup float bias[64][6];
    threadgroup CompositeInertia tgInertia[64];
    threadgroup float tauLocal[64];
    threadgroup float driveK[64];
    threadgroup float3 tgOrigin;

    for (int d = int(lane); d < n; d += 64) {
        int g = dofBase + d;
        qdWork[g] = S_QD(g);
    }
    const int myJ = jStart + int(lane);
    const int myDepth = myJ < jEnd ? jointDepth[myJ] : -1;
    const int lastLevel = jointDepth[P.jointCount + art];

    if (!P.posesPublished) {
        for (int level = 0; level <= lastLevel; ++level) {
            if (level == myDepth) {
                int parent = T_JP(myJ);
                int child = T_JC(myJ);
                XForm xwpj = jointXp[myJ];
                if (parent >= 0) xwpj = xmul(bodyQ[parent], xwpj);
                XForm pose = steel_joint_pose(P, topo, xwpj, jointXc, jointAxis, q, myJ);
                bodyQ[child] = pose;
                bodyComWorld[child] = float4(xpoint(pose, bodyCom[child].xyz), 0);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
    if (lane == 0u) {
        float3 o = bodyComWorld[T_JC(jStart)].xyz;
        tgOrigin = o;
        artOrigin[art] = float4(o, 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float3 origin = tgOrigin;

    // 1. Level-parallel forward RNEA: S, v, a, bias, self-inertia.
    for (int level = 0; level <= lastLevel; ++level) {
        if (level == myDepth) {
            const int parent = T_JP(myJ);
            const int child = T_JC(myJ);
            const int t = T_JT(myJ);
            const int ds = T_JQD(myJ);
            XForm xwpj = jointXp[myJ];
            if (parent >= 0) xwpj = xmul(bodyQ[parent], xwpj);
            float3 anchorLocal = xwpj.p.xyz - origin;
            float4 rot = xwpj.q;
            float vj[6] = {0, 0, 0, 0, 0, 0};
            if (t == JOINT_PRISMATIC) {
                float3 axis = qrot(rot, jointAxis[myJ].xyz);
                device float* S = jointS + ds * 6;
                S[0] = axis.x; S[1] = axis.y; S[2] = axis.z; S[3] = 0; S[4] = 0; S[5] = 0;
                for (int k = 0; k < 3; k++) vj[k] = axis[k] * qdWork[ds];
            } else if (t == JOINT_REVOLUTE) {
                float3 axis = qrot(rot, jointAxis[myJ].xyz);
                float3 lin = cross(axis, -anchorLocal);
                device float* S = jointS + ds * 6;
                S[0] = lin.x; S[1] = lin.y; S[2] = lin.z; S[3] = axis.x; S[4] = axis.y; S[5] = axis.z;
                for (int k = 0; k < 3; k++) { vj[k] = lin[k] * qdWork[ds]; vj[3 + k] = axis[k] * qdWork[ds]; }
            } else if (t == JOINT_BALL) {
                for (int a = 0; a < 3; a++) {
                    float3 axis = qrot(rot, float3(a == 0, a == 1, a == 2));
                    float3 lin = cross(axis, -anchorLocal);
                    device float* S = jointS + (ds + a) * 6;
                    S[0] = lin.x; S[1] = lin.y; S[2] = lin.z; S[3] = axis.x; S[4] = axis.y; S[5] = axis.z;
                    for (int k = 0; k < 3; k++) { vj[k] += lin[k] * qdWork[ds + a]; vj[3 + k] += axis[k] * qdWork[ds + a]; }
                }
            } else if (t == JOINT_FREE) {
                for (int a = 0; a < 3; a++) {
                    float3 axis = qrot(rot, float3(a == 0, a == 1, a == 2));
                    device float* SL = jointS + (ds + a) * 6;
                    SL[0] = axis.x; SL[1] = axis.y; SL[2] = axis.z; SL[3] = 0; SL[4] = 0; SL[5] = 0;
                    device float* SA = jointS + (ds + 3 + a) * 6;
                    SA[0] = 0; SA[1] = 0; SA[2] = 0; SA[3] = axis.x; SA[4] = axis.y; SA[5] = axis.z;
                }
                float3 vl0 = qrot(rot, float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]));
                float3 wl0 = qrot(rot, float3(qdWork[ds + 3], qdWork[ds + 4], qdWork[ds + 5]));
                vj[0] = vl0.x; vj[1] = vl0.y; vj[2] = vl0.z; vj[3] = wl0.x; vj[4] = wl0.y; vj[5] = wl0.z;
            }
            float vp[6] = {0, 0, 0, 0, 0, 0}, ap[6] = {0, 0, 0, 0, 0, 0};
            if (parent >= 0) {
                int lp = T_JA(myJ) - jStart;
                for (int k = 0; k < 6; k++) { vp[k] = bodyV[lp][k]; ap[k] = bodyAacc[lp][k]; }
            }
            float v[6];
            for (int k = 0; k < 6; k++) v[k] = vp[k] + vj[k];
            float3 vl = float3(v[0], v[1], v[2]), va = float3(v[3], v[4], v[5]);
            float3 jl = float3(vj[0], vj[1], vj[2]), ja = float3(vj[3], vj[4], vj[5]);
            float3 wp = float3(vp[3], vp[4], vp[5]), alphaP = float3(ap[3], ap[4], ap[5]);
            float3 linear, angular;
            if (t == JOINT_FREE) {
                if (parent < 0) {
                    linear = 0; angular = 0;
                } else {
                    float3 pc = bodyComWorld[parent].xyz - origin;
                    float3 cc = bodyComWorld[child].xyz - origin;
                    float3 parentVelocity = float3(vp[0], vp[1], vp[2]) + cross(wp, pc);
                    float3 parentSpatial = float3(ap[0], ap[1], ap[2]) - cross(alphaP, pc) - cross(wp, parentVelocity);
                    angular = alphaP + cross(va, ja);
                    linear = parentSpatial + cross(va, jl) + cross(vl, ja) + cross(angular, cc) + cross(va, vl + cross(va, cc));
                }
            } else {
                float3 r = steel_child_com_offset(myJ, P, topo, jointXp, jointXc, jointAxis, bodyCom, q, bodyQ, bodyComWorld);
                float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[myJ].p.xyz);
                float3 relative = t == JOINT_PRISMATIC ? jl : cross(ja, childArm);
                linear = float3(ap[0], ap[1], ap[2]) + cross(alphaP, r) + cross(wp, cross(wp, r)) + 2 * cross(wp, relative)
                         + cross(ja, cross(ja, childArm));
                angular = alphaP + cross(wp, ja);
            }
            float3 comLocal = bodyComWorld[child].xyz - origin;
            float4 rotation = bodyQ[child].q;
            float3 principal = bodyInertia[child].xyz;
            float m = bodyMass[child];
            float3 vCom = vl + cross(va, comLocal);
            bodySpeed[child] = length(vCom) + length(va) * bodyRadius[child];
#if STEEL_PREDICT_CONTACTS
            device packed_float3* motion = (device packed_float3*)(bodySpeed + P.bodyCount);
            motion[2 * child] = packed_float3(vCom);
            motion[2 * child + 1] = packed_float3(va);
#endif
            float3 momentum = qrot(rotation, principal * qrot(qconj(rotation), va));
            float3 torque = qrot(rotation, principal * qrot(qconj(rotation), angular)) + cross(va, momentum) + angularRate * momentum;
            float drag = m * max(P.linearDamping, 0.0f);
#if STEEL_HAS_SCALED_GRAVITY
            float3 force = m * (linear - gravity * bodyInertia[child].w) + drag * vCom;
#else
            float3 force = m * (linear - gravity) + drag * vCom;
#endif
            if (P.hasBodyWrenches) {
                const device packed_float3* wrench = (const device packed_float3*)(ctrlIn + 3 * P.dofCount + 6 * child);
                force -= float3(wrench[0]);
                torque -= float3(wrench[1]);
            }
            float3x3 R = float3x3(qrot(rotation, float3(1, 0, 0)), qrot(rotation, float3(0, 1, 0)), qrot(rotation, float3(0, 0, 1)));
            tgInertia[lane].centerMass = float4(comLocal, m * linearScale);
            tgInertia[lane].rotational = float3x3(R[0] * (principal.x * angularScale), R[1] * (principal.y * angularScale),
                                                  R[2] * (principal.z * angularScale)) * transpose(R);
            for (int k = 0; k < 3; k++) {
                bias[lane][k] = force[k];
                bias[lane][3 + k] = torque[k];
                bodyV[lane][k] = v[k];
                bodyV[lane][3 + k] = v[3 + k];
                bodyAacc[lane][k] = linear[k];
                bodyAacc[lane][3 + k] = angular[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Level-parallel backward RNEA + CRBA composite inertia (reusing dead bodyV as shifted child wrench).
    const device int* childStart = childCSR;
    const device int* childList = childCSR + (P.jointCount + 1);
    for (int level = lastLevel; level >= 0; --level) {
        if (level == myDepth) {
            float3 force = float3(bias[lane][0], bias[lane][1], bias[lane][2]);
            float3 torque = float3(bias[lane][3], bias[lane][4], bias[lane][5]);
            CompositeInertia ci = tgInertia[lane];
            const int c0 = childStart[myJ], c1 = childStart[myJ + 1];
            for (int idx = c0; idx < c1; ++idx) {
                const int cli = childList[idx] - jStart;
                force += float3(bodyV[cli][0], bodyV[cli][1], bodyV[cli][2]);
                torque += float3(bodyV[cli][3], bodyV[cli][4], bodyV[cli][5]);
                ci = combineInertia(ci, tgInertia[cli]);
            }
            const int child = T_JC(myJ);
            tgInertia[lane] = ci;
            bodyIsBuf[child] = ci;
            const int ds = T_JQD(myJ), de = T_JQD(myJ + 1), type = T_JT(myJ);
            float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[myJ].p.xyz);
            float3 comLocal = bodyComWorld[child].xyz - origin;
            for (int d = ds; d < de; ++d) {
                const device float* S = jointS + d * 6;
                float3 ang = float3(S[3], S[4], S[5]);
                float3 lin = (type == JOINT_REVOLUTE || type == JOINT_BALL)
                    ? cross(ang, childArm)
                    : (type == JOINT_FREE ? float3(S[0], S[1], S[2]) + cross(ang, comLocal) : float3(S[0], S[1], S[2]));
                tauLocal[d - dofBase] = -(dot(lin, force) + dot(ang, torque)) + S_TAU(d);
            }
            if (T_JP(myJ) >= 0) {
                float3 shifted = torque + cross(steel_child_com_offset(myJ, P, topo, jointXp, jointXc, jointAxis, bodyCom, q, bodyQ, bodyComWorld), force);
                for (int k = 0; k < 3; ++k) {
                    bodyV[lane][k] = force[k];
                    bodyV[lane][3 + k] = shifted[k];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Passive material + implicit/explicit drives in parallel.
    for (int d = int(lane); d < n; d += 64) {
#if STEEL_HAS_PASSIVE_MATERIAL
        if (P.usesPassiveMaterial) {
            float c = max(D_PC(dofBase + d), 0.0f);
            driveK[d] = dt * c;
            tauLocal[d] -= c * qd[dofBase + d];
        } else
#endif
        {
            driveK[d] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (myJ < jEnd) {
        const int t = T_JT(myJ);
        const int ds = T_JQD(myJ), de = T_JQD(myJ + 1), cs = T_JQS(myJ);
        if (steel_scalar_dofs(t)) {
#if STEEL_HAS_PASSIVE_MATERIAL
            if (P.usesPassiveMaterial && de > ds) {
                for (int k = ds; k < steel_scalar_end(ds, de); ++k)
                    tauLocal[k - dofBase] -= D_PK(k) * (S_Q(cs + k - ds) - dofParams[DOF_SPRING_REFERENCE * P.dofCount + k]);
            }
#endif
            for (int d = ds; d < steel_scalar_end(ds, de); ++d) {
                float ke = D_KE(d), kd = D_KD(d);
                float K = ke * dt * dt + kd * dt;
                float cap = D_EFF(d);
                if ((isfinite(cap) && cap >= 0) || K <= 0)
                    continue;
                float error = S_Q(cs + d - ds) - S_TP(d);
                if (t == JOINT_REVOLUTE && cap >= 0)
                    error -= 6.28318530718f * floor((error + 3.14159265359f) / 6.28318530718f);
                float effort = -(ke * (error + dt * qd[d]) + kd * (qd[d] - S_TV(d)));
                if (cap < 0 && isfinite(cap)) {
                    float lim = -cap;
                    if (P.scaleDrives != 0 && fabs(effort) > lim)
                        K *= lim / fabs(effort);
                    effort = clamp(effort, -lim, lim);
                }
                driveK[d - dofBase] += K;
                tauLocal[d - dofBase] += effort;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* L = Lbuf + T_ALS(art);
    for (int d = int(lane); d < n; d += 64) {
        L[d * n + d] = D_ARM(dofBase + d) + driveK[d];
        vHat[dofBase + d] = tauLocal[d];
    }
}
#endif

#if STEEL_DYNAMICS_DOFS > 64 || STEEL_SMALL_GROUP_MASS
// One threadgroup factors one articulation. Small matrices are assembled here
// in shared memory. Long chains enter with their lower triangle in device memory.
// Each element still sees the descending pivots in the fused solver's order.
kernel void steel_group_mass_factor(constant Params& P [[buffer(0)]],
                                  const device int* topo [[buffer(1)]],
#if STEEL_HAS_KINEMATIC_BODIES
                                  const device float4* bodyCom [[buffer(8)]],
#endif
#if STEEL_SMALL_GROUP_MASS
                                  const device float* jointS [[buffer(15)]],
                                  const device CompositeInertia* bodyIsBuf [[buffer(16)]],
#endif
                                  const device float* qdWork [[buffer(17)]],
                                  device float* vHat [[buffer(18)]],
                                  device float* factors [[buffer(19)]],
                                  const device uint* groupedArticulations [[buffer(24)]],
#if STEEL_DEVICE_DYNAMICS_SCRATCH
                                  device float* scratch [[buffer(28)]],
#endif
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]],
                                  uint threads [[threads_per_threadgroup]]) {
    const uint rawArt = groupedArticulations[group];
    if ((rawArt & 0x80000000u) != 0u) return;
    const uint art = rawArt & 0x7fffffffu;
    const int n = T_ADC(art), base = T_ADS(art);
    device float* L = factors + T_ALS(art);
#if STEEL_SMALL_GROUP_MASS
    threadgroup float H[MAX_DOFS * MAX_DOFS];
    for (int i = int(lane); i < n * n; i += int(threads))
        H[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = T_AJS(art) + int(lane); j < T_AJS(art + 1); j += int(threads))
        steel_assemble_joint_mass(P, topo, jointS, bodyIsBuf, j, base, n, H);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = int(lane); d < n; d += int(threads))
        H[d * n + d] += L[d * n + d];
#if STEEL_HAS_CABLES
    for (int j = T_AJS(art) + int(lane); j < T_AJS(art + 1); j += int(threads)) {
        if (T_JT(j) != JOINT_CABLE) continue;
        int ld = T_JQD(j) - base, dc = T_JQD(j + 1) - T_JQD(j);
        for (int r = 0; r < dc; ++r)
            for (int c = 0; c < r; ++c)
                H[(ld + r) * n + (ld + c)] += L[(ld + r) * n + (ld + c)];
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr mem_flags matrix_memory = mem_flags::mem_threadgroup;
#else
    device float* H = L;
    constexpr mem_flags matrix_memory = mem_flags::mem_device;
#endif
#if STEEL_DEVICE_DYNAMICS_SCRATCH
    device float* scale = scratch + 24u * P.jointCount + base;
    device float* pivot = scale + P.dofCount;
    constexpr mem_flags factor_memory = mem_flags::mem_device;
#else
    threadgroup float scale[MAX_DOFS], pivot[MAX_DOFS];
    constexpr mem_flags factor_memory = mem_flags::mem_threadgroup;
#endif
    for (int d = int(lane); d < n; d += int(threads))
        scale[d] = sqrt(max(H[d * n + d], 1.0e-30f));
    threadgroup_barrier(factor_memory);
    for (int r = 0; r < n; ++r) {
        const float inverseScale = 1.0f / scale[r];
        for (int c = int(lane); c < r; c += int(threads))
            H[r * n + c] *= inverseScale / scale[c];
        if (lane == 0)
            H[r * n + r] = 1.0f + P.massLoad;
    }
    threadgroup_barrier(matrix_memory);
    constexpr float normalizedFloor = 1.0e-5f;
    for (int k = n - 1; k >= 0; --k) {
        const float root = sqrt(max(H[k * n + k], normalizedFloor));
        const float inverseRoot = 1.0f / root;
        for (int c = int(lane); c < k; c += int(threads)) {
            const float value = H[k * n + c] * inverseRoot;
            H[k * n + c] = value;
            pivot[c] = value;
        }
        threadgroup_barrier(matrix_memory | factor_memory);
        if (lane == 0)
            H[k * n + k] = root;
        for (int r = 0; r < k; ++r) {
            const float entry = pivot[r];
            if (entry == 0)
                continue;
            for (int c = int(lane); c <= r; c += int(threads))
                H[r * n + c] -= entry * pivot[c];
        }
        threadgroup_barrier(matrix_memory | factor_memory);
    }
#if STEEL_SMALL_GROUP_MASS
    // Solve against the factor while it is still in threadgroup memory.
    for (int index = int(lane); index < n * n; index += int(threads)) {
        int row = index / n, col = index % n;
        if (col <= row) {
            H[index] *= scale[col];
            L[index] = H[index];
        }
    }
    for (int d = int(lane); d < n; d += int(threads))
        pivot[d] = vHat[base + d];
    threadgroup_barrier(matrix_memory | factor_memory);
    for (int k = n - 1; k >= 0; --k) {
        if (lane == 0) pivot[k] /= H[k * n + k];
        threadgroup_barrier(factor_memory);
        for (int j = int(lane); j < k; j += int(threads))
            pivot[j] -= H[k * n + j] * pivot[k];
        threadgroup_barrier(factor_memory);
    }
    for (int k = 0; k < n; ++k) {
        if (lane == 0) pivot[k] /= H[k * n + k];
        threadgroup_barrier(factor_memory);
        for (int j = k + 1 + int(lane); j < n; j += int(threads))
            pivot[j] -= H[j * n + k] * pivot[k];
        threadgroup_barrier(factor_memory);
    }
    for (int d = int(lane); d < n; d += int(threads))
        vHat[base + d] = qdWork[base + d] + pivot[d] * P.dt;
#else
    for (int r = 0; r < n; ++r)
        for (int c = int(lane); c <= r; c += int(threads))
            L[r * n + c] = H[r * n + c] * scale[c];
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0) {
#if STEEL_DEVICE_DYNAMICS_SCRATCH
        device float* x = vHat + base;
#else
        float x[MAX_DOFS];
        for (int d = 0; d < n; ++d)
            x[d] = vHat[base + d];
#endif
        for (int k = n - 1; k >= 0; --k) {
            x[k] /= L[k * n + k];
            for (int i = 0; i < k; ++i)
                x[i] -= L[k * n + i] * x[k];
        }
        for (int k = 0; k < n; ++k) {
            float value = x[k];
            for (int i = 0; i < k; ++i)
                value -= L[k * n + i] * x[i];
            x[k] = value / L[k * n + k];
        }
        for (int d = 0; d < n; ++d)
            vHat[base + d] = qdWork[base + d] + x[d] * P.dt;
    }
#endif
#if STEEL_HAS_KINEMATIC_BODIES
    if (P.hasPrescribedMotion) {
        threadgroup_barrier(mem_flags::mem_device);
        for (int j = T_AJS(art) + int(lane); j < T_AJS(art + 1); j += int(threads))
            if (bodyCom[T_JC(j)].w != 0)
                for (int d = T_JQD(j); d < T_JQD(j + 1); ++d) vHat[d] = qdWork[d];
    }
#endif
}
#endif

#if STEEL_SPARSE_GROUP_MASS
#if STEEL_SPARSE_MULTI
struct SparseMassDispatchParams {
    uint groupCount;
    uint planOffset;
    uint dofCount;
    uint nonzeroCount;
    uint levelCount;
    uint orderOffset;
};
#endif

// One 32-lane SIMD group per articulation (up to STEEL_SPARSE_WARPS per
// threadgroup): sparse CRBA assembly, diagonal equilibration, left-looking
// level-parallel fill-free reverse Cholesky (H = L^T L), and level-parallel
// triangular solve in threadgroup memory. Works at any batch size.
kernel void steel_sparse_mass_factor(constant Params& P [[buffer(0)]],
                                     const device int* topo [[buffer(1)]],
#if STEEL_HAS_KINEMATIC_BODIES
                                     const device float4* bodyCom [[buffer(8)]],
#endif
                                     const device float* jointS [[buffer(15)]],
                                     const device CompositeInertia* bodyIsBuf [[buffer(16)]],
                                     const device float* qdWork [[buffer(17)]],
                                     device float* vHat [[buffer(18)]],
                                     device float* factors [[buffer(19)]],
                                     const device uint* groupedArticulations [[buffer(24)]],
                                     const device int* plan [[buffer(29)]],
#if STEEL_SPARSE_MULTI
                                     constant SparseMassDispatchParams& dispatchParams [[buffer(30)]],
#else
                                     constant uint& groupCount [[buffer(30)]],
#endif
                                     uint groupIdx [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint threads [[threads_per_threadgroup]]) {
#if STEEL_SPARSE_MULTI
    const uint groupCount = dispatchParams.groupCount;
    const int n = int(dispatchParams.dofCount);
    const int nnz = int(dispatchParams.nonzeroCount);
    const int levelCount = int(dispatchParams.levelCount);
    constexpr int maxN = STEEL_SPARSE_DOFS;
    constexpr int maxNnz = STEEL_SPARSE_NNZ;
    constexpr int warps = STEEL_SPARSE_WARPS;
#else
    constexpr int n = STEEL_SPARSE_DOFS;
    constexpr int nnz = STEEL_SPARSE_NNZ;
    constexpr int levelCount = STEEL_SPARSE_LEVELS;
    constexpr int warps = STEEL_SPARSE_WARPS;
    constexpr int maxN = n;
    constexpr int maxNnz = nnz;
#endif

    const uint globalGroup = (groupIdx * threads + tid) >> 5;
    if (globalGroup >= groupCount)
        return;
    const uint warp = tid >> 5;
    const uint lane = tid & 31;

    threadgroup float factorsMem[warps * maxNnz];
    threadgroup float forcesMem[warps * maxN * 6];
    threadgroup float motionsMem[warps * maxN * 6];
    threadgroup float scalesMem[warps * maxN];
    threadgroup float rhsMem[warps * maxN];

    threadgroup float* factor = factorsMem + warp * maxNnz;
    threadgroup float* forces = forcesMem + warp * (maxN * 6);
    threadgroup float* motions = motionsMem + warp * (maxN * 6);
    threadgroup float* scales = scalesMem + warp * maxN;
    threadgroup float* rhs = rhsMem + warp * maxN;

#if STEEL_SPARSE_MULTI
    plan += dispatchParams.planOffset;
    groupedArticulations += dispatchParams.orderOffset;
#endif

    // Unpack compile-time offsets inside the read-only sparsity plan.
    const device int* dofJoint = plan;
    const device int* rowStart = dofJoint + n;
    const device int* entryRow = rowStart + (n + 1);
    const device int* entryCol = entryRow + nnz;
    const device int* colStart = entryCol + nnz;
    const device int* colEntries = colStart + (n + 1);
    const device int* levelColStart = colEntries + nnz;
    const device int* levelCols = levelColStart + (levelCount + 1);
    const device int* levelEntryStart = levelCols + n;
    const device int* levelEntries = levelEntryStart + (levelCount + 1);

    const uint rawArt = groupedArticulations[globalGroup];
    if ((rawArt & 0x80000000u) != 0u) return;
    const uint art = rawArt & 0x7fffffffu;
    const int base = T_ADS(art);
    const int jStart = T_AJS(art);
    device float* L = factors + T_ALS(art);

    // 1. Cache motion subspaces S[d] and precompute I_c * S[d] in shared memory.
    for (int d = int(lane); d < n; d += 32) {
        const int childBody = T_JC(jStart + dofJoint[d]);
        const CompositeInertia inertia = bodyIsBuf[childBody];
        const device float* Si = jointS + (base + d) * 6;
        const float3 lin = float3(Si[0], Si[1], Si[2]);
        const float3 ang = float3(Si[3], Si[4], Si[5]);
        const float3 linear = lin + cross(ang, inertia.centerMass.xyz);
        const float3 f = inertia.centerMass.w * linear;
        const float3 t = inertia.rotational * ang + cross(inertia.centerMass.xyz, f);
        motions[d * 6 + 0] = lin.x;
        motions[d * 6 + 1] = lin.y;
        motions[d * 6 + 2] = lin.z;
        motions[d * 6 + 3] = ang.x;
        motions[d * 6 + 4] = ang.y;
        motions[d * 6 + 5] = ang.z;
        forces[d * 6 + 0] = f.x;
        forces[d * 6 + 1] = f.y;
        forces[d * 6 + 2] = f.z;
        forces[d * 6 + 3] = t.x;
        forces[d * 6 + 4] = t.y;
        forces[d * 6 + 5] = t.z;
        rhs[d] = vHat[base + d];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Assemble only the nnz lower-triangle ancestor entries of H.
    for (int e = int(lane); e < nnz; e += 32) {
        const int r = entryRow[e];
        const int c = entryCol[e];
        float s = motions[c * 6 + 0] * forces[r * 6 + 0]
                + motions[c * 6 + 1] * forces[r * 6 + 1]
                + motions[c * 6 + 2] * forces[r * 6 + 2]
                + motions[c * 6 + 3] * forces[r * 6 + 3]
                + motions[c * 6 + 4] * forces[r * 6 + 4]
                + motions[c * 6 + 5] * forces[r * 6 + 5];
        if (r == c
#if STEEL_HAS_CABLES
            || (dofJoint[r] == dofJoint[c] && T_JT(jStart + dofJoint[r]) == JOINT_CABLE)
#endif
        )
            s += L[r * n + c];
        factor[e] = s;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Diagonal equilibration.
    for (int d = int(lane); d < n; d += 32) {
        const int diag = rowStart[d + 1] - 1;
        scales[d] = sqrt(max(factor[diag], 1.0e-30f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(lane); e < nnz; e += 32) {
        const int r = entryRow[e];
        const int c = entryCol[e];
        if (r == c) {
            factor[e] = 1.0f + P.massLoad;
        } else {
            factor[e] *= (1.0f / scales[r]) / scales[c];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Left-looking, level-parallel fill-free reverse Cholesky (H = L^T L).
    constexpr float normalizedFloor = 1.0e-5f;
    for (int lv = 0; lv < levelCount; ++lv) {
        const int cb = levelColStart[lv], ce = levelColStart[lv + 1];
        for (int p = cb + int(lane); p < ce; p += 32) {
            const int k = levelCols[p];
            const int cs = colStart[k], cend = colStart[k + 1];
            const int diag = colEntries[cs];
            float val = factor[diag];
            for (int q = cs + 1; q < cend; ++q) {
                const float ldk = factor[colEntries[q]];
                val -= ldk * ldk;
            }
            factor[diag] = sqrt(max(val, normalizedFloor));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int eb = levelEntryStart[lv], ee = levelEntryStart[lv + 1];
        for (int p = eb + int(lane); p < ee; p += 32) {
            const int target = levelEntries[p];
            const int k = entryRow[target];
            const int cs = colStart[k], cend = colStart[k + 1];
            const int diag = colEntries[cs];
            const int delta = diag - target;
            float val = factor[target];
            for (int q = cs + 1; q < cend; ++q) {
                const int e_dk = colEntries[q];
                val -= factor[e_dk] * factor[e_dk - delta];
            }
            factor[target] = val / factor[diag];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Rescale factor and write only the nnz ancestor entries to device L.
    for (int e = int(lane); e < nnz; e += 32) {
        const int r = entryRow[e];
        const int c = entryCol[e];
        const float v = factor[e] * scales[c];
        factor[e] = v;
        L[r * n + c] = v;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Level-parallel triangular solve x = L^-1 L^-T tau in shared memory.
    for (int lv = 0; lv < levelCount; ++lv) {
        const int cb = levelColStart[lv], ce = levelColStart[lv + 1];
        for (int p = cb + int(lane); p < ce; p += 32) {
            const int k = levelCols[p];
            const int cs = colStart[k], cend = colStart[k + 1];
            const int diag = colEntries[cs];
            float val = rhs[k];
            for (int q = cs + 1; q < cend; ++q) {
                const int e_dk = colEntries[q];
                val -= factor[e_dk] * rhs[entryRow[e_dk]];
            }
            rhs[k] = val / factor[diag];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int lv = levelCount - 1; lv >= 0; --lv) {
        const int cb = levelColStart[lv], ce = levelColStart[lv + 1];
        for (int p = cb + int(lane); p < ce; p += 32) {
            const int k = levelCols[p];
            const int rb = rowStart[k], re = rowStart[k + 1] - 1;
            float val = rhs[k];
            for (int e = rb; e < re; ++e) {
                val -= factor[e] * rhs[entryCol[e]];
            }
            rhs[k] = val / factor[re];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int d = int(lane); d < n; d += 32)
        vHat[base + d] = qdWork[base + d] + rhs[d] * P.dt;
#if STEEL_HAS_KINEMATIC_BODIES
    if (P.hasPrescribedMotion) {
        for (int j = jStart + int(lane); j < T_AJS(art + 1); j += 32) {
            if (bodyCom[T_JC(j)].w != 0)
                for (int d = T_JQD(j); d < T_JQD(j + 1); ++d) vHat[d] = qdWork[d];
        }
    }
#endif
}
#endif

// Fresh pose/velocity publication needs kinematics only, never an additional
// mass matrix, inverse dynamics evaluation or factorization. Output velocity is
// at the authored body origin, matching BodyPoseStream (not implicitly at COM).
kernel void steel_publish_motion(constant Params& P [[buffer(0)]],
                                 const device int* topo [[buffer(1)]],
                                 const device XForm* jointXp [[buffer(2)]],
                                 const device XForm* jointXc [[buffer(3)]],
                                 const device float4* jointAxis [[buffer(4)]],
                                 const device float4* bodyCom [[buffer(5)]],
                                 const device float* q [[buffer(6)]],
                                 const device float* qd [[buffer(7)]],
                                 device XForm* bodyQ [[buffer(8)]],
                                 device float4* bodyComWorld [[buffer(9)]],
                                 const device int* targets [[buffer(10)]],
                                 const device float4* worldOrigins [[buffer(11)]],
                                 device float4* positions [[buffer(12)]],
                                 device float4* rotations [[buffer(13)]],
                                 device float4* linear [[buffer(14)]],
                                 device float4* angular [[buffer(15)]],
#if STEEL_DEVICE_DYNAMICS_SCRATCH
                                 device float4* scratch [[buffer(16)]],
#endif
                                 constant uint& publishFlags [[buffer(17)]],
                                 device float4* localPositions [[buffer(18)]],
                                 device float4* localRotations [[buffer(19)]],
#if (STEEL_SMALL_GROUP_MASS || STEEL_SPARSE_GROUP_MASS) && STEEL_DYNAMICS_JOINTS <= 64
                                 device const int* jointDepth [[buffer(20)]],
#endif
                                 const device uint* artAsleep [[buffer(21)]],
                                 const device float* controls [[buffer(22)]],
                                 const device uint* bodyActive [[buffer(23)]],
                                 const device int* artWorld [[buffer(24)]],
#if (STEEL_SMALL_GROUP_MASS || STEEL_SPARSE_GROUP_MASS) && STEEL_DYNAMICS_JOINTS <= 64
                                 uint art [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
#else
                                 uint art [[thread_position_in_grid]]) {
#endif
    if (art >= P.articulationCount)
        return;
    const int rootJ = T_AJS(art);
    if (rootJ < T_AJS(art + 1) && bodyActive[T_JC(rootJ)] == 0u)
        return;
    const bool publishLocal = (publishFlags & 1u) != 0u;
    const bool cullSleeping = (publishFlags & 2u) != 0u;
    bool frozenForBroadphase = false;
    if (cullSleeping && artAsleep[art] != 0u) {
        frozenForBroadphase = true;
        const int j0 = T_AJS(art), j1 = T_AJS(art + 1u);
        for (int jj = j0; frozenForBroadphase && jj < j1; ++jj) {
            const int d0 = T_JQD(jj), d1 = T_JQD(jj + 1);
            for (int d = d0; d < d1; ++d) {
                if (controls[2 * P.dofCount + d] != 0.0f) {
                    frozenForBroadphase = false;
                    break;
                }
            }
            if (frozenForBroadphase && P.hasBodyWrenches) {
                const device packed_float3* wrench =
                    (const device packed_float3*)(controls + 3 * P.dofCount + 6 * T_JC(jj));
                if (any(float3(wrench[0]) != 0.0f) || any(float3(wrench[1]) != 0.0f)) {
                    frozenForBroadphase = false;
                }
            }
        }
    }
    int start = T_AJS(art), end = T_AJS(art + 1);
#if (STEEL_SMALL_GROUP_MASS || STEEL_SPARSE_GROUP_MASS) && STEEL_DYNAMICS_JOINTS <= 64
    // Dependencies run from parent to child. Siblings can publish together.
    threadgroup XForm linkPose[64];
    threadgroup float3 linearAtOrigin[64], omega[64], rootOrigin;
    int j = start + int(lane);
    int depth = j < end ? jointDepth[j] : -1;
    int lastLevel = jointDepth[P.jointCount + art];
    for (int level = 0; level <= lastLevel; ++level) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (level != depth) continue;
#else
    float3 origin = 0;
#if STEEL_DEVICE_DYNAMICS_SCRATCH
    device float3* linearAtOrigin = reinterpret_cast<device float3*>(scratch) + start;
    device float3* omega = linearAtOrigin + P.jointCount;
#else
    float3 linearAtOrigin[STEEL_DYNAMICS_JOINTS], omega[STEEL_DYNAMICS_JOINTS];
#endif
    for (int j = start; j < end; ++j) {
#endif
        int parent = T_JP(j), child = T_JC(j), t = T_JT(j), ds = T_JQD(j);
        XForm frame = jointXp[j];
#if (STEEL_SMALL_GROUP_MASS || STEEL_SPARSE_GROUP_MASS) && STEEL_DYNAMICS_JOINTS <= 64
        if (parent >= 0)
            frame = xmul(linkPose[T_JA(j) - start], frame);
#else
        if (parent >= 0)
            frame = xmul(bodyQ[parent], frame);
#endif
        XForm pose = steel_joint_pose(P, topo, frame, jointXc, jointAxis, q, j);
        float3 com = xpoint(pose, bodyCom[child].xyz);
        bodyQ[child] = pose;
        bodyComWorld[child] = float4(com, 0);
#if (STEEL_SMALL_GROUP_MASS || STEEL_SPARSE_GROUP_MASS) && STEEL_DYNAMICS_JOINTS <= 64
        linkPose[lane] = pose;
        if (lane == 0) rootOrigin = com;
        float3 origin = lane == 0 ? com : rootOrigin;
#else
        if (j == start) origin = com;
#endif
        float3 v = 0, w = 0;
        if (t == JOINT_FREE) {
            v = qrot(frame.q, float3(S_QD(ds), S_QD(ds + 1), S_QD(ds + 2)));
            w = qrot(frame.q, float3(S_QD(ds + 3), S_QD(ds + 4), S_QD(ds + 5)));
        } else if (t == JOINT_PRISMATIC)
            v = qrot(frame.q, jointAxis[j].xyz) * S_QD(ds);
        else if (t == JOINT_REVOLUTE || t == JOINT_BALL) {
            w = t == JOINT_BALL ? qrot(frame.q, float3(S_QD(ds), S_QD(ds + 1), S_QD(ds + 2)))
                                : qrot(frame.q, jointAxis[j].xyz) * S_QD(ds);
            v = cross(w, origin - frame.p.xyz);
        }
#if STEEL_HAS_GENERAL_JOINTS
        else if (t == JOINT_D6) {
            float3 slide = 0, angularBias = 0;
            steel_general_motion(P, topo, jointAxis, q, qd, j, frame, origin, nullptr,
                v, w, slide, angularBias);
        }
#endif
        if (parent >= 0) {
            int ancestor = T_JA(j) - start;
            v += linearAtOrigin[ancestor];
            w += omega[ancestor];
        }
        linearAtOrigin[j - start] = v;
        omega[j - start] = w;
        if (publishLocal) {
            localPositions[child] = float4(pose.p.xyz, 0);
            localRotations[child] = pose.q;
        }
        int target = targets[child];
        if (target < 0)
            continue;
        uint world = uint(artWorld[art]);
        const float wPrev = positions[target].w;
        const float wOut = !cullSleeping ? wPrev : (wPrev == 0.0f ? 0.0f : (frozenForBroadphase ? -fabs(wPrev) : fabs(wPrev)));
        positions[target] = float4(pose.p.xyz + worldOrigins[world].xyz, wOut);
        rotations[target] = pose.q;
        linear[target] = float4(v + cross(w, pose.p.xyz - origin), 0);
        angular[target] = float4(w, 0);
    }
}

#if STEEL_HAS_KINEMATIC_ROTATION
struct PrescribedRotation {
    uint4 target;
    float4 origin;
    float4 rotation;
    float4 angularVelocity;
};

kernel void steel_publish_prescribed_motion(
    constant float& time [[buffer(0)]],
    const device PrescribedRotation* motion [[buffer(1)]],
    device float4* positions [[buffer(2)]],
    device float4* rotations [[buffer(3)]],
    device float4* linear [[buffer(4)]],
    device float4* angular [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    const PrescribedRotation spin = motion[index];
    const uint body = spin.target.x;
    const float3 omega = spin.angularVelocity.xyz;
    const float speed = length(omega);
    float4 rotation = spin.rotation;
    if (speed > 0.0f) {
        const float halfAngle = 0.5f * speed * time;
        const float4 delta = float4(omega * (sin(halfAngle) / speed), cos(halfAngle));
        rotation = normalize(qmul(delta, rotation));
    }
    positions[body] = float4(spin.origin.xyz, positions[body].w);
    rotations[body] = rotation;
    linear[body] = float4(0.0f);
    angular[body] = spin.angularVelocity;
}
#endif

// Body orientations in the authored link frames: the compiled (principal-axes) orientation turned
// back by each body's link frame, the inverse of its principal rotation. Without link frames the
// compiled orientation is copied as is.
kernel void steel_publish_link_rotations(
    const device float4* rotations [[buffer(0)]],
    const device float4* linkFrames [[buffer(1)]],
    device float4* linkRotations [[buffer(2)]],
    constant uint2& shape [[buffer(3)]],  // bodies, has link frames
    uint body [[thread_position_in_grid]]) {
    if (body >= shape.x) return;
    linkRotations[body] = shape.y != 0u ? qmul(rotations[body], linkFrames[body]) : rotations[body];
}


// The recorded mass pullback reads the same packed articulation topology.
#if !STEEL_RECORD_PULLBACK
#undef T_AJS
#undef T_ADS
#undef T_ADC
#undef T_ARF
#undef T_JT
#undef T_JP
#undef T_JC
#undef T_JA
#undef T_JQS
#undef T_JQD
#undef T_ALS
#endif
#undef D_ARM
#undef D_KE
#undef D_PK
#undef D_PC
#undef D_KD
#undef D_EFF
#undef S_Q
#undef S_QD
#undef S_TP
#undef S_TV
#undef S_TAU

// ════════════════════════════════════════════════════════════════════════
// K2 — contact staging: one thread per collision pair slot, fixed layout
// (deterministic: no atomics).
// ════════════════════════════════════════════════════════════════════════

struct StagedContact {
    float4 pointA; // world xyz; native box clipping feature in w
    float4 pointB; // world xyz, adhesive activation gap in w
    float4 normal;   // A→B, .w = active flag
    float4 material; // dynamic friction, restitution, static friction, adhesion force
};

struct SurfaceRotation {
    float4 origin;
    float4 angular;
};
inline float3 surface_velocity(SurfaceRotation motion, float3 point) {
    return cross(motion.angular.xyz, point - motion.origin.xyz);
}
inline float3 surface_advance(SurfaceRotation motion, float3 point, float dt) {
    float speed = length(motion.angular.xyz);
    if (speed == 0)
        return point;
    float3 axis = motion.angular.xyz / speed, r = point - motion.origin.xyz;
    float s = sin(speed * dt), c = cos(speed * dt);
    return motion.origin.xyz + c * r + s * cross(axis, r) + (1 - c) * axis * dot(axis, r);
}
#if STEEL_COMPOUND_PATCH
struct CompoundMember {
    uint owner, next, flags; // sorted per-world witness index and region membership
    int normalRow;           // emitted world-local normal row, or -1
    float4 location;         // selected anchor in world coordinates
};
constant constexpr uint patchWitness = 1u, patchEligible = 2u, patchAnchor = 4u,
                        patchCarryOnly = 8u, patchAngular = 16u;
#endif
struct StagedPair {
    StagedContact contacts[SLOTS_PER_PAIR];
#if STEEL_COMPOUND_PATCH
    // The key orders canonical bodies (static endpoints are keyed by authored shape).
    int4 patchKey;
    float4 patchMaterial;
    float patchOrientation, patchRadius;
    uint patchMask, patchFrozen;
    CompoundMember patch[SLOTS_PER_PAIR];
#endif
#if STEEL_SHAPE_ANGULAR
    float4 shapeAngular; // per endpoint (spin, roll), negative uses body or ground material
#endif
#if STEEL_HAS_KINEMATIC_ROTATION
    SurfaceRotation motionA, motionB;
#endif
};


using FrictionAnchorRecord = steel_patch::FrictionAnchorRecord;
using FrictionPatchPair = steel_patch::SteelFrictionPatch<XForm>;
static_assert(SLOTS_PER_PAIR == steel_patch::slots && WARM_ROWS_PER_PAIR == steel_patch::warmRows, "patch layout");

// One owner per world builds sleep islands from the current staged contacts.
inline uint steel_sleep_root(device uint4* state, uint art) {
    while (state[art].z != art) {
        state[art].z = state[state[art].z].z;
        art = state[art].z;
    }
    return art;
}

inline bool steel_sleep_observe_pair(const device StagedPair& pair, thread bool& supported) {
    bool active = false;
    for (uint slot = 0; slot < SLOTS_PER_PAIR; ++slot) {
        const device StagedContact& point = pair.contacts[slot];
        if (point.normal.w > 0.0f) {
            active = true;
            supported |= sleep_is_supported_contact(contact_gap(point.pointA.xyz, point.pointB.xyz, point.normal.xyz));
        }
    }
    return active;
}

struct ClosureGPU {
    int4 meta; // bodyA, bodyB, 0 pin / 1 weld / 2 hinge / 3 cable, identityBase
    float4 rA; // xyz anchor, w passive angular damping
    float4 rB;
    float4 restRotation; // qA^-1 qB for a weld, child-local hinge axis for a hinge, cable qRest for cable
    float4 fracture;     // threshold, include-linear, broken, armature
    // Velocity of B relative to A that the rest pose is moving at, in world
    // axes. An authored closure holds still and leaves these zero; a runtime
    // hold on a prescribed hand carries the hand's motion, so the rows track
    // it instead of chasing it through the Baumgarte recovery clamp.
    float4 targetLinear;
    float4 targetAngular;
    float4 hingeAxisA; // xyz parent-local hinge axis; w when explicitly disabled
#if STEEL_HAS_CABLE_CLOSURES
    float4 cableParentRot;
    float4 cableChildRot;
    float4 cableKeLin; // xyz = ke[0..2], w = dahlEpsMax
    float4 cableKdLin; // xyz = kd[0..2], w = dahlTau
    float4 cableKeAng; // xyz = ke[3..5], w = dahlInitialized
    float4 cableKdAng; // xyz = kd[3..5], w = 0
    float4 cableDahlStrain;
    float4 cableDahlStress;
#endif
};

struct ClosureRowInfo {
    int4 meta;     // x: world, y: firstRow (-1 if inactive), z: directFactored (0/1), w: sleepingSkip (0/1)
    float4 scale0; // row normalization scales 0..3 (inverse row norm when eigenbasis active, else 1)
    float4 scale1; // row normalization scales 4..5 in xy, pad in zw
#if STEEL_WARM_CLOSURES
    float3 basis[6]; // rows of E, including the final Jacobi refinement
#endif
};

#if STEEL_WARM_CLOSURES
inline float steel_closure_scale(const device ClosureRowInfo& info, int a) {
    return a < 4 ? info.scale0[a] : info.scale1[a - 4];
}
#endif

inline bool steel_sleep_endpoint_at_rest(
    int art,
    const device uint* asleep,
    const device uint2* nodes,
    const device int* dofStart,
    const device float* velocity
) {
    if (art < 0) return true;
    if (asleep[art] != 0u) return true;
    if ((nodes[art].y & 2u) == 0u) return false;
    for (int d = dofStart[art]; d < dofStart[art + 1]; ++d) {
        if (velocity[d] != 0.0f) return false;
    }
    return true;
}

inline void steel_sleep_apply_pair(
    int pair,
    const device int* bodyA,
    const device int* bodyB,
    const device StagedPair* staged,
    const device float* velocity,
    const device int* bodyArt,
    const device int* dofStart,
    const device uint2* nodes,
    device uint4* state
) {
    bool supported = false;
    if (!steel_sleep_observe_pair(staged[pair], supported))
        return;
    int a = bodyA[pair] >= 0 ? bodyArt[bodyA[pair]] : -1;
    int b = bodyB[pair] >= 0 ? bodyArt[bodyB[pair]] : -1;
    // A prescribed body supplies support independently to each contact island.
    // Its generalized velocity is prescribed, so any motion wakes the neighbor.
    const int endpoints[] = {a, b};
    for (uint side = 0; side < 2; ++side) {
        const int art = endpoints[side], other = endpoints[1 - side];
        if (art < 0 || (nodes[art].y & 2u) == 0) continue;
        if (other >= 0) {
            for (int d = dofStart[art]; d < dofStart[art + 1]; ++d) {
                if (velocity[d] != 0.0f) state[other].w |= sleep_vetoed;
            }
        }
        if (side == 0) a = -1; else b = -1;
    }
    const int supportedNode = sleep_supported_node(a, b, supported);
    if (supportedNode >= 0) state[supportedNode].w |= sleep_supported;
#if STEEL_HAS_KINEMATIC_ROTATION
    if (a >= 0 && any(staged[pair].motionB.angular.xyz != 0.0f)) state[a].w |= sleep_vetoed;
    if (b >= 0 && any(staged[pair].motionA.angular.xyz != 0.0f)) state[b].w |= sleep_vetoed;
#endif
    if (a >= 0 && b >= 0) {
        const uint ra = steel_sleep_root(state, uint(a)), rb = steel_sleep_root(state, uint(b));
        state[max(ra, rb)].z = min(ra, rb);
    }
}

inline void steel_sleep_apply_closures(
    constant Params& p,
    int firstClosure,
    int endClosure,
    const device ClosureGPU* closures,
    const device int* bodyArt,
    const device XForm* bodyQ,
    const device uint2* nodes,
    const device int* dofStart,
    const device float* velocity,
    constant float4& thresholds,
    device uint4* state
) {
    // Loop closures: world-anchored or fixed-boundary closures supply physical support,
    // moving closure targets veto sleep, and cross-articulation closures couple endpoints
    // into the same sleep island so they sleep and wake together.
    const float closurePosTol = max(1.0e-4f, thresholds.x * p.dt);
    const float closurePosTolSq = closurePosTol * closurePosTol;
    const float closureAngTol = max(1.0e-3f, thresholds.y * p.dt);
    const float closureAngTolSq = closureAngTol * closureAngTol;
    for (int c = firstClosure; c < endClosure; ++c) {
        if (closures[c].hingeAxisA.w != 0.0f) continue;
#if STEEL_HAS_BREAKABLE_CLOSURES
        if (closures[c].fracture.x >= 0.0f && closures[c].fracture.z != 0.0f) continue;
#endif
        const int bodyAIdx = closures[c].meta.x;
        const int bodyBIdx = closures[c].meta.y;
        int a = bodyAIdx >= 0 ? bodyArt[bodyAIdx] : -1;
        int b = bodyBIdx >= 0 ? bodyArt[bodyBIdx] : -1;
        bool veto = any(closures[c].targetLinear.xyz != 0.0f) || any(closures[c].targetAngular.xyz != 0.0f);
        if (!veto) {
            const float3 pA = bodyAIdx >= 0
                ? (bodyQ[bodyAIdx].p.xyz + qrot(bodyQ[bodyAIdx].q, closures[c].rA.xyz))
                : closures[c].rA.xyz;
            const float3 pB = bodyBIdx >= 0
                ? (bodyQ[bodyBIdx].p.xyz + qrot(bodyQ[bodyBIdx].q, closures[c].rB.xyz))
                : closures[c].rB.xyz;
            const float3 dP = pB - pA;
            if (dot(dP, dP) > closurePosTolSq) {
                veto = true;
            } else {
                const int rotKind = closures[c].meta.z;
                if (rotKind == 1) {
                    const float4 qA = bodyAIdx >= 0 ? bodyQ[bodyAIdx].q : float4(0.0f, 0.0f, 0.0f, 1.0f);
                    const float4 qB = bodyBIdx >= 0 ? bodyQ[bodyBIdx].q : float4(0.0f, 0.0f, 0.0f, 1.0f);
                    const float4 qErr = qmul(qB, qconj(qmul(qA, closures[c].restRotation)));
                    if (4.0f * dot(qErr.xyz, qErr.xyz) > closureAngTolSq) veto = true;
                } else if (rotKind == 2) {
                    const float4 qA = bodyAIdx >= 0 ? bodyQ[bodyAIdx].q : float4(0.0f, 0.0f, 0.0f, 1.0f);
                    const float4 qB = bodyBIdx >= 0 ? bodyQ[bodyBIdx].q : float4(0.0f, 0.0f, 0.0f, 1.0f);
                    const float3 axisA = qrot(qA, closures[c].hingeAxisA.xyz);
                    const float3 axisB = qrot(qB, closures[c].restRotation.xyz);
                    const float3 cAxis = cross(axisA, axisB);
                    if (dot(axisA, axisB) < 0.0f || dot(cAxis, cAxis) > closureAngTolSq) veto = true;
                }
            }
        }
        if (veto) {
            if (a >= 0) state[a].w |= sleep_vetoed;
            if (b >= 0) state[b].w |= sleep_vetoed;
        }
        if (a < 0 && b >= 0) {
            state[b].w |= sleep_supported;
        } else if (b < 0 && a >= 0) {
            state[a].w |= sleep_supported;
        } else if (a >= 0 && b >= 0) {
            const int endpoints[] = {a, b};
            for (uint side = 0; side < 2; ++side) {
                const int art = endpoints[side], other = endpoints[1 - side];
                if (art < 0 || (nodes[art].y & 2u) == 0) continue;
                if (other >= 0) {
                    for (int d = dofStart[art]; d < dofStart[art + 1]; ++d) {
                        if (velocity[d] != 0.0f) state[other].w |= sleep_vetoed;
                    }
                    state[other].w |= sleep_supported;
                }
                if (side == 0) a = -1; else b = -1;
            }
            if (a >= 0 && b >= 0 && a != b) {
                const uint ra = steel_sleep_root(state, uint(a)), rb = steel_sleep_root(state, uint(b));
                state[max(ra, rb)].z = min(ra, rb);
            }
        }
    }
}

inline uint steel_sleep_check_art_flags(
    constant Params& p,
    uint art,
    const device float* velocity,
    const device float* controls,
    const device int* dofStart,
    const device uint2* nodes,
    const device uint4* state,
    constant float4& thresholds,
    const device int* jointStart,
    const device int* child,
    const device int* ancestor,
    const device int* jointDofStart,
    const device float* motionAxis,
    const device float4* com,
    const device float4* origin,
    const device XForm* quietPose,
    const device float4* worldGravity,
    const device XForm* bodyQ,
    const device float4* bodyInertia,
    const device float* bodyMass,
    float motionThresholdSq
) {
    const float3 gravity = p.hasWorldGravity ? worldGravity[art].xyz : float3(p.gravityX, p.gravityY, p.gravityZ);
    const bool needsSupport = sleep_needs_support(gravity, thresholds.z != 0);
    bool quiet = nodes[art].x != 0 && state[art].y == 0;
    for (int d = dofStart[art]; quiet && d < dofStart[art + 1]; ++d)
        quiet = controls[2 * p.dofCount + d] == 0;
    // Observe each link at its center of mass using the motion subspaces
    // already computed by forward dynamics for this substep. Carry the spatial
    // twist (at origin[art]) incrementally down serial chains so long cables
    // check in O(N) instead of O(N^2) ancestor walks.
    const int jStart = jointStart[art], jEnd = jointStart[art + 1];
    float3 prevV = 0.0f, prevW = 0.0f;
    int prevJ = -1;
    for (int j = jStart; quiet && j < jEnd; ++j) {
        const int b = child[j];
        if (p.hasBodyWrenches) {
            const device packed_float3* wrench = (const device packed_float3*)(controls + 3 * p.dofCount + 6 * b);
            if (any(float3(wrench[0]) != 0) || any(float3(wrench[1]) != 0)) {
                quiet = false;
                break;
            }
        }
        float3 v, w;
        const int parentJ = ancestor[j];
        if (j == jStart || parentJ < jStart) {
            v = 0.0f;
            w = 0.0f;
        } else if (parentJ == prevJ) {
            v = prevV;
            w = prevW;
        } else {
            v = 0.0f;
            w = 0.0f;
            for (int parent = parentJ; parent >= jStart; parent = ancestor[parent]) {
                for (int d = jointDofStart[parent]; d < jointDofStart[parent + 1]; ++d) {
                    const device float* axis = motionAxis + 6 * d;
                    v += float3(axis[0], axis[1], axis[2]) * velocity[d];
                    w += float3(axis[3], axis[4], axis[5]) * velocity[d];
                }
            }
        }
        for (int d = jointDofStart[j]; d < jointDofStart[j + 1]; ++d) {
            const device float* axis = motionAxis + 6 * d;
            v += float3(axis[0], axis[1], axis[2]) * velocity[d];
            w += float3(axis[3], axis[4], axis[5]) * velocity[d];
        }
        prevV = v;
        prevW = w;
        prevJ = j;
        v += cross(w, com[b].xyz - origin[art].xyz);
        if (!isfinite(dot(v, v)) || !isfinite(dot(w, w))) {
            quiet = false;
        } else if (motionThresholdSq > 0.0f && bodyMass[b] > 0.0f) {
            const float invMass = 1.0f / bodyMass[b];
            const float3 inertiaDiag = bodyInertia[b].xyz;
            const XForm ref = quietPose[b];
            float dispSq;
            if (ref.p.w > 0.5f) {
                dispSq = sleep_material_displacement_sq_diag(
                    ref.p.xyz, ref.q, com[b].xyz, bodyQ[b].q, inertiaDiag, invMass);
            } else {
                const float3 localW = qrot(float4(-bodyQ[b].q.xyz, bodyQ[b].q.w), w);
                dispSq = sleep_first_order_displacement_sq_diag(v, localW, p.dt, inertiaDiag, invMass);
            }
            quiet = sleep_displacement_quiet(dispSq, motionThresholdSq);
        } else {
            quiet = sleep_motion_quiet(v, w, thresholds.x, thresholds.y);
        }
    }
    return sleep_node_flags((nodes[art].y & (thresholds.z != 0 ? 4u : 1u)) != 0, needsSupport, !quiet);
}

inline void steel_sleep_skip_pair(
    constant Params& p,
    int pair,
    const device int* bodyA,
    const device int* bodyB,
    const device int* bodyArt,
    const device uint* asleep,
    device StagedPair* staged,
    device FrictionPatchPair* patchHistory,
    const device int* pairIdentity
) {
    const int a = bodyA[pair] >= 0 ? bodyArt[bodyA[pair]] : -1;
    const int b = bodyB[pair] >= 0 ? bodyArt[bodyB[pair]] : -1;
    if ((a >= 0 || b >= 0) && (a < 0 || asleep[a] != 0) && (b < 0 || asleep[b] != 0)) {
        uint witnessMask = 0;
        for (uint slot = 0; slot < SLOTS_PER_PAIR; ++slot) {
            if (staged[pair].contacts[slot].normal.w != 0) witnessMask |= 1u << slot;
            staged[pair].contacts[slot].normal.w = 0.0f;
        }
        if (p.useFrictionPatches && witnessMask != 0) {
            device FrictionPatchPair& previous = patchHistory[steel_pair_slot(uint(pairIdentity[pair]), p.pairSlotStride, p.worldCount)];
            previous.extra.yz = as_type<float2>(uint2(witnessMask, p.stepIndex));
        }
    }
}

kernel void steel_update_sleep(
    constant Params& p [[buffer(0)]],
    const device int* pairStart [[buffer(1)]],
    const device int* bodyA [[buffer(2)]],
    const device int* bodyB [[buffer(3)]],
    device StagedPair* staged [[buffer(4)]],
    const device float* velocity [[buffer(5)]],
    const device float* controls [[buffer(6)]],
    const device int* bodyArt [[buffer(7)]],
    const device int* dofStart [[buffer(8)]],
    const device uint2* nodes [[buffer(9)]],
    device uint4* state [[buffer(10)]],
    device uint* asleep [[buffer(11)]],
    constant float4& thresholds [[buffer(12)]],
    constant float2& timing [[buffer(13)]],
    const device int* jointStart [[buffer(14)]],
    const device int* child [[buffer(15)]],
    const device int* ancestor [[buffer(16)]],
    const device int* jointDofStart [[buffer(17)]],
    const device float* motionAxis [[buffer(18)]],
    const device float4* com [[buffer(19)]],
    const device float4* origin [[buffer(20)]],
    device XForm* quietPose [[buffer(21)]],
    const device float4* worldGravity [[buffer(22)]],
    device FrictionPatchPair* patchHistory [[buffer(23)]],
    const device int* pairIdentity [[buffer(24)]],
    const device ClosureGPU* closures [[buffer(25)]],
    const device int* closureWorldStart [[buffer(26)]],
    device ClosureRowInfo* closureRowStart [[buffer(27)]],
    const device XForm* bodyQ [[buffer(28)]],
    const device float4* bodyInertia [[buffer(29)]],
    const device float* bodyMass [[buffer(30)]],
    uint world [[thread_position_in_grid]]) {
    if (steel_sparse_aborted(p) || (p.mappedTotalPairs > 0 && uint(pairStart[p.worldCount]) > p.mappedTotalPairs))
        return;
#if STEEL_HETEROGENEOUS_WORLDS
    const uint first = uint(closureWorldStart[p.worldCount + 1u + world]);
    const uint end = uint(closureWorldStart[p.worldCount + 2u + world]);
#else
    const uint perWorld = p.articulationCount / p.worldCount;
    const uint first = world * perWorld, end = first + perWorld;
#endif
    for (uint art = first; art < end; ++art) {
        const bool inactive = origin[art].w < -0.5f;
        const bool wasAsleep = !inactive && asleep[art] != 0;
        const uint previous = state[art].z;
        // Frozen contacts can disappear from detection. Keep the last sleeping
        // component connected and supported until something wakes it.
        const bool keepParent = wasAsleep && previous >= first && previous <= art;
        state[art].zw = uint2(keepParent ? previous : art, wasAsleep ? sleep_supported : sleep_previously_awake);
        if (inactive) {
            state[art].xy = uint2(0u);
            asleep[art] = 0u;
        }
    }
    if (timing.x == 0) {
        for (uint art = first; art < end; ++art) {
            state[art] = uint4(0);
            asleep[art] = 0u;
            for (int j = jointStart[art]; j < jointStart[art + 1]; ++j) {
                quietPose[child[j]].p = float4(0.0f);
                quietPose[child[j]].q = float4(0.0f, 0.0f, 0.0f, 1.0f);
            }
        }
        for (int c = closureWorldStart[world]; c < closureWorldStart[world + 1]; ++c) {
            closureRowStart[c].meta.w = 0;
        }
        return;
    }

    const int firstPair = pairStart[world], endPair = pairStart[world + 1];
    for (int pair = firstPair; pair < endPair; ++pair) {
        steel_sleep_apply_pair(pair, bodyA, bodyB, staged, velocity, bodyArt, dofStart, nodes, state);
    }
    const int firstClosure = closureWorldStart[world], endClosure = closureWorldStart[world + 1];
    steel_sleep_apply_closures(
        p, firstClosure, endClosure, closures, bodyArt, bodyQ, nodes, dofStart, velocity, thresholds, state);
    // Gather support and wake vetoes at the island roots before aging any member.
    const float motionThresholdSq = thresholds.w;
    for (uint art = first; art < end; ++art) {
        if (origin[art].w < -0.5f)
            continue;
        const uint artFlags = steel_sleep_check_art_flags(
            p, art, velocity, controls, dofStart, nodes, state, thresholds,
            jointStart, child, ancestor, jointDofStart, motionAxis, com, origin,
            quietPose, worldGravity, bodyQ, bodyInertia, bodyMass, motionThresholdSq);
        if (state[art].y > 0) --state[art].y;
        const uint flags = state[art].w | artFlags;
        state[steel_sleep_root(state, art)].w |= flags;
    }
    for (uint art = first; art < end; ++art) {
        if (origin[art].w < -0.5f) {
            state[art].x = 0u;
            continue;
        }
        const uint root = steel_sleep_root(state, art);
        const float age = sleep_initial_age(as_type<float>(state[art].x), asleep[art] != 0, state[root].w);
        const float next = sleep_advance_age(age, timing.x, timing.y, state[root].w);
        state[art].x = as_type<uint>(next);
        if (motionThresholdSq > 0.0f) {
            for (int j = jointStart[art]; j < jointStart[art + 1]; ++j) {
                const int b = child[j];
                if (next == 0.0f || quietPose[b].p.w < 0.5f) {
                    quietPose[b].p = float4(com[b].xyz, 1.0f);
                    quietPose[b].q = bodyQ[b].q;
                }
            }
        }
        if (next < timing.y)
            state[root].w |= sleep_pending;
    }
    for (uint art = first; art < end; ++art) {
        const uint root = steel_sleep_root(state, art);
        state[art].z = root;
        asleep[art] = (origin[art].w < -0.5f) ? 0u : (sleep_is_ready(state[root].w) ? 1u : 0u);
    }
    if (p.sleepSkipConstraints) {
        for (int pair = firstPair; pair < endPair; ++pair) {
            steel_sleep_skip_pair(p, pair, bodyA, bodyB, bodyArt, asleep, staged, patchHistory, pairIdentity);
        }
    }
    for (int c = firstClosure; c < endClosure; ++c) {
        const int a = closures[c].meta.x >= 0 ? bodyArt[closures[c].meta.x] : -1;
        const int b = closures[c].meta.y >= 0 ? bodyArt[closures[c].meta.y] : -1;
        const bool skip = p.sleepSkipConstraints != 0
            && (a >= 0 || b >= 0)
            && steel_sleep_endpoint_at_rest(a, asleep, nodes, dofStart, velocity)
            && steel_sleep_endpoint_at_rest(b, asleep, nodes, dofStart, velocity);
        closureRowStart[c].meta.w = skip ? 1 : 0;
    }
}

// Threadgroup-parallel per-world sleep update for large-pair / low-worldCount scenes
// (e.g. multi-cable piles with tens of thousands of broadphase pairs). Preserves the
// exact island root invariants (minimum articulation index per component) of steel_update_sleep.
kernel void steel_update_sleep_tg(
    constant Params& p [[buffer(0)]],
    const device int* pairStart [[buffer(1)]],
    const device int* bodyA [[buffer(2)]],
    const device int* bodyB [[buffer(3)]],
    device StagedPair* staged [[buffer(4)]],
    const device float* velocity [[buffer(5)]],
    const device float* controls [[buffer(6)]],
    const device int* bodyArt [[buffer(7)]],
    const device int* dofStart [[buffer(8)]],
    const device uint2* nodes [[buffer(9)]],
    device uint4* state [[buffer(10)]],
    device uint* asleep [[buffer(11)]],
    constant float4& thresholds [[buffer(12)]],
    constant float2& timing [[buffer(13)]],
    const device int* jointStart [[buffer(14)]],
    const device int* child [[buffer(15)]],
    const device int* ancestor [[buffer(16)]],
    const device int* jointDofStart [[buffer(17)]],
    const device float* motionAxis [[buffer(18)]],
    const device float4* com [[buffer(19)]],
    const device float4* origin [[buffer(20)]],
    device XForm* quietPose [[buffer(21)]],
    const device float4* worldGravity [[buffer(22)]],
    device FrictionPatchPair* patchHistory [[buffer(23)]],
    const device int* pairIdentity [[buffer(24)]],
    const device ClosureGPU* closures [[buffer(25)]],
    const device int* closureWorldStart [[buffer(26)]],
    device ClosureRowInfo* closureRowStart [[buffer(27)]],
    const device XForm* bodyQ [[buffer(28)]],
    const device float4* bodyInertia [[buffer(29)]],
    const device float* bodyMass [[buffer(30)]],
    uint world [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]) {
    if (steel_sparse_aborted(p) || (p.mappedTotalPairs > 0 && uint(pairStart[p.worldCount]) > p.mappedTotalPairs))
        return;
#if STEEL_HETEROGENEOUS_WORLDS
    const uint first = uint(closureWorldStart[p.worldCount + 1u + world]);
    const uint end = uint(closureWorldStart[p.worldCount + 2u + world]);
#else
    const uint perWorld = p.articulationCount / p.worldCount;
    const uint first = world * perWorld, end = first + perWorld;
#endif
    for (uint art = first + tid; art < end; art += tgSize) {
        const bool inactive = origin[art].w < -0.5f;
        const bool wasAsleep = !inactive && asleep[art] != 0;
        const uint previous = state[art].z;
        const bool keepParent = wasAsleep && previous >= first && previous <= art;
        state[art].zw = uint2(keepParent ? previous : art, wasAsleep ? sleep_supported : sleep_previously_awake);
        if (inactive) {
            state[art].xy = uint2(0u);
            asleep[art] = 0u;
        }
    }
    if (timing.x == 0) {
        for (uint art = first + tid; art < end; art += tgSize) {
            state[art] = uint4(0);
            asleep[art] = 0u;
            for (int j = jointStart[art]; j < jointStart[art + 1]; ++j) {
                quietPose[child[j]].p = float4(0.0f);
                quietPose[child[j]].q = float4(0.0f, 0.0f, 0.0f, 1.0f);
            }
        }
        for (int c = closureWorldStart[world] + int(tid); c < closureWorldStart[world + 1]; c += int(tgSize)) {
            closureRowStart[c].meta.w = 0;
        }
        return;
    }

    constexpr uint sleepActiveCap = 2048u;
    threadgroup int tgActivePairs[sleepActiveCap];
    threadgroup atomic_uint tgActiveCount;
    threadgroup atomic_uint tgOverflowMin;
    if (tid == 0) {
        atomic_store_explicit(&tgActiveCount, 0u, memory_order_relaxed);
        atomic_store_explicit(&tgOverflowMin, 0xffffffffu, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Parallel filter of staged pairs: skip inactive pairs in 4 float loads.
    const int firstPair = pairStart[world], endPair = pairStart[world + 1];
    for (int pair = firstPair + int(tid); pair < endPair; pair += int(tgSize)) {
        bool anyNonZero = false;
        for (uint slot = 0; slot < SLOTS_PER_PAIR; ++slot) {
            if (staged[pair].contacts[slot].normal.w != 0.0f) {
                anyNonZero = true;
                break;
            }
        }
        if (anyNonZero) {
            const uint idx = atomic_fetch_add_explicit(&tgActiveCount, 1u, memory_order_relaxed);
            if (idx < sleepActiveCap) {
                tgActivePairs[idx] = pair;
            } else {
                atomic_fetch_min_explicit(&tgOverflowMin, uint(pair), memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint activeCount = atomic_load_explicit(&tgActiveCount, memory_order_relaxed);
    const int firstClosure = closureWorldStart[world], endClosure = closureWorldStart[world + 1];

    // Union-find over compacted active pairs + closures (order-independent min-root).
    if (tid == 0) {
        const uint stored = min(activeCount, sleepActiveCap);
        for (uint k = 0; k < stored; ++k) {
            steel_sleep_apply_pair(tgActivePairs[k], bodyA, bodyB, staged, velocity, bodyArt, dofStart, nodes, state);
        }
        if (activeCount > sleepActiveCap) {
            const int overflowStart = max(firstPair, int(atomic_load_explicit(&tgOverflowMin, memory_order_relaxed)));
            for (int pair = overflowStart; pair < endPair; ++pair) {
                steel_sleep_apply_pair(pair, bodyA, bodyB, staged, velocity, bodyArt, dofStart, nodes, state);
            }
        }
        steel_sleep_apply_closures(
            p, firstClosure, endClosure, closures, bodyArt, bodyQ, nodes, dofStart, velocity, thresholds, state);
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Parallel per-articulation quietness check with O(N) chain twist accumulator.
    const float motionThresholdSq = thresholds.w;
    for (uint art = first + tid; art < end; art += tgSize) {
        if (origin[art].w < -0.5f)
            continue;
        const uint artFlags = steel_sleep_check_art_flags(
            p, art, velocity, controls, dofStart, nodes, state, thresholds,
            jointStart, child, ancestor, jointDofStart, motionAxis, com, origin,
            quietPose, worldGravity, bodyQ, bodyInertia, bodyMass, motionThresholdSq);
        if (state[art].y > 0) --state[art].y;
        state[art].w |= artFlags;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Fold island flags to canonical minimum roots and flatten parents.
    if (tid == 0) {
        for (uint art = first; art < end; ++art) {
            const uint root = steel_sleep_root(state, art);
            state[art].z = root;
            if (root != art) state[root].w |= state[art].w;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Parallel age advance & quietPose update (reads state[root].w read-only).
    for (uint art = first + tid; art < end; art += tgSize) {
        if (origin[art].w < -0.5f) {
            state[art].x = 0u;
            continue;
        }
        const uint root = state[art].z;
        const float age = sleep_initial_age(as_type<float>(state[art].x), asleep[art] != 0, state[root].w);
        const float next = sleep_advance_age(age, timing.x, timing.y, state[root].w);
        state[art].x = as_type<uint>(next);
        if (motionThresholdSq > 0.0f) {
            for (int j = jointStart[art]; j < jointStart[art + 1]; ++j) {
                const int b = child[j];
                if (next == 0.0f || quietPose[b].p.w < 0.5f) {
                    quietPose[b].p = float4(com[b].xyz, 1.0f);
                    quietPose[b].q = bodyQ[b].q;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0) {
        for (uint art = first; art < end; ++art) {
            if (origin[art].w >= -0.5f && as_type<float>(state[art].x) < timing.y)
                state[state[art].z].w |= sleep_pending;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint art = first + tid; art < end; art += tgSize) {
        asleep[art] = (origin[art].w < -0.5f) ? 0u : (sleep_is_ready(state[state[art].z].w) ? 1u : 0u);
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (p.sleepSkipConstraints) {
        if (activeCount <= sleepActiveCap) {
            for (uint k = tid; k < activeCount; k += tgSize) {
                steel_sleep_skip_pair(p, tgActivePairs[k], bodyA, bodyB, bodyArt, asleep, staged, patchHistory, pairIdentity);
            }
        } else {
            for (int pair = firstPair + int(tid); pair < endPair; pair += int(tgSize)) {
                steel_sleep_skip_pair(p, pair, bodyA, bodyB, bodyArt, asleep, staged, patchHistory, pairIdentity);
            }
        }
    }
    for (int c = firstClosure + int(tid); c < endClosure; c += int(tgSize)) {
        const int a = closures[c].meta.x >= 0 ? bodyArt[closures[c].meta.x] : -1;
        const int b = closures[c].meta.y >= 0 ? bodyArt[closures[c].meta.y] : -1;
        const bool skip = p.sleepSkipConstraints != 0
            && (a >= 0 || b >= 0)
            && steel_sleep_endpoint_at_rest(a, asleep, nodes, dofStart, velocity)
            && steel_sleep_endpoint_at_rest(b, asleep, nodes, dofStart, velocity);
        closureRowStart[c].meta.w = skip ? 1 : 0;
    }
}

// Feature identity is independent of geometric reduction. Claim surviving
// features before placing new ones, exactly as SteelContactFeatureSlots does.
inline void steel_box_slots(int count,
                            const thread uint* features,
                            const thread uint* previous,
                            thread int* slots,
                            device float* warm,
                            uint pair) {
    uint occupied = 0;
    for (int k = 0; k < 8; ++k)
        if (previous[k] != 0) occupied |= 1u << k;
    const auto changes = assign_feature_slots(features, previous, slots, uint(count), occupied);
    for (uint bits = changes.added; bits; bits &= bits - 1u) {
        const uint k = ctz(bits);
        for (int r = 0; r < 3; ++r)
            warm[pair * WARM_ROWS_PER_PAIR + k * 3 + r] = 0;
    }
    if (changes.evicted)
        for (int r = 0; r < 6; ++r)
            warm[pair * WARM_ROWS_PER_PAIR + POINT_WARM_ROWS_PER_PAIR + r] = 0;
}

// Exact 64-byte mirror of SteelCore.RigidContactRecord: four packed vectors,
// avoiding the language-specific padding of adjacent float3/scalar fields.
struct RigidContactRecordGPU {
    int4 metadata;          // shapeA, shapeB, world, feature
    float4 pointAThickness; // body-local (world for static), thickness
    float4 pointBThickness;
    float4 normalFriction; // world A→B, combined friction
};

/// Reconstruct solver-local staged contacts from an externally generated
/// body-local stream after this substep's forward kinematics.
kernel void steel_external_contacts(constant Params& P [[buffer(0)]],
                                    const device RigidContactRecordGPU* records [[buffer(1)]],
                                    const device float2* materials [[buffer(2)]],
                                    const device int* pairContactCount [[buffer(3)]],
                                    const device int* pairBodyA [[buffer(4)]],
                                    const device int* pairBodyB [[buffer(5)]],
                                    const device XForm* bodyQ [[buffer(6)]],
                                    device StagedPair* staged [[buffer(7)]],
                                    const device int* sourcePairOfPair [[buffer(8)]],
                                    device atomic_uint* invalidContactCount [[buffer(9)]],
                                    const device int* pairWorld [[buffer(10)]],
#if STEEL_HAS_KINEMATIC_ROTATION
                                    const device SurfaceRotation* shapeMotion [[buffer(11)]],
                                    constant uint& motionShapeCount [[buffer(12)]],
#endif
#if STEEL_ADHESION
                                    const device float2* shapeAdhesion [[buffer(13)]],
                                    constant uint2& adhesionLayout [[buffer(14)]],
#endif
#if STEEL_OBSERVE
                                    device int* observationMeta [[buffer(15)]],
#endif
#if STEEL_SHAPE_ANGULAR
                                    const device float2* shapeAngular [[buffer(16)]],
                                    constant uint2& angularLayout [[buffer(17)]],
#endif
                                    // The gap gate at staging. Reused contacts stage ungated and are gated
                                    // every substep after their witnesses move (steel_contacts_gate, refresh),
                                    // as Newton gates each step's rows against the current poses.
                                    constant float& stagingGapGate [[buffer(22)]],
                                    const device uint* bodyActive [[buffer(23)]],
                                    uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount || (P.mappedTotalPairs > 0 && pair >= P.mappedTotalPairs))
        return;
    int sourcePair = sourcePairOfPair[pair];
    device StagedContact* out = staged[pair].contacts;
#if STEEL_HAS_KINEMATIC_ROTATION
    staged[pair].motionA = SurfaceRotation{float4(0), float4(0)};
    staged[pair].motionB = SurfaceRotation{float4(0), float4(0)};
#endif
    for (int k = 0; k < SLOTS_PER_PAIR; k++)
        out[k].normal.w = 0;
    if (sourcePair < 0)
        return; // inactive slot in a device-owned world range
    int bodyA = pairBodyA[pair];
    int bodyB = pairBodyB[pair];
    if ((bodyA >= 0 && bodyActive[bodyA] == 0u) || (bodyB >= 0 && bodyActive[bodyB] == 0u))
        return;
    int count = min(pairContactCount[sourcePair], SLOTS_PER_PAIR);
#if STEEL_SHAPE_ANGULAR
    // A producer manifold is keyed by its two shape IDs.
    shapeAngular += uint(pairWorld[pair]) * angularLayout.y;
    const uint shapeCount = angularLayout.x;
    const int2 shapes = count > 0 ? records[sourcePair * SLOTS_PER_PAIR].metadata.xy : int2(-1);
    staged[pair].shapeAngular = float4(uint(shapes.x) < shapeCount ? shapeAngular[shapes.x] : float2(-1),
                                         uint(shapes.y) < shapeCount ? shapeAngular[shapes.y] : float2(-1));
#endif
#if STEEL_ADHESION
    shapeAdhesion += uint(pairWorld[pair]) * adhesionLayout.y;
    const uint adhesionShapeCount = adhesionLayout.x;
#endif
    for (int k = 0; k < count; k++) {
        int index = sourcePair * SLOTS_PER_PAIR + k;
        const device RigidContactRecordGPU& input = records[index];
        float3 rawNormal = input.normalFriction.xyz;
        float normalSquared = dot(rawNormal, rawNormal);
        float2 material = materials[index];
        bool valid = input.metadata.z == pairWorld[pair] && all(isfinite(rawNormal)) && isfinite(normalSquared)
                     && normalSquared > 1e-16f && all(isfinite(input.pointAThickness))
                     && all(isfinite(input.pointBThickness)) && isfinite(input.normalFriction.w)
                     && input.normalFriction.w >= 0 && all(isfinite(material));
#if STEEL_HAS_KINEMATIC_ROTATION
        valid = valid && input.metadata.x >= -1 && input.metadata.y >= -1
                && (input.metadata.x < 0 || uint(input.metadata.x) < motionShapeCount)
                && (input.metadata.y < 0 || uint(input.metadata.y) < motionShapeCount);
#endif
        if (!valid) {
            atomic_fetch_add_explicit(invalidContactCount, 1u, memory_order_relaxed);
            continue;
        }
#if STEEL_HAS_KINEMATIC_ROTATION
        staged[pair].motionA =
            input.metadata.x < 0 ? SurfaceRotation{float4(0), float4(0)} : shapeMotion[input.metadata.x];
        staged[pair].motionB =
            input.metadata.y < 0 ? SurfaceRotation{float4(0), float4(0)} : shapeMotion[input.metadata.y];
#endif
#if STEEL_OBSERVE
        steel_observed_features(P, observationMeta)[pair * SLOTS_PER_PAIR + k] = input.metadata;
#endif
        float3 normal = rawNormal * rsqrt(normalSquared);
        float3 pointA = bodyA >= 0 ? xpoint(bodyQ[bodyA], input.pointAThickness.xyz) : input.pointAThickness.xyz;
        float3 pointB = bodyB >= 0 ? xpoint(bodyQ[bodyB], input.pointBThickness.xyz) : input.pointBThickness.xyz;
        pointA += input.pointAThickness.w * normal;
        pointB -= input.pointBThickness.w * normal;
        if (dot(pointB - pointA, normal) > stagingGapGate) continue;
        out[k].pointA = float4(pointA, 0);
        out[k].pointB = float4(pointB, 0);
        out[k].normal = float4(normal, 1);
        float staticFriction = material.y >= 0 ? material.y : input.normalFriction.w;
        out[k].material = float4(input.normalFriction.w, material.x, staticFriction, 0);
#if STEEL_ADHESION
        const int sa = input.metadata.x, sb = input.metadata.y;
        const float2 adhesionA = sa >= 0 && uint(sa) < adhesionShapeCount ? shapeAdhesion[sa] : float2(0);
        const float2 adhesionB = sb >= 0 && uint(sb) < adhesionShapeCount ? shapeAdhesion[sb] : float2(0);
        out[k].material.w = adhesionA.x + adhesionB.x;
        out[k].pointB.w = adhesionA.y + adhesionB.y;
#endif
    }
}

#if STEEL_PREDICT_CONTACTS
inline float3 steel_predict_velocity(int body, float3 point, const device packed_float3* motion, const device float4* com) {
    if (body < 0) return float3(0);
    return float3(motion[2*body]) + cross(float3(motion[2*body+1]),point-com[body].xyz);
}
kernel void steel_predict_contacts(constant Params& p [[buffer(0)]],
        const device int* a [[buffer(1)]], const device int* b [[buffer(2)]], device StagedPair* staged [[buffer(3)]],
        const device float* speed [[buffer(4)]], const device float4* com [[buffer(5)]],
        const device float4* bodySize [[buffer(6)]], const device float4* staticSize [[buffer(7)]],
        const device int* sources [[buffer(8)]], const device RigidContactRecordGPU* records [[buffer(9)]],
        const device float* shapeGaps [[buffer(10)]], constant int4& config [[buffer(11)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.pairCount) return;
    const bool external = config.x != 0;
    if (external && sources[i] < 0) return;
    const int ba = a[i], bb = b[i];
    float ga,gb;
    if (external) {
        const int4 meta = records[sources[i]*SLOTS_PER_PAIR].metadata;
        const int2 shapes = meta.xy;
        shapeGaps += max(0,meta.z)*config.z;
        ga = uint(shapes.x)<uint(config.y) ? shapeGaps[shapes.x] : 0.5f*p.contactMargin;
        gb = uint(shapes.y)<uint(config.y) ? shapeGaps[shapes.y] : 0.5f*p.contactMargin;
    } else {
        ga = bodySize[ba].w;
        gb = bb>=0 ? bodySize[bb].w : bb == -1 ? p.groundContactGap : staticSize[-2-bb].w;
    }
    const float base = external
        ? ga + gb
        : (ga >= 0 ? ga : 0.5f * p.contactMargin) + (gb >= 0 ? gb : 0.5f * p.contactMargin);
    const device packed_float3* motion = (const device packed_float3*)(speed + p.bodyCount);
    for (int k = 0; k < SLOTS_PER_PAIR; ++k) {
        device StagedContact& c = staged[i].contacts[k];
        if (!c.normal.w) continue;
        const float separation = dot(c.pointB.xyz - c.pointA.xyz, c.normal.xyz);
        if (separation <= base) continue;
        const float closing = dot(
            c.normal.xyz,
            steel_predict_velocity(ba, c.pointA.xyz, motion, com)
                - steel_predict_velocity(bb, c.pointB.xyz, motion, com));
        if (separation > min(p.predictiveMax, max(0.0f, closing) * p.dt * float(max(config.w, 1)))) {
            c.normal.w = 0;
        }
    }
}
#endif
struct SerialSupportPoints {
    enum : int { slots = SLOTS_PER_PAIR };
    const device int *a, *b, *source;
    device StagedPair* staged;
    int lo, hi;

    bool includes(int q) const {
        return source[q] >= 0 && min(a[q], b[q]) == lo && max(a[q], b[q]) == hi;
    }
    bool read(int id, thread float3& n, thread float3& p, thread float& gap) const {
        const int q = id / slots;
        const device StagedContact& c = staged[q].contacts[id % slots];
        if (c.normal.w == 0) return false;
        n = (a[q] == lo ? 1.0f : -1.0f) * c.normal.xyz;
        p = contact_midpoint(c.pointA.xyz, c.pointB.xyz);
        gap = contact_gap(c.pointA.xyz, c.pointB.xyz, c.normal.xyz);
        return true;
    }
    void drop(int id) const { staged[id / slots].contacts[id % slots].normal.w = 0; }
};

kernel void steel_reduce_support_polygon(constant Params& P [[buffer(0)]],
                                  const device int* worldPairStart [[buffer(1)]],
                                  const device int* pairBodyA [[buffer(2)]],
                                  const device int* pairBodyB [[buffer(3)]],
                                  device StagedPair* staged [[buffer(4)]],
                                  const device int* sourcePairOfPair [[buffer(5)]],
                                  const device int* pairWorld [[buffer(6)]],
                                  uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount || sourcePairOfPair[pair] < 0)
        return;
    int leader = int(pair);
    int w = pairWorld[pair];
    const int first = worldPairStart[w], end = worldPairStart[w + 1];
    int lo = min(pairBodyA[leader], pairBodyB[leader]), hi = max(pairBodyA[leader], pairBodyB[leader]);
    bool repeated = false;
    for (int q = first; q < leader && !repeated; q++)
        repeated = sourcePairOfPair[q] >= 0 && min(pairBodyA[q], pairBodyB[q]) == lo
                   && max(pairBodyA[q], pairBodyB[q]) == hi;
    if (repeated)
        return;
    // Only bodies touching through more than one shape pair: a single shape pair's manifold is
    // already the narrow phase's (a box face on a box keeps its eight clipped points).
    int sources = 0;
    for (int q = leader; q < end; q++)
        sources += sourcePairOfPair[q] >= 0 && min(pairBodyA[q], pairBodyB[q]) == lo
                   && max(pairBodyA[q], pairBodyB[q]) == hi;
    if (sources < 2)
        return;
    reduce_support_polygon(SerialSupportPoints{pairBodyA, pairBodyB, sourcePairOfPair, staged, lo, hi}, leader, end);
}

struct SerialReductionEntry {
    packed_uint3 group;
    int next;
    float2 position;
    float gap;
    uint identity;
    ReductionKey key() const device { return ReductionKey{uint3(group), position, gap, identity}; }
};
static_assert(sizeof(SerialReductionEntry) == 32, "reduction scratch stride");

struct SerialSpatialGroup {
    device SerialReductionEntry* entries;
    device StagedPair* staged;
    int next(int i) const { return entries[i].next; }
    ReductionKey key(int i) const { return entries[i].key(); }
    void drop(int i) const { staged[i / SLOTS_PER_PAIR].contacts[i % SLOTS_PER_PAIR].normal.w = 0; }
};

// A primitive has one manifold per body pair and at most eight witnesses.
// Its group list fits in the owning thread.
struct PrimitiveSpatialGroup {
    thread ReductionKey* keys;
    thread int* nextSlot;
    device StagedContact* contacts;
    int next(int i) const { return nextSlot[i]; }
    ReductionKey key(int i) const { return keys[i]; }
    void drop(int i) const { contacts[i].normal.w = 0; }
};
kernel void steel_reduce_primitive_manifold(constant Params& p [[buffer(0)]],
                                            const device int* bodyA [[buffer(1)]],
                                            const device int* bodyB [[buffer(2)]],
                                            const device XForm* poses [[buffer(3)]],
                                            device StagedPair* staged [[buffer(4)]],
                                            constant float& cell [[buffer(5)]],
                                            uint pair [[thread_position_in_grid]]) {
    if (pair >= p.pairCount) return;
    const int a = bodyA[pair], b = bodyB[pair];
    const int reference = b >= 0 ? min(a, b) : a;
    const float3 origin = poses[reference].p.xyz;
    // Built-in shapes are numbered in body order, followed by ground and statics.
    const uint ga = uint(a), gb = b >= 0 ? uint(b) : p.bodyCount + uint(-1 - b);
    thread ReductionKey keys[SLOTS_PER_PAIR];
    int next[SLOTS_PER_PAIR];
    uint remaining = 0;
    device StagedContact* contacts = staged[pair].contacts;
    for (int i = 0; i < SLOTS_PER_PAIR; ++i) {
        if (contacts[i].normal.w == 0) continue;
        const auto point = ManifoldWitness::from_surfaces(contacts[i].pointA.xyz, contacts[i].pointB.xyz, contacts[i].normal.xyz);
        keys[i] = contact_reduction_key(point, origin, ga, gb, p.contactMargin, cell);
        remaining |= 1u << i;
    }
    while (remaining) {
        const int seed = ctz(remaining);
        int head = -1;
        for (uint bits = remaining; bits; bits &= bits - 1) {
            const int i = ctz(bits);
            if (any(keys[i].group != keys[seed].group)) continue;
            remaining &= ~(1u << i);
            next[i] = head;
            head = i;
        }
        if (next[head] >= 0) retain_spatial_extremes(PrimitiveSpatialGroup{keys, next, contacts}, head);
    }
}

// One thread owns all live slots of one body pair. Score candidates with the
// same rule as the parallel reducer. Temporary flags live only in this dispatch.
kernel void steel_reduce_contacts(constant Params& P [[buffer(0)]],
                                  const device int* worldPairStart [[buffer(1)]],
                                  const device int* bodyA [[buffer(2)]],
                                  const device int* bodyB [[buffer(3)]],
                                  device StagedPair* staged [[buffer(4)]],
                                  const device int* sources [[buffer(5)]],
                                  const device int* pairWorld [[buffer(6)]],
                                  const device RigidContactRecordGPU* records [[buffer(7)]],
                                  const device XForm* poses [[buffer(8)]],
                                  const device uint* groups [[buffer(9)]],
                                  device SerialReductionEntry* keys [[buffer(10)]],
                                  constant float& cellSize [[buffer(11)]],
                                  constant uint& groupCount [[buffer(12)]],
                                  uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount || (P.mappedTotalPairs > 0 && pair >= P.mappedTotalPairs) || sources[pair] < 0)
        return;
    const int world = pairWorld[pair], first = worldPairStart[world], end = worldPairStart[world + 1];
    const int lo = min(bodyA[pair], bodyB[pair]), hi = max(bodyA[pair], bodyB[pair]);
    for (int q = first; q < int(pair); ++q)
        if (sources[q] >= 0 && min(bodyA[q], bodyB[q]) == lo && max(bodyA[q], bodyB[q]) == hi)
            return;

    // Link only the slots owned by this body pair.
    const int reference = lo >= 0 ? lo : hi;
    const float3 origin = reference >= 0 ? poses[reference].p.xyz : float3(0);
    int head = -1;
    for (int q = end - 1; q >= int(pair); --q) {
        if (sources[q] < 0 || min(bodyA[q], bodyB[q]) != lo || max(bodyA[q], bodyB[q]) != hi)
            continue;
        for (int k = SLOTS_PER_PAIR - 1; k >= 0; --k) {
            const StagedContact c = staged[q].contacts[k];
            if (c.normal.w == 0) continue;
            const int slot = q * SLOTS_PER_PAIR + k;
            const int2 shapes = records[sources[q] * SLOTS_PER_PAIR + k].metadata.xy;
            const uint ga = uint(shapes.x) < groupCount ? groups[shapes.x] : 0xffffffffu;
            const uint gb = uint(shapes.y) < groupCount ? groups[shapes.y] : 0xffffffffu;
            if ((ga | gb) & 0x80000000u) continue;
            const auto witness = ManifoldWitness::from_surfaces(c.pointA.xyz, c.pointB.xyz, c.normal.xyz);
            const ReductionKey key = contact_reduction_key(witness, origin, ga, gb, P.contactMargin, cellSize);
            keys[slot] = SerialReductionEntry{packed_uint3(key.group), head, key.position, key.gap, key.identity};
            head = slot;
        }
    }
    // Partition the live list by reduction key. Each group needs two linear
    // passes, one to find its maxima and one to retain every exact winner.
    while (head >= 0) {
        const int firstMember = head;
        const uint3 group(keys[head].group);
        head = keys[head].next;
        keys[firstMember].next = -1;
        int previous = -1, members = firstMember;
        for (int j = head; j >= 0;) {
            const int next = keys[j].next;
            if (all(uint3(keys[j].group) == group)) {
                if (previous < 0) head = next;
                else keys[previous].next = next;
                keys[j].next = members;
                members = j;
            } else {
                previous = j;
            }
            j = next;
        }
        if (members == firstMember) continue;
        retain_spatial_extremes(SerialSpatialGroup{keys, staged}, members);
    }
}

// After a detection each active witness
// keeps its offset from its body's origin in world axes, and the pair keeps
// the tangential part of its witness separation. A substep that reuses the
// contact set moves each witness with its body's translation (Box2D-style
// substep anchors: the lever arm of a rolling or spinning body stays at the
// contact instead of turning with the body frame), then restores the
// detection-time tangential separation, so the witnesses slide along each
// other instead of opening a tangential drift that position-pass friction
// would read as slip. Only the normal separation (the gap) follows the
// motion; rotation within the reuse interval enters through the row
// velocities. The normal keeps its world direction and the slot its feature
// tag, so rows and warm-start slots are unchanged. Newton has no reuse interval
// (it reconstructs material witnesses, which turn with the body); turning them
// here would move a rolling body's lever arm off the contact for the whole
// interval and pump energy into the roll.
struct StagedLocal {
    float4 offsetA;
    float4 offsetB;
    float4 tangentSeparation;
};

kernel void steel_contacts_capture_local(constant Params& P [[buffer(0)]],
                                         const device int* pairBodyA [[buffer(1)]],
                                         const device int* pairBodyB [[buffer(2)]],
                                         const device XForm* bodyQ [[buffer(3)]],
                                         const device StagedPair* staged [[buffer(4)]],
                                         device StagedLocal* local [[buffer(5)]],
                                         const device int* sources [[buffer(6)]],
                                         const device RigidContactRecordGPU* records [[buffer(7)]],
                                         constant uint& external [[buffer(8)]],
                                         uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount)
        return;
    const int a = pairBodyA[pair], b = pairBodyB[pair];
    for (int k = 0; k < SLOTS_PER_PAIR; k++) {
        const StagedContact c = staged[pair].contacts[k];
        if (c.normal.w == 0) {
            local[pair * SLOTS_PER_PAIR + k].tangentSeparation.w = 0;
            continue;
        }
        (void)sources; (void)records; (void)external;
        const float3 n = c.normal.xyz, separation = c.pointB.xyz - c.pointA.xyz;
        StagedLocal l = StagedLocal{c.pointA, c.pointB, float4(separation - n * dot(n, separation), 1)};
        if (a >= 0) l.offsetA = float4(c.pointA.xyz - bodyQ[a].p.xyz, 0);
        if (b >= 0) l.offsetB = float4(c.pointB.xyz - bodyQ[b].p.xyz, 0);
        local[pair * SLOTS_PER_PAIR + k] = l;
    }
}

kernel void steel_contacts_refresh(constant Params& P [[buffer(0)]],
                                   const device int* pairBodyA [[buffer(1)]],
                                   const device int* pairBodyB [[buffer(2)]],
                                   const device XForm* bodyQ [[buffer(3)]],
                                   device StagedPair* staged [[buffer(4)]],
                                   const device StagedLocal* local [[buffer(5)]],
                                   uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount)
        return;
    const int a = pairBodyA[pair], b = pairBodyB[pair];
    const bool gated = isfinite(P.contactGapGate);
    for (int k = 0; k < SLOTS_PER_PAIR; k++) {
        device StagedContact& c = staged[pair].contacts[k];
        const StagedLocal l = local[pair * SLOTS_PER_PAIR + k];
        // A gated slot stays captured: it gets rows on the substeps its gap is within the gate.
        if (gated ? l.tangentSeparation.w == 0 : c.normal.w == 0)
            continue;
        // Static sides keep their world witness (stored as is).
        const float3 pointA = a >= 0 ? bodyQ[a].p.xyz + l.offsetA.xyz : l.offsetA.xyz;
        const float3 pointB = b >= 0 ? bodyQ[b].p.xyz + l.offsetB.xyz : l.offsetB.xyz;
        const float3 n = c.normal.xyz;
        const float gap = contact_gap(pointA, pointB, n);
        if (a >= 0) {
            c.pointA.xyz = pointA;
            c.pointB.xyz = pointA + n * gap + l.tangentSeparation.xyz;
        } else {
            c.pointB.xyz = pointB;
            c.pointA.xyz = pointB - n * gap - l.tangentSeparation.xyz;
        }
        if (gated)
            c.normal.w = gap <= P.contactGapGate ? 1 : 0;
    }
}

// The detection substep's gate, after capture: rows only for contacts within the gate, with
// every captured contact kept for the reuse interval's refreshes.
kernel void steel_contacts_gate(constant Params& P [[buffer(0)]],
                                device StagedPair* staged [[buffer(1)]],
                                uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount)
        return;
    for (int k = 0; k < SLOTS_PER_PAIR; k++) {
        device StagedContact& c = staged[pair].contacts[k];
        if (c.normal.w != 0 && dot(c.pointB.xyz - c.pointA.xyz, c.normal.xyz) > P.contactGapGate)
            c.normal.w = 0;
    }
}

kernel void steel_contacts(constant Params& P [[buffer(0)]],
                           const device int* pairBodyA [[buffer(1)]],
                           const device int* pairBodyB [[buffer(2)]], // -1 ground, <=-2 static k
                           const device XForm* bodyQ [[buffer(3)]],
                           const device int* bodyShapeType [[buffer(4)]],
                           const device float4* bodyShapeSize [[buffer(5)]],
                           const device float* bodyFriction [[buffer(6)]],
                           const device float* bodyRestitution [[buffer(7)]],
                           device StagedPair* staged [[buffer(8)]],
                           const device int* staticShapeType [[buffer(9)]],
                           const device float4* staticShapeSize [[buffer(10)]],
                           const device XForm* staticPose [[buffer(11)]],
                           const device float* staticFriction [[buffer(12)]],
                           const device float* bodySpeed [[buffer(13)]],
                           const device float* staticRestitution [[buffer(14)]],
                           device float* warmStore [[buffer(15)]],
#if STEEL_ADHESION
                           const device float* bodyAdhesion [[buffer(16)]],
                           const device float* staticAdhesion [[buffer(17)]],
#endif
#if STEEL_OBSERVE
                           device int* observationMeta [[buffer(18)]],
#endif
                           const device uint* bodyResponds [[buffer(19)]],
                           const device uint* bodyActive [[buffer(20)]],
                           uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount)
        return;
    device StagedContact* out = staged[pair].contacts;
#if STEEL_HAS_KINEMATIC_ROTATION
    staged[pair].motionA = SurfaceRotation{float4(0), float4(0)};
    staged[pair].motionB = SurfaceRotation{float4(0), float4(0)};
#endif

#if STEEL_SHAPE_ANGULAR
    staged[pair].shapeAngular = float4(-1);
#endif
    int a = pairBodyA[pair];
    int bRaw = pairBodyB[pair];
#if STEEL_OBSERVE
    for (int k = 0; k < SLOTS_PER_PAIR; k++)
        steel_observed_features(P, observationMeta)[pair * SLOTS_PER_PAIR + k] = int4(-1, -1, -1, k);
#endif
    // Speculative margin: a tight resting band plus whatever the pair can
    // close this step, so stacks build minimal rows and fast bodies still
    // get caught before tunneling (see SteelOptions.contactMargin).
    // Native detection uses gap < margin. Include a contact exactly at Newton's gate.
    if (bodyActive[a] == 0u || (bRaw >= 0 && bodyActive[bRaw] == 0u)) {
        for (uint k = 0; k < SLOTS_PER_PAIR; ++k) out[k].normal.w = 0;
        return;
    }
    if (P.hasPrescribedMotion && bodyResponds[a] == 0 && (bRaw < 0 || bodyResponds[bRaw] == 0)) {
        for (uint k = 0; k < SLOTS_PER_PAIR; ++k) out[k].normal.w = 0;
        return;
    }
    const float gapA = bodyShapeSize[a].w;
    const float gapB = bRaw >= 0 ? bodyShapeSize[bRaw].w : bRaw == -1 ? P.groundContactGap : staticShapeSize[-2 - bRaw].w;
    const bool authoredGap = gapA >= 0 || gapB >= 0;
    const float baseGap = (gapA >= 0 ? gapA : 0.5f * P.contactMargin) + (gapB >= 0 ? gapB : 0.5f * P.contactMargin);
#if STEEL_PREDICT_CONTACTS
    const float margin = nextafter(min(P.contactGapGate,max(baseGap,min(P.predictiveMax,P.dt*(bodySpeed[a]+(bRaw>=0 ? bodySpeed[bRaw]:0))))),INFINITY);
#else
    const float margin = min(nextafter(P.contactGapGate, INFINITY),
                             authoredGap ? nextafter(baseGap, INFINITY) : P.contactMargin + P.contactSpecScale * P.dt
                               * (bodySpeed[a] + (bRaw >= 0 ? bodySpeed[bRaw] : 0.0f)));
#endif

    // Resolve side B: another body, a static collider, or the ground plane.
    int sa = bodyShapeType[a];
    XForm xa = bodyQ[a];
    float4 sizeA = bodyShapeSize[a];
    float fr, re;
    int sb = SHAPE_NONE;
    XForm xb;
    float4 sizeB = float4(0);
    if (bRaw >= 0) {
        sb = bodyShapeType[bRaw];
        xb = bodyQ[bRaw];
        sizeB = bodyShapeSize[bRaw];
        fr = steel_combine(bodyFriction[a], bodyFriction[bRaw], P.frictionCombine);
        re = steel_combine(bodyRestitution[a], bodyRestitution[bRaw], P.restitutionCombine);
    } else if (bRaw <= -2) {
        int k = -2 - bRaw;
        sb = staticShapeType[k];
        xb = staticPose[k];
        sizeB = staticShapeSize[k];
        fr = steel_combine(bodyFriction[a], staticFriction[k], P.frictionCombine);
        re = steel_combine(bodyRestitution[a], staticRestitution[k], P.restitutionCombine);
    } else {
        fr = steel_combine(bodyFriction[a], P.groundFriction, P.frictionCombine);
        re = steel_combine(bodyRestitution[a], P.groundRestitution, P.restitutionCombine);
    }

    float adhesion = 0, adhesiveGap = 0;
#if STEEL_ADHESION
    adhesion = bodyAdhesion[a] + (bRaw >= 0 ? bodyAdhesion[bRaw] : bRaw == -1 ? P.groundAdhesion : staticAdhesion[-2 - bRaw]);
    adhesiveGap = baseGap;
#endif
    uint previousFeature[8];
    for (int k = 0; k < SLOTS_PER_PAIR; ++k) {
        previousFeature[k] = (sa == SHAPE_BOX && sb == SHAPE_BOX && out[k].normal.w != 0) ? uint(out[k].pointA.w) : 0;
        out[k].normal.w = 0;
    }

#define EMIT(slotIdx, pA, pB, nAB)                                                                                     \
    {                                                                                                                  \
        out[slotIdx].pointA = float4(pA, 0);                                                                           \
        out[slotIdx].pointB = float4(pB, adhesiveGap);                                                                           \
        out[slotIdx].normal = float4(nAB, 1);                                                                          \
        out[slotIdx].material = float4(fr, re, fr, adhesion);                                                                 \
    }

    if (bRaw == -1) {
        // vs ground plane z = 0, normal A→B = down.
        if (sa == SHAPE_SPHERE) {
            float r = sizeA.x;
            float3 c = xa.p.xyz;
            if (c.z - r < margin)
                EMIT(0, c - float3(0, 0, r), float3(c.x, c.y, 0), float3(0, 0, -1));
        } else if (sa == SHAPE_BOX) {
            float3 h = sizeA.xyz;
            // Retain vertices incident to a downward-facing box face.
            // Upper vertices have redundant plane-normal inequalities.
            float3 down = qrot(qconj(xa.q), float3(0, 0, -1));
            // Newton's corner order (x fastest, then y, then z); slots run in it.
            for (int cz = 0; cz < 2; cz++)
                for (int cy = 0; cy < 2; cy++)
                    for (int cx = 0; cx < 2; cx++) {
                        if (!any(float3(cx * 2 - 1, cy * 2 - 1, cz * 2 - 1) * down > 0))
                            continue;
                        float3 corner = xpoint(xa, float3((cx * 2 - 1) * h.x, (cy * 2 - 1) * h.y, (cz * 2 - 1) * h.z));
                        int k = cz * 4 + cy * 2 + cx;
                        if (corner.z < margin)
                            EMIT(k, corner, float3(corner.x, corner.y, 0), float3(0, 0, -1));
                    }
        } else if (sa == SHAPE_CAPSULE) {
            float r = sizeA.x, hl = sizeA.y;
            for (int k = 0; k < 2; k++) {
                float3 end = xpoint(xa, float3(0, 0, (k * 2 - 1) * hl));
                if (end.z - r < margin)
                    EMIT(k, end - float3(0, 0, r), float3(end.x, end.y, 0), float3(0, 0, -1));
            }
        }
        return;
    }

    // Generic pair primitives (mirror SteelSolve.collideShapePair).
    int bodyBIdx = bRaw >= 0 ? bRaw : -1;
    (void)bodyBIdx;

#define SPHERE_SPHERE(cA, ra, cB, rb, slotIdx)                                                                         \
    {                                                                                                                  \
        float3 dss = (cB) - (cA);                                                                                      \
        float dist = length(dss);                                                                                      \
        if (dist > 1e-9f && dist - (ra) - (rb) < margin) {                                                             \
            float3 nss = dss / dist;                                                                                   \
            EMIT(slotIdx, (cA) + nss * (ra), (cB) - nss * (rb), nss);                                                  \
        }                                                                                                              \
    }

    // Sphere-vs-box helper writes slot only on hit; flip swaps A/B roles.
#define SPHERE_BOX(c, radius, boxPose, half, slotIdx, flip)                                                            \
    {                                                                                                                  \
        XForm inv = xinv(boxPose);                                                                                     \
        float3 local = xpoint(inv, c);                                                                                 \
        float3 clamped = clamp(local, -(half), (half));                                                                \
        float3 nL;                                                                                                     \
        float3 surf;                                                                                                   \
        if (length(local - clamped) > 1e-9f) {                                                                         \
            surf = clamped;                                                                                            \
            nL = normalize(local - clamped);                                                                           \
        } else {                                                                                                       \
            int axis = 0;                                                                                              \
            float best = 1e30f;                                                                                        \
            for (int k = 0; k < 3; k++) {                                                                              \
                float dpen = (half)[k] - fabs(local[k]);                                                               \
                if (dpen < best) {                                                                                     \
                    best = dpen;                                                                                       \
                    axis = k;                                                                                          \
                }                                                                                                      \
            }                                                                                                          \
            nL = float3(0);                                                                                            \
            nL[axis] = local[axis] >= 0 ? 1.0f : -1.0f;                                                                \
            surf = local;                                                                                              \
            surf[axis] = nL[axis] * (half)[axis];                                                                      \
        }                                                                                                              \
        float3 pBox = xpoint(boxPose, surf);                                                                           \
        float3 nW = qrot((boxPose).q, nL);                                                                             \
        float gapSB = dot(nW, (c) - pBox) - (radius);                                                                  \
        if (gapSB < margin) {                                                                                          \
            float3 pSph = (c) - nW * (radius);                                                                         \
            if (flip) {                                                                                                \
                EMIT(slotIdx, pBox, pSph, nW)                                                                          \
            } else {                                                                                                   \
                EMIT(slotIdx, pSph, pBox, -nW)                                                                         \
            }                                                                                                          \
        }                                                                                                              \
    }

#define SEG_CLOSEST(pt, s0, s1)                                                                                        \
    ((s0)                                                                                                              \
     + ((s1) - (s0)) * clamp(dot((pt) - (s0), (s1) - (s0)) / max(dot((s1) - (s0), (s1) - (s0)), 1e-12f), 0.0f, 1.0f))

    if (sa == SHAPE_BOX && sb == SHAPE_BOX) {
        // Full SAT manifold (mirrors SteelCPUSolver.appendBoxBoxContacts):
        // 6 face axes + 9 edge crosses, reference-face clipping, edge-edge
        // closest points. Deterministic fixed slot order.
        float3 halfA = sizeA.xyz;
        float3 halfB = sizeB.xyz;
        float3 axesA[3], axesB[3];
        for (int k = 0; k < 3; k++) {
            float3 e = float3(k == 0, k == 1, k == 2);
            axesA[k] = qrot(xa.q, e);
            axesB[k] = qrot(xb.q, e);
        }
        float3 dAB = xb.p.xyz - xa.p.xyz;

#define BOX_OVERLAP(axis)                                                                                              \
    (halfA.x * fabs(dot(axis, axesA[0])) + halfA.y * fabs(dot(axis, axesA[1])) + halfA.z * fabs(dot(axis, axesA[2]))   \
     + halfB.x * fabs(dot(axis, axesB[0])) + halfB.y * fabs(dot(axis, axesB[1])) + halfB.z * fabs(dot(axis, axesB[2])) \
     - fabs(dot(axis, dAB)))

        float bestFace = 1e30f;
        float3 bestFaceAxis = float3(0);
        bool bestFaceIsA = true;
        for (int k = 0; k < 3; k++) {
            float oA = BOX_OVERLAP(axesA[k]);
            if (oA < -margin)
                return;
            if (oA < bestFace) {
                bestFace = oA;
                bestFaceAxis = axesA[k];
                bestFaceIsA = true;
            }
            float oB = BOX_OVERLAP(axesB[k]);
            if (oB < -margin)
                return;
            if (oB < bestFace - 1e-5f) {
                bestFace = oB;
                bestFaceAxis = axesB[k];
                bestFaceIsA = false;
            }
        }
        float bestEdge = 1e30f;
        float3 bestEdgeAxis = float3(0);
        int ei = 0, ej = 0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                float3 axis = cross(axesA[i], axesB[j]);
                float len = length(axis);
                if (len <= 1e-6f)
                    continue;
                axis /= len;
                float o = BOX_OVERLAP(axis);
                if (o < -margin)
                    return;
                if (o < bestEdge) {
                    bestEdge = o;
                    bestEdgeAxis = axis;
                    ei = i;
                    ej = j;
                }
            }
        }
#undef BOX_OVERLAP

        // Keep the face preference positive even across speculative gaps.
        if (bestEdge < bestFace - 0.05f * fabs(bestFace) - 1e-4f) {
            float3 n = bestEdgeAxis;
            if (dot(n, dAB) < 0)
                n = -n;
            float3 pA = xa.p.xyz;
            for (int k = 0; k < 3; k++)
                if (k != ei)
                    pA += axesA[k] * halfA[k] * (dot(axesA[k], n) > 0 ? 1.0f : -1.0f);
            float3 pB = xb.p.xyz;
            for (int k = 0; k < 3; k++)
                if (k != ej)
                    pB -= axesB[k] * halfB[k] * (dot(axesB[k], n) > 0 ? 1.0f : -1.0f);
            float3 dirA = axesA[ei] * halfA[ei];
            float3 dirB = axesB[ej] * halfB[ej];
            float3 r = pB - pA;
            float a11 = dot(dirA, dirA), a22 = dot(dirB, dirB);
            float a12 = -dot(dirA, dirB);
            float b1 = dot(dirA, r), b2 = -dot(dirB, r);
            float det = a11 * a22 - a12 * a12;
            float t1 = 0, t2 = 0;
            if (fabs(det) > 1e-9f) {
                t1 = clamp((b1 * a22 - b2 * a12) / det, -1.0f, 1.0f);
                t2 = clamp((b2 * a11 - b1 * a12) / det, -1.0f, 1.0f);
            }
            uint feature = (1u << 20) | uint(ei) | (uint(ej) << 2);
            for (int k = 0; k < 3; ++k) {
                if (k != ei && dot(axesA[k], n) > 0)
                    feature |= 1u << (4 + k);
                if (k != ej && dot(axesB[k], n) > 0)
                    feature |= 1u << (7 + k);
            }
            int slot;
            steel_box_slots(1, &feature, previousFeature, &slot, warmStore, pair);
            out[slot].pointA = float4(pA + dirA * t1, float(feature));
            out[slot].pointB = float4(pB + dirB * t2, adhesiveGap);
            out[slot].normal = float4(n, 1);
            out[slot].material = float4(fr, re, fr, adhesion);
            return;
        }

        float3 n = bestFaceAxis;
        bool refIsA = bestFaceIsA;
        if (refIsA) {
            if (dot(n, dAB) < 0)
                n = -n;
        } else {
            if (dot(n, dAB) > 0)
                n = -n;
        }
        float3 refOut = n; // outward of the reference box in both branches
        XForm xr = refIsA ? xa : xb;
        XForm xi2 = refIsA ? xb : xa;
        float3 halfR = refIsA ? halfA : halfB;
        float3 halfI = refIsA ? halfB : halfA;
        thread float3* axesR = refIsA ? axesA : axesB;
        thread float3* axesI = refIsA ? axesB : axesA;

        int incAxis = 0;
        float incSign = 1;
        float minDot = 1e30f;
        for (int k = 0; k < 3; k++) {
            float dv = dot(axesI[k], refOut);
            if (dv < minDot) {
                minDot = dv;
                incAxis = k;
                incSign = 1;
            }
            if (-dv < minDot) {
                minDot = -dv;
                incAxis = k;
                incSign = -1;
            }
        }
        float3 incCenter = xi2.p.xyz + axesI[incAxis] * halfI[incAxis] * incSign;
        int u = (incAxis + 1) % 3, v = (incAxis + 2) % 3;
        float3 poly[8];
        // Side planes use six bits per body, independent of which face is clipped.
        uint incidentOffset = refIsA ? 6u : 0u;
        uint up = 1u << (incidentOffset + 2u * u), vp = 1u << (incidentOffset + 2u * v);
        uint un = up << 1, vn = vp << 1;
        uint boundary[8] = {up | vp, un | vp, un | vn, up | vn};
        int polyN = 4;
        poly[0] = incCenter + axesI[u] * halfI[u] + axesI[v] * halfI[v];
        poly[1] = incCenter - axesI[u] * halfI[u] + axesI[v] * halfI[v];
        poly[2] = incCenter - axesI[u] * halfI[u] - axesI[v] * halfI[v];
        poly[3] = incCenter + axesI[u] * halfI[u] - axesI[v] * halfI[v];

        int refAxis = 0;
        float refSign = 1;
        float maxDot = -1e30f;
        for (int k = 0; k < 3; k++) {
            float dv = dot(axesR[k], refOut);
            if (dv > maxDot) {
                maxDot = dv;
                refAxis = k;
                refSign = 1;
            }
            if (-dv > maxDot) {
                maxDot = -dv;
                refAxis = k;
                refSign = -1;
            }
        }
        float3 refCenter = xr.p.xyz + axesR[refAxis] * halfR[refAxis] * refSign;
        uint referenceOffset = refIsA ? 0u : 6u;
        for (int k = 0; k < 3; k++) {
            if (k == refAxis)
                continue;
            for (int sside = 0; sside < 2; sside++) {
                uint clipPlane = referenceOffset + 2u * k + sside;
                float3 planeN = axesR[k] * (sside == 0 ? 1.0f : -1.0f);
                float planeD = dot(planeN, xr.p.xyz) + halfR[k];
                float3 outPoly[8];
                uint outBoundary[8];
                int outN = 0;
                for (int idx = 0; idx < polyN; idx++) {
                    float3 p0 = poly[idx];
                    float3 p1 = poly[(idx + 1) % polyN];
                    float d0 = planeD - dot(planeN, p0);
                    float d1 = planeD - dot(planeN, p1);
                    if (d0 >= 0 && outN < 8) {
                        outBoundary[outN] = boundary[idx];
                        outPoly[outN++] = p0;
                    }
                    if (d0 * d1 < 0 && outN < 8) {
                        outBoundary[outN] = (boundary[idx] & boundary[(idx + 1) % polyN]) | (1u << clipPlane);
                        outPoly[outN++] = p0 + (p1 - p0) * (d0 / (d0 - d1));
                    }
                }
                polyN = outN;
                for (int idx = 0; idx < polyN; idx++) {
                    poly[idx] = outPoly[idx];
                    boundary[idx] = outBoundary[idx];
                }
                if (polyN == 0)
                    return;
            }
        }
        float3 planeN = axesR[refAxis] * refSign;
        float planeD = dot(planeN, refCenter);
        // Keep every clipped support vertex (at most eight), even when
        // the entire footprint lies inside one reference-face quadrant.
        uint refFace = 2u * refAxis + uint(refSign < 0);
        uint incFace = 2u * incAxis + uint(incSign < 0);
        uint face = refIsA ? 6u * refFace + incFace : 6u * incFace + refFace;
        uint features[8];
        int kept[8], slots[8], count = 0;
        for (int idx = 0; idx < polyN; ++idx) {
            float depth = dot(planeN, poly[idx]) - planeD;
            if (depth < margin) {
                features[count] = (face << 12) | boundary[idx];
                kept[count++] = idx;
            }
        }
        steel_box_slots(count, features, previousFeature, slots, warmStore, pair);
        for (int k = 0; k < count; ++k) {
            int idx = kept[k], slot = slots[k];
            float depth = dot(planeN, poly[idx]) - planeD;
            float3 onRef = poly[idx] - planeN * depth;
            out[slot].pointA = float4(refIsA ? onRef : poly[idx], float(features[k]));
            out[slot].pointB = float4(refIsA ? poly[idx] : onRef, adhesiveGap);
            out[slot].normal = float4(refIsA ? planeN : -planeN, 1);
            out[slot].material = float4(fr, re, fr, adhesion);
        }
        return;
    }

    if (sa == SHAPE_SPHERE && sb == SHAPE_SPHERE) {
        SPHERE_SPHERE(xa.p.xyz, sizeA.x, xb.p.xyz, sizeB.x, 0);
        return;
    }
    if (sa == SHAPE_SPHERE && sb == SHAPE_BOX) {
        SPHERE_BOX(xa.p.xyz, sizeA.x, xb, sizeB.xyz, 0, false);
        return;
    }
    if (sa == SHAPE_BOX && sb == SHAPE_SPHERE) {
        SPHERE_BOX(xb.p.xyz, sizeB.x, xa, sizeA.xyz, 0, true);
        return;
    }
    if (sa == SHAPE_CAPSULE && sb == SHAPE_CAPSULE) {
        float3 a0 = xpoint(xa, float3(0, 0, -sizeA.y));
        float3 a1 = xpoint(xa, float3(0, 0, sizeA.y));
        float3 b0 = xpoint(xb, float3(0, 0, -sizeB.y));
        float3 b1 = xpoint(xb, float3(0, 0, sizeB.y));
        float3 pa = (a0 + a1) * 0.5f;
        float3 pb = (b0 + b1) * 0.5f;
        for (int it = 0; it < 4; it++) {
            pa = SEG_CLOSEST(pb, a0, a1);
            pb = SEG_CLOSEST(pa, b0, b1);
        }
        SPHERE_SPHERE(pa, sizeA.x, pb, sizeB.x, 0);
        return;
    }
    if (sa == SHAPE_CAPSULE && sb == SHAPE_SPHERE) {
        float3 a0 = xpoint(xa, float3(0, 0, -sizeA.y));
        float3 a1 = xpoint(xa, float3(0, 0, sizeA.y));
        float3 pa = SEG_CLOSEST(xb.p.xyz, a0, a1);
        SPHERE_SPHERE(pa, sizeA.x, xb.p.xyz, sizeB.x, 0);
        return;
    }
    if (sa == SHAPE_SPHERE && sb == SHAPE_CAPSULE) {
        float3 b0 = xpoint(xb, float3(0, 0, -sizeB.y));
        float3 b1 = xpoint(xb, float3(0, 0, sizeB.y));
        float3 pb = SEG_CLOSEST(xa.p.xyz, b0, b1);
        SPHERE_SPHERE(xa.p.xyz, sizeA.x, pb, sizeB.x, 0);
        return;
    }
    if (sa == SHAPE_CAPSULE && sb == SHAPE_BOX) {
        float3 a0 = xpoint(xa, float3(0, 0, -sizeA.y));
        float3 a1 = xpoint(xa, float3(0, 0, sizeA.y));
        float3 mid = SEG_CLOSEST(xb.p.xyz, a0, a1);
        float3 samples[3] = {a0, a1, mid};
        for (int k = 0; k < 3; k++) {
            SPHERE_BOX(samples[k], sizeA.x, xb, sizeB.xyz, k, false);
        }
        return;
    }
    if (sa == SHAPE_BOX && sb == SHAPE_CAPSULE) {
        float3 b0 = xpoint(xb, float3(0, 0, -sizeB.y));
        float3 b1 = xpoint(xb, float3(0, 0, sizeB.y));
        float3 mid = SEG_CLOSEST(xa.p.xyz, b0, b1);
        float3 samples[3] = {b0, b1, mid};
        for (int k = 0; k < 3; k++) {
            SPHERE_BOX(samples[k], sizeB.x, xa, sizeA.xyz, k, true);
        }
        return;
    }
#undef EMIT
#undef SPHERE_SPHERE
#undef SPHERE_BOX
#undef SEG_CLOSEST
}

// ════════════════════════════════════════════════════════════════════════
// K3 — row building: one thread per WORLD (deterministic serial compaction
// of staged contacts + limit rows + velocity-limit rows, J via chain walk).
// ════════════════════════════════════════════════════════════════════════

inline int steel_closure_row_count(int rotationKind, float impedance) {
    return rotationKind == 2 ? 5 : (rotationKind == 1 || rotationKind == 3 || impedance > 0 ? 6 : 3);
}

// Row init helper: zero J row + defaults on append.
#define BEGIN_ROW_HEADER()                                                                                             \
    rowBlockMeta[(w * MAX_ROWS + count) * 8 + 0] = -1;                                                                 \
    rowBlockMeta[(w * MAX_ROWS + count) * 8 + 1] = 0;                                                                  \
    rowBlockMeta[(w * MAX_ROWS + count) * 8 + 2] = -1;                                                                 \
    rowBlockMeta[(w * MAX_ROWS + count) * 8 + 3] = 0;                                                                  \
    rowBlockMeta[(w * MAX_ROWS + count) * 8 + 4] = -1;                                                                 \
    rowPhi[w * MAX_ROWS + count] = 0;                                                                                  \
    rowMu[w * MAX_ROWS + count] = 0;                                                                                   \
    rowRest[w * MAX_ROWS + count] = 0;                                                                                 \
    rowTargetVel[w * MAX_ROWS + count] = 0;                                                                            \
    rowParent[w * MAX_ROWS + count] = -1;

#define BEGIN_ROW()                                                                                                    \
    {                                                                                                                  \
        device float* Jr = rowJ + steel_row_slot(w, uint(count), P.worldCount) * ROW_STRIDE;                           \
        if ((ROW_STRIDE & 3) == 0) {                                                                                   \
            device float4* Jr4 = (device float4*)Jr;                                                                   \
            for (int d0 = 0; d0 < ROW_STRIDE / 4; d0++)                                                                \
                Jr4[d0] = float4(0.0f);                                                                                \
        } else {                                                                                                       \
            for (int d0 = 0; d0 < ROW_STRIDE; d0++)                                                                    \
                Jr[d0] = 0.0f;                                                                                         \
        }                                                                                                              \
    }                                                                                                                  \
    BEGIN_ROW_HEADER()

#define BEGIN_ROW_SLOT0(width)                                                                                         \
    {                                                                                                                  \
        device float* Jr = rowJ + steel_row_slot(w, uint(count), P.worldCount) * ROW_STRIDE;                           \
        for (int d0 = 0; d0 < (width); d0++)                                                                           \
            Jr[d0] = 0;                                                                                                \
    }                                                                                                                  \
    BEGIN_ROW_HEADER()

inline void steel_write_closure_rows(int c,
                                     int count,
                                     uint w,
                                     constant Params& P,
                                     const device XForm* bodyQ,
                                     device int* rowBlockMeta,
                                     const device int* jointQdStart,
                                     const device int* jointAncestor,
                                     const device int* jointArticulation,
                                     const device int* artDofStart,
                                     const device int* artDofCount,
#if STEEL_HAS_CABLE_CLOSURES
                                     device ClosureGPU* closures,
#else
                                     const device ClosureGPU* closures,
#endif
#if STEEL_HAS_CLOSURE_ROTORS
                                     const device float4* closureMotion,
#endif
                                     const device float4* artOrigin,
                                     const device float* jointS,
                                     const device int* bodyJoint,
                                     device float* rowJ,
                                     device float* rowPhi,
                                     device float* rowMu,
                                     device float* rowRest,
                                     device float* rowTargetVel,
                                     device int* rowType,
                                     device int* rowParent,
                                     device ClosureRowInfo& rowInfo) {
    const uint rowStep = P.worldCount * ROW_STRIDE;
    device float* J = rowJ + w * ROW_STRIDE;
    int bodyA = closures[c].meta.x;
    int bodyB = closures[c].meta.y;
    int rotationKind = closures[c].meta.z;
    int idBase = closures[c].meta.w;
    float armature = 0, impedance = 0;
#if STEEL_HAS_CLOSURE_ROTORS
    armature = closures[c].fracture.w;
    impedance = armature + P.dt * closures[c].rA.w;
#endif
    int closureStart = count;
    int closureRows = steel_closure_row_count(rotationKind, impedance);
    int closureEnd = closureStart + closureRows;
#if STEEL_WARM_CLOSURES
    for (int a = 0; a < closureRows; ++a) {
        float3 axis = 0;
        axis[a % 3] = 1;
        rowInfo.basis[a] = axis;
    }
#endif
#if STEEL_HAS_CABLE_CLOSURES
    if (rotationKind == 3) {
        float3 pA = bodyA >= 0 ? xpoint(bodyQ[bodyA], closures[c].rA.xyz) : closures[c].rA.xyz;
        float3 pB = xpoint(bodyQ[bodyB], closures[c].rB.xyz);
        float4 qA = bodyA >= 0 ? bodyQ[bodyA].q : float4(0, 0, 0, 1);
        float4 Rp = normalize(qmul(qA, closures[c].cableParentRot));
        float4 Rc = normalize(qmul(bodyQ[bodyB].q, closures[c].cableChildRot));
        float4 qRel = normalize(qmul(qconj(Rp), Rc));
        float3 eLin = qrot(qconj(Rp), pB - pA);
        RodAngularMeasure ang = rod_angular_measure(qRel);
        RodAngularMeasure ref = rod_angular_measure(closures[c].restRotation);
        float3 eAng = rod_angle_delta(ang.alpha, ref.alpha);
        float dahlLimit = closures[c].cableKeLin.w;
        float dahlDecay = closures[c].cableKdLin.w;
        bool hasDahl = (dahlLimit > 0.0f && dahlDecay > 0.0f);
        if (hasDahl) {
            if (closures[c].cableKeAng.w == 0.0f) {
                closures[c].cableDahlStrain = float4(eAng, 0.0f);
                closures[c].cableDahlStress = float4(0.0f);
                closures[c].cableKeAng.w = 1.0f;
            } else {
                // Lazy commit of previous step's strain increment at the newly integrated pose.
                float3 prevStrain = closures[c].cableDahlStrain.xyz;
                float3 prevStress = closures[c].cableDahlStress.xyz;
                float3 dCommit = rod_angle_delta(eAng, prevStrain);
                float3 newStress = float3(0.0f);
                for (int i = 0; i < 3; ++i) {
                    float bound = dahlLimit * closures[c].cableKeAng[i];
                    if (bound > 0.0f) {
                        float s = rod_advance_dahl_stress(prevStress[i], dCommit[i], bound, dahlDecay);
                        newStress[i] = clamp(s, -bound, bound);
                    }
                }
                closures[c].cableDahlStrain = float4(eAng, 0.0f);
                closures[c].cableDahlStress = float4(newStress, 0.0f);
            }
        }
        float3 omegaA = float3(0.0f), omegaB = float3(0.0f);
#if STEEL_HAS_CLOSURE_ROTORS
        omegaA = bodyA >= 0 ? closureMotion[bodyA * 2].xyz : float3(0.0f);
        omegaB = closureMotion[bodyB * 2].xyz;
#endif
        float3 relOmega = omegaB - omegaA;
        int artA = bodyA >= 0 ? jointArticulation[bodyJoint[bodyA]] : -1;
        // Every row in this block owns the same endpoint slots, even for
        // inactive material axes. Coloring and dense block scatter both use
        // the first row's support. BEGIN_ROW keeps disabled Jacobians zero.
        int artB = jointArticulation[bodyJoint[bodyB]];
        int firstArt = bodyA >= 0 ? artA : artB;
        int4 support = int4(artDofStart[firstArt], artDofCount[firstArt], -1, 0);
        if (artB != firstArt) support.zw = int2(artDofStart[artB], artDofCount[artB]);
        for (int axis = 0; axis < 3; axis++) {
            BEGIN_ROW();
            int gi = w * MAX_ROWS + count;
            for (int k = 0; k < 4; ++k) rowBlockMeta[gi * 8 + k] = support[k];
            device float* Jr = J + uint(count) * rowStep;
            float ke = closures[c].cableKeLin[axis];
            float kd = closures[c].cableKdLin[axis];
            float dEff = kd + P.dt * ke;
            if (dEff > 0.0f) {
                float3 dir = qrot(Rp, float3(axis == 0, axis == 1, axis == 2));
                int bodies2[2] = {bodyA, bodyB};
                float signs2[2] = {-1.0f, 1.0f};
                for (int sd = 0; sd < 2; sd++) {
                    int body = bodies2[sd];
                    if (body < 0) continue;
                    int joint = bodyJoint[body];
                    int art = jointArticulation[joint];
                    int slot = (sd == 1 && bodyA >= 0 && art != artA) ? 1 : 0;
                    int artBase = artDofStart[art];
                    device float* Jb = Jr + slot * BLOCK_DOFS;
                    float3 rel = pB - artOrigin[art].xyz;
                    int jj = joint;
                    while (jj >= 0) {
                        int ds = jointQdStart[jj], de = jointQdStart[jj + 1];
                        for (int d = ds; d < de; d++) {
                            const device float* S = jointS + d * 6;
                            float3 v = float3(S[0], S[1], S[2]) + cross(float3(S[3], S[4], S[5]), rel);
                            Jb[d - artBase] += signs2[sd] * dot(dir, v);
                        }
                        jj = jointAncestor[jj];
                    }
                }
                rowMu[gi] = 1.0f / (P.dt * dEff);
                rowTargetVel[gi] = -(ke * eLin[axis]) / dEff;
            } else {
#if STEEL_WARM_CLOSURES
                rowInfo.basis[axis] = 0;
#endif
                rowMu[gi] = 1.0f;
                rowTargetVel[gi] = 0.0f;
            }
            rowBlockMeta[gi * 8 + 5] = c;
            rowType[gi] = ROW_ROTOR;
            rowParent[gi] = closureEnd;
            rowPhi[gi] = 0.0f;
            rowBlockMeta[gi * 8 + 4] = idBase + axis;
            count++;
        }
        float3 jwRows[3] = {ang.JwRow0, ang.JwRow1, ang.JwRow2};
        for (int axis = 0; axis < 3; axis++) {
            BEGIN_ROW();
            int gi = w * MAX_ROWS + count;
            for (int k = 0; k < 4; ++k) rowBlockMeta[gi * 8 + k] = support[k];
            device float* Jr = J + uint(count) * rowStep;
            float ke = closures[c].cableKeAng[axis];
            float kd = closures[c].cableKdAng[axis];
            float3 dir = qrot(Rp, jwRows[axis]);
            float rate = dot(dir, relOmega);
            float2 dahl = hasDahl ? rod_dahl_terms(closures[c].cableDahlStress[axis], 0.0f, dahlLimit, dahlDecay, ke, rate) : float2(0.0f);
            float dEff = kd + P.dt * (ke + dahl.y);
            if (dEff > 0.0f) {
                int bodies2[2] = {bodyA, bodyB};
                float signs2[2] = {-1.0f, 1.0f};
                for (int sd = 0; sd < 2; sd++) {
                    int body = bodies2[sd];
                    if (body < 0) continue;
                    int joint = bodyJoint[body];
                    int art = jointArticulation[joint];
                    int slot = (sd == 1 && bodyA >= 0 && art != artA) ? 1 : 0;
                    int artBase = artDofStart[art];
                    device float* Jb = Jr + slot * BLOCK_DOFS;
                    int jj = joint;
                    while (jj >= 0) {
                        int ds = jointQdStart[jj], de = jointQdStart[jj + 1];
                        for (int d = ds; d < de; d++) {
                            const device float* S = jointS + d * 6;
                            Jb[d - artBase] += signs2[sd] * dot(dir, float3(S[3], S[4], S[5]));
                        }
                        jj = jointAncestor[jj];
                    }
                }
                rowMu[gi] = 1.0f / (P.dt * dEff);
                rowTargetVel[gi] = -(ke * eAng[axis] + dahl.x) / dEff;
            } else {
#if STEEL_WARM_CLOSURES
                rowInfo.basis[3 + axis] = 0;
#endif
                rowMu[gi] = 1.0f;
                rowTargetVel[gi] = 0.0f;
            }
            rowBlockMeta[gi * 8 + 5] = c;
            rowType[gi] = ROW_ROTOR;
            rowParent[gi] = closureEnd;
            rowPhi[gi] = 0.0f;
            rowBlockMeta[gi * 8 + 4] = idBase + 3 + axis;
            count++;
        }
        return;
    }
#endif
    // Same-articulation closures merge into one block (see SteelSolve).
    int artA = bodyA >= 0 ? jointArticulation[bodyJoint[bodyA]] : -1;
    int artB = jointArticulation[bodyJoint[bodyB]];
    float3 originB = artOrigin[artB].xyz;
    float3 relA, relB, gapv;
    bool useRel = false;
    float3 pA = 0, pB = 0;
    if (bodyA < 0) {
        relA = closures[c].rA.xyz - originB;
        relB = (bodyQ[bodyB].p.xyz - originB) + qrot(bodyQ[bodyB].q, closures[c].rB.xyz);
        gapv = relA - relB;
        useRel = true;
    } else if (artA == artB) {
        relA = (bodyQ[bodyA].p.xyz - originB) + qrot(bodyQ[bodyA].q, closures[c].rA.xyz);
        relB = (bodyQ[bodyB].p.xyz - originB) + qrot(bodyQ[bodyB].q, closures[c].rB.xyz);
        gapv = relA - relB;
        useRel = true;
    } else {
        pA = xpoint(bodyQ[bodyA], closures[c].rA.xyz);
        pB = xpoint(bodyQ[bodyB], closures[c].rB.xyz);
        relA = pA;
        relB = pB;
        gapv = pA - pB;
    }
    ulong nzMask0 = 0ull, nzMask1 = 0ull;
    for (int axis = 0; axis < 3; axis++) {
        BEGIN_ROW();
        int gi = w * MAX_ROWS + count;
        device float* Jr = J + uint(count) * rowStep;
        float3 dir = float3(axis == 0, axis == 1, axis == 2);
        int bodies2[2] = {bodyA, bodyB};
        float signs2[2] = {1.0f, -1.0f};
        float3 pts2[2] = {useRel ? relA : pA, useRel ? relB : pB};
        for (int sd = 0; sd < 2; sd++) {
            int body = bodies2[sd];
            if (body < 0)
                continue;
            int joint = bodyJoint[body];
            int art = jointArticulation[joint];
            int slot = (sd == 1 && bodyA >= 0 && art != artA) ? 1 : 0;
            int artBase = artDofStart[art];
            rowBlockMeta[gi * 8 + slot * 2 + 0] = artBase;
            rowBlockMeta[gi * 8 + slot * 2 + 1] = artDofCount[art];
            device float* Jb = Jr + slot * BLOCK_DOFS;
            float3 rel = useRel ? pts2[sd] : (pts2[sd] - artOrigin[art].xyz);
            int jj = joint;
            while (jj >= 0) {
                int ds = jointQdStart[jj], de = jointQdStart[jj + 1];
                for (int d = ds; d < de; d++) {
                    const device float* S = jointS + d * 6;
                    float3 sl = float3(S[0], S[1], S[2]);
                    float3 sa2 = float3(S[3], S[4], S[5]);
                    float3 v = sl + cross(sa2, rel);
                    int ld = d - artBase;
                    Jb[ld] += signs2[sd] * dot(dir, v);
                    if (BLOCK_DOFS <= 64) {
                        if (slot == 0) nzMask0 |= (1ull << uint(ld));
                        else nzMask1 |= (1ull << uint(ld));
                    }
                }
                jj = jointAncestor[jj];
            }
        }
        rowBlockMeta[gi * 8 + 5] = c;
        rowType[gi] = ROW_BILATERAL;
        rowParent[gi] = closureEnd;
        rowTargetVel[gi] = -closures[c].targetLinear[axis];
        rowPhi[gi] = gapv[axis];
        rowBlockMeta[gi * 8 + 4] = idBase + axis;
        count++;
    }
    if (closureRows > 3) {
        float4 qA = bodyA >= 0 ? bodyQ[bodyA].q : float4(0, 0, 0, 1);
        float3 dirs[3] = {float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1)};
        float3 err = 0;
        if (rotationKind == 2) {
            float3 localA = closures[c].hingeAxisA.xyz;
            float3 helper = fabs(localA.z) > 0.9f ? float3(1, 0, 0) : float3(0, 0, 1);
            float3 t1 = normalize(cross(localA, helper));
            dirs[0] = qrot(qA, t1);
            dirs[1] = qrot(qA, cross(localA, t1));
            float3 axisA = qrot(qA, localA);
            float3 axisB = qrot(bodyQ[bodyB].q, closures[c].restRotation.xyz);
            float3 misalignment = cross(axisA, axisB) * (dot(axisA, axisB) < 0 ? -1.0f : 1.0f);
            err = float3(dot(dirs[0], misalignment), dot(dirs[1], misalignment), 0);
        } else {
            float4 desiredB = normalize(qmul(qA, closures[c].restRotation));
            float4 qError = normalize(qmul(bodyQ[bodyB].q, qconj(desiredB)));
            err = 2.0f * (qError.w < 0 ? -qError.xyz : qError.xyz);
        }
        float3 rotorTarget = 0;
#if STEEL_HAS_CLOSURE_ROTORS
        float3 omegaA = bodyA >= 0 ? closureMotion[bodyA * 2].xyz : float3(0);
        float3 omegaB = closureMotion[bodyB * 2].xyz;
        float3 biasA = bodyA >= 0 ? closureMotion[bodyA * 2 + 1].xyz : float3(0);
        float3 biasB = closureMotion[bodyB * 2 + 1].xyz;
        rotorTarget = omegaB - omegaA + P.dt * (cross(omegaA, omegaB) - biasB + biasA);
#endif
        for (int axis = 0; axis < closureRows - 3; axis++) {
            BEGIN_ROW();
            int gi = w * MAX_ROWS + count;
            device float* Jr = J + uint(count) * rowStep;
            float3 dir = dirs[axis];
            int bodies2[2] = {bodyA, bodyB};
            float signs2[2] = {-1.0f, 1.0f};
            for (int sd = 0; sd < 2; sd++) {
                int body = bodies2[sd];
                if (body < 0)
                    continue;
                int joint = bodyJoint[body];
                int art = jointArticulation[joint];
                int slot = (sd == 1 && bodyA >= 0 && art != artA) ? 1 : 0;
                int artBase = artDofStart[art];
                rowBlockMeta[gi * 8 + slot * 2 + 0] = artBase;
                rowBlockMeta[gi * 8 + slot * 2 + 1] = artDofCount[art];
                device float* Jb = Jr + slot * BLOCK_DOFS;
                int jj = joint;
                while (jj >= 0) {
                    int ds = jointQdStart[jj], de = jointQdStart[jj + 1];
                    for (int d = ds; d < de; d++) {
                        const device float* S = jointS + d * 6;
                        float3 sa2 = float3(S[3], S[4], S[5]);
                        int ld = d - artBase;
                        Jb[ld] += signs2[sd] * dot(dir, sa2);
                        if (BLOCK_DOFS <= 64) {
                            if (slot == 0) nzMask0 |= (1ull << uint(ld));
                            else nzMask1 |= (1ull << uint(ld));
                        }
                    }
                    jj = jointAncestor[jj];
                }
            }
            rowBlockMeta[gi * 8 + 5] = c;
            rowType[gi] = impedance > 0 ? ROW_ROTOR : ROW_BILATERAL;
            rowParent[gi] = closureEnd;
            if (impedance > 0) {
                rowMu[gi] = 1.0f / impedance;
                rowTargetVel[gi] = (armature / impedance) * rotorTarget[axis];
            } else {
                // The angular rows measure omega(B) - omega(A); the linear
                // rows measure the anchor of A minus that of B.
                rowTargetVel[gi] = dot(dir, closures[c].targetAngular.xyz);
                rowPhi[gi] = err[axis];
            }
            rowBlockMeta[gi * 8 + 4] = idBase + 3 + axis;
            count++;
        }
    }

    // Stage 1 closure row robustness (Newton PRs #84, #98, #101):
    // eigenbasis rotation + unit normalization + finite normalized phi clamp (0.5).
    const int activeCount = impedance > 0 ? min(closureRows, 3) : closureRows;
    rowInfo.scale0 = float4(1.0f);
    rowInfo.scale1 = float4(1.0f, 1.0f, 0.0f, 0.0f);
    const int g0 = int(w) * MAX_ROWS + closureStart;
    const int w0 = rowBlockMeta[g0 * 8 + 1];
    const int w1 = rowBlockMeta[g0 * 8 + 2] >= 0 ? rowBlockMeta[g0 * 8 + 3] : 0;
    constexpr float kClosurePhiMax = 0.5f;
    // Helper macro: iterate only over touched DOF indices when BLOCK_DOFS <= 64.
#define CLOS_FOR_EACH_DOF(SLOT, WIDTH, ...) \
    if (BLOCK_DOFS <= 64) { \
        ulong _mask = (SLOT) == 0 ? nzMask0 : nzMask1; \
        while (_mask != 0ull) { \
            int d = int(ctz(_mask)); \
            _mask &= _mask - 1ull; \
            __VA_ARGS__ \
        } \
    } else { \
        for (int d = 0; d < (WIDTH); d++) { __VA_ARGS__ } \
    }
    if (P.closureEigenbasis != 0u && activeCount > 0) {
        float rowNormSq[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int groupCount = activeCount == 6 ? 2 : 1;
        int normFilled = groupCount * 3;
        for (int grp = 0; grp < groupCount; grp++) {
            const int b0 = closureStart + grp * 3;
            float g6[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int slot = 0; slot < 2; slot++) {
                const int width = slot == 0 ? w0 : w1;
                if (width <= 0) continue;
                const int off = slot * BLOCK_DOFS;
                device float* J0 = J + uint(b0) * rowStep + off;
                device float* J1 = J + uint(b0 + 1) * rowStep + off;
                device float* J2 = J + uint(b0 + 2) * rowStep + off;
                CLOS_FOR_EACH_DOF(slot, width, {
                    float x0 = J0[d], x1 = J1[d], x2 = J2[d];
                    g6[0] += x0 * x0; g6[1] += x1 * x1; g6[2] += x2 * x2;
                    g6[3] += x0 * x1; g6[4] += x0 * x2; g6[5] += x1 * x2;
                })
            }
            float a_[3][3] = {{g6[0], g6[3], g6[4]}, {g6[3], g6[1], g6[5]}, {g6[4], g6[5], g6[2]}};
            float V_[3][3] = {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
            for (int sw = 0; sw < 6; sw++) {
                for (int pr = 0; pr < 3; pr++) {
                    int p = pr == 2 ? 1 : 0, q = pr == 0 ? 1 : 2;
                    float apq = a_[p][q];
                    if (apq == 0.f || fabs(apq) <= 1.0e-30f * (fabs(a_[p][p]) + fabs(a_[q][q]))) continue;
                    float th = (a_[q][q] - a_[p][p]) / (2.f * apq);
                    float t = fabs(th) > 1.0e15f ? 0.5f / th : copysign(1.f, th) / (fabs(th) + sqrt(th * th + 1.f));
                    float cs = 1.f / sqrt(t * t + 1.f), sn = t * cs;
                    for (int k = 0; k < 3; k++) { float x = a_[k][p], y = a_[k][q]; a_[k][p] = cs * x - sn * y; a_[k][q] = sn * x + cs * y; }
                    for (int k = 0; k < 3; k++) { float x = a_[p][k], y = a_[q][k]; a_[p][k] = cs * x - sn * y; a_[q][k] = sn * x + cs * y; }
                    for (int k = 0; k < 3; k++) { float x = V_[k][p], y = V_[k][q]; V_[k][p] = cs * x - sn * y; V_[k][q] = sn * x + cs * y; }
                }
            }
            int o_[3] = {0, 1, 2};
            if (a_[o_[1]][o_[1]] > a_[o_[0]][o_[0]]) { int tmp = o_[0]; o_[0] = o_[1]; o_[1] = tmp; }
            if (a_[o_[2]][o_[2]] > a_[o_[1]][o_[1]]) { int tmp = o_[1]; o_[1] = o_[2]; o_[2] = tmp; }
            if (a_[o_[1]][o_[1]] > a_[o_[0]][o_[0]]) { int tmp = o_[0]; o_[0] = o_[1]; o_[1] = tmp; }
            float E[3][3];
            for (int r = 0; r < 3; r++) {
                float x0 = V_[0][o_[r]], x1 = V_[1][o_[r]], x2 = V_[2][o_[r]];
                float best = x0;
                if (fabs(x1) > fabs(best)) best = x1;
                if (fabs(x2) > fabs(best)) best = x2;
                float sg = best < 0.f ? -1.f : 1.f;
                E[r][0] = sg * x0; E[r][1] = sg * x1; E[r][2] = sg * x2;
            }
            float m11 = 0.f, m22 = 0.f, m12 = 0.f;
            for (int slot = 0; slot < 2; slot++) {
                const int width = slot == 0 ? w0 : w1;
                if (width <= 0) continue;
                const int off = slot * BLOCK_DOFS;
                device float* J0 = J + uint(b0) * rowStep + off;
                device float* J1 = J + uint(b0 + 1) * rowStep + off;
                device float* J2 = J + uint(b0 + 2) * rowStep + off;
                CLOS_FOR_EACH_DOF(slot, width, {
                    float x0 = J0[d], x1 = J1[d], x2 = J2[d];
                    float y1 = E[1][0] * x0 + E[1][1] * x1 + E[1][2] * x2;
                    float y2 = E[2][0] * x0 + E[2][1] * x1 + E[2][2] * x2;
                    m11 += y1 * y1; m22 += y2 * y2; m12 += y1 * y2;
                })
            }
            float th2 = (m12 == 0.f && m11 == m22) ? 0.f : 0.5f * atan2(2.f * m12, m11 - m22);
            float c2 = cos(th2), s2 = sin(th2);
            for (int q = 0; q < 3; q++) {
                float u = E[1][q], v = E[2][q];
                E[1][q] = c2 * u + s2 * v;
                E[2][q] = -s2 * u + c2 * v;
            }
#if STEEL_WARM_CLOSURES
            for (int r = 0; r < 3; ++r)
                rowInfo.basis[grp * 3 + r] = float3(E[r][0], E[r][1], E[r][2]);
#endif
            float n0 = 0.f, n1 = 0.f, n2 = 0.f;
            for (int slot = 0; slot < 2; slot++) {
                const int width = slot == 0 ? w0 : w1;
                if (width <= 0) continue;
                const int off = slot * BLOCK_DOFS;
                device float* J0 = J + uint(b0) * rowStep + off;
                device float* J1 = J + uint(b0 + 1) * rowStep + off;
                device float* J2 = J + uint(b0 + 2) * rowStep + off;
                CLOS_FOR_EACH_DOF(slot, width, {
                    float x0 = J0[d], x1 = J1[d], x2 = J2[d];
                    float y0 = E[0][0] * x0 + E[0][1] * x1 + E[0][2] * x2;
                    float y1 = E[1][0] * x0 + E[1][1] * x1 + E[1][2] * x2;
                    float y2 = E[2][0] * x0 + E[2][1] * x1 + E[2][2] * x2;
                    J0[d] = y0;
                    J1[d] = y1;
                    J2[d] = y2;
                    n0 += y0 * y0;
                    n1 += y1 * y1;
                    n2 += y2 * y2;
                })
            }
            rowNormSq[grp * 3 + 0] = n0;
            rowNormSq[grp * 3 + 1] = n1;
            rowNormSq[grp * 3 + 2] = n2;
            const int gb = int(w) * MAX_ROWS + b0;
            float p0 = rowPhi[gb], p1 = rowPhi[gb + 1], p2 = rowPhi[gb + 2];
            float t0 = rowTargetVel[gb], t1 = rowTargetVel[gb + 1], t2 = rowTargetVel[gb + 2];
            for (int i = 0; i < 3; i++) {
                float e0 = E[i][0], e1 = E[i][1], e2 = E[i][2];
                rowPhi[gb + i] = (e0 != 0.f ? e0 * p0 : 0.f) + (e1 != 0.f ? e1 * p1 : 0.f) + (e2 != 0.f ? e2 * p2 : 0.f);
                rowTargetVel[gb + i] = (e0 != 0.f ? e0 * t0 : 0.f) + (e1 != 0.f ? e1 * t1 : 0.f) + (e2 != 0.f ? e2 * t2 : 0.f);
            }
        }
        if (rotationKind == 2 && activeCount == 5) {
            const int b3 = closureStart + 3, b4 = closureStart + 4;
            float th = 0.f;
            for (int pass = 0; pass < 2; pass++) {
                float c1 = pass == 0 ? 1.f : cos(th), s1 = pass == 0 ? 0.f : sin(th);
                float h00 = 0.f, h11 = 0.f, h01 = 0.f;
                for (int slot = 0; slot < 2; slot++) {
                    const int width = slot == 0 ? w0 : w1;
                    if (width <= 0) continue;
                    const int off = slot * BLOCK_DOFS;
                    device float* J3 = J + uint(b3) * rowStep + off;
                    device float* J4 = J + uint(b4) * rowStep + off;
                    CLOS_FOR_EACH_DOF(slot, width, {
                        float r3 = J3[d], r4 = J4[d];
                        float x3 = pass == 0 ? r3 : (c1 * r3 + s1 * r4);
                        float x4 = pass == 0 ? r4 : (-s1 * r3 + c1 * r4);
                        h00 += x3 * x3; h11 += x4 * x4; h01 += x3 * x4;
                    })
                }
                if (h01 != 0.f || h00 != h11) th += 0.5f * atan2(2.f * h01, h00 - h11);
            }
            float cs = cos(th), sn = sin(th);
#if STEEL_WARM_CLOSURES
            rowInfo.basis[3] = float3(cs, sn, 0);
            rowInfo.basis[4] = float3(-sn, cs, 0);
#endif
            float n3 = 0.f, n4 = 0.f;
            for (int slot = 0; slot < 2; slot++) {
                const int width = slot == 0 ? w0 : w1;
                if (width <= 0) continue;
                const int off = slot * BLOCK_DOFS;
                device float* J3 = J + uint(b3) * rowStep + off;
                device float* J4 = J + uint(b4) * rowStep + off;
                CLOS_FOR_EACH_DOF(slot, width, {
                    float r3 = J3[d], r4 = J4[d];
                    float y3 = cs * r3 + sn * r4;
                    float y4 = -sn * r3 + cs * r4;
                    J3[d] = y3;
                    J4[d] = y4;
                    n3 += y3 * y3;
                    n4 += y4 * y4;
                })
            }
            rowNormSq[3] = n3;
            rowNormSq[4] = n4;
            normFilled = 5;
            const int g3 = int(w) * MAX_ROWS + b3, g4 = int(w) * MAX_ROWS + b4;
            float p3 = rowPhi[g3], p4 = rowPhi[g4];
            float t3 = rowTargetVel[g3], t4 = rowTargetVel[g4];
            rowPhi[g3] = (cs != 0.f ? cs * p3 : 0.f) + (sn != 0.f ? sn * p4 : 0.f);
            rowPhi[g4] = (sn != 0.f ? -sn * p3 : 0.f) + (cs != 0.f ? cs * p4 : 0.f);
            rowTargetVel[g3] = (cs != 0.f ? cs * t3 : 0.f) + (sn != 0.f ? sn * t4 : 0.f);
            rowTargetVel[g4] = (sn != 0.f ? -sn * t3 : 0.f) + (cs != 0.f ? cs * t4 : 0.f);
        }
        // Two-part floor (|J|^2 > 1e-8 and |J|^2 > (1e-4)^2 * groupMax; slightly tighter than
        // Newton's 1e-5 CONNECT_ROW_REL_TOL to reliably zero float32 roundoff in redundant/planar
        // directions under tilted rotations without discarding valid short lever arms).
        constexpr float kClosureAbsNormSqFloor = 1.0e-8f;
        constexpr float kClosureRelNormSqTol = 1.0e-8f;
        for (int r = normFilled; r < activeCount; r++) {
            const int rowIdx = closureStart + r;
            float normSq = 0.f;
            for (int slot = 0; slot < 2; slot++) {
                const int width = slot == 0 ? w0 : w1;
                if (width <= 0) continue;
                device float* Jr = J + uint(rowIdx) * rowStep + slot * BLOCK_DOFS;
                CLOS_FOR_EACH_DOF(slot, width, { normSq += Jr[d] * Jr[d]; })
            }
            rowNormSq[r] = normSq;
        }
        for (int r = 0; r < activeCount; r++) {
            const int rowIdx = closureStart + r;
            const int gi = int(w) * MAX_ROWS + rowIdx;
            const float normSq = rowNormSq[r];
            float gmax = normSq;
            if (r < 3) {
                for (int k = 0; k < min(3, activeCount); k++) gmax = max(gmax, rowNormSq[k]);
            } else if (activeCount == 6) {
                for (int k = 3; k < 6; k++) gmax = max(gmax, rowNormSq[k]);
            } else if (activeCount == 5) {
                for (int k = 3; k < 5; k++) gmax = max(gmax, rowNormSq[k]);
            }
            if (isfinite(normSq) && normSq > kClosureAbsNormSqFloor && normSq > kClosureRelNormSqTol * gmax) {
                float inv = rsqrt(normSq);
                for (int slot = 0; slot < 2; slot++) {
                    const int width = slot == 0 ? w0 : w1;
                    if (width <= 0) continue;
                    device float* Jr = J + uint(rowIdx) * rowStep + slot * BLOCK_DOFS;
                    CLOS_FOR_EACH_DOF(slot, width, { Jr[d] *= inv; })
                }
                float sp = rowPhi[gi] * inv;
                rowPhi[gi] = isfinite(sp) ? clamp(sp, -kClosurePhiMax, kClosurePhiMax) : sp;
                rowTargetVel[gi] *= inv;
                if (r < 4) rowInfo.scale0[r] = inv; else rowInfo.scale1[r - 4] = inv;
            } else {
                for (int slot = 0; slot < 2; slot++) {
                    const int width = slot == 0 ? w0 : w1;
                    if (width <= 0) continue;
                    device float* Jr = J + uint(rowIdx) * rowStep + slot * BLOCK_DOFS;
                    CLOS_FOR_EACH_DOF(slot, width, { Jr[d] = 0.f; })
                }
                rowPhi[gi] = 0.f;
                rowTargetVel[gi] = 0.f;
                if (r < 4) rowInfo.scale0[r] = 0.f; else rowInfo.scale1[r - 4] = 0.f;
            }
        }
    } else if (activeCount > 0) {
        for (int r = 0; r < activeCount; r++) {
            const int rowIdx = closureStart + r;
            const int gi = int(w) * MAX_ROWS + rowIdx;
            float normSq = 0.f;
            for (int slot = 0; slot < 2; slot++) {
                const int width = slot == 0 ? w0 : w1;
                if (width <= 0) continue;
                device float* Jr = J + uint(rowIdx) * rowStep + slot * BLOCK_DOFS;
                CLOS_FOR_EACH_DOF(slot, width, { normSq += Jr[d] * Jr[d]; })
            }
            float p = rowPhi[gi];
            if (isfinite(normSq) && normSq > 1.0e-16f && isfinite(p)) {
                float cap = kClosurePhiMax * sqrt(normSq);
                rowPhi[gi] = clamp(p, -cap, cap);
            }
        }
    }
#undef CLOS_FOR_EACH_DOF
}

kernel void steel_build_rows(constant Params& P [[buffer(0)]],
                             const device XForm* bodyQ [[buffer(1)]],
                             device int* rowBlockMeta [[buffer(2)]], // 8 ints/row (+identity)
                             const device int* jointType [[buffer(3)]],
                             const device int* jointQStart [[buffer(4)]],
                             const device int* jointQdStart [[buffer(5)]],
                             const device int* jointAncestor [[buffer(6)]],
                             const device int* jointArticulation [[buffer(7)]],
                             const device int* worldJointStart [[buffer(8)]], // CSR world→joints
                             const device int* artDofStart [[buffer(29)]],
                             const device int* artDofCount [[buffer(30)]],
                             const device float* dofParams [[buffer(9)]], // packed (see K1)
#if STEEL_HAS_CABLE_CLOSURES
                             device ClosureGPU* closures [[buffer(10)]],
#else
                             const device ClosureGPU* closures [[buffer(10)]],
#endif
                             const device int* closureWorldStart [[buffer(11)]],
                             const device float* q [[buffer(12)]],
                             const device float* vHat [[buffer(13)]], // predictor gates vel-limit rows
                             const device float* controls [[buffer(14)]],
                             device ClosureRowInfo* closureRowStart [[buffer(15)]],
#if STEEL_HAS_CLOSURE_ROTORS
                             const device float4* closureMotion [[buffer(16)]],
#endif
#if STEEL_HAS_MIMICS
                             const device int4* mimics [[buffer(17)]],
#endif
                             const device float4* artOrigin [[buffer(18)]],
                             const device float* jointS [[buffer(19)]],
                             const device int* bodyJoint [[buffer(20)]], // body → its joint
                             device float* rowJ [[buffer(21)]],
                             device float* rowPhi [[buffer(22)]],
                             device float* rowMu [[buffer(23)]],
                             device float* rowRest [[buffer(24)]],
                             device float* rowTargetVel [[buffer(25)]],
                             device int* rowType [[buffer(26)]],
                             device int* rowParent [[buffer(27)]],
                             device int* rowCount [[buffer(28)]],
                             uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount)
        return;
    const uint rowStep = P.worldCount * ROW_STRIDE;
    device float* J = rowJ + w * ROW_STRIDE;
    const int rowLimit = min(int(P.mappedMaxRows), int(STEEL_DENSE_CAP));
    int count = 0;
    int demanded = 0;

#if STEEL_HAS_MIMICS
    int2 mimicRange = mimics[w].xy;
    for (int k = 0; k < mimicRange.y; k++) {
        demanded++;
        if (count >= rowLimit)
            continue;
        int4 dofs = mimics[mimicRange.x + 2 * k];
        if (dofs.w >= 0 && (artOrigin[dofs.z].w < -0.5f || artOrigin[dofs.w].w < -0.5f))
            continue;
        if (dofs.w < 0) {
            BEGIN_ROW();
            rowType[w * MAX_ROWS + count] = ROW_MIMIC;
            count++;
            continue;
        }
        int4 coordinates = mimics[mimicRange.x + 2 * k + 1];
        float scale = as_type<float>(coordinates.w);
        int followerBase = artDofStart[dofs.z], leaderBase = artDofStart[dofs.w];
        int slot = dofs.z == dofs.w ? 0 : 1;
        BEGIN_ROW();
        int gi = w * MAX_ROWS + count;
        rowBlockMeta[gi * 8] = followerBase;
        rowBlockMeta[gi * 8 + 1] = artDofCount[dofs.z];
        rowBlockMeta[gi * 8 + 2 * slot] = leaderBase;
        rowBlockMeta[gi * 8 + 2 * slot + 1] = artDofCount[dofs.w];
        device float* Jr = J + uint(count) * rowStep;
        Jr[dofs.x - followerBase] = 1.0f;
        Jr[slot * BLOCK_DOFS + dofs.y - leaderBase] = -scale;
        rowType[gi] = ROW_MIMIC;
        rowPhi[gi] = q[coordinates.x] - as_type<float>(coordinates.z) - scale * q[coordinates.y];
        count++;
    }
#endif

    // 1. joint position limits
    for (int j = worldJointStart[w]; j < worldJointStart[w + 1]; j++) {
        int t = jointType[j];
        if (!steel_scalar_dofs(t))
            continue;
        int ds = jointQdStart[j], cs = jointQStart[j];
        int art = jointArticulation[j];
        if (artOrigin[art].w < -0.5f)
            continue;
        int artBase = artDofStart[art];
        int artWidth = artDofCount[art];
        int de = steel_scalar_end(ds, jointQdStart[j + 1]);
        for (int d = ds; d < de; ++d) {
            float qv = q[cs + d - ds];
            float lower = dofParams[5 * P.dofCount + d];
            float upper = dofParams[6 * P.dofCount + d];
            // Newton's speed-aware gate (infinite gap: every finite limit).
            float speed = vHat[d];
            float reach = P.limitGap + (P.limitSpeedScale > 0 ? P.limitSpeedScale * P.dt * fabs(speed) : 0.0f);
            for (int side = 0; side < 2; side++) {
                float bound = side == 0 ? lower : upper;
                if (!isfinite(bound))
                    continue;
                float phi = side == 0 ? qv - lower : upper - qv;
                if (isfinite(reach) && phi > reach)
                    continue;
                demanded++;
                if (count >= rowLimit)
                    continue;
                BEGIN_ROW_SLOT0(artWidth);
                int gi = w * MAX_ROWS + count;
                rowBlockMeta[gi * 8 + 0] = artBase;
                rowBlockMeta[gi * 8 + 1] = artWidth;
                J[uint(count) * rowStep + d - artBase] = side == 0 ? 1.0f : -1.0f;
                rowType[gi] = ROW_JOINT_LIMIT;
                rowPhi[gi] = phi;
                count++;
            }
        }
    }

    // Finite drives: implicit PD with an actual force/torque impulse bound.
    for (int j = worldJointStart[w]; j < worldJointStart[w + 1]; j++) {
        int t = jointType[j];
        if (!steel_scalar_dofs(t))
            continue;
        int ds = jointQdStart[j], cs = jointQStart[j];
        int art = jointArticulation[j];
        if (artOrigin[art].w < -0.5f)
            continue;
        int artBase = artDofStart[art];
        for (int d = ds; d < steel_scalar_end(ds, jointQdStart[j + 1]); ++d) {
            float cap = dofParams[3 * P.dofCount + d];
            float ke = dofParams[P.dofCount + d];
            float kd = dofParams[2 * P.dofCount + d];
            float gain = ke * P.dt + kd;
            if (!isfinite(cap) || cap <= 0 || gain <= 0)
                continue;
            demanded++;
            if (count >= rowLimit)
                continue;
            float error = controls[d] - q[cs + d - ds];

            int artWidth = artDofCount[art];
            BEGIN_ROW_SLOT0(artWidth);
            int gi = w * MAX_ROWS + count;
            rowBlockMeta[gi * 8] = artBase;
            rowBlockMeta[gi * 8 + 1] = artWidth;
            (J + uint(count) * rowStep)[d - artBase] = 1.0f;
            rowType[gi] = ROW_DRIVE;
#if STEEL_DRIVE_VELOCITY_LIMITS
            if (P.clampsDrivenVelocities) rowBlockMeta[gi * 8 + 5] = as_type<int>(dofParams[4 * P.dofCount + d]);
#endif
            rowMu[gi] = 1.0f / (P.dt * gain);
            rowRest[gi] = P.dt * cap;
            rowTargetVel[gi] = (ke * error + kd * controls[P.dofCount + d]) / gain;
            count++;
        }
    }

    // Dry joint friction (SteelSolve.buildRows): one cold-started row per DOF
    // of a prismatic, revolute or ball joint, bounded by friction * dt.
    for (int j = worldJointStart[w]; j < worldJointStart[w + 1]; j++) {
        int t = jointType[j];
        if (!steel_scalar_dofs(t) && t != JOINT_BALL)
            continue;
        int art = jointArticulation[j];
        if (artOrigin[art].w < -0.5f)
            continue;
        int artBase = artDofStart[art];
        for (int d = jointQdStart[j]; d < jointQdStart[j + 1]; d++) {
            float friction = dofParams[DOF_JOINT_FRICTION * P.dofCount + d];
            if (!(friction >= 0) || !isfinite(friction))
                continue;
#if STEEL_HAS_JOINT_FRICTION_LOAD
            float coefficient = dofParams[DOF_FRICTION_LOAD * P.dofCount + d];
            if (coefficient > 0 && isfinite(coefficient))
                friction = min(friction + coefficient * vHat[P.dofCount + d], FLT_MAX);
#endif
            if (!(friction > 0))
                continue;
            demanded++;
            if (count >= rowLimit)
                continue;
            int artWidth = artDofCount[art];
            BEGIN_ROW_SLOT0(artWidth);
            int gi = w * MAX_ROWS + count;
            rowBlockMeta[gi * 8] = artBase;
            rowBlockMeta[gi * 8 + 1] = artWidth;
            (J + uint(count) * rowStep)[d - artBase] = 1.0f;
            rowType[gi] = ROW_JOINT_FRICTION;
            rowRest[gi] = min(friction * P.dt, FLT_MAX);
            count++;
        }
    }

    // Closure blocks, in world order.
    for (int c = closureWorldStart[w]; c < closureWorldStart[w + 1]; c++) {
        closureRowStart[c].meta.x = int(w);
        closureRowStart[c].meta.y = -1;
        if (closureRowStart[c].meta.w != 0)
            continue;
        if (closures[c].hingeAxisA.w != 0)
            continue;
        {
            const int cbA = closures[c].meta.x, cbB = closures[c].meta.y;
            if ((cbA >= 0 && artOrigin[jointArticulation[bodyJoint[cbA]]].w < -0.5f)
                || (cbB >= 0 && artOrigin[jointArticulation[bodyJoint[cbB]]].w < -0.5f))
                continue;
        }
#if STEEL_HAS_BREAKABLE_CLOSURES
        if (closures[c].fracture.x >= 0 && closures[c].fracture.z != 0)
            continue;
#endif
        float impedance = 0;
#if STEEL_HAS_CLOSURE_ROTORS
        impedance = closures[c].fracture.w + P.dt * closures[c].rA.w;
#endif
        int n = steel_closure_row_count(closures[c].meta.z, impedance);
        demanded += n;
        if (count + n > rowLimit)
            continue;
        closureRowStart[c].meta.y = count;
        // For a single multi-loop world, reserve in the usual order and let
        // steel_fill_closure_rows populate the disjoint ranges in parallel.
#if STEEL_DEFER_SINGLE_WORLD_CLOSURES
        count += n;
        continue;
#else
        if (P.worldCount == 1 && closureWorldStart[1] > 1) {
            count += n;
            continue;
        }
        steel_write_closure_rows(c, count, w, P, bodyQ, rowBlockMeta, jointQdStart, jointAncestor, jointArticulation,
                                 artDofStart, artDofCount, closures,
#if STEEL_HAS_CLOSURE_ROTORS
                                 closureMotion,
#endif
                                 artOrigin, jointS, bodyJoint, rowJ, rowPhi, rowMu, rowRest, rowTargetVel, rowType,
                                 rowParent, closureRowStart[c]);
        count += n;
#endif
    }

    // Contacts and velocity-limit rows are appended by steel_pair_scan /
    // steel_pair_fill (parallel over pairs); this kernel's rowCount is the
    // limits+closures prefix they build on.
#undef BEGIN_ROW
    rowCount[w] = count;
    rowCount[P.worldCount + w] = demanded;
    rowCount[2 * P.worldCount + w] = 0; // impact event flag
    if (P.mappedMaxRows < MAX_ROWS && demanded > int(P.mappedMaxRows)) {
        atomic_fetch_max_explicit((device atomic_int*)(rowCount + 4 * P.worldCount), demanded, memory_order_relaxed);
        atomic_fetch_min_explicit((device atomic_uint*)(rowCount + 4 * P.worldCount + 1), P.stepIndex, memory_order_relaxed);
    }
}

// Single-world latency path. Reuse the build_rows bindings and exact
// arithmetic. A negative start means disabled, fractured or over capacity.
kernel void steel_fill_closure_rows(constant Params& P [[buffer(0)]],
                             const device XForm* bodyQ [[buffer(1)]],
                             device int* rowBlockMeta [[buffer(2)]], // 8 ints/row (+identity)
                             const device int* jointQdStart [[buffer(5)]],
                             const device int* jointAncestor [[buffer(6)]],
                             const device int* jointArticulation [[buffer(7)]],
                             const device int* artDofStart [[buffer(29)]],
                             const device int* artDofCount [[buffer(30)]],
                             device ClosureGPU* closures [[buffer(10)]],
                             device ClosureRowInfo* closureRowStart [[buffer(15)]],
#if STEEL_HAS_CLOSURE_ROTORS
                             const device float4* closureMotion [[buffer(16)]],
#endif
                             const device float4* artOrigin [[buffer(18)]],
                             const device float* jointS [[buffer(19)]],
                             const device int* bodyJoint [[buffer(20)]], // body → its joint
                             device float* rowJ [[buffer(21)]],
                             device float* rowPhi [[buffer(22)]],
                             device float* rowMu [[buffer(23)]],
                             device float* rowRest [[buffer(24)]],
                             device float* rowTargetVel [[buffer(25)]],
                             device int* rowType [[buffer(26)]],
                             device int* rowParent [[buffer(27)]],
                             uint c [[thread_position_in_grid]]) {
    const uint w = 0;
    const int count = closureRowStart[c].meta.y;
    if (count < 0)
        return;
    steel_write_closure_rows(c, count, w, P, bodyQ, rowBlockMeta, jointQdStart, jointAncestor, jointArticulation,
                             artDofStart, artDofCount, closures,
#if STEEL_HAS_CLOSURE_ROTORS
                             closureMotion,
#endif
                             artOrigin, jointS, bodyJoint, rowJ, rowPhi, rowMu, rowRest, rowTargetVel, rowType,
                             rowParent, closureRowStart[c]);
}

// Keep the event-time calculation in sync with SteelImpact.swift. Position
// advances with displacement/dt; stored velocity uses the terminal target.
// Newton's restitution under SteelImpactModel.steelBias (SteelImpact.swift
// steelSteelRebound).
inline bool steel_rebound(
    float gap, float start, float incident, float restitution, float dt, float threshold, thread float& rebound) {
    if (!(restitution > 0) || !(start < -threshold))
        return false;
    bool fires = gap <= END_GAP_SLOP || gap + dt * incident <= END_GAP_SLOP;
    rebound = -restitution * start;
    return fires;
}

#ifndef STEEL_RECORD_PULLBACK
#define STEEL_RECORD_PULLBACK 0
#endif
struct SteelImpactTarget {
    float2 velocity;
    bool hasRebound;
};
template <bool Differentiate = false>
inline bool steel_impact_targets(
    float gap, float start, float predicted, float e, float dt, float threshold, thread SteelImpactTarget& targets,
    thread float3* slopes = nullptr) {
    // Differentiate gap and the two incoming speeds at fixed material and timestep.
    // The ordinary response specializes away the derivative arithmetic.
    float phi = gap;
    if (phi < 0 && start >= 0)
        return false;
    float a = (predicted - start) / dt;
    float discriminant = start * start - 2 * a * phi;
    if (discriminant < 0)
        return false;
    float speed = sqrt(discriminant);
    float denominator = speed - start;
    float impactTime;
    if (phi == 0 && start < 0)
        impactTime = 0;
    else if (denominator > 0)
        impactTime = 2 * phi / denominator;
    else if (a < 0 && start > 0)
        impactTime = -2 * start / a;
    else
        return false;
    if (!(impactTime >= -dt && impactTime <= dt && start + a * impactTime < 0))
        return false;
    float3 dGap(1, 0, 0), dStart(0, 1, 0), dA(0, -1 / dt, 1 / dt);
    float3 dSpeed, dRemaining, dBounce;
    if (Differentiate) {
        // Implicit derivative of gap + start*t + a*t²/2 = 0 on the approaching root.
        float3 dTime = -(dGap + impactTime * dStart + (0.5f * impactTime * impactTime) * dA)
                       / (start + a * impactTime);
        dSpeed = -(dStart + impactTime * dA + a * dTime);
        dRemaining = -dTime;
    }
    e = speed > threshold ? e : 0;
    if (e == 0 && impactTime < 0)
        return false;
    targets.hasRebound = e > 0;
    float remaining = dt - impactTime;
    float bounce = e * speed;
    if (Differentiate)
        dBounce = e * dSpeed;
    if (a < 0 && remaining > -2 * bounce / a) {
        float flight = -2 * bounce / a;
        float3 dFlight;
        if (Differentiate)
            dFlight = (-2 * dBounce - flight * dA) / a;
        if (e >= 1) {
            if (Differentiate)
                dRemaining -= floor(remaining / flight) * dFlight;
            remaining = fmod(remaining, flight);
        } else {
            float total = flight / (1 - e);
            if (remaining >= total) {
                targets.velocity = float2(-phi / dt, 0);
                if (Differentiate) {
                    slopes[0] = -dGap / dt;
                    slopes[1] = 0;
                }
                return true;
            }
            float n = max(0.0f, floor(log(1 - remaining / total) / log(e)));
            float scale = pow(e, n);
            if (Differentiate) {
                // The integer count of completed flights is constant within this event branch.
                dRemaining -= ((1 - scale) / (1 - e)) * dFlight;
                dBounce *= scale;
            }
            remaining -= total * (1 - scale);
            bounce *= scale;
        }
    }
    float endGap = max(0.0f, bounce * remaining + 0.5f * a * remaining * remaining);
    targets.velocity = float2((endGap - phi) / dt, bounce + a * remaining);
    if (Differentiate) {
        float3 dEndGap = remaining * dBounce + targets.velocity.y * dRemaining + (0.5f * remaining * remaining) * dA;
        slopes[0] = ((endGap > 0 ? dEndGap : float3(0)) - dGap) / dt;
        slopes[1] = dBounce + remaining * dA + a * dRemaining;
    }
    return true;
}

// K3b — per-pair contact row demand (parallel).
// One contact row along `direction`: the Jacobian at points[0] on bodies[0]
// (sign +1) and points[1] on bodies[1] (sign -1) by walking each body's chain,
// the body ids for the propagation response, and every other row field reset. Shared by steel_pair_fill's point rows and the Newton
// friction-patch rows.
// Octahedral unit-vector encoding into 32 bits (16 bits/axis, < 1e-4 angular error) for pinch block normal storage.
inline uint steel_pinch_encode_normal(float3 n) {
    float l1 = fabs(n.x) + fabs(n.y) + fabs(n.z);
    if (l1 <= 1e-20f)
        return 0u;
    float2 p = n.xy / l1;
    if (n.z < 0.0f) {
        float2 s = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = (1.0f - fabs(p.yx)) * s;
    }
    uint qx = uint(clamp(round((p.x * 0.5f + 0.5f) * 65535.0f), 0.0f, 65535.0f));
    uint qy = uint(clamp(round((p.y * 0.5f + 0.5f) * 65535.0f), 0.0f, 65535.0f));
    return (qx & 0xFFFFu) | ((qy & 0xFFFFu) << 16u);
}

template<bool paired = false>
inline void steel_contact_row(constant Params& P,
                              uint w,
                              int count,
                              thread const int* bodies,
                              thread const float3* points,
                              float3 direction,
                              const device int* bodyJoint,
                              const device int* jointArticulation,
                              const device int* jointQdStart,
                              const device int* jointAncestor,
                              const device int* artDofStart,
                              const device int* artDofCount,
                              const device float4* artOrigin,
                              const device float* jointS,
                              device int* rowBlockMeta,
                              device float* rowJ,
                              device float* rowPhi,
                              device float* rowMu,
                              device float* rowRest,
                              device float* rowTargetVel,
                              device int* rowParent,
                              device int2* rowBodies,
                              bool angular = false, float3 secondDirection = float3(0)) {
    // angular: a pure angular row about `direction` (Newton's free-rigid
    // rolling and spin rows), J = [0, axis] on A and [0, -axis] on B.
    const float signs[2] = {1.0f, -1.0f};
    int artA = bodies[0] >= 0 ? jointArticulation[bodyJoint[bodies[0]]] : -1;
    int artB = bodies[1] >= 0 ? jointArticulation[bodyJoint[bodies[1]]] : -1;
    bool sameArt = artA >= 0 && artA == artB;
    uint gi = w * MAX_ROWS + count;
    for (uint k = 0; k < (paired ? 2u : 1u); ++k) {
        const uint r = gi + k;
        device float* Jr = rowJ + steel_row_slot(w, uint(count) + k, P.worldCount) * ROW_STRIDE;
        // Ordinary row consumers use metadata widths. Clear each populated slot
        // once before either side accumulates, including same-articulation pairs.
        int firstWidth = artA >= 0 ? artDofCount[artA] : (artB >= 0 ? artDofCount[artB] : 0);
        int secondWidth = artA >= 0 && artB >= 0 && !sameArt ? artDofCount[artB] : 0;
        for (int d = 0; d < firstWidth; d++)
            Jr[d] = 0;
        for (int d = 0; d < secondWidth; d++)
            Jr[BLOCK_DOFS + d] = 0;
        if (P.propagation || P.pinchBlocks) {
            rowBodies[r] = int2(bodies[0], bodies[1]);
            if (P.pinchBlocks && k == 0 && !angular)
                rowBodies[P.worldCount * MAX_ROWS + r] = int2(as_type<int>(steel_pinch_encode_normal(direction)), 0);
        }
#if STEEL_OBSERVE
        steel_observe_row(P, rowBlockMeta, r, bodies[0], bodies[1], k == 0 ? direction : secondDirection, points[0], points[1], angular);
#endif
        rowBlockMeta[r * 8 + 0] = -1;
        rowBlockMeta[r * 8 + 1] = 0;
        rowBlockMeta[r * 8 + 2] = -1;
        rowBlockMeta[r * 8 + 3] = 0;
        rowBlockMeta[r * 8 + 5] = 0;
        rowBlockMeta[r * 8 + 6] = 0;
        rowPhi[r] = 0;
        rowMu[r] = 0;
        rowRest[r] = 0;
        rowTargetVel[r] = 0;
        rowParent[r] = -1;
    }
    for (int sd = 0; sd < 2; sd++) {
        int body = bodies[sd];
        if (body < 0)
            continue;
        int joint = bodyJoint[body];
        int art = jointArticulation[joint];
        int slot = (sd == 1 && !sameArt && bodies[0] >= 0) ? 1 : 0;
        int artBase = artDofStart[art];
        for (uint k = 0; k < (paired ? 2u : 1u); ++k) {
            rowBlockMeta[(gi + k) * 8 + slot * 2] = artBase;
            rowBlockMeta[(gi + k) * 8 + slot * 2 + 1] = artDofCount[art];
        }
        device float* Jb = rowJ + steel_row_slot(w, uint(count), P.worldCount) * ROW_STRIDE + slot * BLOCK_DOFS;
        device float* Jb2 = paired ? (rowJ + steel_row_slot(w, uint(count) + 1u, P.worldCount) * ROW_STRIDE + slot * BLOCK_DOFS) : Jb;
        float3 rel = points[sd] - artOrigin[art].xyz;
        int jj = joint;
        while (jj >= 0) {
            int ds = jointQdStart[jj], de = jointQdStart[jj + 1];
            for (int d = ds; d < de; d++) {
                const device float* S = jointS + d * 6;
                float3 sl = float3(S[0], S[1], S[2]);
                float3 sa2 = float3(S[3], S[4], S[5]);
                float3 vv = angular ? sa2 : sl + cross(sa2, rel);
                Jb[d - artBase] += signs[sd] * dot(direction, vv);
                if (paired) Jb2[d - artBase] += signs[sd] * dot(secondDirection, vv);
            }
            jj = jointAncestor[jj];
        }
    }
}

// ════════════════════════════════════════════════════════════════════════
// Newton friction patches (`SteelFrictionModel.patch`): Newton's
// friction_patches.py, mirrored line by line from SteelFrictionPatches.swift
// (see there for the description). One thread per collider pair builds the
// pair's regions, anchors and carried displacements and emits its rows;
// steel_friction_patch_finish releases anchors after the solve.
// ════════════════════════════════════════════════════════════════════════

// A friction row's region load (rowBlockMeta[gi*8+5]): the region's first
// row << FP_LOAD_SHIFT | a mask of its normal rows; zero: the parent normal.
// Eight normals, four tangents and three angular rows fit in this mask.
constant constexpr int FP_LOAD_SHIFT = 15;

inline float3 steel_world_point(int body, const device XForm* bodyQ, float3 p) {
    return body >= 0 ? xpoint(bodyQ[body], p) : p;
}
inline float3 steel_local_point(int body, const device XForm* bodyQ, float3 p) {
    return body >= 0 ? xpoint(xinv(bodyQ[body]), p) : p;
}
inline float3 steel_world_vector(int body, const device XForm* bodyQ, float3 v) {
    return body >= 0 ? qrot(bodyQ[body].q, v) : v;
}
inline float3 steel_local_vector(int body, const device XForm* bodyQ, float3 v) {
    return body >= 0 ? qrot(qconj(bodyQ[body].q), v) : v;
}

// _pose_motion: the pose increment's SE(3) logarithm at a world point.
inline float3 steel_pose_motion(XForm current, XForm previous, float3 point) {
    return friction_anchor::motion(previous.p.xyz, previous.q, current.p.xyz, current.q, point);
}

// The regions of one pair (steelFrictionRegions): members region by region in
// `order` (region r is order[start[r]..start[r + 1])), each region's one or
// two anchor contacts and locations.
struct FrictionRegions {
    int count;
#if STEEL_COMPOUND_PATCH
    bool compound;
    int angularAnchor[SLOTS_PER_PAIR];
#endif
    int order[SLOTS_PER_PAIR];
    int start[SLOTS_PER_PAIR + 1];
    int anchors[SLOTS_PER_PAIR]; // contacts with active friction rows
    int historyAnchors[SLOTS_PER_PAIR]; // includes history-only regions
    int anchorContact[2 * SLOTS_PER_PAIR];
    float3 location[2 * SLOTS_PER_PAIR];
};

// Only the recording pipeline stores the material samples selected by the
// forward match. The ordinary patch, including its warm state, keeps its ABI.
struct SteelAnchorSample {
    float4 normal, displacement, localA, localB;
};
struct SteelAnchorInput {
    XForm previous[2];
    SteelAnchorSample sample[2];
    float4 location; // xyz world location, w footprint radius
    int4 origins;    // previous solved tangent row and orientation for each sample
    int4 selection;  // sample count, canonical flip, canonical body A and B
    int4 material; // this anchor's persistent key, the keys of its two sources, reserved
    friction_anchor::FootprintInput footprint;
};
static_assert(sizeof(SteelAnchorInput) == 26 * 16, "friction anchor tape layout");

// Indices into the region order stay contiguous even when contact slots do not.
struct SteelFootprintPoints {
    thread const int* order;
    thread const int* slots;
    thread const float3* centers;
    thread const float* gaps;
    thread const float3* normals;
    uint mask, base;
    float3 center(uint i) const { return centers[order[i]]; }
    float gap(uint i) const { return gaps[order[i]]; }
    float3 normal(uint i) const { return normals[order[i]]; }
    bool eligible(uint i) const { return (mask & (1u << order[i])) != 0; }
    uint next(uint i) const { return i + 1; }
    uint slot(uint i) const { return base + slots[order[i]]; }
};

template<typename Recorder>
inline void steel_friction_regions(thread const float3* centers, thread const float* gaps,
                                   thread const float3* normals,
                                   thread const float* mu, uint eligible,
                                   int count,
                                   float radius,
                                   thread FrictionRegions& out, thread const int* slots, uint base, thread Recorder& recorder) {
    int owner[SLOTS_PER_PAIR];
    for (int c = 0; c < count; c++)
        owner[c] = -1;
    out.count = 0;
    int placed = 0;
    for (int seed = 0; seed < count; seed++) {
        if (owner[seed] >= 0)
            continue;
        owner[seed] = seed;
        int region = out.count++;
        out.start[region] = placed;
        out.order[placed++] = seed;
        for (int c = seed + 1; c < count; c++) {
            if (owner[c] >= 0)
                continue;
            float3 d = centers[c] - centers[seed];
            bool compatible = dot(normals[seed], normals[c]) >= friction_anchor::normal_cosine && mu[seed] == mu[c]
                              && fabs(dot(d, normals[seed])) <= friction_anchor::plane_offset * radius
                              && length_squared(d) <= friction_anchor::radius_squared * radius * radius;
            if (!compatible)
                continue;
            owner[c] = seed;
            out.order[placed++] = c;
        }
        SteelFootprintPoints points{out.order, slots, centers, gaps, normals, eligible, base};
        const auto fp = friction_anchor::footprint(points, out.start[region], placed, radius, 0, recorder);
        out.anchors[region] = fp.carry_only ? 0 : int(fp.count);
        out.historyAnchors[region] = int(fp.count);
        out.anchorContact[2 * region] = out.order[fp.first];
        out.location[2 * region] = fp.location0;
        out.anchorContact[2 * region + 1] = out.order[fp.second];
        out.location[2 * region + 1] = fp.location1;
    }
    out.start[out.count] = placed;
}

// The active contacts of a staged pair in slot order, with Newton's frame:
// body a has the lower key (a static side the higher), the frame normal
// points from b to a.
struct FrictionPairContacts {
    int count;
    int slot[SLOTS_PER_PAIR];
    float3 center[SLOTS_PER_PAIR];
    float3 normal[SLOTS_PER_PAIR]; // frame normal
    float mu[SLOTS_PER_PAIR], gap[SLOTS_PER_PAIR];
    bool flipped;
    int a, b;
    float radius;
};

inline FrictionPairContacts
steel_friction_pair_contacts(const device StagedPair& pair, int bodyA, int bodyB,
                             const device float* bodyRadius, uint frozenWitnesses = 0) {
    FrictionPairContacts p;
    int keyA = bodyA >= 0 ? bodyA : INT_MAX, keyB = bodyB >= 0 ? bodyB : INT_MAX;
    p.flipped = keyA > keyB;
    p.a = p.flipped ? bodyB : bodyA;
    p.b = p.flipped ? bodyA : bodyB;
    float r = 1.0e10f;
    if (bodyA >= 0)
        r = min(r, bodyRadius[bodyA]);
    if (bodyB >= 0)
        r = min(r, bodyRadius[bodyB]);
    p.radius = max(r, friction_anchor::minimum_radius);
    p.count = 0;
    for (int k = 0; k < SLOTS_PER_PAIR; k++) {
        const device StagedContact& sc = pair.contacts[k];
        if (sc.normal.w == 0 && (frozenWitnesses & (1u << k)) == 0)
            continue;
        int c = p.count++;
        p.slot[c] = k;
        p.center[c] = contact_midpoint(sc.pointA.xyz, sc.pointB.xyz);
        p.normal[c] = p.flipped ? sc.normal.xyz : -sc.normal.xyz;
        p.mu[c] = sc.material.x;
        p.gap[c] = dot(-sc.normal.xyz, sc.pointA.xyz - sc.pointB.xyz);
    }
    return p;
}

// xy hold torsional and rolling friction; z selects Newton's free-rigid contact route.
inline bool steel_free_rigid_or_static(int body, const device float4* bodyAngular) {
    return body < 0 || bodyAngular[body].z != 0;
}

// Newton's free-rigid (torsional, rolling) coefficients of a pair [m]
// (SteelCPUSolver.freeRigidAngularFriction): the larger side's, or the
// overrides; zero off the free-body route. rawB: -1 ground, <= -2 static.
inline float2 steel_free_rigid_angular(constant Params& P, const device StagedPair& staged,
                                       int bodyA,
                                       int rawB,
                                       const device float4* bodyAngular,
                                       const device float2* staticAngular) {
    if (!steel_free_rigid_or_static(bodyA, bodyAngular) || !steel_free_rigid_or_static(rawB, bodyAngular))
        return float2(0);
    float2 sideB = rawB >= 0    ? bodyAngular[rawB].xy
                   : rawB <= -2 ? staticAngular[-2 - rawB]
                                : float2(P.groundTorsional, P.groundRolling);
    float2 sideA = bodyA >= 0 ? bodyAngular[bodyA].xy : float2(P.groundTorsional, P.groundRolling);
#if STEEL_SHAPE_ANGULAR
    if (staged.shapeAngular.x >= 0) sideA = staged.shapeAngular.xy;
    if (staged.shapeAngular.z >= 0) sideB = staged.shapeAngular.zw;
#endif
    float2 angular = max(sideA, sideB);
    return max(angular, float2(0));
}

inline bool steel_compound_enabled(constant Params& p, const device StagedPair& pair) {
#if STEEL_COMPOUND_PATCH
    return p.compoundPatchCapacity != 0 && pair.patchKey.x != INT_MIN;
#else
    return false;
#endif
}

// Plan of a pair's rows under Newton's friction: regions with patches,
// otherwise one region per contact with its witness points as the anchor.
inline void
steel_newton_friction_plan(constant Params& P, thread const FrictionPairContacts& p, thread FrictionRegions& regions,
                           const device StagedPair& pair
#if STEEL_RECORD_PULLBACK
                           , device SteelAnchorInput* tape = nullptr, uint base = 0
#endif
                           ) {
#if STEEL_COMPOUND_PATCH
    regions.compound = steel_compound_enabled(P, pair);
    if (regions.compound) {
        regions.count = 0;
        // Keep the producer's local witnesses in row order. The link pass pools their
        // solved loads across every manifold of the physical patch after allocation.
        for (int c = 0; c < p.count; ++c) {
            const device CompoundMember& member = pair.patch[p.slot[c]];
            const int r = regions.count++;
            regions.start[r] = c;
            regions.order[c] = c;
            regions.anchors[r] = (member.flags & patchAnchor) ? 1 : 0;
            regions.historyAnchors[r] = 0; // the body-pair owner matches and carries them
            regions.angularAnchor[r] = (member.flags & patchAngular) ? c : -1;
            regions.anchorContact[2 * r] = c;
            regions.location[2 * r] = member.location.xyz;
        }
        regions.start[regions.count] = p.count;
        return;
    }
#endif
    if (P.useFrictionPatches) {
        float nearest = INFINITY;
        for (int c = 0; c < p.count; c++) nearest = min(nearest, p.gap[c]);
        float threshold = max(nearest, 0.0f) + 0.01f * p.radius;
        uint eligible = 0;
        for (int c = 0; c < p.count; c++)
            if (p.gap[c] <= threshold) eligible |= 1u << c;
        friction_anchor::IgnoreFootprint ignore;
#if STEEL_RECORD_PULLBACK
        if (tape) {
            friction_anchor::RecordFootprint<SteelAnchorInput> record{tape, p.flipped ? -1.f : 1.f};
            steel_friction_regions(p.center, p.gap, p.normal, p.mu, eligible, p.count, p.radius, regions, p.slot, base, record);
            return;
        }
#endif
        steel_friction_regions(p.center, p.gap, p.normal, p.mu, eligible, p.count, p.radius, regions, p.slot, 0, ignore);
        return;
    }
    regions.count = p.count;
    for (int c = 0; c < p.count; c++) {
        regions.order[c] = c;
        regions.start[c] = c;
        regions.anchors[c] = 1;
        regions.historyAnchors[c] = 0;
        regions.anchorContact[2 * c] = c;
        regions.location[2 * c] = p.center[c];
    }
    regions.start[p.count] = p.count;
}

// Normal rows carry net impulses. In the shifted adhesion cone the
// load is the net impulse plus the pull budget.
template <typename RM>
inline float steel_contact_pull(uint gi, RM rowBlockMeta) {
#if STEEL_ADHESION
    return as_type<float>(rowBlockMeta[gi * 8 + 6]);
#else
    return 0.0f;
#endif
}

#if STEEL_COMPOUND_PATCH
inline int steel_normal_link(const device int* meta, uint index) { return meta[index]; }
template<typename Meta>
inline int steel_normal_link(Meta meta, uint index) { return meta.normalLink(index); }
#endif

// Coulomb load of a friction row: its region's loads, or its point load.
template <typename Lambdas, typename RM>
inline float
steel_friction_load(constant Params& P, uint w, int parent, int packedLoad, Lambdas rowLambda, RM rowBlockMeta) {
    if (!P.useFrictionPatches || packedLoad == 0) {
        uint gi = w * MAX_ROWS + parent;
        return max(rowLambda[gi] + steel_contact_pull(gi, rowBlockMeta), 0.0f);
    }
#if STEEL_COMPOUND_PATCH
    if (packedLoad < 0) {
        float load = 0;
        const uint base = w * MAX_ROWS;
        const uint links = P.worldCount * MAX_ROWS * 8u;
        for (int row = -1 - packedLoad; row >= 0; row = steel_normal_link(rowBlockMeta, links + base + row))
            load += max(rowLambda[base + row] + steel_contact_pull(base + row, rowBlockMeta), 0.0f);
        return load;
    }
#endif
    int first = packedLoad >> FP_LOAD_SHIFT;
    uint mask = uint(packedLoad) & ((1u << FP_LOAD_SHIFT) - 1u);
    float load = 0;
    while (mask != 0u) {
        uint k = ctz(mask);
        mask &= mask - 1u;
        uint gi = w * MAX_ROWS + first + int(k);
        load += rowLambda[gi] + steel_contact_pull(gi, rowBlockMeta);
    }
    return load;
}

// _build for one anchor of contact c at `location`: match it against the
// previous anchors (consuming the match), write its record and return its
// carried tangential displacement in frame order (a minus b).
struct LocalAnchorHistory {
    thread FrictionAnchorRecord* records;
    thread bool* used;
#if STEEL_RECORD_PULLBACK
    thread int* keys;
    int key(int i) const { return keys[i]; }
#endif
    FrictionAnchorRecord at(int i) const { return records[i]; }
    bool available(int i) const { return !used[i]; }
    bool flipped;
    bool wasFlipped(int i) const { return flipped; }
    bool valid(int i) const { return true; }
    void consume(int i) const { used[i] = true; }
};

template <typename Previous>
inline float3 steel_friction_anchor(thread const FrictionPairContacts& p,
                                    int c,
                                    float3 location,
                                    int owner,
                                    const device StagedContact& sc,
                                    const device XForm* bodyQ,
                                    thread Previous& previous,
                                    int previousCount,
                                    bool hasPrevious,
                                    XForm previousA,
                                    XForm previousB,
                                    float supportGapLimit,
                                    bool carryOnly,
                                    device FrictionAnchorRecord& record
#if STEEL_RECORD_PULLBACK
                                    ,
                                    device SteelAnchorInput* tape = nullptr, int materialKey = -1
#endif
) {
    int a = p.a, b = p.b;
    float r = p.radius;
    float3 n = p.normal[c];
    float3 witnessA = p.flipped ? sc.pointB.xyz : sc.pointA.xyz;
    float3 witnessB = p.flipped ? sc.pointA.xyz : sc.pointB.xyz;
    float currentGap = dot(witnessA - witnessB, n);
    float3 motion = 0;
    if (hasPrevious) {
        if (a >= 0)
            motion += steel_pose_motion(bodyQ[a], previousA, location);
        if (b >= 0)
            motion -= steel_pose_motion(bodyQ[b], previousB, location);
    }
    int chosen = -1;
    float nearest = 1.0e30f;
    for (int q = 0; q < previousCount; q++) {
        if (!previous.available(q) || previous.at(q).anchorA.w != sc.material.x)
            continue;
        float3 oldNormal = steel_world_vector(a, bodyQ, previous.at(q).normal.xyz);
        if (!(dot(oldNormal, n) >= friction_anchor::normal_cosine))
            continue;
        float3 pa = steel_world_point(a, bodyQ, previous.at(q).anchorA.xyz);
        float3 pb = steel_world_point(b, bodyQ, previous.at(q).anchorB.xyz);
        float3 offset = 0.5f * (pa + pb) - location;
        float distance = length_squared(offset);
        float supportGap = dot(steel_world_point(a, bodyQ, previous.at(q).surfaceA.xyz)
                                   - steel_world_point(b, bodyQ, previous.at(q).surfaceB.xyz),
                               n);
        if (!friction_anchor::nearby(pa - pb, offset, n, distance, nearest, r)
            || !friction_anchor::within_support(supportGap, currentGap, supportGapLimit, r, carryOnly))
            continue;
        float3 carried =
            friction_anchor::transport(steel_world_vector(a, bodyQ, previous.at(q).displacement.xyz), oldNormal, n);
        if (!friction_anchor::carries(carried, motion, n, r))
            continue;
        chosen = q;
        nearest = distance;
    }
    float3 error = 0;
    int secondary = -1;
    if (chosen >= 0) {
        previous.consume(chosen);
        error = friction_anchor::transport(steel_world_vector(a, bodyQ, previous.at(chosen).displacement.xyz),
                                           steel_world_vector(a, bodyQ, previous.at(chosen).normal.xyz), n);
        float3 oldCenter = 0.5f
                           * (steel_world_point(a, bodyQ, previous.at(chosen).anchorA.xyz)
                              + steel_world_point(b, bodyQ, previous.at(chosen).anchorB.xyz));
        // Two carried samples describe a planar rigid displacement; evaluate
        // that field at the new anchor.
        for (int q = 0; q < previousCount; q++) {
            if (q == chosen || !previous.valid(q) || previous.at(q).meta.y != previous.at(chosen).meta.y)
                continue;
            float3 otherNormal = steel_world_vector(a, bodyQ, previous.at(q).normal.xyz);
            float otherGap = dot(steel_world_point(a, bodyQ, previous.at(q).surfaceA.xyz)
                                     - steel_world_point(b, bodyQ, previous.at(q).surfaceB.xyz),
                                 n);
            if (dot(otherNormal, n) < friction_anchor::normal_cosine || !friction_anchor::within_support(otherGap, currentGap, supportGapLimit, r, false))
                break;
            float3 otherCenter = 0.5f
                                 * (steel_world_point(a, bodyQ, previous.at(q).anchorA.xyz)
                                    + steel_world_point(b, bodyQ, previous.at(q).anchorB.xyz));
            const float3 otherError = friction_anchor::transport(
                steel_world_vector(a, bodyQ, previous.at(q).displacement.xyz), otherNormal, n);
            secondary = q;
            error = friction_anchor::resample(error, otherError, oldCenter, otherCenter, location, n, r);
            break;
        }
        error = friction_anchor::tangent(error + motion, n);
    }
#if STEEL_RECORD_PULLBACK
    if (tape) {
        int samples = chosen < 0 ? 0 : (secondary < 0 ? 1 : 2);
        tape->selection = int4(samples, int(p.flipped), a, b);
        tape->material = int4(materialKey, chosen >= 0 ? previous.key(chosen) : -1,
                              secondary >= 0 ? previous.key(secondary) : -1, 0);
        tape->location = float4(location, r);
        if (samples) {
            tape->previous[0] = previousA;
            tape->previous[1] = previousB;
            for (int i = 0; i < samples; ++i) {
                FrictionAnchorRecord old = previous.at(i == 0 ? chosen : secondary);
                tape->sample[i] = {old.normal, old.displacement, old.anchorA, old.anchorB};
                tape->origins[i] = old.meta.z;
                tape->origins[2 + i] = previous.wasFlipped(i == 0 ? chosen : secondary);
            }
        }
    }
#endif
    FrictionAnchorRecord next;
    next.anchorA = float4(steel_local_point(a, bodyQ, location), sc.material.x);
    // The unused w components hold the previous solved tangent in canonical body A's frame.
    float3 carriedImpulse = chosen >= 0 ? float3(previous.at(chosen).anchorB.w, previous.at(chosen).surfaceA.w, previous.at(chosen).surfaceB.w) : float3(0);
    next.anchorB = float4(steel_local_point(b, bodyQ, location), carriedImpulse.x);
    next.surfaceA = float4(steel_local_point(a, bodyQ, witnessA), carriedImpulse.y);
    next.surfaceB = float4(steel_local_point(b, bodyQ, witnessB), carriedImpulse.z);
    next.normal = float4(steel_local_vector(a, bodyQ, n), 0);
    next.displacement = float4(steel_local_vector(a, bodyQ, error), 0);
    next.meta = int4(1, owner, -1, chosen >= 0);
    record = next;
    return error;
}

// Rows of one pair under Newton's friction (dispatched instead of
// steel_pair_fill): every contact's normal row; friction rows only at the
// region anchors, at the anchor location, with the coefficient divided by
// the anchor count, the region's normal rows as load and the bias
// SteelFrictionModel.patchAnchorBeta * displacement / dt. Regions are contiguous.
inline float steel_pair_depenetration(constant Params& P, const device float4* bodyMotion, int a, int b) {
    if (!P.usesBodyCorrectionLimits) return P.maxDepenetrationVelocity;
    float cap = INFINITY;
    if (a >= 0)
        cap = bodyMotion[a].z > 0 ? bodyMotion[a].z : P.maxDepenetrationVelocity;
    if (b >= 0)
        cap = min(cap, bodyMotion[b].z > 0 ? bodyMotion[b].z : P.maxDepenetrationVelocity);
    return cap;
}

kernel void steel_friction_patch_fill(constant Params& P [[buffer(0)]],
                                      device StagedPair* staged [[buffer(1)]],
                                      const device int* pairBodyA [[buffer(2)]],
                                      const device int* pairBodyB [[buffer(3)]],
                                      const device int* pairRowOffset [[buffer(4)]],
                                      const device int* bodyJoint [[buffer(5)]],
                                      const device int* jointArticulation [[buffer(6)]],
                                      const device int* jointQdStart [[buffer(7)]],
                                      const device int* jointAncestor [[buffer(8)]],
                                      const device int* topo [[buffer(9)]],
#if STEEL_RECORD_PULLBACK
                                      device SteelAnchorInput* anchorTape [[buffer(10)]],
#endif
                                      const device float4* artOrigin [[buffer(11)]],
                                      const device float* jointS [[buffer(12)]],
                                      device int* rowBlockMeta [[buffer(13)]],
                                      device float* rowJ [[buffer(14)]],
                                      device float* rowPhi [[buffer(15)]],
                                      device float* rowMu [[buffer(16)]],
                                      device float* rowRest [[buffer(17)]],
                                      device float* rowTargetVel [[buffer(18)]],
                                      device int* rowType [[buffer(19)]],
                                      device int* rowParent [[buffer(20)]],
                                      const device int* pairWorld [[buffer(21)]],
                                      const device int* pairIdentity [[buffer(22)]],
                                      const device int* pairContactSlot [[buffer(23)]],
                                      const device XForm* bodyQ [[buffer(24)]],
                                      device int2* rowBodies [[buffer(25)]],
                                      const device float* bodyRadius [[buffer(26)]],
                                      device FrictionPatchPair* patches [[buffer(27)]],
                                      const device float4* bodyAngular [[buffer(28)]],
                                      const device float2* staticAngular [[buffer(29)]],
                                      const device float4* bodyMotion [[buffer(30)]],
                                      uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount)
        return;
    if (steel_sparse_aborted(P))
        return;
    const device int* artDofStart = topo + P.articulationCount + 1;
    const device int* artDofCount = artDofStart + P.articulationCount + 1;
    int w = pairWorld[pair];
    int count = pairRowOffset[pair];
    const bool withPatches = P.useFrictionPatches != 0;
    const int persistent = pairIdentity[pair];
    device FrictionPatchPair& history = patches[steel_pair_slot(uint(persistent), P.pairSlotStride, P.worldCount)];
    const bool compound = steel_compound_enabled(P, staged[pair]);
    uint frozenWitnesses = 0;
    if (count < 0) {
        if (!withPatches || compound) return;
        if (P.sleepSkipConstraints && as_type<uint>(history.extra.z) == P.stepIndex)
            frozenWitnesses = as_type<uint>(history.extra.y);
        if (!frozenWitnesses && count == -1) return;
        // Contact slots of this persistent collider pair all have the same two shape IDs.
        // A repeated frozen set keeps its material points and impulse without solving rows.
        if (frozenWitnesses && history.meta.x + 1u == P.stepIndex && history.meta.w == popcount(frozenWitnesses)) {
            history.meta.x = P.stepIndex;
            for (uint k = 0; k < SLOTS_PER_PAIR; ++k) history.records[k].meta.z = -1;
            return;
        }
    }
    int bodies[2] = {pairBodyA[pair], pairBodyB[pair]};
    FrictionPairContacts p = steel_friction_pair_contacts(staged[pair], bodies[0], bodies[1], bodyRadius, frozenWitnesses);
    FrictionRegions regions;
    steel_newton_friction_plan(P, p, regions, staged[pair]
#if STEEL_RECORD_PULLBACK
                               , anchorTape, pair * SLOTS_PER_PAIR
#endif
    );
    float2 angular = steel_free_rigid_angular(P, staged[pair], bodies[0], pairBodyB[pair], bodyAngular, staticAngular);

    // Previous anchors of this pair (valid only from the previous step).
    bool hasPrevious = withPatches && !compound && history.meta.x + 1u == P.stepIndex;
    FrictionAnchorRecord previous[SLOTS_PER_PAIR];
    bool used[SLOTS_PER_PAIR];
    int previousCount = 0;
#if STEEL_RECORD_PULLBACK
    int previousKeys[SLOTS_PER_PAIR];
#endif
    if (hasPrevious) {
        for (int k = 0; k < SLOTS_PER_PAIR; k++) {
            if (history.records[k].meta.x == 0)
                continue;
#if STEEL_RECORD_PULLBACK
            previousKeys[previousCount] = -2 - int(persistent * SLOTS_PER_PAIR + k);
#endif
            previous[previousCount] = history.records[k];
            used[previousCount++] = false;
        }
    }
    LocalAnchorHistory localHistory = {previous, used,
#if STEEL_RECORD_PULLBACK
                                     previousKeys,
#endif
                                     history.meta.z != 0};
    XForm previousA = history.poseA, previousB = history.poseB;
    int a = p.a, b = p.b;
    float r = p.radius;
    float supportGapLimit = max(P.contactMargin, 0.0f);
    if (withPatches && !compound) {
        XForm identity = {float4(0), float4(0, 0, 0, 1)};
        history.poseA = a >= 0 ? bodyQ[a] : identity;
        history.poseB = b >= 0 ? bodyQ[b] : identity;
        history.meta = uint4(P.stepIndex, uint(w), uint(p.flipped), uint(p.count));
        history.extra = float4(r, 0, 0, 0);
        for (int k = 0; k < SLOTS_PER_PAIR; k++)
            history.records[k].meta = int4(0, -1, -1, 0);
    }

    for (int region = 0; region < regions.count; region++) {
        int regionStart = count;
        uint normalMask = 0;
        float share = 1.0f / float(max(regions.anchors[region], 1));
        // Anchors in Newton's order (first, then second): a match is consumed.
        float3 anchorError[2] = {float3(0), float3(0)};
        if (withPatches) {
            for (int k = 0; k < regions.historyAnchors[region]; k++) {
                int c = regions.anchorContact[2 * region + k];
                anchorError[k] = steel_friction_anchor(
                    p, c, regions.location[2 * region + k], regions.order[regions.start[region]],
                    staged[pair].contacts[p.slot[c]], bodyQ, localHistory, previousCount, hasPrevious, previousA,
                    previousB, supportGapLimit, regions.anchors[region] == 0, history.records[c]
#if STEEL_RECORD_PULLBACK
                    ,
                    anchorTape + pair * SLOTS_PER_PAIR + p.slot[c], -2 - int(persistent * SLOTS_PER_PAIR + c)
#endif
                );
                if (regions.anchors[region] == 0 && history.records[c].meta.w == 0)
                    history.records[c].meta.x = 0;
            }
        }
        // A rejected contact still participates in geometry matching, but has no solved row.
        if (count < 0) continue;
#if STEEL_FAMILY_CAPACITY
        if (count == pairRowOffset[P.pairCount + pair]) continue;
#endif
        int emittedAnchors = 0;
        uint allocatedContacts = 0;
        for (int m = regions.start[region]; m < regions.start[region + 1]; m++) {
#if STEEL_FAMILY_CAPACITY
            if (count == pairRowOffset[P.pairCount + pair]) break;
#endif
            int c = regions.order[m];
            allocatedContacts |= 1u << c;
            const device StagedContact& sc = staged[pair].contacts[p.slot[c]];
            float3 nBA = -sc.normal.xyz; // internal B→A
            float3 witness[2] = {sc.pointA.xyz, sc.pointB.xyz};
            int warmSlot = pairContactSlot[pair * SLOTS_PER_PAIR + p.slot[c]];
            int normalRow = count;
#if STEEL_COMPOUND_PATCH
            if (regions.compound) staged[pair].patch[p.slot[c]].normalRow = normalRow;
#endif
            uint gi = w * MAX_ROWS + count;
            steel_contact_row(P, w, count, bodies, witness, nBA, bodyJoint, jointArticulation, jointQdStart,
                              jointAncestor, artDofStart, artDofCount, artOrigin, jointS, rowBlockMeta, rowJ, rowPhi,
                              rowMu, rowRest, rowTargetVel, rowParent, rowBodies);
#if STEEL_HAS_KINEMATIC_ROTATION
            rowTargetVel[gi] = dot(nBA, surface_velocity(staged[pair].motionB, witness[1])
                                            - surface_velocity(staged[pair].motionA, witness[0]));
#endif
            const uint warmKey = steel_pair_slot(uint(persistent), P.warmSlotStride, P.worldCount);
            rowBlockMeta[gi * 8 + 4] = int(warmKey) * WARM_ROWS_PER_PAIR + warmSlot * 3;
            rowType[gi] = ROW_CONTACT;
#if STEEL_ARTICULATED_TORSION
            rowBlockMeta[gi * 8 + 5] = regionStart;
            rowBlockMeta[gi * 8 + 6] = int(pair * SLOTS_PER_PAIR) + p.slot[c];
#endif
#if STEEL_OBSERVE
            steel_observed_rows(P, rowBlockMeta)[gi].ids.z = int(pair * SLOTS_PER_PAIR) + p.slot[c];
#endif
                rowBlockMeta[gi * 8 + 7] = as_type<int>(steel_pair_depenetration(P, bodyMotion, pairBodyA[pair], pairBodyB[pair]));
#if STEEL_COUPLED_MODE
            uint mode = STEEL_COUPLED_MODE;
            const bool free = steel_free_rigid_or_static(bodies[0], bodyAngular)
                              && steel_free_rigid_or_static(bodies[1], bodyAngular);
            if (!free)
                mode = STEEL_COUPLED_MODE == 3 ? 0 : contact_cone_dense_bisection;
            rowBlockMeta[gi * 8 + 5] = int(mode);
#endif
            rowPhi[gi] = dot(nBA, witness[0] - witness[1]);
#if STEEL_ADHESION
            rowBlockMeta[gi * 8 + 6] = as_type<int>(rowPhi[gi] <= sc.pointB.w ? sc.material.w * P.dt : 0.0f);
#endif
            rowMu[gi] = sc.material.x;
            rowRest[gi] = sc.material.y;
            normalMask |= 1u << uint(count - regionStart);
            count++;

            int anchor = -1;
            for (int k = 0; k < regions.anchors[region]; k++)
                if (regions.anchorContact[2 * region + k] == c)
                    anchor = k;
            if (anchor < 0)
                continue;
            ++emittedAnchors;
            float3 location = regions.location[2 * region + anchor];
            // Contact order: A minus B.
            if (withPatches) {
                const int record = compound ? p.slot[c] : c;
                history.records[record].meta.z = count;
#if STEEL_COMPOUND_PATCH
                if (regions.compound)
                    anchorError[anchor] = steel_world_vector(p.a, bodyQ, history.records[record].displacement.xyz);
#endif
            }
            float3 error = p.flipped ? -anchorError[anchor] : anchorError[anchor];
            float3 t0, t1;
            float3 refv = fabs(nBA.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
            t0 = normalize(cross(refv, nBA));
            t1 = cross(nBA, t0);
            float3 dirs[2] = {t0, t1};
            float3 points[2] = {withPatches ? location : witness[0],
                                withPatches ? location : witness[1]};
            // Both tangent rows share endpoints, point velocities and ancestor paths.
            steel_contact_row<true>(P, w, count, bodies, points, t0, bodyJoint, jointArticulation, jointQdStart,
                              jointAncestor, artDofStart, artDofCount, artOrigin, jointS, rowBlockMeta, rowJ,
                              rowPhi, rowMu, rowRest, rowTargetVel, rowParent, rowBodies, false, t1);
            float mu = sc.material.x * share;
            for (int k = 0; k < 2; k++) {
                gi = w * MAX_ROWS + count;
                float bias = (withPatches ? STEEL_PATCH_ANCHOR_BETA : 0.0f) * dot(error, dirs[k]) / P.dt;
#if STEEL_HAS_KINEMATIC_ROTATION
                rowTargetVel[gi] = dot(dirs[k], surface_velocity(staged[pair].motionB, points[1])
                                                    - surface_velocity(staged[pair].motionA, points[0]));
                rowPhi[gi] = bias;
#else
                rowTargetVel[gi] = -bias;
#endif
                const uint warmKeyF = steel_pair_slot(uint(persistent), P.warmSlotStride, P.worldCount);
                rowBlockMeta[gi * 8 + 4] = int(warmKeyF) * WARM_ROWS_PER_PAIR + warmSlot * 3 + 1 + k;
                rowType[gi] = ROW_FRICTION;
                rowParent[gi] = normalRow;
                rowMu[gi] = mu;
                rowRest[gi] = mu;
                count++;
            }
            // Free-rigid rolling pair and spin row on the region's first anchor
            // in contact order (Newton _first_patch_anchor), whole coefficients.
            int firstAnchor = regions.anchorContact[2 * region];
            if (regions.anchors[region] == 2)
                firstAnchor = min(firstAnchor, regions.anchorContact[2 * region + 1]);
#if STEEL_COMPOUND_PATCH
            if (regions.compound) firstAnchor = regions.angularAnchor[region];
#endif
            if (c != firstAnchor)
                continue;
            float3 axes[3] = {t0, t1, nBA};
            for (int k = 0; k < 3; k++) {
                float coefficient = k < 2 ? angular.y : angular.x;
                if (!(coefficient > 0))
                    continue;
                gi = w * MAX_ROWS + count;
                steel_contact_row(P, w, count, bodies, points, axes[k], bodyJoint, jointArticulation, jointQdStart,
                                  jointAncestor, artDofStart, artDofCount, artOrigin, jointS, rowBlockMeta, rowJ,
                                  rowPhi, rowMu, rowRest, rowTargetVel, rowParent, rowBodies, true);
                rowType[gi] = k < 2 ? ROW_ROLLING : ROW_SPIN;
                rowParent[gi] = normalRow;
                rowMu[gi] = coefficient;
                rowRest[gi] = coefficient;
                count++;
            }
        }
        if (withPatches && !compound) {
            int packedLoad = (regionStart << FP_LOAD_SHIFT) | int(normalMask);
            if (regions.anchors[region] == 0) {
                for (int k = 0; k < regions.historyAnchors[region]; k++) {
                    const int c = regions.anchorContact[2 * region + k];
                    if (allocatedContacts & (1u << c)) history.records[c].meta.z = -2 - packedLoad;
                }
            }
            for (int row = regionStart; row < count; row++) {
                int type = rowType[w * MAX_ROWS + row];
                if (type == ROW_FRICTION || type == ROW_ROLLING || type == ROW_SPIN)
                    rowBlockMeta[(w * MAX_ROWS + row) * 8 + 5] = packedLoad;
#if STEEL_FAMILY_CAPACITY
                if (type == ROW_FRICTION && emittedAnchors == 1 && regions.anchors[region] == 2) {
                    rowMu[w * MAX_ROWS + row] *= 2;
                    rowRest[w * MAX_ROWS + row] *= 2;
                }
#endif
            }
        }
    }
}

inline void steel_warm_tangents(float3 n, thread float3& u, thread float3& v) {
    float3 ref = fabs(n.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
    u = normalize(cross(ref, n));
    v = cross(n, u);
}

#if STEEL_RECORD_PULLBACK
// xy map the two stored impulses, z maps this point's normal, and w maps
// the linked patch load. The source may be a stable slot or a matched row.
struct SteelWarmFrame {
    float4 normal, angular, oldNormal, oldAngular;
};
struct SteelWarmTransfer {
    float4 weights;
    int4 source; // x/y identifiers, z: direct row indices, w: terminal pass
    SteelWarmFrame frame;
};
static_assert(sizeof(SteelWarmTransfer) == 96, "warm transfer recording ABI");

inline float3 steel_warm_basis_pull(float3 n, float3 u, float3 bu, float3 bv) {
    float3 ref = abs(n.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0);
    bu += cross(bv, n);
    return cross(u, bv) + cross((bu - u * dot(u, bu)) / length(cross(ref, n)), ref);
}
inline SteelWarmFrame steel_warm_frame_pull(float3 n,
                                            float3 u,
                                            float3 basis,
                                            bool vAxis,
                                            float3 impulse,
                                            float3 oldN,
                                            float3 oldU,
                                            float2 oldLambda,
                                            float4 transport,
                                            float gain,
                                            bool moving) {
    float3 oldBasis = qrot(qconj(transport), basis) * gain;
    float3 normal = steel_warm_basis_pull(n, u, vAxis ? float3(0) : impulse, vAxis ? impulse : float3(0));
    float3 prior = steel_warm_basis_pull(oldN, oldU, oldLambda.x * oldBasis, oldLambda.y * oldBasis);
    float3 angular = moving ? cross(impulse, basis) : float3(0);
    return {float4(normal, 0), float4(angular, 0), float4(prior, 0), float4(-qrot(qconj(transport), angular), 0)};
}
inline void steel_project_warm_frame(float2 seed, float radius, thread SteelWarmFrame& x, thread SteelWarmFrame& y) {
    float m = length(seed);
    if (m <= radius)
        return;
    float2 u = seed / m;
    float2x2 A = (radius / m) * float2x2(float2(1 - u.x * u.x, -u.x * u.y), float2(-u.x * u.y, 1 - u.y * u.y));
    SteelWarmFrame oldX = x, oldY = y;
    x = {A[0].x * oldX.normal + A[1].x * oldY.normal, A[0].x * oldX.angular + A[1].x * oldY.angular,
         A[0].x * oldX.oldNormal + A[1].x * oldY.oldNormal, A[0].x * oldX.oldAngular + A[1].x * oldY.oldAngular};
    y = {A[0].y * oldX.normal + A[1].y * oldY.normal, A[0].y * oldX.angular + A[1].y * oldY.angular,
         A[0].y * oldX.oldNormal + A[1].y * oldY.oldNormal, A[0].y * oldX.oldAngular + A[1].y * oldY.oldAngular};
}

inline void
steel_project_warm_derivatives(float2 seed, float radius, float2 loadSlope, thread float4& dx, thread float4& dy) {
    float mag = length(seed);
    if (mag <= radius)
        return;
    float2 unit = seed / mag;
    float4 radial = dx * unit.x + dy * unit.y;
    float4 dr = float4(0, 0, loadSlope);
    dx = (radius / mag) * (dx - unit.x * radial) + unit.x * dr;
    dy = (radius / mag) * (dy - unit.y * radial) + unit.y * dr;
}
#endif

// The row seed pass has loaded the contact-matched impulses. Transport each point to
// its new tangent basis, then override persistent friction anchors from patch history.
kernel void steel_newton_warm_seed(constant Params& P [[buffer(0)]],
                                   const device StagedPair* staged [[buffer(1)]],
                                   const device int* pairWorld [[buffer(2)]],
                                   const device int* pairIdentity [[buffer(3)]],
                                   const device int* slots [[buffer(4)]],
                                   const device int* offsets [[buffer(5)]],
                                   const device int* counts [[buffer(6)]],
                                   const device int* meta [[buffer(7)]],
                                   const device int* type [[buffer(8)]],
                                   const device float* mu [[buffer(9)]],
                                   device float* lambda [[buffer(10)]],
                                   const device FrictionPatchPair* patches [[buffer(11)]],
                                   device float4* oldNormals [[buffer(12)]],
                                   constant uint& stage [[buffer(13)]],
#if STEEL_RECORD_PULLBACK
                                   device SteelWarmTransfer* transfer [[buffer(14)]],
                                   const device SteelAnchorInput* anchorTape [[buffer(15)]],
#endif
                                   uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount || offsets[pair] < 0) return;
    if (steel_sparse_aborted(P)) return;
    const int w = pairWorld[pair], key = pairIdentity[pair];
    const uint normalKey = steel_pair_slot(uint(key), P.pairSlotStride, P.worldCount);
    // Store the timestep with the pair, so restored or branched worlds use
    // the actual duration of their saved impulses.
    const float previousDt = oldNormals[normalKey * SLOTS_PER_PAIR].w;
    const float scale = previousDt > 0 ? P.warmDecay * (P.dt / previousDt) : 0;
    const uint base = w * MAX_ROWS, end = base + offsets[pair] + counts[pair];
    if (stage != 2) for (uint g = base + offsets[pair]; g < end; g++) {
        if (type[g] != ROW_CONTACT) continue;
        const int slot = (meta[g * 8 + 4] % WARM_ROWS_PER_PAIR) / 3;
        int c = 0;
        while (c < SLOTS_PER_PAIR && (staged[pair].contacts[c].normal.w == 0 || slots[pair * SLOTS_PER_PAIR + c] != slot)) c++;
        if (c == SLOTS_PER_PAIR) continue;
        const uint index = normalKey * SLOTS_PER_PAIR + uint(slot);
        float3 n = -staged[pair].contacts[c].normal.xyz, old = oldNormals[index].xyz;
        oldNormals[index].xyz = n;
        bool valid = dot(n, old) > 0;
        float pull = steel_contact_pull(g, meta);
#if STEEL_RECORD_PULLBACK
        transfer[g].weights.x = valid && lambda[g] * scale > -pull ? scale : 0;
#endif
        lambda[g] = valid ? max(lambda[g] * scale, -pull) : 0;
        if (g + 2 >= end || type[g + 1] != ROW_FRICTION || type[g + 2] != ROW_FRICTION) continue;
        float2 seed = 0;
#if STEEL_RECORD_PULLBACK
        float4 dx = 0, dy = 0;
        SteelWarmFrame fx = {}, fy = {};
#endif
        if (valid) {
            float3 oldU, oldV, u, v;
            steel_warm_tangents(old, oldU, oldV);
            steel_warm_tangents(n, u, v);
            float3 impulse = scale * (oldU * lambda[g + 1] + oldV * lambda[g + 2]);
            seed = float2(dot(u, impulse), dot(v, impulse));
            float radius = max(0.0f, mu[g + 1] * (lambda[g] + pull)), mag = length(seed);
#if STEEL_RECORD_PULLBACK
            float2 previous(lambda[g + 1], lambda[g + 2]);
            float4 identity = float4(0, 0, 0, 1);
            fx = steel_warm_frame_pull(n, u, u, false, impulse, old, oldU, previous, identity, scale, false);
            fy = steel_warm_frame_pull(n, u, v, true, impulse, old, oldU, previous, identity, scale, false);
            steel_project_warm_frame(seed, radius, fx, fy);
            dx.xy = scale * float2(dot(u, oldU), dot(u, oldV));
            dy.xy = scale * float2(dot(v, oldU), dot(v, oldV));
            steel_project_warm_derivatives(seed, radius, float2(mu[g + 1], 0), dx, dy);
#endif
            if (mag > radius) seed *= radius / mag;
        }
#if STEEL_RECORD_PULLBACK
        int4 source = int4(meta[8 * (g + 1) + 4], meta[8 * (g + 2) + 4], 0, 1);
        transfer[g + 1] = {dx, source, fx};
        transfer[g + 2] = {dy, source, fy};
#endif
        lambda[g + 1] = seed.x;
        lambda[g + 2] = seed.y;
    }
    if (stage == 1) return;
    oldNormals[normalKey * SLOTS_PER_PAIR].w = P.dt;
    if (!P.useFrictionPatches) return;
    const device FrictionPatchPair& history = patches[steel_pair_slot(uint(key), P.pairSlotStride, P.worldCount)];
    for (int c = 0; c < SLOTS_PER_PAIR; c++) {
        const device FrictionAnchorRecord& record = history.records[c];
        if (!record.meta.x || record.meta.z < 0) continue;
        const uint g = base + record.meta.z;
        float2 seed = float2(lambda[g], lambda[g + 1]);
#if STEEL_RECORD_PULLBACK
        float4 dx = transfer[g].weights, dy = transfer[g + 1].weights;
        int4 src = transfer[g].source;
        SteelWarmFrame fx = transfer[g].frame, fy = transfer[g + 1].frame;
#endif
        if (record.meta.w) {
            float sign = history.meta.z ? -1.0f : 1.0f;
            float3 n = sign * qrot(history.poseA.q, record.normal.xyz), u, v;
            steel_warm_tangents(n, u, v);
            // An anchor can move to a new leaf whose normal has no saved timestep.
            const float anchorScale = record.normal.w != 0 && history.extra.w > 0
                ? P.warmDecay * (P.dt / history.extra.w) : scale;
            float3 impulse = sign * anchorScale * qrot(history.poseA.q, float3(record.anchorB.w, record.surfaceA.w, record.surfaceB.w));
#if STEEL_RECORD_PULLBACK
            // The observed normal identifies the staged witness even when the
            // pair's history was compacted or matched across collision leaves.
            const int stagedSlot = steel_observed_rows(P, const_cast<device int*>(meta))[g - 1].ids.z;
            const device SteelAnchorInput& a = anchorTape[stagedSlot];
            float4 oldQ = a.previous[0].q;
            float oldSign = a.origins.z ? -1.f : 1.f;
            float3 oldU, oldV;
            steel_warm_tangents(oldSign * qrot(oldQ, a.sample[0].normal.xyz), oldU, oldV);
            float4 transport = qmul(history.poseA.q, qconj(oldQ));
            float3 fromU = qrot(transport, oldU) * (sign * oldSign * anchorScale);
            float3 fromV = qrot(transport, oldV) * (sign * oldSign * anchorScale);
            float3 oldN = oldSign * qrot(oldQ, a.sample[0].normal.xyz);
            float3 local = float3(record.anchorB.w, record.surfaceA.w, record.surfaceB.w);
            float3 prior = oldSign * qrot(oldQ, local);
            float2 previous = float2(dot(oldU, prior), dot(oldV, prior));
            float gain = sign * oldSign * anchorScale;
            fx = steel_warm_frame_pull(n, u, u, false, impulse, oldN, oldU, previous, transport, gain, true);
            fy = steel_warm_frame_pull(n, u, v, true, impulse, oldN, oldU, previous, transport, gain, true);
            dx = float4(dot(u, fromU), dot(u, fromV), 0, 0);
            dy = float4(dot(v, fromU), dot(v, fromV), 0, 0);
            src = int4(a.origins.x, a.origins.x < 0 ? -1 : a.origins.x + 1, 1, 1);
#endif
            seed = float2(dot(u, impulse), dot(v, impulse));
        }
        float radius = max(0.0f, mu[g] * steel_friction_load(P, w, record.meta.z - 1, meta[g * 8 + 5], lambda, meta));
        float mag = length(seed);
#if STEEL_RECORD_PULLBACK
        steel_project_warm_derivatives(seed, radius, float2(0, mu[g]), dx, dy);
        steel_project_warm_frame(seed, radius, fx, fy);
        transfer[g] = {dx, src, fx};
        transfer[g + 1] = {dy, src, fy};
#endif
        if (mag > radius) seed *= radius / mag;
        lambda[g] = seed.x;
        lambda[g + 1] = seed.y;
    }
}

// finish_patch_impulses after the solve, from the final generalized velocity
// (see SteelCPUSolver.finishFrictionPatches).
kernel void steel_friction_patch_finish(constant Params& P [[buffer(0)]],
                                        device FrictionPatchPair* patches [[buffer(1)]],
                                        const device int* pairIdentity [[buffer(2)]],
                                        const device int* rowBlockMeta [[buffer(3)]],
                                        const device float* rowJ [[buffer(4)]],
                                        const device float* rowMu [[buffer(5)]],
                                        const device float* rowTargetVel [[buffer(6)]],
                                        const device float* rowLambda [[buffer(7)]],
                                        const device float* velocity [[buffer(8)]],
                                        const device int* rowParent [[buffer(9)]],
                                        uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount)
        return;
    if (steel_sparse_aborted(P))
        return;
    device FrictionPatchPair& history = patches[steel_pair_slot(uint(pairIdentity[pair]), P.pairSlotStride, P.worldCount)];
    if (history.meta.x != P.stepIndex)
        return;
    uint w = history.meta.y;
    float r = history.extra.x;
    for (int k = 0; k < SLOTS_PER_PAIR; k++) {
        device FrictionAnchorRecord& record = history.records[k];
        if (record.meta.x == 0 || record.meta.z == -1) continue;
        if (record.meta.z < -1) {
            int loadKey = -2 - record.meta.z;
#if STEEL_COMPOUND_PATCH
            if (record.normal.w != 0) loadKey = rowBlockMeta[(w * MAX_ROWS + loadKey) * 8 + 5];
#endif
            if (steel_friction_load(P, w, 0, loadKey, rowLambda, rowBlockMeta) <= 0) record.meta.x = 0;
            continue;
        }
        int first = record.meta.z;
        uint g0 = w * MAX_ROWS + first;
        float load = steel_friction_load(P, w, rowParent[g0], rowBlockMeta[g0 * 8 + 5], rowLambda, rowBlockMeta);
        if (load <= 0) {
            record.meta.x = 0;
            continue;
        }
        float radius = max(rowMu[g0] * load, 0.0f);
        float2 tangent = float2(rowLambda[g0], rowLambda[g0 + 1]);
        float sign = history.meta.z ? -1.0f : 1.0f;
        float3 n = sign * qrot(history.poseA.q, record.normal.xyz);
        float3 ref = fabs(n.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
        float3 u = normalize(cross(ref, n)), v = cross(n, u);
        float3 local = qrot(qconj(history.poseA.q), sign * (u * tangent.x + v * tangent.y));
        record.anchorB.w = local.x;
        record.surfaceA.w = local.y;
        record.surfaceB.w = local.z;
        float2 slip = 0;
        for (int axis = 0; axis < 2; axis++) {
            uint gi = g0 + axis;
            float s = 0;
            for (int slot = 0; slot < 2; slot++) {
                int start = rowBlockMeta[gi * 8 + slot * 2];
                int width = rowBlockMeta[gi * 8 + slot * 2 + 1];
                for (int d = 0; d < width; d++)
                    s += rowJ[steel_row_slot(gi, P.worldCount) * ROW_STRIDE + slot * BLOCK_DOFS + d] * velocity[start + d];
            }
#if STEEL_HAS_KINEMATIC_ROTATION
            s -= rowTargetVel[gi];
#endif
            slip[axis] = s;
        }
        if (friction_anchor::slips(tangent, slip, radius, r, P.dt))
            record.meta.x = 0;
    }
}

kernel void steel_pair_count(constant Params& P [[buffer(0)]],
                             const device StagedPair* staged [[buffer(1)]],
                             device int* pairRowCount [[buffer(2)]],
                             const device int* pairBodyA [[buffer(4)]],
                             const device int* pairBodyB [[buffer(5)]],
                             const device int* bodyJoint [[buffer(6)]],
                             const device int* jointAncestor [[buffer(7)]],
                             const device int* jointQdStart [[buffer(8)]],
                             const device int* jointArticulation [[buffer(9)]],
                             const device float4* artOrigin [[buffer(10)]],
                             const device float* jointS [[buffer(11)]],
                             const device float* vStart [[buffer(12)]],
                             const device float* vHat [[buffer(13)]],
                             const device float* bodyRadius [[buffer(14)]],
                             const device float4* bodyAngular [[buffer(15)]],
                             const device float2* staticAngular [[buffer(16)]],
                             // Optional per-body depenetration parameters.
                             const device float4* bodyMotion [[buffer(17)]],
                             uint pair [[thread_position_in_grid]]) {
    if (pair >= P.pairCount || (P.mappedTotalPairs > 0 && pair >= P.mappedTotalPairs))
        return;
    // Every normal row, two friction rows per anchor, and the free-rigid
    // angular rows on each region's first anchor.
    FrictionPairContacts p =
        steel_friction_pair_contacts(staged[pair], pairBodyA[pair], pairBodyB[pair], bodyRadius);
    FrictionRegions regions;
    steel_newton_friction_plan(P, p, regions, staged[pair]);
    float2 angular =
        steel_free_rigid_angular(P, staged[pair], pairBodyA[pair], pairBodyB[pair], bodyAngular, staticAngular);
    int angularRows = (angular.y > 0 ? 2 : 0) + (angular.x > 0 ? 1 : 0);
    int rows = p.count;
    for (int region = 0; region < regions.count; region++)
        rows += 2 * regions.anchors[region] +
#if STEEL_COMPOUND_PATCH
            (regions.compound ? regions.angularAnchor[region] >= 0 : regions.anchors[region] > 0)
#else
            (regions.anchors[region] > 0)
#endif
            * angularRows;
    pairRowCount[pair] = rows;
#if STEEL_FAMILY_CAPACITY
    // Four bits per contact in the same order that patch_fill emits its rows.
    uint widths = 0, index = 0;
    for (int r = 0; r < regions.count; r++) {
        int first = regions.anchors[r] > 0 ? regions.anchorContact[2 * r] : -1;
        if (regions.anchors[r] == 2) first = min(first, regions.anchorContact[2 * r + 1]);
#if STEEL_COMPOUND_PATCH
        if (regions.compound) first = regions.angularAnchor[r];
#endif
        for (int k = regions.start[r]; k < regions.start[r + 1]; k++) {
            const int c = regions.order[k];
            uint width = 1;
            for (int j = 0; j < regions.anchors[r]; j++)
                if (regions.anchorContact[2 * r + j] == c) width += 2;
            widths |= (width + (c == first ? angularRows : 0)) << (4 * index++);
        }
    }
    pairRowCount[P.pairCount + pair] = as_type<int>(widths);
#endif
}

// K3c — per-world serial scan: absolute row offsets per pair, then the
// velocity-limit tail (kept AFTER contacts to preserve the row order the
// CPU oracle builds). Serial work is O(pairs + limited dofs) adds.
kernel void steel_pair_scan(constant Params& P [[buffer(0)]],
                            const device int* worldPairStart [[buffer(1)]],
                            device int* pairRowCount [[buffer(2)]],
                            device int* pairRowOffset [[buffer(3)]],
                            device int* rowCount [[buffer(4)]],
                            const device int* worldJointStart [[buffer(5)]],
                            const device int* jointType [[buffer(6)]],
                            const device int* jointQdStart [[buffer(7)]],
                            const device int* jointArticulation [[buffer(8)]],
                            const device int* artDofStart [[buffer(9)]],
                            const device int* artDofCount [[buffer(10)]],
                            const device float* dofParams [[buffer(11)]],
                            const device float* vHat [[buffer(12)]],
                            device int* rowBlockMeta [[buffer(13)]],
                            device float* rowJ [[buffer(14)]],
                            device float* rowPhi [[buffer(15)]],
                            device float* rowMu [[buffer(16)]],
                            device float* rowRest [[buffer(17)]],
                            device float* rowTargetVel [[buffer(18)]],
                            device int* rowType [[buffer(19)]],
                            device int* rowParent [[buffer(20)]],
#if STEEL_FAMILY_CAPACITY
                            const device int* pairA [[buffer(22)]], const device int* pairB [[buffer(23)]],
                            const device int* bodyJoint [[buffer(24)]], const device float4* bodyAngular [[buffer(25)]],
                            const device int* jointChild [[buffer(26)]], const device StagedPair* staged [[buffer(27)]],
                            device atomic_uint* accounting [[buffer(28)]],
#endif
                            const device int* pairIdentity [[buffer(29)]],
                            uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount)
        return;
    int count = rowCount[w]; // limits + closures prefix from K3a
    int demanded = rowCount[P.worldCount + w];
#if STEEL_FAMILY_CAPACITY
    const int3 cap = int3(STEEL_DENSE_CAP, STEEL_FREE_CAP, STEEL_PROP_CAP);
    int3 used = int3(count, 0, 0), requested = int3(demanded, 0, 0);
    bool accepting[3] = {true, true, true};
#else
    bool acceptingContacts = true;
#endif
    for (int pair = worldPairStart[w]; pair < worldPairStart[w + 1]; pair++) {
        if (P.pairSlotStride > 0 && P.mappedPairSlots < P.pairSlotStride) {
            uint slot = uint(pairIdentity[pair]) % P.pairSlotStride;
            if (slot >= P.mappedPairSlots) {
                atomic_fetch_max_explicit((device atomic_int*)(rowCount + 4 * P.worldCount), int(P.mappedMaxRows) + 1, memory_order_relaxed);
                atomic_fetch_min_explicit((device atomic_uint*)(rowCount + 4 * P.worldCount + 1), P.stepIndex, memory_order_relaxed);
            }
        }
        int need = pairRowCount[pair];
        demanded += need;
        // -1 denotes an empty manifold. -2 keeps unallocated witnesses available for patch history.
        pairRowOffset[pair] = need > 0 && P.useFrictionPatches ? -2 : -1;
#if STEEL_FAMILY_CAPACITY
        const int a = pairA[pair], b = pairB[pair];
        const int ja = a >= 0 ? bodyJoint[a] : -1, jb = b >= 0 ? bodyJoint[b] : -1;
        const int artA = ja >= 0 ? jointArticulation[ja] : -1, artB = jb >= 0 ? jointArticulation[jb] : -1;
        const bool propagation = P.propagation != 0 && (artA < 0 || artA != artB);
        const int family = propagation ? 2 : ((steel_free_rigid_or_static(a, bodyAngular) && steel_free_rigid_or_static(b, bodyAngular)) ? 1 : 0);
        requested[family] += need;
        if (!accepting[family]) continue;
        if (need == 0)
#else
        if (!acceptingContacts || need == 0)
#endif
            continue;
        // Keep a pair's regions whole.
        int block = need;
        int remaining = int(P.mappedMaxRows) - count;
#if STEEL_FAMILY_CAPACITY
        remaining = min(remaining, cap[family] - used[family]);
#endif
        int emit = min(need, (remaining / max(block, 1)) * block);
#if STEEL_FAMILY_CAPACITY
        if (remaining < need) {
            for (uint widths = as_type<uint>(pairRowCount[P.pairCount + pair]); widths; widths >>= 4) {
                int width = int(widths & 15u);
                if (emit + width > remaining) break;
                emit += width;
            }
        }
        pairRowCount[pair] = emit;
        pairRowOffset[P.pairCount + pair] = count + emit;
#endif
        if (emit > 0) {
            pairRowOffset[pair] = count;
            count += emit;
        }
#if STEEL_FAMILY_CAPACITY
        used[family] += emit;
        if (emit < need) accepting[family] = false;
#else
        if (emit < need) acceptingContacts = false;
#endif
    }
    const uint rowStep = P.worldCount * ROW_STRIDE;
    device float* J = rowJ + w * ROW_STRIDE;

    // Velocity-limit tail (predictor gate except for bounded drive rows).
    // AUTHORED limits only; no numerical spin cap.
    for (int j = worldJointStart[w]; j < worldJointStart[w + 1]; j++) {
        int t = jointType[j];
        if (!steel_scalar_dofs(t) && t != JOINT_FREE)
            continue;
        int artV = jointArticulation[j];
        int artVBase = artDofStart[artV];
        int dLo = jointQdStart[j];
        for (int d = dLo; d < jointQdStart[j + 1]; d++) {
            float limit = dofParams[4 * P.dofCount + d];
            if (!(limit > 0) || !isfinite(limit))
                continue;
            float frac = P.velLimitActivationFraction;
            float effort = dofParams[3 * P.dofCount + d];
            bool boundedDrive =
                isfinite(effort) && effort > 0 && dofParams[P.dofCount + d] * P.dt + dofParams[2 * P.dofCount + d] > 0;
            if (isinf(frac) || (boundedDrive && P.fuseVelocityLimits)) continue;
            if (!boundedDrive && frac > 0 && fabs(vHat[d]) < frac * limit)
                continue;
            demanded += 2;
#if STEEL_FAMILY_CAPACITY
            const int family = steel_free_rigid_or_static(jointChild[j], bodyAngular) ? 1 : 0;
            requested[family] += 2;
            if (used[family] + 2 > cap[family] || count + 2 > int(P.mappedMaxRows)) continue;
            used[family] += 2;
#else
            if (count + 2 > int(P.mappedMaxRows)) continue;
#endif
            for (int sgn = 0; sgn < 2; sgn++) {
                uint gi = w * MAX_ROWS + count;
                device float* Jr = J + uint(count) * rowStep;
                for (int d0 = 0; d0 < ROW_STRIDE; d0++)
                    Jr[d0] = 0;
                rowBlockMeta[gi * 8 + 0] = artVBase;
                rowBlockMeta[gi * 8 + 1] = artDofCount[artV];
                rowBlockMeta[gi * 8 + 2] = -1;
                rowBlockMeta[gi * 8 + 3] = 0;
                rowBlockMeta[gi * 8 + 4] = -1;
                rowPhi[gi] = 0;
                rowMu[gi] = 0;
                rowRest[gi] = 0;
                rowParent[gi] = -1;
                Jr[d - artVBase] = sgn == 0 ? 1.0f : -1.0f;
                rowType[gi] = ROW_VELOCITY_LIMIT;
                rowTargetVel[gi] = -limit;
                count++;
            }
        }
    }
    rowCount[w] = count;
#if STEEL_FAMILY_CAPACITY
    // Authored family budgets drop complete reservation units and stay inspectable
    // until reset. Storage overflow continues to use the solver's legacy policy.
    rowCount[P.worldCount + w] = count;
    uint overflow = 0;
    for (int f = 0; f < 3; f++) {
        if (requested[f] > used[f]) overflow |= 1u << f;
#if STEEL_ARTICULATED_TORSION
        // Rows each family used, for the articulated torsion rows appended later in the step.
        atomic_store_explicit(accounting + P.worldCount + 1 + 3 * w + f, uint(used[f]), memory_order_relaxed);
#endif
    }
    if (overflow) atomic_fetch_or_explicit(accounting + w, overflow, memory_order_relaxed);
#else
    rowCount[P.worldCount + w] = demanded;
    if (P.mappedMaxRows < MAX_ROWS && demanded > int(P.mappedMaxRows)) {
        atomic_fetch_max_explicit((device atomic_int*)(rowCount + 4 * P.worldCount), demanded, memory_order_relaxed);
        atomic_fetch_min_explicit((device atomic_uint*)(rowCount + 4 * P.worldCount + 1), P.stepIndex, memory_order_relaxed);
    }
#endif
    if (P.mappedTotalPairs > 0 && w == 0 && uint(worldPairStart[P.worldCount]) > P.mappedTotalPairs) {
        atomic_fetch_max_explicit((device atomic_int*)(rowCount + 4 * P.worldCount), int(P.mappedMaxRows) + 1, memory_order_relaxed);
        atomic_fetch_min_explicit((device atomic_uint*)(rowCount + 4 * P.worldCount + 1), P.stepIndex, memory_order_relaxed);
    }
    if (w == 0) {
        ulong errAddr = ulong(P.prepOverflowAddrLo) | (ulong(P.prepOverflowAddrHi) << 32);
        if (errAddr != 0 && ((*(const device uint*)errAddr) & 16u) != 0) {
            atomic_fetch_max_explicit((device atomic_int*)(rowCount + 4 * P.worldCount), int(P.mappedMaxRows) + 1, memory_order_relaxed);
            atomic_fetch_min_explicit((device atomic_uint*)(rowCount + 4 * P.worldCount + 1), P.stepIndex, memory_order_relaxed);
        }
    }
    if (P.pairSlotStride > 0 && P.mappedPairSlots < P.pairSlotStride && uint(worldPairStart[w + 1] - worldPairStart[w]) > P.mappedPairSlots) {
        atomic_fetch_max_explicit((device atomic_int*)(rowCount + 4 * P.worldCount), int(P.mappedMaxRows) + 1, memory_order_relaxed);
        atomic_fetch_min_explicit((device atomic_uint*)(rowCount + 4 * P.worldCount + 1), P.stepIndex, memory_order_relaxed);
    }
    rowCount[2 * P.worldCount + w] = 0; // impact event flag
}


struct SteelRowTargets {
    float position, terminal;
    uint flags;
    bool arrival;
};

template <bool Differentiate>
inline SteelRowTargets steel_row_targets(constant Params& P, int t, float phi, float initial, float incident,
                                         float target, float restitution, float depenetration, thread float4* slopes) {
    float rhs = -target;
#if STEEL_HAS_KINEMATIC_ROTATION
    float velocityRhs = rhs;
    if (t == ROW_FRICTION)
        rhs += phi;
#else
    float velocityRhs = t == ROW_FRICTION ? 0.0f : rhs;
#endif
    // (signed gap, initial row speed, force-updated row speed, surface/drive target).
    float4 dp(0, 0, 0, -1), dv(0, 0, 0, -1);
#if STEEL_HAS_KINEMATIC_ROTATION
    if (t == ROW_FRICTION) dp.x = 1;
#else
    if (t == ROW_FRICTION) dv.w = 0;
#endif
    uint contactFlags = 0;
    bool arrival = false;
    float rebound = 0;
    if (t == ROW_CONTACT || t == ROW_JOINT_LIMIT) {
        if (t == ROW_CONTACT && phi > 0)
            contactFlags |= CONTACT_HARD_TARGET;
        if (t == ROW_CONTACT && phi > END_GAP_SLOP)
            contactFlags |= CONTACT_INVALID_HISTORY;
        if (phi < 0) {
            float rowBeta = t == ROW_CONTACT ? P.contactBeta : P.beta;
            float recovery = rowBeta * phi / P.dt;
            rhs += t == ROW_CONTACT ? max(recovery, -depenetration) : recovery;
            dp.x = t != ROW_CONTACT || recovery > -depenetration ? rowBeta / P.dt : 0;
        } else {
            float scale = P.impactTargets == 0 && t == ROW_CONTACT ? P.contactSpecScale : 1.0f;
            rhs += scale * phi / P.dt;
            dp.x = scale / P.dt;
        }
        if (P.impactTargets == 0 && t == ROW_CONTACT
            && steel_rebound(phi, initial - target, incident - target, restitution, P.dt,
                             P.restitutionThreshold, rebound)) {
            // Newton's rebound replaces the bias in both passes, solved rigidly.
            rhs = -target - rebound;
            velocityRhs = rhs;
            dp = dv = float4(0, restitution, 0, -1 - restitution);
            contactFlags |= CONTACT_HARD_TARGET | CONTACT_TIMED_TARGET;
        }
        float e = t == ROW_CONTACT ? restitution : 0;
        SteelImpactTarget targets;
        float3 motion[2];
        if (P.impactTargets != 0
            && steel_impact_targets<Differentiate>(phi, initial - target, incident - target, e, P.dt,
                                    P.restitutionThreshold, targets, motion)) {
            // Both targets use the same frozen incoming velocity/acceleration.
            // Keep the terminal result instead of reconstructing it after GS.
            velocityRhs -= targets.velocity.y;
            if (Differentiate)
                dv = float4(-motion[1], -1 + motion[1].y + motion[1].z);
            contactFlags |= CONTACT_TIMED_TARGET;
            if (targets.hasRebound
                || max(fabs(phi + P.dt * targets.velocity.x), fabs(P.dt * (targets.velocity.x - targets.velocity.y)))
                       > END_GAP_SLOP) {
                // Ordinary zero-gap support keeps its history and schedule.
                rhs = -target - targets.velocity.x;
                if (Differentiate)
                    dp = float4(-motion[0], -1 + motion[0].y + motion[0].z);
                contactFlags |= CONTACT_HARD_TARGET | CONTACT_INVALID_HISTORY;
                arrival = true;
            }
        }
#if STEEL_HAS_MIMICS
    } else if (t == ROW_MIMIC) {
        rhs += P.beta * phi / P.dt;
        dp.x = P.beta / P.dt;
#endif
    } else if (t == ROW_BILATERAL) {
        // Velocity-aware recovery clamp — see SteelOptions.
        float cap = P.closureMaxRecovery + fabs(incident);
        float recovery = P.beta * phi / P.dt;
        rhs += clamp(recovery, -cap, cap);
        if (fabs(recovery) < cap)
            dp.x = P.beta / P.dt;
        else
            dp.z = sign(recovery) * sign(incident);
    }
    if (Differentiate) {
        slopes[0] = dp;
        slopes[1] = dv;
    }
    return {rhs, velocityRhs, contactFlags, arrival};
}

inline float steel_snapshot_row_velocity(uint gi, uint worlds, const device int* meta,
                                         const device float* rowJ, const device float* vSnap) {
    const device float* J = rowJ + steel_row_slot(gi, worlds) * ROW_STRIDE;
    float speed = 0;
    for (int slot = 0; slot < 2; slot++) {
        int start = meta[gi * 8 + slot * 2], width = meta[gi * 8 + slot * 2 + 1];
        for (int k = 0; k < width; k++) speed += J[slot * BLOCK_DOFS + k] * vSnap[start + k];
    }
    return speed;
}

#if STEEL_RECORD_PULLBACK
// Capture beside the primal response. Compiling its mass response and row
// targets together with slope arithmetic can change forward roundoff.
kernel void steel_capture_target_slopes(constant Params& P [[buffer(0)]],
                                        const device int* rowBlockMeta [[buffer(1)]],
                                        const device float* vHat [[buffer(8)]],
                                        const device int* rowCount [[buffer(9)]],
                                        const device float* rowJ [[buffer(10)]],
                                        const device float* rowPhi [[buffer(11)]],
                                        const device float* rowRest [[buffer(12)]],
                                        const device float* rowTargetVel [[buffer(13)]],
                                        const device int* rowType [[buffer(14)]],
                                        const device float* vStart [[buffer(19)]],
                                        device float4* targetSlopes [[buffer(24)]],
                                        uint tid [[thread_position_in_grid]]) {
    uint world = tid % P.worldCount, row = tid / P.worldCount;
    if (row >= P.mappedMaxRows || int(row) >= rowCount[world])
        return;
    uint gi = world * MAX_ROWS + row;
    int type = rowType[gi];
    bool impact = type == ROW_CONTACT || type == ROW_JOINT_LIMIT;
    float initial = impact ? steel_snapshot_row_velocity(gi, P.worldCount, rowBlockMeta, rowJ, vStart) : 0;
    float incident = impact || type == ROW_BILATERAL
        ? steel_snapshot_row_velocity(gi, P.worldCount, rowBlockMeta, rowJ, vHat) : 0;
    float depenetration = P.maxDepenetrationVelocity;
#if STEEL_HAS_BODY_DEPENETRATION
    if (type == ROW_CONTACT)
        depenetration = as_type<float>(rowBlockMeta[gi * 8 + 7]);
#endif
    float4 slopes[2];
    steel_row_targets<true>(P, type, rowPhi[gi], initial, incident, rowTargetVel[gi], rowRest[gi], depenetration, slopes);
    targetSlopes[2 * gi] = slopes[0];
    targetSlopes[2 * gi + 1] = slopes[1];
}
#endif

// Compute indirect threadgroup counts for world-minor row kernels over only
// [0, min(max_w rowCount[w], P.mappedMaxRows) * P.worldCount) instead of full
// row capacity. Writes three MTLDispatchThreadgroupsIndirectArguments entries:
// offset 0 (tgWidth=256), offset 12 (tgWidth=128), offset 24 (tgWidth=64).
kernel void steel_row_dispatch_args(constant Params& P [[buffer(0)]],
                                    device int* rowCount [[buffer(1)]],
                                    device uint* args [[buffer(2)]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    uint localMax = 0u;
    for (uint w = tid; w < P.worldCount; w += 256u) {
        int c = rowCount[w];
        if (c > 0)
            localMax = max(localMax, uint(c));
    }
    threadgroup uint shared[8];
    uint s = simd_max(localMax);
    if ((tid & 31u) == 0u)
        shared[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint maxRows = 0u;
        for (uint k = 0u; k < 8u; ++k)
            maxRows = max(maxRows, shared[k]);
        maxRows = min(maxRows, P.mappedMaxRows);
#if STEEL_COMPACT_ROWS
        device int* rowStart = rowCount + 4u * P.worldCount + 2u;
        if (steel_sparse_aborted(P)) {
            maxRows = 0u;
            for (uint w = 0u; w <= P.worldCount; ++w)
                rowStart[w] = 0;
        } else {
            uint running = 0u;
            rowStart[0] = 0;
            for (uint w = 0u; w < P.worldCount; ++w) {
                uint c = rowCount[w] > 0 ? min(uint(rowCount[w]), P.mappedMaxRows) : 0u;
                running += c;
                rowStart[w + 1u] = int(running);
            }
            if (running > P.mappedCompactYRows && P.mappedCompactYRows < P.worldCount * MAX_ROWS) {
                device atomic_uint* compactDemand = (device atomic_uint*)(rowCount + 5u * P.worldCount + 3u);
                atomic_fetch_max_explicit(compactDemand, running, memory_order_relaxed);
                device atomic_uint* growFlag = (device atomic_uint*)(rowCount + 4u * P.worldCount);
                atomic_fetch_max_explicit(growFlag, 1u, memory_order_relaxed);
                device atomic_uint* overStep = (device atomic_uint*)(rowCount + 4u * P.worldCount + 1u);
                atomic_fetch_min_explicit(overStep, P.stepIndex, memory_order_relaxed);
                maxRows = 0u;
            }
        }
#endif
        uint active = maxRows * P.worldCount;
        args[0] = (active + 255u) / 256u;
        args[1] = 1u;
        args[2] = 1u;
        args[3] = (active + 127u) / 128u;
        args[4] = 1u;
        args[5] = 1u;
        args[6] = (active + 63u) / 64u;
        args[7] = 1u;
        args[8] = 1u;
        // Offset 36: 2D world-coherent dispatch (x = row in world, y = world), tgWidth = 32.
        args[9] = (maxRows + 31u) / 32u;
        args[10] = P.worldCount;
        args[11] = 1u;
    }
}

kernel void steel_response(constant Params& P [[buffer(0)]],
                           device int* rowBlockMeta [[buffer(1)]],
                           const device int* dofArticulation [[buffer(2)]],
                           const device int* artDofStart [[buffer(3)]],
#if STEEL_HETEROGENEOUS_WORLDS
                           const device int* worldDofStart [[buffer(5)]],
#endif
                           const device int* artLStart [[buffer(6)]],
                           const device float* Lbuf [[buffer(7)]],
                           const device float* vHat [[buffer(8)]],
                           device int* rowCount [[buffer(9)]],
                           const device float* rowJ [[buffer(10)]],
                           const device float* rowPhi [[buffer(11)]],
                           const device float* rowRest [[buffer(12)]],
                           const device float* rowTargetVel [[buffer(13)]],
                           const device int* rowType [[buffer(14)]],
                           device float* rowY [[buffer(15)]],
                           device float* rowDiag [[buffer(16)]],
                           device float* rowRhs [[buffer(17)]],
                           device float* rowMuOut [[buffer(4)]],
                           device float* rowContactFlags [[buffer(18)]],
                           const device float* vStart [[buffer(19)]],
                           device float* rowRhsU [[buffer(20)]],
#if STEEL_HAS_CLOSURE_DIRECT && !STEEL_RECORD_PULLBACK
                           const device ClosureRowInfo* closureInfo [[buffer(21)]],
                           const device int* artClosureRep [[buffer(25)]],
#endif
#if STEEL_HAS_KINEMATIC_BODIES
                           const device int* articulationFlags [[buffer(22)]],
#endif
#if STEEL_DEVICE_DYNAMICS_SCRATCH
                           device float* responseScratch [[buffer(23)]],
#endif
#if STEEL_RECORD_PULLBACK && STEEL_FACTOR_ROWS
                           device float* physicalResponse [[buffer(24)]],
#endif
                           uint2 tid [[thread_position_in_grid]],
                           uint lid [[thread_index_in_threadgroup]]) {
#if !STEEL_COMPILED_SPARSE_RESPONSE && !STEEL_DEVICE_DYNAMICS_SCRATCH && STEEL_BLOCK_DOFS > 16 && STEEL_BLOCK_DOFS <= 64
    threadgroup float tgY[32 * BLOCK_DOFS];
    threadgroup float* yBuf = tgY + lid * BLOCK_DOFS;
#if STEEL_HAS_CLOSURE_DIRECT && !STEEL_RECORD_PULLBACK && !STEEL_FACTOR_ROWS && !STEEL_COUPLED_MODE
    threadgroup float tgYNext[32 * BLOCK_DOFS];
    threadgroup float* yNext = tgYNext + lid * BLOCK_DOFS;
#endif
#endif
    uint i = tid.x;
    uint w = tid.y;
    if (steel_sparse_aborted(P) || w >= P.worldCount || i >= P.mappedMaxRows || (int)i >= rowCount[w])
        return;
    const uint gi = w * MAX_ROWS + i;
    const uint slotIdx = steel_row_slot(w, i, P.worldCount);
    const device float* J = rowJ + slotIdx * ROW_STRIDE;
#if STEEL_COMPACT_ROWS
    const uint ySlot = uint(rowCount[4u * P.worldCount + 2u + w]) + i;
    device float* Y = rowY + ySlot * ROW_STRIDE;
#else
    device float* Y = rowY + slotIdx * ROW_STRIDE;
#endif

    const int rt = rowType[gi];
    float depenetration = P.maxDepenetrationVelocity;
    if (rt == ROW_CONTACT)
        depenetration = as_type<float>(rowBlockMeta[gi * 8 + 7]);

    float diag = P.cfm;
    bool firstTangent = (rt == ROW_FRICTION || rt == ROW_ROLLING) && int(i) + 1 < rowCount[w]
                        && rowType[gi + 1] == rt;
    float tangentCross = 0;
#if STEEL_COUPLED_MODE
    const bool coupledTangent = rt == ROW_FRICTION;
    const int contactNormal = int(gi) - (firstTangent ? 1 : 2);
    float coupledCross = 0;
#endif
    bool classifySlip = rt == ROW_FRICTION && int(i) >= 2 && rowType[gi - 1] == ROW_FRICTION
                        && rowRest[gi] > rowMuOut[gi] + 1e-6f && rowBlockMeta[gi * 8 + 6] == 0;
    float2 incomingSlip = 0;
    bool canImpact = rt == ROW_CONTACT || rt == ROW_JOINT_LIMIT;
    float incident = 0, initial = 0;
#if STEEL_HAS_CLOSURE_DIRECT && !STEEL_RECORD_PULLBACK
    const bool skipFactoredClosure = steel_closure_row(rt)
        && (closureInfo[rowBlockMeta[gi * 8 + 5]].meta.z != 0);
    const bool directSweepEligibleRow =
        (rt == ROW_CONTACT || rt == ROW_FRICTION || rt == ROW_JOINT_LIMIT || rt == ROW_VELOCITY_LIMIT
         || rt == ROW_JOINT_FRICTION || rt == ROW_ROLLING || rt == ROW_SPIN);
#else
    constexpr bool skipFactoredClosure = false;
#endif
#if STEEL_FACTOR_ROWS
    // A prescribed articulation has no factor entries: its fixed velocity enters the row
    // as a constant, as its dense J did against its unchanged velocity.
    float prescribedVelocity = 0;
    // The row's nonzero entries, (value, world dof), replace its dense Z.
    device float2* entries = (device float2*)Y;
    int entryCount = 0;
#if STEEL_HETEROGENEOUS_WORLDS
    const int worldBase = worldDofStart[w];
#else
    const int worldBase = int(w) * int(P.dofCount / P.worldCount);
#endif
#endif
    for (int slot = 0; slot < 2; slot++) {
        int start = rowBlockMeta[gi * 8 + slot * 2 + 0];
        int width = rowBlockMeta[gi * 8 + slot * 2 + 1];
        if (width <= 0)
            continue;
        int art = dofArticulation[start];
        const device float* L = Lbuf + artLStart[art];
        int n = width;
        // H = L^T L (steel_dynamics). The row in factor coordinates is
        // z = L^-T J^T, nonzero only on the ancestors of J's dofs; the
        // response M^-1 J^T is y = L^-1 z.
#if STEEL_DEVICE_DYNAMICS_SCRATCH
        device float* y = responseScratch + slotIdx * BLOCK_DOFS;
#elif STEEL_COMPILED_SPARSE_RESPONSE
        float y[STEEL_COMPILED_MAX_ART_DOF];
#elif STEEL_BLOCK_DOFS > 16 && STEEL_BLOCK_DOFS <= 64
        threadgroup float* y = yBuf;
#else
        float y[BLOCK_DOFS];
#endif
#if STEEL_HAS_KINEMATIC_BODIES
        const bool prescribed = (articulationFlags[art] & 16) != 0;
#else
        constexpr bool prescribed = false;
#endif
        const bool needsPhysicalY =
#if !STEEL_FACTOR_ROWS || STEEL_RECORD_PULLBACK
            true;
#else
            firstTangent
#if STEEL_COUPLED_MODE
            || coupledTangent
#endif
            ;
#endif
        const device float* Jslot = J + slot * BLOCK_DOFS;
        const device float* Jprev =
            classifySlip ? (rowJ + steel_row_slot(gi - 1, P.worldCount) * ROW_STRIDE + slot * BLOCK_DOFS) : nullptr;
        for (int k = 0; k < n; k++) {
            const float jk = Jslot[k];
            y[k] = prescribed ? 0.0f : jk;
            if (jk != 0.0f) {
                const float vhk = vHat[start + k];
                incident += jk * vhk;
#if STEEL_FACTOR_ROWS
                if (prescribed)
                    prescribedVelocity += jk * vhk;
#endif
                if (canImpact)
                    initial += jk * vStart[start + k];
                if (classifySlip)
                    incomingSlip.y += jk * vStart[start + k];
            }
            if (classifySlip) {
                const float vsk = vStart[start + k];
                incomingSlip.x += Jprev[k] * vsk;
            }
        }
        if (skipFactoredClosure)
            continue;
#if STEEL_HAS_CLOSURE_DIRECT && !STEEL_RECORD_PULLBACK && !STEEL_FACTOR_ROWS && !STEEL_COUPLED_MODE
        // ClosureDirect's sweep_rows overwrites Y[slot] and updates rowDiag by (newDot - oldDot).
        // Zero Y[slot] (oldDot == 0) and skip the O(n^2) dense forward solve completely; for firstTangent
        // compute exact tangentCross = (L^-T Jnext^T) . (L^-T J^T) via the sparse back-solve alone.
        if (directSweepEligibleRow) {
            const int repC = artClosureRep[art];
            if (repC >= 0 && closureInfo[repC].meta.y >= 0 && closureInfo[repC].meta.z != 0) {
                device float* Yslot = Y + slot * BLOCK_DOFS;
                for (int k = 0; k < n; k++)
                    Yslot[k] = 0.0f;
                if (firstTangent && !prescribed) {
                    const device float* Jnext =
                        rowJ + steel_row_slot(gi + 1, P.worldCount) * ROW_STRIDE + slot * BLOCK_DOFS;
#if STEEL_COMPILED_SPARSE_RESPONSE && !STEEL_DEVICE_DYNAMICS_SCRATCH
                    float yNext[STEEL_COMPILED_MAX_ART_DOF];
                    for (int k = 0; k < n; k++)
                        yNext[k] = Jnext[k];
                    tangentCross += steel_compiled_sparse_backsolve_pair(art, L, y, yNext);
#elif !STEEL_DEVICE_DYNAMICS_SCRATCH && STEEL_BLOCK_DOFS > 16 && STEEL_BLOCK_DOFS <= 64
                    for (int k = 0; k < n; k++)
                        yNext[k] = Jnext[k];
                    for (int r = n - 1; r >= 0; r--) {
                        float yr = y[r];
                        float yn = yNext[r];
                        if (yr == 0.0f && yn == 0.0f)
                            continue;
                        const float lrr = L[r * n + r];
                        yr /= lrr;
                        yn /= lrr;
                        y[r] = yr;
                        yNext[r] = yn;
                        tangentCross += yr * yn;
                        for (int k = 0; k < r; k++) {
                            float lrk = L[r * n + k];
                            if (lrk != 0.0f) {
                                y[k] -= lrk * yr;
                                yNext[k] -= lrk * yn;
                            }
                        }
                    }
#else
                    int firstNz = n;
                    for (int r = n - 1; r >= 0; r--) {
                        if (y[r] == 0.0f) continue;
                        firstNz = r;
                        const float yr = y[r] / L[r * n + r];
                        y[r] = yr;
                        for (int k = 0; k < r; k++) y[k] -= L[r * n + k] * yr;
                    }
                    for (int r = firstNz; r < n; r++) {
                        float sv = y[r];
                        for (int k = firstNz; k < r; k++) sv -= L[r * n + k] * y[k];
                        y[r] = sv / L[r * n + r];
                    }
                    for (int k = 0; k < n; k++) tangentCross += Jnext[k] * y[k];
#endif
                }
                continue;
            }
        }
#endif
#if STEEL_COMPILED_SPARSE_RESPONSE && !STEEL_DEVICE_DYNAMICS_SCRATCH
        int firstNz = steel_compiled_sparse_backsolve(art, L, y);
#else
        int firstNz = n;
        for (int r = n - 1; r >= 0; r--) {
            if (y[r] == 0.0f)
                continue;
            firstNz = r;
            const float yr = y[r] / L[r * n + r];
            y[r] = yr;
            for (int k = 0; k < r; k++)
                y[k] -= L[r * n + k] * yr;
        }
#endif
#if STEEL_FACTOR_ROWS
        // At most the two bodies' ancestor chains: the host sizes BLOCK_DOFS
        // for them (SteelMetalSolver.rowBlockDofs). Keep the diagonal formula
        // identical whether or not the pullback tape also records physical Y.
        for (int k = firstNz; k < n; k++) {
            const float zk = y[k];
            if (zk != 0.0f) {
                entries[entryCount++] = float2(zk, as_type<float>(uint(start + k - worldBase)));
                diag += zk * zk;
            }
        }
#endif
        if (needsPhysicalY) {
#if STEEL_COMPILED_SPARSE_RESPONSE && !STEEL_DEVICE_DYNAMICS_SCRATCH
            steel_compiled_sparse_fwsolve(art, L, y, firstNz);
#else
            for (int r = firstNz; r < n; r++) {
                float sv = y[r];
                for (int k = firstNz; k < r; k++)
                    sv -= L[r * n + k] * y[k];
                y[r] = sv / L[r * n + r];
            }
#endif
            const device float* Jnext =
                firstTangent ? (rowJ + steel_row_slot(gi + 1, P.worldCount) * ROW_STRIDE + slot * BLOCK_DOFS) : nullptr;
#if STEEL_COUPLED_MODE
            const device float* Jcoupled =
                coupledTangent
                    ? (rowJ + steel_row_slot(uint(contactNormal), P.worldCount) * ROW_STRIDE + slot * BLOCK_DOFS)
                    : nullptr;
#endif
            for (int k = 0; k < n; k++) {
                const float yk = y[k];
#if !STEEL_FACTOR_ROWS
                Y[slot * BLOCK_DOFS + k] = yk;
#elif STEEL_RECORD_PULLBACK
                // The solve keeps packed Z, but the endpoint differentiates the physical response.
                physicalResponse[gi * ROW_STRIDE + slot * BLOCK_DOFS + k] = yk;
#endif
                if (yk == 0.0f)
                    continue;
#if !STEEL_FACTOR_ROWS
                diag += Jslot[k] * yk;
#endif
                if (firstTangent)
                    tangentCross += Jnext[k] * yk;
#if STEEL_COUPLED_MODE
                if (coupledTangent)
                    coupledCross += Jcoupled[k] * yk;
#endif
            }
        }
    }
    if (rowType[gi] == ROW_BILATERAL && !skipFactoredClosure) {
        // Relative compliance + singular floor — see SteelOptions.
        float raw = max(diag - P.cfm, 0.0f);
        float frac = P.closureSingularDiag / (P.closureSingularDiag + raw);
        float alphaRow = P.closureCompliance * raw + (P.closureComplianceSoft / (P.dt * P.dt)) * frac;
        diag += alphaRow;
        rowMuOut[gi] = alphaRow;
    }
    if (rowType[gi] == ROW_DRIVE) {
#if STEEL_DRIVE_VELOCITY_LIMITS
        if (P.clampsDrivenVelocities) rowBlockMeta[gi * 8 + 6] = as_type<int>(diag); // unsoftened speed-clamp diagonal
#endif
        diag += rowMuOut[gi] - P.cfm;
    }
#if STEEL_HAS_CLOSURE_ROTORS
    if (rowType[gi] == ROW_ROTOR)
        diag += rowMuOut[gi];
#endif
    rowDiag[gi] = diag;
#if STEEL_FACTOR_ROWS
    rowBlockMeta[gi * 8 + 7] = entryCount;
    // Zero entries up to eight: the solve loads a row's first eight without
    // waiting for its count.
    for (int k = entryCount; k < (BLOCK_DOFS < 16 ? BLOCK_DOFS : 16); k++)
        entries[k] = float2(0.0f);
#endif

    SteelRowTargets targets = steel_row_targets<false>(
        P, rowType[gi], rowPhi[gi], initial, incident, rowTargetVel[gi], rowRest[gi], depenetration, nullptr);
    if (targets.arrival)
        atomic_store_explicit((device atomic_int*)(rowCount + 2 * P.worldCount + w), 1, memory_order_relaxed);
    float rhs = targets.position, velocityRhs = targets.terminal;
    uint contactFlags = targets.flags;
    if (classifySlip) {
#if STEEL_HAS_KINEMATIC_ROTATION
        incomingSlip -= float2(rowTargetVel[gi - 1], rowTargetVel[gi]);
#endif
        if (length(incomingSlip) > 1e-6f) {
            contactFlags |= CONTACT_STARTED_SLIDING;
            // Spare second-plane entries retain the incoming vector for a
            // local stopping event.
            int base = P.worldCount * MAX_ROWS + int(gi) - 2;
            rowContactFlags[base] = incomingSlip.x;
            rowContactFlags[base + 1] = incomingSlip.y;
        }
    }
#if STEEL_FACTOR_ROWS
    rhs += prescribedVelocity;
    velocityRhs += prescribedVelocity;
#endif
    rowRhs[gi] = rhs;
    rowRhsU[gi] = velocityRhs;
#if STEEL_COUPLED_MODE
    if (coupledTangent)
        rowBlockMeta[gi * 8 + 6] = as_type<int>(coupledCross);
#endif
    // Normals store classification bits; the first tangent stores its
    // off-diagonal response; the second stores incoming-slip classification.
    rowContactFlags[gi] = firstTangent ? tangentCross : as_type<float>(contactFlags);
}

// ════════════════════════════════════════════════════════════════════════
// K5 — velocity-pass rhs (end-gap classification on vSnap).
// ════════════════════════════════════════════════════════════════════════

// Only a speculative unilateral row without a timed event needs its target
// finalized: the position solve determines whether its end gap has closed.
kernel void steel_velocity_rhs(constant Params& P [[buffer(0)]],
                               device int* rowBlockMeta [[buffer(1)]],
                               const device float* vSnap [[buffer(4)]],
                               device int* rowCount [[buffer(5)]],
                               const device float* rowJ [[buffer(6)]],
                               const device float* rowPhi [[buffer(7)]],
                               const device float* rowTargetVel [[buffer(9)]],
                               const device int* rowType [[buffer(10)]],
                               device float* rowRhsU [[buffer(11)]],
                               const device float* rowContactFlags [[buffer(12)]],
#if STEEL_RECORD_PULLBACK
                               device float4* targetSlopes [[buffer(24)]],
#endif
                               uint tid [[thread_position_in_grid]]) {
    if (steel_sparse_aborted(P))
        return;
    uint i = tid / P.worldCount;
    uint w = tid - i * P.worldCount;
    if (i >= P.mappedMaxRows || (int)i >= rowCount[w])
        return;
    const uint gi = w * MAX_ROWS + i;
#if STEEL_ARTICULATED_TORSION
    if (rowType[gi] == ROW_TORSION) {
        const int base = int(w) * MAX_ROWS;
        for (int member = rowBlockMeta[gi * 8 + 6]; member >= 0; member = rowBlockMeta[(base + member) * 8 + 6]) {
            const uint row = base + member;
            const float separation = rowPhi[row];
            if (separation <= END_GAP_SLOP) return;
            const float speed = steel_snapshot_row_velocity(row, P.worldCount, rowBlockMeta, rowJ, vSnap) - rowTargetVel[row];
            if (separation + P.dt * speed <= END_GAP_SLOP) return;
        }
        // No witness reached the surface. The velocity sweep refunds accumulated
        // spin while continuing to project sliding against the final normal load.
        rowBlockMeta[gi * 8 + 5] = 0;
        return;
    }
#endif
    float phi = rowPhi[gi];
    if ((rowType[gi] != ROW_CONTACT && rowType[gi] != ROW_JOINT_LIMIT) || phi <= 0
        || (as_type<uint>(rowContactFlags[gi]) & CONTACT_TIMED_TARGET) != 0)
        return;
    // Newton's velocity-only rhs keeps a limit's phi / dt (kernels.py
    // compute_world_contact_velocity_bias).
    if (P.impactTargets == 0 && rowType[gi] == ROW_JOINT_LIMIT) {
        rowRhsU[gi] += phi / P.dt;
#if STEEL_RECORD_PULLBACK
        targetSlopes[2 * gi + 1].x += 1 / P.dt;
#endif
        return;
    }
    float velocity = steel_snapshot_row_velocity(gi, P.worldCount, rowBlockMeta, rowJ, vSnap);
    float endGap = phi + P.dt * (velocity - rowTargetVel[gi]);
    if (endGap > END_GAP_SLOP) {
        rowRhsU[gi] += phi / P.dt;
#if STEEL_RECORD_PULLBACK
        targetSlopes[2 * gi + 1].x += 1 / P.dt;
#endif
    } else if (phi > END_GAP_SLOP) {
        // Drives and other constraints can create an arrival absent from
        // the free-flight predictor. Complete its terminal velocity too.
        atomic_store_explicit((device atomic_int*)(rowCount + 2 * P.worldCount + w), 1, memory_order_relaxed);
    }
}

// ════════════════════════════════════════════════════════════════════════
// K6 — projected Gauss-Seidel: one SIMD group cooperates on a world, or
// independent narrow worlds occupy separate lanes. Row order is unchanged.
// ════════════════════════════════════════════════════════════════════════

// Exact local Schur solve for one authored loop closure (3 point or 6 weld
// rows). The cached factor uses 36 floats/closure; each live solve needs only
// its six residuals and six corrections in threadgroup memory.
// Factor each active closure once after all row responses are available.
// Every sweep then changes only the residual, preserving rank handling.
kernel void steel_prepare_closures(constant Params& P [[buffer(0)]],
                                   const device int* rowBlockMeta [[buffer(1)]],
#if STEEL_COMPACT_ROWS
                                   const device int* rowCount [[buffer(2)]],
#endif
                                   const device float* rowJ [[buffer(4)]],
                                   const device float* rowY [[buffer(5)]],
                                   const device float* rowDiag [[buffer(6)]],
                                   const device int* rowParent [[buffer(9)]],
                                   const device ClosureRowInfo* closureRowStart [[buffer(17)]],
                                   device float* closureFactors [[buffer(18)]],
#if STEEL_WARM_CLOSURES
                                   const device float* warmStore [[buffer(19)]],
                                   device float* rowLambda [[buffer(20)]],
#endif
                                   uint c [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (steel_sparse_aborted(P)) return;
    int4 location = closureRowStart[c].meta;
    uint w = uint(location.x);
    int first = location.y;
    if (first < 0 || location.z != 0)
        return;
    int n = rowParent[w * MAX_ROWS + first] - first;
    threadgroup float A[36];
    for (int entry = int(lane); entry < n * n; entry += 32) {
        int a = entry / n;
        int b = entry - a * n;
        int ga = int(w) * MAX_ROWS + first + a;
        int gb = int(w) * MAX_ROWS + first + b;
        float value = 0;
        if (a == b) {
            value = rowDiag[ga];
        } else {
#if STEEL_FACTOR_ROWS
            // J_a M^-1 J_b^T = Z_a . Z_b, over the entries both rows have.
#if STEEL_COMPACT_ROWS
            const uint yBase = uint(rowCount[4u * P.worldCount + 2u + w]);
            const device float2* Ea = (const device float2*)(rowY + (yBase + uint(first + a)) * ROW_STRIDE);
            const device float2* Eb = (const device float2*)(rowY + (yBase + uint(first + b)) * ROW_STRIDE);
#else
            const device float2* Ea = (const device float2*)(rowY + steel_row_slot(uint(ga), P.worldCount) * ROW_STRIDE);
            const device float2* Eb = (const device float2*)(rowY + steel_row_slot(uint(gb), P.worldCount) * ROW_STRIDE);
#endif
            int na = rowBlockMeta[ga * 8 + 7], nb = rowBlockMeta[gb * 8 + 7];
            for (int ea = 0; ea < na; ea++)
                for (int eb = 0; eb < nb; eb++)
                    if (as_type<uint>(Ea[ea].y) == as_type<uint>(Eb[eb].y))
                        value += Ea[ea].x * Eb[eb].x;
#else
            const device float* Ja = rowJ + steel_row_slot(uint(ga), P.worldCount) * ROW_STRIDE;
            const device float* Yb = rowY + steel_row_slot(uint(gb), P.worldCount) * ROW_STRIDE;
            for (int sa = 0; sa < 2; sa++) {
                int a0 = rowBlockMeta[ga * 8 + sa * 2 + 0];
                int an = rowBlockMeta[ga * 8 + sa * 2 + 1];
                if (an <= 0)
                    continue;
                for (int sb = 0; sb < 2; sb++) {
                    int b0 = rowBlockMeta[gb * 8 + sb * 2 + 0];
                    int bn = rowBlockMeta[gb * 8 + sb * 2 + 1];
                    if (bn <= 0)
                        continue;
                    int lo = max(a0, b0);
                    int hi = min(a0 + an, b0 + bn);
                    for (int d = lo; d < hi; d++) {
                        value += Ja[sa * BLOCK_DOFS + d - a0] * Yb[sb * BLOCK_DOFS + d - b0];
                    }
                }
            }
#endif
        }
        A[entry] = value;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        for (int a = 0; a < n; a++) {
            for (int b = 0; b < a; b++) {
                float value = 0.5f * (A[a * n + b] + A[b * n + a]);
                A[a * n + b] = value;
                A[b * n + a] = value;
            }
        }
        for (int a = 0; a < n; a++) {
            for (int b = 0; b <= a; b++) {
                float sum = A[a * n + b];
                for (int k = 0; k < b; k++) {
                    sum -= A[a * n + k] * A[b * n + k];
                }
                if (a == b) {
                    // Float32 Delassus roundoff on a redundant closure direction is O(1e-6..1e-5) * A_aa;
                    // a 1e-4 relative pivot floor drops rank-deficient rows instead of dividing by noise.
                    float floor = max(P.cfm, fabs(A[a * n + a]) * 1e-4f);
                    A[a * n + a] = sum > floor ? sqrt(sum) : -1.0f;
                } else if (A[b * n + b] < 0) {
                    A[a * n + b] = 0;
                } else {
                    A[a * n + b] = sum / A[b * n + b];
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = int(lane); k < n * n; k += 32) {
        closureFactors[c * 36 + k] = A[k];
    }
#if STEEL_WARM_CLOSURES
    // J' = diag(scale) E J. Project the stored canonical load into the
    // final local factor, never seeding a dropped pivot. K6 realizes it once.
    int a = int(lane);
    if (a < n && A[a * n + a] > 0) {
        const device ClosureRowInfo& info = closureRowStart[c];
        float scale = steel_closure_scale(info, a);
        int gi = w * MAX_ROWS + first + a;
        int j = rowBlockMeta[gi * 8 + 4] - a % 3;
        float3 load = float3(warmStore[j], warmStore[j + 1], warmStore[j + 2]);
        rowLambda[gi] = scale > 0 ? dot(info.basis[a], load) * P.dt / scale : 0;
    }
#endif
}

#ifndef STEEL_WORLD_LANES
#define STEEL_WORLD_LANES 32
#endif
#ifndef STEEL_COLOR_GROUPS
#define STEEL_COLOR_GROUPS 1
#endif
// Factor rows are zero-padded to ROW_BATCH entries; one world a lane, the
// solve loads that many straight-line, in the scope that uses them.
constant constexpr int ROW_BATCH = BLOCK_DOFS < 16 ? BLOCK_DOFS : 16;
#ifndef STEEL_ROW_TAIL
#define STEEL_ROW_TAIL 1
#endif
// One world a lane: a row's entries loaded straight-line into an array of the
// caller's scope, its dot, and its update from the same registers.
#define STEEL_LANE_ROW_LOAD(E, ROWS, GI) steel_load_row_batch(E, ROWS, GI);
template <typename Velocity> inline float steel_lane_row_dot(thread const float2* e, Velocity v) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < ROW_BATCH; j++)
        sum += e[j].x * v[as_type<uint>(e[j].y)];
    return sum;
}
template <typename Velocity> inline void steel_lane_row_add(thread const float2* e, float impulse, Velocity v) {
#pragma unroll
    for (int j = 0; j < ROW_BATCH; j++)
        v[as_type<uint>(e[j].y)] += e[j].x * impulse;
}
// Row-major view over rowJ / rowY (takes logical world-major index `gi = w * MAX_ROWS + row`).
struct SteelRowMajor {
    const device float* data;
    uint worlds;
#if STEEL_COMPACT_ROWS
    uint compactBase;
    uint worldRowBase;
#endif
    const device float* row(uint gi) const {
#if STEEL_COMPACT_ROWS
        return data + (compactBase + (gi - worldRowBase)) * ROW_STRIDE;
#else
        return data + steel_row_slot(gi, worlds) * ROW_STRIDE;
#endif
    }
};
// Entry k of a factor row: (value, world dof), packed in the row's rowY slice.
inline float2 steel_entry(SteelRowMajor rows, int gi, int k) {
    return ((const device float2*)rows.row(uint(gi)))[k];
}
inline void steel_load_row_batch(thread float2* e, SteelRowMajor rows, int gi) {
    const device float2* base = (const device float2*)rows.row(uint(gi));
    if ((ROW_STRIDE & 3) == 0) {
        const device float4* base4 = (const device float4*)base;
#pragma unroll
        for (int j = 0; j < ROW_BATCH / 2; j++) {
            float4 pair = base4[j];
            e[2 * j] = pair.xy;
            e[2 * j + 1] = pair.zw;
        }
        if (ROW_BATCH & 1)
            e[ROW_BATCH - 1] = base[ROW_BATCH - 1];
    } else {
#pragma unroll
        for (int j = 0; j < ROW_BATCH; j++)
            e[j] = base[j];
    }
}

// World-minor rows (STEEL_MINOR_ROWS: one world a lane, factor rows). The
// solve's inputs are packed so that element `row` of every world is
// contiguous (row * worlds + world) AND all fields of row `r` sit in a single
// contiguous prefix `[0, mappedMaxRows * stride * worlds)` for Metal 4 sparse
// buffer mapping while keeping 32-world SIMD coalescing.
#define STEEL_MINOR_ROWS (STEEL_SERIAL_WORLD_DOFS > 0 && STEEL_FACTOR_ROWS)
inline uint steel_minor(uint gi, uint worlds) {
    uint w = gi / MAX_ROWS;
    return (gi - w * MAX_ROWS) * worlds + w;
}
struct SteelMinorF {
    const device float* data;
    uint worlds;
    uint stride;
    uint field;
    float operator[](uint index) const {
        uint perRegion = worlds * MAX_ROWS;
        uint region = index < perRegion ? 0u : index / perRegion;
        uint gi = index - region * perRegion;
        uint w = gi / MAX_ROWS;
        uint row = gi - w * MAX_ROWS;
        return data[(row * stride + field + region) * worlds + w];
    }
};
struct SteelMinorI {
    const device int* data;
    uint worlds;
    uint stride;
    uint field;
    int operator[](uint gi) const {
        uint w = gi / MAX_ROWS;
        uint row = gi - w * MAX_ROWS;
        return data[(row * stride + field) * worlds + w];
    }
};
// rowBlockMeta's eight words a row, row-major outer + word middle + world inner.
struct SteelMinorMeta {
    const device int* data;
    uint worlds;
#if STEEL_COMPOUND_PATCH
    const device int* unpacked;
    int normalLink(uint i) const { return unpacked[i]; }
#endif
    int operator[](uint index) const {
        uint gi = index >> 3;
        uint w = gi / MAX_ROWS;
        uint row = gi - w * MAX_ROWS;
        return data[(row * 8u + (index & 7u)) * worlds + w];
    }
};
struct SteelMinorEntries {
    const device float2* data;
    uint worlds;
};
inline float2 steel_entry(SteelMinorEntries rows, int gi, int k) {
    uint w = uint(gi) / MAX_ROWS, row = uint(gi) - w * MAX_ROWS;
    return rows.data[(row * uint(BLOCK_DOFS) + uint(k)) * rows.worlds + w];
}
inline void steel_load_row_batch(thread float2* e, SteelMinorEntries rows, int gi) {
    uint w = uint(gi) / MAX_ROWS, row = uint(gi) - w * MAX_ROWS;
    const device float2* base = rows.data + row * uint(BLOCK_DOFS) * rows.worlds + w;
#pragma unroll
    for (int j = 0; j < ROW_BATCH; j++)
        e[j] = base[uint(j) * rows.worlds];
}
struct SteelMinorLambdas {
    device float* data;
    uint worlds;
    device float& operator[](uint gi) const { return data[steel_minor(gi, worlds)]; }
};
// A lane's world velocity in threadgroup memory, dof-major: dof d of the 32
// worlds of a SIMD group are 32 consecutive words, one bank each.
struct SteelLaneVelocity {
    threadgroup float* base;
    threadgroup float& operator[](uint d) const { return base[d * 32]; }
};
struct SteelMinorUnits {
    const device int2* data;
    uint worlds;
    int2 operator[](uint gi) const { return data[steel_minor(gi, worlds)]; }
};
// A world's lanes: all 32 of a SIMD group, an aligned part of one (two or
// four worlds a SIMD group, the per-row scalar logic then issued once for all
// of them), or one lane. Sums and the first lane's value over a world's lanes.
template <int Lanes> inline float steel_lane_sum(float x) {
    if (Lanes == 1)
        return x;
    if (Lanes == 32)
        return simd_sum(x);
    for (ushort offset = Lanes / 2; offset > 0; offset /= 2)
        x += simd_shuffle_xor(x, offset);
    return x;
}
template <int Lanes> inline float steel_lane_max(float x) {
    if (Lanes == 1)
        return x;
    if (Lanes == 32)
        return simd_max(x);
    for (ushort offset = Lanes / 2; offset > 0; offset /= 2)
        x = max(x, simd_shuffle_xor(x, offset));
    return x;
}
template <int Lanes> inline int steel_lane_min(int x) {
    if (Lanes == 1)
        return x;
    if (Lanes == 32)
        return simd_min(x);
    for (ushort offset = Lanes / 2; offset > 0; offset /= 2)
        x = min(x, simd_shuffle_xor(x, offset));
    return x;
}
template <int Lanes> inline int steel_lane_max(int x) {
    if (Lanes == 1)
        return x;
    if (Lanes == 32)
        return simd_max(x);
    for (ushort offset = Lanes / 2; offset > 0; offset /= 2)
        x = max(x, simd_shuffle_xor(x, offset));
    return x;
}
template <int Lanes> inline float steel_lane_first(float x, uint lane) {
    if (Lanes == 1)
        return x;
    if (Lanes == 32)
        return simd_broadcast(x, 0);
    return steel_lane_sum<Lanes>(lane == 0 ? x : 0.0f);
}
template <int Lanes> inline uint steel_lane_first(uint x, uint lane) {
    if (Lanes == 1)
        return x;
    if (Lanes == 32)
        return simd_broadcast(x, 0);
    uint y = lane == 0 ? x : 0u;
    for (ushort offset = Lanes / 2; offset > 0; offset /= 2)
        y |= simd_shuffle_xor(y, offset);
    return y;
}

// A row's two operations in the solve: its velocity (J v) and an impulse's
// change of velocity (v += Y dl). Factor rows (STEEL_FACTOR_ROWS) keep only
// the nonzero entries of Z = J L^-1, (value, world dof) pairs packed into the
// row's rowY slice, their count in meta word 7; Z serves as both J and Y.
// Otherwise two dense blocks of J and Y, as rowBlockMeta places them.
// A single lane computes each closure residual even in a cooperative solve.
// Use only live entries in both cooperative schedules for identical reduction
// order and to avoid racing on padding's dummy velocity index zero. Retain the
// straight-line padded loads only for worlds owned entirely by a single lane.
template <int Lanes, typename Velocity, typename RM, typename RJ>
inline float steel_row_dot(int gi, RM meta, RJ J, int dofBase, uint lane, Velocity v) {
    float partial = 0;
#if STEEL_FACTOR_ROWS
    constexpr bool padded = Lanes == 1 && STEEL_SERIAL_WORLD_DOFS > 0;
    int n = padded && !STEEL_ROW_TAIL ? 0 : meta[gi * 8 + 7];
    if (padded) {
        // One lane a world. A row's entries load straight-line into registers
        // in this scope (zero past its count): kept in a struct or behind a
        // loop of unknown length they went to per-thread memory, and long rows
        // took a serial tail, costing the solve 3x (Documentation/Modes.md).
        float2 e[ROW_BATCH];
#pragma unroll
        for (int j = 0; j < ROW_BATCH; j++)
            e[j] = steel_entry(J, gi, j);
#pragma unroll
        for (int j = 0; j < ROW_BATCH; j++)
            partial += e[j].x * v[as_type<uint>(e[j].y)];
#if STEEL_ROW_TAIL
        for (int k = ROW_BATCH; k < n; k++) {
            float2 x = steel_entry(J, gi, k);
            partial += x.x * v[as_type<uint>(x.y)];
        }
#endif
    } else {
        for (int k = int(lane); k < n; k += Lanes) {
            float2 x = steel_entry(J, gi, k);
            partial += x.x * v[as_type<uint>(x.y)];
        }
    }
#else
    const device float* R = J.row(uint(gi));
    for (int slot = 0; slot < 2; slot++) {
        int width = meta[gi * 8 + slot * 2 + 1];
        if (width <= 0) continue;
        int base = meta[gi * 8 + slot * 2] - dofBase;
#pragma unroll
        for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
            if (offset >= width) break;
            int d = offset + int(lane);
            if (d < width)
                partial += R[slot * BLOCK_DOFS + d] * v[base + d];
        }
    }
#endif
    return steel_lane_sum<Lanes>(partial);
}

template <int Lanes, typename Velocity, typename RM, typename RY>
inline void steel_row_add(int gi, float impulse, RM meta, RY Y, int dofBase, uint lane,
                          Velocity v) {
#if STEEL_FACTOR_ROWS
    constexpr bool padded = Lanes == 1 && STEEL_SERIAL_WORLD_DOFS > 0;
    int n = padded && !STEEL_ROW_TAIL ? 0 : meta[gi * 8 + 7];
    if (padded) {
        float2 e[ROW_BATCH];
#pragma unroll
        for (int j = 0; j < ROW_BATCH; j++)
            e[j] = steel_entry(Y, gi, j);
#pragma unroll
        for (int j = 0; j < ROW_BATCH; j++)
            v[as_type<uint>(e[j].y)] += e[j].x * impulse;
#if STEEL_ROW_TAIL
        for (int k = ROW_BATCH; k < n; k++) {
            float2 x = steel_entry(Y, gi, k);
            v[as_type<uint>(x.y)] += x.x * impulse;
        }
#endif
    } else {
        for (int k = int(lane); k < n; k += Lanes) {
            float2 x = steel_entry(Y, gi, k);
            v[as_type<uint>(x.y)] += x.x * impulse;
        }
    }
#else
    const device float* R = Y.row(uint(gi));
    for (int slot = 0; slot < 2; slot++) {
        int width = meta[gi * 8 + slot * 2 + 1];
        if (width <= 0) continue;
        int base = meta[gi * 8 + slot * 2] - dofBase;
#pragma unroll
        for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
            if (offset >= width) break;
            int d = offset + int(lane);
            if (d < width)
                v[base + d] += R[slot * BLOCK_DOFS + d] * impulse;
        }
    }
#endif
}


// A cooperative world with more reserved impulses than threadgroup space works
// directly in its device row buffer. Synchronize that address space between rows.
#if STEEL_DEVICE_SOLVE_LAMBDAS
#define STEEL_SOLVE_FENCE (mem_flags::mem_threadgroup | mem_flags::mem_device)
#else
#define STEEL_SOLVE_FENCE mem_flags::mem_threadgroup
#endif

template <int Lanes = 32, typename Velocity, typename Scratch, typename Lambdas, typename RM, typename RJ, typename RY, typename RF>
inline void steel_solve_closure_block(int first,
                                      int end,
                                      uint w,
                                      int dofBase,
                                      uint lane,
                                      constant Params& P,
                                      RM rowBlockMeta,
                                      RJ rowJ,
                                      RY rowY,
                                      RF rowDiag,
                                      RF rowRhs,
                                      RF rowMu,
                                      Lambdas rowLambda,
                                      const device float* closureFactors,
                                      Velocity v,
                                      Scratch scratch,
                                      thread float& sweepMaxDv) {
    const int n = end - first;
    int c = rowBlockMeta[(w * MAX_ROWS + first) * 8 + 5];
    const device float* A = closureFactors + c * 36;
    if (A[0] < 0.0f) {
        bool allSkipped = true;
        for (int a = 1; a < n; a++) {
            if (A[a * n + a] >= 0.0f) {
                allSkipped = false;
                break;
            }
        }
        if (allSkipped)
            return;
    }
    Scratch residual = scratch;
    Scratch delta = residual + 6;

    for (int a = int(lane); a < n; a += Lanes) {
        int ga = int(w) * MAX_ROWS + first + a;
#if STEEL_FACTOR_ROWS
        float jv = steel_row_dot<1>(ga, rowBlockMeta, rowJ, dofBase, 0, v);
#else
        const device float* Ja = rowJ.row(uint(ga));
        float jv = 0;
        for (int s = 0; s < 2; s++) {
            int base = rowBlockMeta[ga * 8 + s * 2 + 0] - dofBase;
            int width = rowBlockMeta[ga * 8 + s * 2 + 1];
            for (int d = 0; d < width; d++) {
                jv += Ja[s * BLOCK_DOFS + d] * v[base + d];
            }
        }
#endif
        residual[a] = jv + rowRhs[ga] + rowMu[ga] * rowLambda[ga];
    }
    if (Lanes > 1)
        simdgroup_barrier(STEEL_SOLVE_FENCE);

    if (lane == 0) {
        for (int a = 0; a < n; a++) {
            if (A[a * n + a] < 0) {
                delta[a] = 0;
                continue;
            }
            float sum = -residual[a];
            for (int k = 0; k < a; k++)
                sum -= A[a * n + k] * delta[k];
            delta[a] = sum / A[a * n + a];
        }
        for (int a = n - 1; a >= 0; a--) {
            if (A[a * n + a] < 0) {
                delta[a] = 0;
                continue;
            }
            float sum = delta[a];
            for (int k = a + 1; k < n; k++)
                sum -= A[k * n + a] * delta[k];
            delta[a] = sum / A[a * n + a];
        }
        for (int a = 0; a < n; a++) {
            delta[a] *= P.omega;
            uint ga = w * MAX_ROWS + first + a;
            rowLambda[ga] += delta[a];
            sweepMaxDv = max(sweepMaxDv, abs(delta[a]) * rowDiag[ga]);
        }
    }
    if (Lanes > 1)
        simdgroup_barrier(STEEL_SOLVE_FENCE);

    // Every row in one authored block has the same articulation slots.
    // Sum responses locally; only the SIMD-group variant needs a barrier.
    int gFirst = int(w) * MAX_ROWS + first;
#if STEEL_FACTOR_ROWS
    for (int a = 0; a < n; a++) {
        steel_row_add<Lanes>(gFirst + a, delta[a], rowBlockMeta, rowY, dofBase, lane, v);
        if (Lanes > 1)
            simdgroup_barrier(STEEL_SOLVE_FENCE);
    }
#else
    for (int s = 0; s < 2; s++) {
        int base = rowBlockMeta[gFirst * 8 + s * 2 + 0] - dofBase;
        int width = rowBlockMeta[gFirst * 8 + s * 2 + 1];
#pragma unroll
        for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
            int d = offset + int(lane);
            if (d < width) {
                float correction = 0;
                for (int a = 0; a < n; a++) {
                    int ga = int(w) * MAX_ROWS + first + a;
                    const device float* Ya = rowY.row(uint(ga));
                    correction += Ya[s * BLOCK_DOFS + d] * delta[a];
                }
                v[base + d] += correction;
            }
        }
    }
#endif
    if (Lanes > 1)
        simdgroup_barrier(STEEL_SOLVE_FENCE);
    if (Lanes > 1)
        simdgroup_barrier(mem_flags::mem_device);
}

// Conditional tangent maximum dissipation; same equation as SteelFriction.swift.
// eta enforces the Coulomb disk, not physical softness or a normal penalty.
inline bool steel_friction_disk_interior(
    float k00, float k11, float k01, float determinant, float2 b, float radius, thread float2& free) {
    if (!(determinant > 0))
        return false;
    free = float2(-k11 * b.x + k01 * b.y, k01 * b.x - k00 * b.y) / determinant;
    return dot(free, free) <= radius * radius;
}

inline float2 steel_friction_disk(float k00, float k11, float k01, float2 b, float radius) {
    if (!(radius > 0))
        return 0;
    float determinant = max(0.0f, k00 * k11 - k01 * k01);
    float2 free;
    if (steel_friction_disk_interior(k00, k11, k01, determinant, b, radius, free))
        return free;
    float speed = length(b);
    if (!(speed > 0))
        return 0;
    float halfTrace = 0.5f * (k00 + k11);
    float split = length(float2(0.5f * (k00 - k11), k01));
    float2 unitB = b / speed;
    if (split <= 1e-6f * halfTrace)
        return -unitB * radius;
    float lowerEigen = max(0.0f, halfTrace - split);
    float upperEigen = halfTrace + split;
    float speedPerImpulse = speed / radius;
    float lo = max(0.0f, speedPerImpulse - upperEigen);
    float hi = max(lo, speedPerImpulse - lowerEigen);
    // Rayleigh quotient along b starts within O(split^2 / eta^2) of the root (0-1 Newton steps for sliding contacts).
    float rayleigh = k00 * unitB.x * unitB.x + 2.0f * k01 * unitB.x * unitB.y + k11 * unitB.y * unitB.y;
    float eta = clamp(speedPerImpulse - rayleigh, lo, hi);
    if (determinant <= 0.0f && eta <= 0.0f)
        eta = hi;
    float2 result = 0;
    float magnitude = 0;
    for (int iteration = 0; iteration < 16; iteration++) {
        float det = determinant + eta * (k00 + k11 + eta);
        if (!(det > 0.0f))
            break;
        float invDet = 1.0f / det;
        float k00e = k00 + eta, k11e = k11 + eta;
        result = float2(-k11e * b.x + k01 * b.y, k01 * b.x - k00e * b.y) * invDet;
        magnitude = length(result);
        if (fabs(magnitude - radius) <= radius * 1e-5f)
            break;
        if (magnitude > radius)
            lo = eta;
        else
            hi = eta;
        float invMag = magnitude > 0.0f ? 1.0f / magnitude : 0.0f;
        float2 u = result * invMag;
        float quadUnit = k11e * u.x * u.x + k00e * u.y * u.y - 2.0f * k01 * u.x * u.y;
        float next = quadUnit > 0.0f ? eta + (1.0f - radius * invMag) * det / quadUnit : 0.5f * (lo + hi);
        eta = next > lo && next < hi ? next : 0.5f * (lo + hi);
    }
    return magnitude > radius ? result * (radius / magnitude) : result;
}

// A straight kinetic velocity ray can reach rest within the substep.
// A directional turn alone is not a stopping event.
inline bool steel_friction_stop_fraction(float3 start, float3 change, thread float& fraction) {
    float square = dot(change, change);
    if (!(square > 0))
        return false;
    fraction = -dot(start, change) / square;
    if (fraction < 0 || fraction > 1)
        return false;
    float tolerance = max(1e-6f, 32 * FLT_EPSILON * (length(start) + length(change)));
    return length(start + fraction * change) <= tolerance;
}
inline bool steel_friction_disk_event(float k00,
                                      float k11,
                                      float k01,
                                      float2 free,
                                      float2 start,
                                      float normal,
                                      float dynamic,
                                      float stat,
                                      thread float2& impulse,
                                      thread bool& sticking) {
    if (!(normal > 0) || !(dot(start, start) > 0))
        return false;
    float2x2 W(float2(k00, k01), float2(k01, k11));
    float2 ray = -dynamic * normal * normalize(start), increment = free - start;
    float fraction;
    if (!steel_friction_stop_fraction(float3(start, 0), float3(increment + W * ray, 0), fraction))
        return false;
    float2 holding = steel_friction_disk(k00, k11, k01, increment, stat * normal);
    float2 held = W * holding;
    sticking = length(held + increment) <= 2e-5f * (length(held) + length(increment));
    float remaining = 1 - fraction;
    float2 rest = sticking ? remaining * holding
                           : steel_friction_disk(k00, k11, k01, remaining * increment, remaining * dynamic * normal);
    impulse = fraction * ray + rest;
    return true;
}

// The normal row has already propagated through velocity. Solve the full 2x2
// tangent effective-mass block subject to the Coulomb disk, then fuse both
// response updates before one barrier. This covers points and patches.
template <int Lanes = 32, bool SharedJY = false, typename Velocity, typename Lambdas, typename RM, typename RJ, typename RY, typename RF>
inline float2 steel_solve_tangents(int first,
                                 int parent,
                                 uint w,
                                 int dofBase,
                                 uint lane,
                                 constant Params& P,
                                 RM rowBlockMeta,
                                 RJ rowJ,
                                 RY rowY,
                                 RF rowDiag,
                                 RF rowRhs,
                                 RF rowMu,
                                 RF rowStaticMu,
                                 RF rowContactFlags,
                                 Lambdas rowLambda,
                                 Velocity v,
                                 thread float& sweepMaxDv,
                                 bool relaxSupportFriction = false) {
    int g0 = int(w) * MAX_ROWS + first;
    int g1 = g0 + 1;
    float old[2] = {rowLambda[g0], rowLambda[g1]};
    int normalGlobal = int(w) * MAX_ROWS + parent;
    int loadKey = P.useFrictionPatches ? rowBlockMeta[g0 * 8 + 5] : 0;
    float normal = steel_friction_load(P, w, parent, loadKey, rowLambda, rowBlockMeta);
    // Unloaded contacts produce zero tangent impulse (zero disk radius): skip row dots,
    // effective-mass loads, disk projection, and (for full-group or single-lane worlds) barriers.
    if (!(normal > 0.0f)) {
        if (old[0] == 0.0f && old[1] == 0.0f) {
            if (Lanes > 1 && Lanes < 32)
                simdgroup_barrier(STEEL_SOLVE_FENCE);
            return float2(0.0f);
        }
        if (lane == 0) {
            rowLambda[g0] = 0.0f;
            rowLambda[g1] = 0.0f;
        }
        float d0 = -old[0], d1 = -old[1];
        sweepMaxDv = max(sweepMaxDv, max(abs(d0) * rowDiag[g0], abs(d1) * rowDiag[g1]));
#if STEEL_FACTOR_ROWS
#if !STEEL_ROW_TAIL
        if (Lanes == 1 && SharedJY) {
            float2 e0[ROW_BATCH], e1[ROW_BATCH];
            STEEL_LANE_ROW_LOAD(e0, rowY, g0)
            STEEL_LANE_ROW_LOAD(e1, rowY, g1)
            steel_lane_row_add(e0, d0, v);
            steel_lane_row_add(e1, d1, v);
        } else
#endif
        {
            steel_row_add<Lanes>(g0, d0, rowBlockMeta, rowY, dofBase, lane, v);
            if (Lanes > 1)
                simdgroup_barrier(STEEL_SOLVE_FENCE);
            steel_row_add<Lanes>(g1, d1, rowBlockMeta, rowY, dofBase, lane, v);
        }
#else
        const device float* y0 = rowY.row(uint(g0));
        const device float* y1 = rowY.row(uint(g1));
        for (int slot = 0; slot < 2; slot++) {
            int width = rowBlockMeta[g0 * 8 + slot * 2 + 1];
            if (width <= 0) continue;
            int base = rowBlockMeta[g0 * 8 + slot * 2 + 0] - dofBase;
#pragma unroll
            for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
                if (offset >= width) break;
                int d = offset + int(lane);
                if (d < width) {
                    int k = slot * BLOCK_DOFS + d;
                    v[base + d] += y0[k] * d0 + y1[k] * d1;
                }
            }
        }
#endif
        if (Lanes > 1)
            simdgroup_barrier(STEEL_SOLVE_FENCE);
        return float2(d0, d1);
    }

    float dynamicMu = max(rowMu[g0], 0.0f);
    float staticMu = max(rowStaticMu[g0], dynamicMu);
    bool hasStaticBand = staticMu > dynamicMu + 1e-6f;
    float velocity[2];
#if STEEL_FACTOR_ROWS
#if !STEEL_ROW_TAIL
    float2 tangentEntries0[ROW_BATCH], tangentEntries1[ROW_BATCH];
#endif
    int n0 = 0, n1 = 0;
    float2 cached0 = float2(0.0f), cached1 = float2(0.0f);
    if (SharedJY) {
        if (Lanes == 1) {
#if !STEEL_ROW_TAIL
            STEEL_LANE_ROW_LOAD(tangentEntries0, rowJ, g0)
            STEEL_LANE_ROW_LOAD(tangentEntries1, rowJ, g1)
            velocity[0] = steel_lane_row_dot(tangentEntries0, v);
            velocity[1] = steel_lane_row_dot(tangentEntries1, v);
#else
            velocity[0] = steel_row_dot<1>(g0, rowBlockMeta, rowJ, dofBase, 0u, v);
            velocity[1] = steel_row_dot<1>(g1, rowBlockMeta, rowJ, dofBase, 0u, v);
#endif
        } else {
            n0 = rowBlockMeta[g0 * 8 + 7];
            n1 = rowBlockMeta[g1 * 8 + 7];
            float p0 = 0.0f, p1 = 0.0f;
            if (n0 <= Lanes) {
                if (int(lane) < n0) {
                    cached0 = steel_entry(rowJ, g0, int(lane));
                    p0 = cached0.x * v[as_type<uint>(cached0.y)];
                }
            } else {
                for (int k = int(lane); k < n0; k += Lanes) {
                    float2 x = steel_entry(rowJ, g0, k);
                    p0 += x.x * v[as_type<uint>(x.y)];
                }
            }
            if (n1 <= Lanes) {
                if (int(lane) < n1) {
                    cached1 = steel_entry(rowJ, g1, int(lane));
                    p1 = cached1.x * v[as_type<uint>(cached1.y)];
                }
            } else {
                for (int k = int(lane); k < n1; k += Lanes) {
                    float2 x = steel_entry(rowJ, g1, k);
                    p1 += x.x * v[as_type<uint>(x.y)];
                }
            }
            velocity[0] = steel_lane_sum<Lanes>(p0);
            velocity[1] = steel_lane_sum<Lanes>(p1);
        }
    } else {
        velocity[0] = steel_row_dot<Lanes>(g0, rowBlockMeta, rowJ, dofBase, lane, v);
        velocity[1] = steel_row_dot<Lanes>(g1, rowBlockMeta, rowJ, dofBase, lane, v);
    }
#else
    const int4 bm = ((const device int4*)rowBlockMeta)[g0 * 2];
    const uint s0 = uint(first) * P.worldCount + w;
    const uint s1 = s0 + P.worldCount;
    const device float* j0 = rowJ.data + s0 * ROW_STRIDE;
    const device float* j1 = rowJ.data + s1 * ROW_STRIDE;
    const device float* y0 = rowY.data + s0 * ROW_STRIDE;
    const device float* y1 = rowY.data + s1 * ROW_STRIDE;
    float p0 = 0.0f, p1 = 0.0f;
    if (bm.y > 0) {
        int base = bm.x - dofBase;
#pragma unroll
        for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
            if (offset >= bm.y) break;
            int d = offset + int(lane);
            if (d < bm.y) {
                float vd = v[base + d];
                p0 = fma(j0[d], vd, p0);
                p1 = fma(j1[d], vd, p1);
            }
        }
    }
    if (bm.w > 0) {
        int base = bm.z - dofBase;
#pragma unroll
        for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
            if (offset >= bm.w) break;
            int d = offset + int(lane);
            if (d < bm.w) {
                int k = BLOCK_DOFS + d;
                float vd = v[base + d];
                p0 = fma(j0[k], vd, p0);
                p1 = fma(j1[k], vd, p1);
            }
        }
    }
    velocity[0] = steel_lane_sum<Lanes>(p0);
    velocity[1] = steel_lane_sum<Lanes>(p1);
#endif
    float k00 = rowDiag[g0], k11 = rowDiag[g1];
    float k01 = rowContactFlags[g0];
    float determinant = k00 * k11 - k01 * k01;
    float determinantFloor = max(P.cfm * P.cfm, abs(k00 * k11) * 1e-6f);
    bool fullRank = isfinite(determinant) && determinant > determinantFloor;

    float2 solveResidual = float2(velocity[0] + rowRhs[g0], velocity[1] + rowRhs[g1]);
#if STEEL_HAS_KINEMATIC_ROTATION
    velocity[0] = solveResidual[0];
    velocity[1] = solveResidual[1];
#endif
    float2 loadCandidate = float2(0);
    if (hasStaticBand) {
        if (fullRank) {
            loadCandidate =
                float2(old[0], old[1])
                + float2(-k11 * velocity[0] + k01 * velocity[1], k01 * velocity[0] - k00 * velocity[1]) / determinant;
        } else {
            loadCandidate = float2(old[0], old[1]) - float2(velocity[0] / k00, velocity[1] / k11);
        }
    }

    bool alreadySlipped = (as_type<uint>(rowContactFlags[g1]) & CONTACT_STARTED_SLIDING) != 0;
    bool sliding = false;
    float friction = dynamicMu;
    if (hasStaticBand) {
        float staticRadius = staticMu * normal;
        float tolerance = staticRadius * 1e-5f;
        sliding = alreadySlipped || length(loadCandidate) > staticRadius + tolerance;
        friction = sliding ? dynamicMu : staticMu;
    }
    float radius = friction * normal;
    float2 residualToSolve = sliding ? float2(velocity[0], velocity[1]) : solveResidual;
    float2 b = P.omega * residualToSolve - float2(k00 * old[0] + k01 * old[1], k01 * old[0] + k11 * old[1]);
    float2 candidate = steel_friction_disk(k00, k11, k01, b, radius);
    if (alreadySlipped) {
        int base = P.worldCount * MAX_ROWS + normalGlobal;
        float2 start = float2(rowContactFlags[base], rowContactFlags[base + 1]);
        float2 free =
            float2(velocity[0], velocity[1]) - float2(k00 * old[0] + k01 * old[1], k01 * old[0] + k11 * old[1]);
        bool sticking;
        if (steel_friction_disk_event(k00, k11, k01, free, start, normal, dynamicMu, staticMu, candidate, sticking)) {
            sliding = !sticking;
        }
    }

    if (relaxSupportFriction) {
        // The tangential solve holds the normal load fixed. With multiple supports,
        // taking its full correction can alternate between two loads indefinitely.
        // Relax the impulse and keep it inside the current contact's friction disk.
        const float2 prior = float2(old[0], old[1]);
        const float limit = max((sliding ? dynamicMu : staticMu) * normal, length(candidate));
        candidate = prior + 0.5f * (candidate - prior);
        const float magnitude = length(candidate);
        if (magnitude > limit)
            candidate *= limit / magnitude;
    }

    float d0 = candidate[0] - old[0];
    float d1 = candidate[1] - old[1];
    // Preserve history above, but avoid response reads, velocity writes and full-group barriers
    // when projection produces no impulse change.
    if (d0 != 0 || d1 != 0) {
        if (lane == 0) {
            rowLambda[g0] = candidate[0];
            rowLambda[g1] = candidate[1];
        }
        sweepMaxDv = max(sweepMaxDv, max(abs(d0) * k00, abs(d1) * k11));
#if STEEL_FACTOR_ROWS
        if (SharedJY) {
            if (Lanes == 1) {
#if !STEEL_ROW_TAIL
                steel_lane_row_add(tangentEntries0, d0, v);
                steel_lane_row_add(tangentEntries1, d1, v);
#else
                steel_row_add<1>(g0, d0, rowBlockMeta, rowY, dofBase, 0u, v);
                steel_row_add<1>(g1, d1, rowBlockMeta, rowY, dofBase, 0u, v);
#endif
            } else if (Lanes == 32 && n0 == n1 && n0 <= 32
                       && simd_all(int(lane) >= n0 || as_type<uint>(cached0.y) == as_type<uint>(cached1.y))) {
                // Matching DOF indices across both tangents fuse into one update without a middle barrier.
                if (int(lane) < n0) {
                    uint dof = as_type<uint>(cached0.y);
                    v[dof] = (v[dof] + cached0.x * d0) + cached1.x * d1;
                }
            } else {
                if (n0 <= Lanes) {
                    if (int(lane) < n0)
                        v[as_type<uint>(cached0.y)] += cached0.x * d0;
                } else {
                    steel_row_add<Lanes>(g0, d0, rowBlockMeta, rowY, dofBase, lane, v);
                }
                simdgroup_barrier(STEEL_SOLVE_FENCE);
                if (n1 <= Lanes) {
                    if (int(lane) < n1)
                        v[as_type<uint>(cached1.y)] += cached1.x * d1;
                } else {
                    steel_row_add<Lanes>(g1, d1, rowBlockMeta, rowY, dofBase, lane, v);
                }
            }
        } else {
            steel_row_add<Lanes>(g0, d0, rowBlockMeta, rowY, dofBase, lane, v);
            if (Lanes > 1)
                simdgroup_barrier(STEEL_SOLVE_FENCE);
            steel_row_add<Lanes>(g1, d1, rowBlockMeta, rowY, dofBase, lane, v);
        }
#else
        if (bm.y > 0) {
            int base = bm.x - dofBase;
#pragma unroll
            for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
                if (offset >= bm.y) break;
                int d = offset + int(lane);
                if (d < bm.y)
                    v[base + d] = fma(y1[d], d1, fma(y0[d], d0, v[base + d]));
            }
        }
        if (bm.w > 0) {
            int base = bm.z - dofBase;
#pragma unroll
            for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
                if (offset >= bm.w) break;
                int d = offset + int(lane);
                if (d < bm.w) {
                    int k = BLOCK_DOFS + d;
                    v[base + d] = fma(y1[k], d1, fma(y0[k], d0, v[base + d]));
                }
            }
        }
#endif
    }
#if STEEL_COLOR_GROUPS <= 1
    if (Lanes == 32) {
        if (d0 != 0 || d1 != 0)
            simdgroup_barrier(STEEL_SOLVE_FENCE);
    } else if (Lanes > 1) {
        simdgroup_barrier(STEEL_SOLVE_FENCE);
    }
#endif
    return float2(d0, d1);
}

// One scalar row: a contact normal, limit, drive, joint friction, spin or
// rolling row, or a friction row solved on its own against its sibling.
template <int Lanes = 32, bool SharedJY = false, typename Velocity, typename Lambdas, typename RM, typename RJ, typename RY, typename RF, typename RI>
inline void steel_solve_scalar_row(int i,
                                   uint w,
                                   int dofBase,
                                   uint lane,
                                   constant Params& P,
                                   RM rowBlockMeta,
                                   RJ rowJ,
                                   RY rowY,
                                   RF rowDiag,
                                   RF rowRhs,
                                   RF rowContactFlags,
                                   RI rowType,
                                   RI rowParent,
                                   RF rowMu,
                                   Lambdas rowLambda,
                                   RF rowStaticMu,
                                   Velocity v,
                                   thread float& sweepMaxDv,
                                   int knownType = -1) {
    uint gi = w * MAX_ROWS + i;
    int t = knownType >= 0 ? knownType : rowType[gi];
    bool wrote = false;
#if STEEL_ARTICULATED_TORSION
    float torsionLimit = 0;
    if (t == ROW_TORSION) {
        // Tangent pairs and spin share a Coulomb budget. Project the tangents
        // first if a later normal row decreased the support in this sweep.
        const int base = int(w) * MAX_ROWS, first = rowBlockMeta[gi * 8 + 6];
        float load = 0, sliding = 0;
        for (int n = first; n >= 0; n = rowBlockMeta[(base + n) * 8 + 6]) {
            load += max(rowLambda[base + n], 0.0f);
            if (n + 2 < i && rowType[base + n + 1] == ROW_FRICTION && rowParent[base + n + 1] == n)
                sliding += length(float2(rowLambda[base + n + 1], rowLambda[base + n + 2]));
        }
        float budget = rowMu[gi] * load;
        if (sliding > budget) {
            wrote = true;
            const float scale = budget / sliding;
            for (int n = first; n >= 0; n = rowBlockMeta[(base + n) * 8 + 6]) {
                if (n + 2 >= i || rowType[base + n + 1] != ROW_FRICTION || rowParent[base + n + 1] != n) continue;
                for (int k = 1; k <= 2; ++k) {
                    int tangent = base + n + k;
                    float oldTangent = rowLambda[tangent], next = oldTangent * scale;
                    sweepMaxDv = max(sweepMaxDv, abs(next - oldTangent) * rowDiag[tangent]);
                    if (Lanes > 1) simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
                    steel_row_add<Lanes>(tangent, next - oldTangent, rowBlockMeta, rowY, dofBase, lane, v);
                    if (lane == 0) rowLambda[tangent] = next;
                    if (Lanes > 1) simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
                }
            }
        } else {
            torsionLimit = as_type<float>(rowBlockMeta[gi * 8 + 5]) * (budget - sliding);
        }
    }
#endif
    // Rows with no effective mass never reach here (steel_solve_plan, steel_solve_row).
    float diag = rowDiag[gi];
#if STEEL_FACTOR_ROWS
#if !STEEL_ROW_TAIL
    float2 rowEntries[ROW_BATCH];
#endif
    int nEntries = 0;
    float2 cachedEntry = float2(0.0f);
    float dotVal = 0.0f;
    if (SharedJY) {
        if (Lanes == 1) {
#if !STEEL_ROW_TAIL
            STEEL_LANE_ROW_LOAD(rowEntries, rowJ, int(gi))
            dotVal = steel_lane_row_dot(rowEntries, v);
#else
            dotVal = steel_row_dot<1>(int(gi), rowBlockMeta, rowJ, dofBase, 0u, v);
#endif
        } else {
            nEntries = rowBlockMeta[gi * 8 + 7];
            float partial = 0.0f;
            if (nEntries <= Lanes) {
                if (int(lane) < nEntries) {
                    cachedEntry = steel_entry(rowJ, int(gi), int(lane));
                    partial = cachedEntry.x * v[as_type<uint>(cachedEntry.y)];
                }
            } else {
                for (int k = int(lane); k < nEntries; k += Lanes) {
                    float2 x = steel_entry(rowJ, int(gi), k);
                    partial += x.x * v[as_type<uint>(x.y)];
                }
            }
            dotVal = steel_lane_sum<Lanes>(partial);
        }
    } else {
        dotVal = steel_row_dot<Lanes>(int(gi), rowBlockMeta, rowJ, dofBase, lane, v);
    }
    float residual = dotVal + rowRhs[gi];
#else
    const int4 bm = ((const device int4*)rowBlockMeta)[gi * 2];
    const uint slotIdx = uint(i) * P.worldCount + w;
    const device float* Jr = rowJ.data + slotIdx * ROW_STRIDE;
    float partial = 0.0f;
    if (bm.y > 0) {
        int base = bm.x - dofBase;
#pragma unroll
        for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
            if (offset >= bm.y) break;
            int d = offset + int(lane);
            if (d < bm.y)
                partial = fma(Jr[d], v[base + d], partial);
        }
    }
    if (bm.w > 0) {
        int base = bm.z - dofBase;
#pragma unroll
        for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
            if (offset >= bm.w) break;
            int d = offset + int(lane);
            if (d < bm.w)
                partial = fma(Jr[BLOCK_DOFS + d], v[base + d], partial);
        }
    }
    float residual = steel_lane_sum<Lanes>(partial) + rowRhs[gi];
#endif
    float old = rowLambda[gi];
    if (t == ROW_DRIVE)
        residual += rowMu[gi] * old;
    float solveDiag = diag;
    float g = P.contactImpedance;
    if (P.velocityPass == 0 && t == ROW_CONTACT && g > 0
        && (as_type<uint>(rowContactFlags[gi]) & CONTACT_HARD_TARGET) == 0) {
        float rawDiag = max(diag - P.cfm, 0.0f);
        float alpha = g * rawDiag;
        residual += alpha * old;
        solveDiag = diag + alpha;
    }
    float delta = -residual / solveDiag;
    float relaxation = t == ROW_DRIVE ? 1.0f : P.omega;
    float neu = old + relaxation * delta;
    float deltaImpulse = 0;

    if (t == ROW_CONTACT || t == ROW_JOINT_LIMIT || t == ROW_VELOCITY_LIMIT) {
        // Accumulation permits a coupled row to release an inactive bound.
#if STEEL_ADHESION
        float lower = t == ROW_CONTACT ? -steel_contact_pull(gi, rowBlockMeta) : 0.0f;
#else
        constexpr float lower = 0.0f;
#endif
        neu = max(neu, lower);
        deltaImpulse = neu - old;
    } else if (t == ROW_DRIVE || t == ROW_JOINT_FRICTION) {
        // Box: the drive's effort or the joint friction bound.
        neu = clamp(neu, -rowStaticMu[gi], rowStaticMu[gi]);
        deltaImpulse = neu - old;
#if STEEL_HAS_MIMICS
    } else if (t == ROW_MIMIC) {
        deltaImpulse = neu - old;
#endif
#if STEEL_ARTICULATED_TORSION
    } else if (t == ROW_TORSION) {
        neu = clamp(neu, -torsionLimit, torsionLimit);
        deltaImpulse = neu - old;
#endif
    } else if (t == ROW_SPIN || t == ROW_ROLLING) {
        // The spin box (and a rolling row whose pair has no response).
        int loadKey = P.useFrictionPatches ? rowBlockMeta[gi * 8 + 5] : 0;
        float radius = max(rowMu[gi] * steel_friction_load(P, w, rowParent[gi], loadKey, rowLambda, rowBlockMeta), 0.0f);
        neu = clamp(neu, -radius, radius);
        deltaImpulse = neu - old;
    } else { // friction cone pair
        int parent = rowParent[gi];
        int parentGlobal = int(w) * MAX_ROWS + parent;
        bool alreadySlipped = (as_type<uint>(rowContactFlags[parentGlobal + 2]) & CONTACT_STARTED_SLIDING) != 0;
        int loadKey = P.useFrictionPatches ? rowBlockMeta[gi * 8 + 5] : 0;
        float normalImpulse = steel_friction_load(P, w, parent, loadKey, rowLambda, rowBlockMeta);
        float dynamicRadius = max(rowMu[gi] * normalImpulse, 0.0f);
        float staticRadius = max(rowStaticMu[gi] * normalImpulse, dynamicRadius);
        if (staticRadius <= 0) {
            neu = 0;
            deltaImpulse = neu - old;
        } else {
            int sib = (i == parent + 1) ? parent + 2 : parent + 1;
            uint gs = w * MAX_ROWS + sib;
            float sibOld = rowLambda[gs];
#if STEEL_HAS_KINEMATIC_ROTATION
            float targetVelocity = 0.0f;
#else
            float targetVelocity = -rowRhs[gi];
#endif
            float withoutAnchor = old + P.omega * (delta - targetVelocity / diag);
            float loadMagnitude = sqrt(withoutAnchor * withoutAnchor + sibOld * sibOld);
            bool sliding = alreadySlipped || loadMagnitude > staticRadius;
            if (sliding)
                neu = withoutAnchor;
            float mag = sqrt(neu * neu + sibOld * sibOld);
            float radius = sliding ? dynamicRadius : staticRadius;
            if (mag > radius) {
                wrote = true;
                float scale = radius / mag;
                neu *= scale;
                float sibNew = sibOld * scale;
                if (lane == 0)
                    rowLambda[gs] = sibNew;
                float sibDelta = sibNew - sibOld;
                sweepMaxDv = max(sweepMaxDv, abs(sibDelta) * rowDiag[gs]);
                steel_row_add<Lanes>(int(gs), sibDelta, rowBlockMeta, rowY, dofBase, lane, v);
#if STEEL_FACTOR_ROWS
                // The sibling's entries need not line up with this row's.
                if (Lanes > 1)
                    simdgroup_barrier(STEEL_SOLVE_FENCE);
#endif
            }
            deltaImpulse = neu - old;
        }
    }
    if (deltaImpulse != 0) {
        wrote = true;
        if (lane == 0)
            rowLambda[gi] = neu;
        sweepMaxDv = max(sweepMaxDv, abs(deltaImpulse) * diag);
#if STEEL_FACTOR_ROWS
        if (SharedJY) {
            if (Lanes == 1) {
#if !STEEL_ROW_TAIL
                steel_lane_row_add(rowEntries, deltaImpulse, v);
#else
                steel_row_add<1>(int(gi), deltaImpulse, rowBlockMeta, rowY, dofBase, 0u, v);
#endif
            } else if (nEntries <= Lanes) {
                if (int(lane) < nEntries)
                    v[as_type<uint>(cachedEntry.y)] += cachedEntry.x * deltaImpulse;
            } else {
                steel_row_add<Lanes>(int(gi), deltaImpulse, rowBlockMeta, rowY, dofBase, lane, v);
            }
        } else {
            steel_row_add<Lanes>(int(gi), deltaImpulse, rowBlockMeta, rowY, dofBase, lane, v);
        }
#else
        const device float* Yr = rowY.data + slotIdx * ROW_STRIDE;
        if (bm.y > 0) {
            int base = bm.x - dofBase;
#pragma unroll
            for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
                if (offset >= bm.y) break;
                int d = offset + int(lane);
                if (d < bm.y)
                    v[base + d] = fma(Yr[d], deltaImpulse, v[base + d]);
            }
        }
        if (bm.w > 0) {
            int base = bm.z - dofBase;
#pragma unroll
            for (int offset = 0; offset < BLOCK_DOFS; offset += Lanes) {
                if (offset >= bm.w) break;
                int d = offset + int(lane);
                if (d < bm.w)
                    v[base + d] = fma(Yr[BLOCK_DOFS + d], deltaImpulse, v[base + d]);
            }
        }
#endif
    }
#if STEEL_COLOR_GROUPS <= 1
    if (Lanes == 32) {
        if (wrote)
            simdgroup_barrier(STEEL_SOLVE_FENCE);
    } else if (Lanes > 1) {
        simdgroup_barrier(STEEL_SOLVE_FENCE);
    }
#endif
}

#if STEEL_COUPLED_MODE
template <typename RI, typename RM>
inline bool steel_coupled_point(int i, int end, uint gi, RI rowType, RM rowBlockMeta) {
    return i + 2 < end && rowType[gi] == ROW_CONTACT && rowBlockMeta[gi * 8 + 5] != 0
           && rowType[gi + 1] == ROW_FRICTION && rowType[gi + 2] == ROW_FRICTION;
}

template <int Lanes, typename Velocity, typename Lambdas, typename RM, typename RJ, typename RY, typename RF>
inline void steel_solve_contact_cone(int i, uint w, int dofBase, uint lane, constant Params& P, RM meta,
                                     RJ rowJ, RY rowY, RF diag, RF rhs, RF flags, RF mu, Lambdas lambda,
                                     Velocity v, thread float& sweepMaxDv) {
    const uint g = w * MAX_ROWS + i;
    const float3 old = float3(lambda[g], lambda[g + 1], lambda[g + 2]);
    const float3 residuals =
        float3(steel_row_dot<Lanes>(int(g), meta, rowJ, dofBase, lane, v) + rhs[g],
               steel_row_dot<Lanes>(int(g + 1), meta, rowJ, dofBase, lane, v) + rhs[g + 1],
               steel_row_dot<Lanes>(int(g + 2), meta, rowJ, dofBase, lane, v) + rhs[g + 2]);
    const float4 G0 = float4(max(diag[g] - P.cfm, 0.0f), as_type<float>(meta[(g + 1) * 8 + 6]),
                             as_type<float>(meta[(g + 2) * 8 + 6]), 0);
    const float4 G1 = float4(max(diag[g + 1] - P.cfm, 0.0f), flags[g + 1], max(diag[g + 2] - P.cfm, 0.0f), 0);
    const float pull = steel_contact_pull(g, meta);
    // The coupled laws take the just-solved scalar normal as their fallback.
    const float normal = max(old.x - P.omega * residuals.x / diag[g], -pull);
    const float dn = normal - old.x;
    float3 solved = contact_block(uint(meta[g * 8 + 5]), residuals.x + G0.x * dn,
                                  residuals.yz + G0.yz * dn, G0, G1, 0, mu[g + 1],
                                  float3(normal + pull, old.yz));
    solved.x -= pull;
    const float3 delta = solved - old;
    for (uint r = 0; r < 3; r++) {
        if (lane == 0)
            lambda[g + r] = solved[r];
        if (delta[r] != 0) {
            sweepMaxDv = max(sweepMaxDv, abs(delta[r]) * diag[g + r]);
            steel_row_add<Lanes>(int(g + r), delta[r], meta, rowY, dofBase, lane, v);
        }
        if (Lanes > 1)
            simdgroup_barrier(STEEL_SOLVE_FENCE);
    }
}
#endif

template <int Lanes = 32, typename Velocity, typename Lambdas, typename RM, typename RJ, typename RY, typename RF, typename RI>
inline int steel_solve_row(int i,
                           int unitEnd,
                           uint w,
                           int dofBase,
                           uint lane,
                           constant Params& P,
                           RM rowBlockMeta,
                           RJ rowJ,
                           RY rowY,
                           RF rowDiag,
                           RF rowRhs,
                           RF rowContactFlags,
                           RI rowType,
                           RI rowParent,
                           RF rowMu,
                           Lambdas rowLambda,
                           RF rowStaticMu,
                           Velocity v,
                           thread float& sweepMaxDv,
                           bool recordPointHistory = true) {
    (void)recordPointHistory;
    uint gi = w * MAX_ROWS + i;
    int t = rowType[gi];
    if (t == ROW_DRIVE && P.velocityPass != 0)
        return i + 1;

#if STEEL_COUPLED_MODE
    if (steel_coupled_point(i, unitEnd, gi, rowType, rowBlockMeta) && rowDiag[gi] > P.cfm * 4) {
        steel_solve_contact_cone<Lanes>(i, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs,
                                        rowContactFlags, rowMu, rowLambda, v, sweepMaxDv);
        return i + 3;
    }
#endif
    if ((t == ROW_FRICTION || t == ROW_ROLLING) && i + 1 < unitEnd) {
        int parent = rowParent[gi];
        int offset = i - parent;
        uint sibling = gi + 1;
        // A sliding pair follows its normal; a rolling pair (Newton's
        // free-rigid angular rows) is solved on its disk the same way.
        bool pairStart = t == ROW_FRICTION ? offset == 1 : rowType[gi - 1] != ROW_ROLLING;
        if (pairStart && rowType[sibling] == t && rowParent[sibling] == parent && rowDiag[gi] > 0
            && rowDiag[sibling] > 0 && rowBlockMeta[gi * 8 + 0] == rowBlockMeta[sibling * 8 + 0]
            && rowBlockMeta[gi * 8 + 1] == rowBlockMeta[sibling * 8 + 1]
            && rowBlockMeta[gi * 8 + 2] == rowBlockMeta[sibling * 8 + 2]
            && rowBlockMeta[gi * 8 + 3] == rowBlockMeta[sibling * 8 + 3]) {
            uint parentGlobal = w * MAX_ROWS + parent;
            int warmId = rowBlockMeta[parentGlobal * 8 + 4];
            if (warmId >= 0) {
                steel_solve_tangents<Lanes>(i, parent, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs,
                                            rowMu, rowStaticMu, rowContactFlags, rowLambda, v, sweepMaxDv);
                return i + 2;
            }
        }
    }

    if (rowDiag[gi] > P.cfm * 4)
        steel_solve_scalar_row<Lanes>(i, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs,
                                      rowContactFlags, rowType, rowParent, rowMu, rowLambda, rowStaticMu,
                                      v, sweepMaxDv, t);
    return i + 1;
}

// The solve's units, decided once a pass rather than on every sweep: what
// a sweep does at each row depends on the rows' types, parents, diagonals and
// blocks, which the pass never changes, and finding it out took a chain of
// dependent loads per row on every sweep. A unit is int2(kind | first row << 3,
// payload), in the order steel_solve_row visits them.
constant constexpr int UNIT_SCALAR = 0;            // payload: rowType[gi]
constant constexpr int UNIT_TANGENTS = 4;          // a point's friction tangent pair (payload: parent)
constant constexpr int UNIT_CONTACT_CONE = 5;      // a point's coupled normal and tangents
constant constexpr int UNIT_ROLLING_TANGENTS = 6;  // a rolling tangent pair (payload: parent)

inline bool steel_tangent_pair(int row, int worldBase, int count, const device int* type, const device int* parent,
                               const device float* diag, const device int* meta) {
    int local = row - worldBase, t = type[row];
    if (local + 1 >= count || (t != ROW_FRICTION && t != ROW_ROLLING)) return false;
    int normal = parent[row], sibling = row + 1;
    bool first = t == ROW_FRICTION ? local == normal + 1 : type[row - 1] != ROW_ROLLING;
    if (!first || type[sibling] != t || parent[sibling] != normal || !(diag[row] > 0 && diag[sibling] > 0)
        || meta[8 * (worldBase + normal) + 4] < 0) return false;
    const device int4* meta4 = (const device int4*)meta;
    return all(meta4[2u * uint(row)] == meta4[2u * uint(sibling)]);
}

#if STEEL_COLOR_GROUPS > 1
static_assert(STEEL_COLOR_GROUPS <= 8, "closure scratch supports at most eight workers");
#define STEEL_CLOSURE_SCRATCH (STEEL_COLOR_GROUPS > 4 ? (12 * STEEL_COLOR_GROUPS) : 48)
#else
#define STEEL_CLOSURE_SCRATCH 48
#endif
#if STEEL_COLOR_GROUPS > 1
// Ordered greedy coloring of complete solve units using per-world threadgroup SRAM
// (1 SIMD group per world prefetches 256-row tiles in parallel; lane 0 colors straight from SRAM).
inline void steel_plan_unit_ab(threadgroup int* after, threadgroup int* fill, thread int& first, thread int& count,
                               device int2* colors, int a, int b, int2 unit) {
    int color = max(first, count - 32);
    if (a >= 0) color = max(color, after[a]);
    if (b >= 0) color = max(color, after[b]);
    while (color < count && fill[color & 31] == STEEL_COLOR_GROUPS) ++color;
    device int2* slots = colors + color * STEEL_COLOR_GROUPS;
    if (color == count) {
        ++count;
        fill[color & 31] = 0;
        for (int j = 1; j < STEEL_COLOR_GROUPS; ++j) slots[j] = int2(-1, 0);
    }
    slots[fill[color & 31]++] = unit;
    if (a >= 0) after[a] = color + 1;
    if (b >= 0) after[b] = color + 1;
    first = max(first, count - 32);
    if (fill[first & 31] == STEEL_COLOR_GROUPS) ++first;
}
#endif

kernel void steel_solve_plan(constant Params& P [[buffer(0)]],
                             const device int* rowCount [[buffer(1)]],
                             const device int* rowType [[buffer(2)]],
                             const device int* rowParent [[buffer(3)]],
                             const device float* rowDiag [[buffer(4)]],
                             const device int* rowBlockMeta [[buffer(5)]],
                             device int2* units [[buffer(6)]],
                             device int* unitCount [[buffer(7)]],
#if STEEL_COLOR_GROUPS > 1
                             const device int* dofArticulation [[buffer(8)]],
                             const device ClosureRowInfo* closureInfo [[buffer(9)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]
#else
                             uint w [[thread_position_in_grid]]
#endif
                             ) {
#if STEEL_COLOR_GROUPS > 1
    const uint w = tgid;
    if (w >= P.worldCount || steel_sparse_aborted(P))
        return;
    threadgroup int after[32];
    threadgroup int fill[32];
    threadgroup int4 tgRows[256]; // (unit.x, unit.y, (a & 0xFFFF) | (b << 16), stepAndFlags)
    after[lane] = 0;
    fill[lane] = 0;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int m = rowCount[w];
    const uint worldBase = w * MAX_ROWS;
    const float diagFloor = P.cfm * 4;
    device int2* colors = units + w * MAX_ROWS * STEEL_COLOR_GROUPS;
    int count = 0;
    int planFirst = 0;
    int bilStart = -1;
    int bilEnd = 0;
    int nextI = 0;

    for (int tileBase = 0; tileBase < m; tileBase += 256) {
        const int tileLen = min(256, m - tileBase);
        for (int k = int(lane); k < tileLen; k += 32) {
            const int i = tileBase + k;
            const uint gi = worldBase + uint(i);
            const int t = rowType[gi];
            int ux = -1, uy = 0, step = 1;
            int a = -1, b = -1;
            if (steel_closure_row(t)) {
                step = 0; // marks closure row
            } else {
                bool emit = false;
#if STEEL_COUPLED_MODE
                if (steel_coupled_point(i, m, gi, rowType, rowBlockMeta) && rowDiag[gi] > diagFloor) {
                    ux = UNIT_CONTACT_CONE | (i << 3);
                    uy = i;
                    step = 3;
                    emit = true;
                } else
#endif
                if (t == ROW_DRIVE && P.velocityPass != 0) {
                    step = 1;
                } else if ((t == ROW_FRICTION || t == ROW_ROLLING) && i + 1 < m
                           && steel_tangent_pair(gi, worldBase, m, rowType, rowParent, rowDiag, rowBlockMeta)) {
                    int kind = t == ROW_FRICTION ? UNIT_TANGENTS : UNIT_ROLLING_TANGENTS;
                    ux = kind | (i << 3);
                    uy = rowParent[gi];
                    step = 2;
                    emit = true;
                } else if (rowDiag[gi] > diagFloor) {
                    ux = UNIT_SCALAR | (i << 3);
                    uy = t;
                    step = 1;
                    emit = true;
                }
                if (emit) {
                    const device int* meta = rowBlockMeta + gi * 8;
                    a = meta[1] > 0 ? (dofArticulation[meta[0]] & 31) : -1;
                    b = meta[3] > 0 ? (dofArticulation[meta[2]] & 31) : -1;
                }
            }
            tgRows[k] = int4(ux, uy, (a & 0xFFFF) | ((b & 0xFFFF) << 16), step);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0u) {
            int k = max(0, nextI - tileBase);
            while (k < tileLen) {
                int4 r = tgRows[k];
                int step = r.w;
                if (step == 0) {
                    int i = tileBase + k;
                    if (bilStart < 0) {
                        bilStart = i;
                        int j = i + 1;
                        while (j < m && steel_closure_row(rowType[worldBase + uint(j)]))
                            j++;
                        bilEnd = j;
                    }
                    nextI = bilEnd;
                    k = nextI - tileBase;
                    continue;
                }
                if (r.x >= 0) {
                    int a = (r.z << 16) >> 16;
                    int b = r.z >> 16;
                    steel_plan_unit_ab(after, fill, planFirst, count, colors, a, b, int2(r.x, r.y));
                }
                k += step;
                nextI = tileBase + k;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        unitCount[w] = count;
        planFirst = count;
        if (bilStart >= 0) {
            for (int i = bilStart; i < bilEnd;) {
                uint gi = worldBase + uint(i);
                int end = clamp(rowParent[gi], i + 1, bilEnd);
                const device int* meta = rowBlockMeta + gi * 8;
                int closure = meta[5];
                if (!closureInfo[closure].meta.z) {
                    int a = meta[1] > 0 ? (dofArticulation[meta[0]] & 31) : -1;
                    int b = meta[3] > 0 ? (dofArticulation[meta[2]] & 31) : -1;
                    steel_plan_unit_ab(after, fill, planFirst, count, colors, a, b, int2(i, end));
                }
                i = end;
            }
        }
        unitCount[P.worldCount + 2 + w] = count;
    }
#else
    // An aborted sparse pass may not have materialized all row metadata.
    if (w >= P.worldCount || steel_sparse_aborted(P))
        return;
    const int m = rowCount[w];
    int bilEnd = 0;
    int count = 0;
#if STEEL_MINOR_ROWS
#define STEEL_EMIT_UNIT(value) units[uint(count++) * P.worldCount + w] = value
#else
#define STEEL_EMIT_UNIT(value) units[w * MAX_ROWS + uint(count++)] = value
#endif
    const uint worldBase = w * MAX_ROWS;
    const float diagFloor = P.cfm * 4;
    for (int i = 0; i < m;) {
        uint gi = worldBase + i;
        int t = rowType[gi];
        if (steel_closure_row(t)) {
            if (bilEnd == 0) {
                int j = i + 1;
                while (j < m && steel_closure_row(rowType[worldBase + j]))
                    j++;
                bilEnd = j;
            }
            i = clamp(rowParent[gi], i + 1, bilEnd);
            continue;
        }
        // steel_solve_row's dispatch, row for row.
#if STEEL_COUPLED_MODE
        if (steel_coupled_point(i, m, gi, rowType, rowBlockMeta) && rowDiag[gi] > diagFloor) {
            STEEL_EMIT_UNIT(int2(UNIT_CONTACT_CONE | (i << 3), i));
            i += 3;
            continue;
        }
#endif
        if (t == ROW_DRIVE && P.velocityPass != 0) {
            i++;
            continue;
        }
        if ((t == ROW_FRICTION || t == ROW_ROLLING) && i + 1 < m) {
            int parent = rowParent[gi];
            if (steel_tangent_pair(gi, worldBase, m, rowType, rowParent, rowDiag, rowBlockMeta)) {
                int kind = t == ROW_FRICTION ? UNIT_TANGENTS : UNIT_ROLLING_TANGENTS;
                STEEL_EMIT_UNIT(int2(kind | (i << 3), parent));
                i += 2;
                continue;
            }
        }
        if (rowDiag[gi] > diagFloor)
            STEEL_EMIT_UNIT(int2(UNIT_SCALAR | (i << 3), t));
        i++;
    }
    unitCount[w] = count;
#undef STEEL_EMIT_UNIT
#endif
}

#if STEEL_DRIVE_VELOCITY_LIMITS
// Clamp the driven coordinate through its exact response without changing motor impulse.
template <int Lanes, typename Velocity, typename RM, typename RJ, typename RY, typename RI>
inline void steel_clamp_driven_speeds(int m, uint w, int dofBase, uint lane,
                                      constant Params& P, RM meta, RJ J, RY Y, RI type, Velocity v,
                                      thread float& sweepMaxDv) {
    if (!P.fuseVelocityLimits || !P.clampsDrivenVelocities) return;
    for (int i = 0; i < m; ++i) {
        const uint row = w * MAX_ROWS + i;
        if (type[row] != ROW_DRIVE) continue;
        float limit = as_type<float>(meta[row * 8 + 5]);
        float diagonal = as_type<float>(meta[row * 8 + 6]);
        if (!(limit > 0 && isfinite(limit) && diagonal > 0)) continue;
        float speed = steel_row_dot<Lanes>(int(row), meta, J, dofBase, lane, v);
        if (abs(speed) > limit) {
            float dv = clamp(speed, -limit, limit) - speed;
            sweepMaxDv = max(sweepMaxDv, abs(dv));
            steel_row_add<Lanes>(int(row), dv / diagonal, meta, Y, dofBase, lane, v);
            if (Lanes > 1) simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}
#endif

// A worker sees rows in color order, which need not be their original
// order. Break ties by row both locally and across SIMD groups.
inline bool steel_friction_peak(float squared, int pair, float peakSquared, int peakPair) {
    return squared > peakSquared || (squared == peakSquared && pair < peakPair);
}

template <int Lanes = 32, typename Velocity, typename Scratch, typename Lambdas, typename RM, typename RJ, typename RY, typename RF, typename RI, typename Units>
inline void steel_gs_iterations(int m,
                                uint w,
                                int dofBase,
                                uint lane,
                                uint iterations,
                                constant Params& P,
                                RM rowBlockMeta,
                                RJ rowJ,
                                RY rowY,
                                RF rowDiag,
                                RF rowRhs,
                                RF rowContactFlags,
                                RI rowType,
                                RI rowParent,
                                RF rowMu,
                                Lambdas rowLambda,
                                RF rowStaticMu,
                                const device float* closureFactors,
                                Units units,
                                int unitCount,
                                Velocity v,
                                Scratch closureScratch
#if STEEL_HAS_NESTEROV
                                , device float* history
#endif
#if STEEL_COLOR_GROUPS > 1
                                , uint worker, int closureEnd
#else
                                , int preBilStart = -1, int preBilEnd = -1
#endif
                                ) {
#if STEEL_COLOR_GROUPS <= 1
    constexpr uint worker = 0;
    // Bilateral rows are contiguous (built between limits and contacts);
    // locate the range once for the priority sweeps (or reuse a parallel pre-scan).
    int bilStart = preBilStart, bilEnd = preBilEnd;
    if (bilStart < 0) {
        bilStart = m;
        bilEnd = 0;
        for (int i = 0; i < m; i++) {
            if (steel_closure_row(rowType[w * MAX_ROWS + i])) {
                bilStart = min(bilStart, i);
                bilEnd = i + 1;
            } else if (bilEnd > 0) {
                break; // past the contiguous closure block
            }
        }
    }
#endif
    // Within each dependent stream the SIMD group spreads DOFs across
    // lanes. The packed variant owns all coordinates on one lane.
    // Closure priority remains the explicit closure-only budget.
    // Point-frame masks are consumed at the next substep, unlike patch slip
    // state used within this solve. Only the final sweep needs to publish them.
#if STEEL_HAS_NESTEROV
    // Match the solve's world-minor layout so neighboring lanes access
    // neighboring words. Cooperative worlds keep their contiguous rows.
#if STEEL_MINOR_ROWS
    const uint historyStride = P.worldCount;
    device float* previous = history + w;
#else
    constexpr uint historyStride = 1;
    device float* previous = history + w * MAX_ROWS * 2;
#endif
    device float* extrapolation = previous + MAX_ROWS * historyStride;
    int momentumStep = 0;
    if (worker == 0 && P.nesterovMomentum != 0) {
        for (int i = int(lane); i < m; i += Lanes) {
            previous[i * historyStride] = rowLambda[w * MAX_ROWS + i];
            extrapolation[i * historyStride] = 0.0f;
        }
        if (Lanes > 1)
            simdgroup_barrier(mem_flags::mem_device);
    }
#endif
    // Watch the largest point-friction correction. In a two-cycle the same
    // pair returns almost to its impulse of two sweeps ago.
    int previousPair = -1;
    float2 previousDelta = 0;
    bool relaxFriction = false;
    for (uint iter = 0; iter < iterations; iter++) {
        float sweepMaxDv = 0.0f;
#if STEEL_HAS_NESTEROV
        if (worker == 0 && P.nesterovMomentum != 0 && iter > 0) {
            float alignment = 0;
            for (int i = int(lane); i < m; i += Lanes) {
                float impulse = rowLambda[w * MAX_ROWS + i];
                alignment += (impulse - previous[i * historyStride] - extrapolation[i * historyStride]) * extrapolation[i * historyStride];
            }
            momentumStep = steel_lane_sum<Lanes>(alignment) < 0 ? 0 : momentumStep + 1;
            float momentum = momentumStep > 1 ? float(momentumStep - 1) / float(momentumStep + 2) : 0.0f;
            for (int i = int(lane); i < m; i += Lanes) {
                uint gi = w * MAX_ROWS + i;
                float impulse = rowLambda[gi];
                float next = rowType[gi] == ROW_VELOCITY_LIMIT ? impulse : impulse + momentum * (impulse - previous[i * historyStride]);
                const float delta = next - impulse;
                previous[i * historyStride] = impulse;
                extrapolation[i * historyStride] = delta;
                if (delta != 0.0f) {
                    sweepMaxDv = max(sweepMaxDv, abs(delta) * rowDiag[gi]);
                    rowLambda[gi] = next;
                    // A lane owns its full velocity, so it can realize the
                    // extrapolation immediately in row order.
                    if (Lanes == 1)
                        steel_row_add<Lanes>(int(gi), delta, rowBlockMeta, rowY, dofBase, lane, v);
                }
            }
            if (Lanes > 1) {
                simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (momentum > 0) {
                    for (int i = 0; i < m; i++) {
                        float e = extrapolation[i * historyStride];
                        if (e == 0.0f)
                            continue;
                        steel_row_add<Lanes>(int(w * MAX_ROWS) + i, e, rowBlockMeta, rowY, dofBase, lane, v);
                        simdgroup_barrier(STEEL_SOLVE_FENCE);
                    }
                }
            }
        }
#endif
        int peakPair = -1;
        float2 peakDelta = 0;
        float peakSquared = 0;
        bool reversed = false;
        bool lastSweep = iter + 1 == iterations || P.convergenceEpsilon > 0.0f;
#if STEEL_COLOR_GROUPS > 1
        for (int u = 0; u < unitCount; ++u) {
            // All workers visit every barrier, including empty slots. Publish
            // the preceding color's velocity, impulse and friction state.
            threadgroup_barrier(STEEL_SOLVE_FENCE);
            int2 unit = units[(w * MAX_ROWS + u) * STEEL_COLOR_GROUPS + worker];
            if (unit.x < 0) continue;
            int kind = unit.x & 7, i = unit.x >> 3, parent = unit.y;
#else
        int2 nextUnit = unitCount > 0 ? units[w * MAX_ROWS] : int2(0);
        for (int u = 0; u < unitCount; u++) {
            int2 unit = nextUnit;
            int kind = unit.x & 7, i = unit.x >> 3, parent = unit.y;
            nextUnit = units[w * MAX_ROWS + min(u + 1, unitCount - 1)];
#endif
#if STEEL_FACTOR_ROWS
            constexpr bool kSharedJY = true;
#else
            constexpr bool kSharedJY = false;
#endif
            if (kind == UNIT_TANGENTS || kind == UNIT_ROLLING_TANGENTS) {
#if STEEL_COUPLED_MODE
                constexpr bool point = false;
#else
                bool point = !P.velocityPass && kind == UNIT_TANGENTS;
#endif
                float2 delta = steel_solve_tangents<Lanes, kSharedJY>(i, parent, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY,
                    rowDiag, rowRhs, rowMu, rowStaticMu, rowContactFlags, rowLambda, v, sweepMaxDv,
                    point && relaxFriction);
                if (point && !relaxFriction) {
                    float squared = dot(delta, delta);
                    if (i == previousPair) {
                        float2 twoSweeps = delta + previousDelta;
                        reversed = dot(twoSweeps, twoSweeps) < 0.25f * min(squared, dot(previousDelta, previousDelta));
                    }
                    if (steel_friction_peak(squared, i, peakSquared, peakPair)) {
                        peakSquared = squared;
                        peakPair = i;
                        peakDelta = delta;
                    }
                }
            } else if (kind == UNIT_SCALAR) {
                steel_solve_scalar_row<Lanes, kSharedJY>(i, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs,
                                              rowContactFlags, rowType, rowParent, rowMu, rowLambda, rowStaticMu,
                                              v, sweepMaxDv, parent);
#if STEEL_COUPLED_MODE
            } else if (kind == UNIT_CONTACT_CONE) {
                steel_solve_contact_cone<Lanes>(i, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs,
                                                rowContactFlags, rowMu, rowLambda, v, sweepMaxDv);
#endif
            }
        }
#if STEEL_COLOR_GROUPS > 1
        // One world-wide two-cycle detector. Reuse closure scratch between
        // phases. At most four workers need 20 floats for this reduction.
#if !STEEL_COUPLED_MODE
        if (!P.velocityPass && !relaxFriction) {
            if (lane == 0) {
                threadgroup float* p = closureScratch + 12 + 5 * worker;
                p[0] = peakSquared;
                p[1] = as_type<float>(peakPair);
                p[2] = peakDelta.x;
                p[3] = peakDelta.y;
                p[4] = float(reversed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0; k < STEEL_COLOR_GROUPS; ++k) {
                threadgroup float* p = closureScratch + 12 + 5 * k;
                int pair = as_type<int>(p[1]);
                // The first maximum in row order wins, as in the serial sweep.
                if (steel_friction_peak(p[0], pair, peakSquared, peakPair)) {
                    peakSquared = p[0];
                    peakPair = pair;
                    peakDelta = float2(p[2], p[3]);
                }
                reversed |= p[4] != 0;
            }
        }
#endif
        threadgroup_barrier(STEEL_SOLVE_FENCE);
#endif
        relaxFriction |= reversed;
        previousPair = peakPair;
        previousDelta = peakDelta;
        // One normal closure block pass finishes the full iteration, after
        // contacts, so contact impulses cannot be its final writer. Further
        // passes remain exactly the public closureExtraIters budget.
#if STEEL_COLOR_GROUPS > 1
        if (unitCount < closureEnd) {
            for (uint e = 0; e <= P.closureExtraIters; ++e) {
                for (int u = unitCount; u < closureEnd; ++u) {
                    int2 block = units[(w * MAX_ROWS + u) * STEEL_COLOR_GROUPS + worker];
                    if (block.x >= 0) {
                        steel_solve_closure_block<Lanes>(block.x, block.y, w, dofBase, lane, P, rowBlockMeta,
                            rowJ, rowY, rowDiag, rowRhs, rowMu, rowLambda, closureFactors, v,
                            closureScratch + 12 * worker, sweepMaxDv);
                    }
                    threadgroup_barrier(STEEL_SOLVE_FENCE);
                }
            }
        }
#else
        if (bilStart < bilEnd) {
            for (uint e = 0; e <= P.closureExtraIters; e++) {
                for (int i = bilStart; i < bilEnd;) {
                    uint gi = w * MAX_ROWS + i;
                    if (!steel_closure_row(rowType[gi])) {
                        i++;
                        continue;
                    }
                    int end = clamp(rowParent[gi], i + 1, bilEnd);
                    steel_solve_closure_block<Lanes>(i, end, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowDiag,
                                                     rowRhs, rowMu, rowLambda, closureFactors, v, closureScratch,
                                                     sweepMaxDv);
                    i = end;
                }
            }
        }
#endif
#if STEEL_DRIVE_VELOCITY_LIMITS
        if (worker == 0)
            steel_clamp_driven_speeds<Lanes>(m, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowType, v, sweepMaxDv);
#endif
        if (P.convergenceEpsilon > 0.0f) {
            float maxDv = steel_lane_max<Lanes>(sweepMaxDv);
#if STEEL_COLOR_GROUPS > 1
            if (lane == 0) closureScratch[32 + worker] = maxDv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0; k < STEEL_COLOR_GROUPS; ++k)
                maxDv = max(maxDv, closureScratch[32 + k]);
#endif
            if (maxDv <= P.convergenceEpsilon)
                break;
        }
    }
}

// A world's impulses in threadgroup memory for the length of a solve,
// indexed like rowLambda (w * MAX_ROWS + row): a row's impulse is read by the
// rows after it within the same sweep, and a round trip through device memory
// sat on the path of every row.
struct SteelWorldLambdas {
    threadgroup float* rows;
    uint first;
    threadgroup float& operator[](uint gi) const { return rows[gi - first]; }
};

#if STEEL_FACTOR_ROWS
// Velocity in factor coordinates, w = L qd per articulation (H = L^T L), and
// back. The solve's rows are Z = J L^-1, their own response (w += Z^T dl).
// L is lower triangular: computing w from the top dof down overwrites only
// coordinates no later dof reads.
template <int Lanes, typename Velocity>
inline void steel_factor_velocity(bool forward, Velocity v, int dofBase, int nD, uint lane,
                                  const device int* dofArticulation, const device int* artDofStart,
                                  const device int* artDofCount, const device int* artLStart,
                                  const device float* Lbuf) {
    for (int s = 0; s < nD;) {
        int art = dofArticulation[dofBase + s];
        int n = artDofCount[art];
        const device float* L = Lbuf + artLStart[art];
        if (forward) {
            for (int top = n; top > 0; top -= Lanes) {
                int k = top - Lanes + int(lane);
                float wk = 0;
                if (k >= 0) {
                    for (int i = 0; i <= k; i++)
                        wk = fma(L[k * n + i], v[s + i], wk);
                }
                if (Lanes > 1)
                    simdgroup_barrier(STEEL_SOLVE_FENCE);
                if (k >= 0)
                    v[s + k] = wk;
                if (Lanes > 1)
                    simdgroup_barrier(STEEL_SOLVE_FENCE);
            }
        } else {
            for (int k = 0; k < n; k++) {
                float partial = 0;
                for (int i = int(lane); i < k; i += Lanes)
                    partial = fma(L[k * n + i], v[s + i], partial);
                float sum = steel_lane_sum<Lanes>(partial);
                if (lane == 0)
                    v[s + k] = (v[s + k] - sum) / L[k * n + k];
                if (Lanes > 1)
                    simdgroup_barrier(STEEL_SOLVE_FENCE);
            }
        }
        s += n;
    }
}
#endif

kernel void steel_gs_solve(constant Params& P [[buffer(0)]],
                           const device int* rowBlockMeta [[buffer(1)]],
                           const device int* rowCount [[buffer(3)]],
#if STEEL_HAS_NESTEROV && STEEL_MINOR_ROWS
                           device float* momentumHistory [[buffer(4)]], // factor rows replace rowJacobian
#else
                           const device float* rowJacobian [[buffer(4)]],
#endif
                           const device float* rowY [[buffer(5)]],
                           const device float* rowDiag [[buffer(6)]],
                           const device float* rowRhs [[buffer(7)]],
                           const device int* rowType [[buffer(8)]],
                           const device int* rowParent [[buffer(9)]],
                           const device float* rowMu [[buffer(10)]],
                           device float* rowLambda [[buffer(11)]],
                           device float* vOut [[buffer(12)]],
#if STEEL_HETEROGENEOUS_WORLDS
                           const device int* worldDofStart [[buffer(13)]],
#endif
                           const device float* rowContactFlags [[buffer(14)]],
                           const device float* rowStaticMu [[buffer(15)]],
                           const device float* closureFactors [[buffer(18)]],
                           const device int* dofArticulation [[buffer(20)]],
                           const device int* artDofStart [[buffer(21)]],
                           const device int* artDofCount [[buffer(22)]],
                           const device int* artLStart [[buffer(23)]],
                           const device float* Lbuf [[buffer(24)]],
                           device int2* units [[buffer(25)]],
                           const device int* unitCount [[buffer(26)]],
#if STEEL_MINOR_ROWS
                           // steel_pack_rows' world-minor copies.
                           const device int* packedMeta [[buffer(2)]],
                           const device float2* packedEntries [[buffer(17)]],
                           const device float* packedFloats [[buffer(27)]], // diag, rhs, mu, static mu
                           const device float* packedFlags [[buffer(28)]],
                           const device int* packedInts [[buffer(29)]], // type, parent
                           device float* packedLambda [[buffer(30)]],
#endif
#if STEEL_HAS_NESTEROV && !STEEL_MINOR_ROWS
                           device float* momentumHistory [[buffer(17)]],
#endif
                           threadgroup float* sV [[threadgroup(0)]],
                           threadgroup float* sClosure [[threadgroup(1)]],
#if !STEEL_DEVICE_SOLVE_LAMBDAS
                           threadgroup float* sLambda [[threadgroup(2)]],
#endif
                           uint tgid [[threadgroup_position_in_grid]],
                           uint threadIndex [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simdInTg [[simdgroup_index_in_threadgroup]],
                           uint simdsPerTg [[simdgroups_per_threadgroup]]) {
#if STEEL_COLOR_GROUPS > 1
    uint w = tgid;
    constexpr int lanes = 32;
    constexpr uint worldInTg = 0;
#elif STEEL_SERIAL_WORLD_DOFS > 0
    uint w = threadIndex;
    const uint hardwareLane = lane;
    lane = 0;
    constexpr int lanes = 1;
#else
    constexpr int lanes = STEEL_WORLD_LANES;
    // Worlds a SIMD group: each takes an aligned run of `lanes` lanes.
    const uint worldInTg = simdInTg * (32 / lanes) + lane / lanes;
    uint w = tgid * simdsPerTg * (32 / lanes) + worldInTg;
    lane = lane % lanes;
#endif
    if (w >= P.worldCount)
        return;
    if (steel_sparse_aborted(P))
        return;
    if (P.velocityPass == 2 && rowCount[2 * P.worldCount + w] == 0)
        return;
    if (P.positionPhase == 2 && rowCount[3 * P.worldCount + w] == 0)
        return;
    const int m = rowCount[w];
    if (m == 0)
        return;
#if STEEL_COUNT_RESIDENT
    // Measurement: SIMD groups solving at once (active, peak) past the world counts.
    device atomic_uint* resident = (device atomic_uint*)(unitCount + P.worldCount);
    if (simd_is_first()) {
        uint now = atomic_fetch_add_explicit(resident, 1u, memory_order_relaxed) + 1u;
        atomic_fetch_max_explicit(resident + 1, now, memory_order_relaxed);
    }
#endif
    // Gather each world's velocity once, solve in private or threadgroup
    // storage, and scatter once. No device velocity round-trip per row.
#if STEEL_HETEROGENEOUS_WORLDS
    const int dofBase = worldDofStart[w];
    const int nD = worldDofStart[w + 1] - dofBase;
#else
    const int nD = int(P.dofCount / P.worldCount);
    const int dofBase = int(w) * nD;
#endif
#if STEEL_MINOR_ROWS && STEEL_SERIAL_WORLD_DOFS <= 64
    SteelLaneVelocity v = {sV + simdInTg * 32 * STEEL_SERIAL_WORLD_DOFS + hardwareLane};
    float closureScratch[12]; // Six residuals and six corrections.
#elif STEEL_SERIAL_WORLD_DOFS > 0
    // One independent world per lane: private storage removes cross-world
    // barriers despite unequal row counts, impact budgets and friction modes.
    float v[STEEL_SERIAL_WORLD_DOFS];
    float closureScratch[12]; // Six residuals and six corrections.
#else
#if STEEL_HETEROGENEOUS_WORLDS
    threadgroup float* v = sV + int(worldInTg) * STEEL_MAX_WORLD_DOFS;
#else
    threadgroup float* v = sV + int(worldInTg) * nD;
#endif
    threadgroup float* closureScratch = sClosure + int(worldInTg) * STEEL_CLOSURE_SCRATCH;
#endif
#if STEEL_COLOR_GROUPS > 1
    const bool leader = simdInTg == 0;
    const uint totalThreads = 32u * uint(STEEL_COLOR_GROUPS);
    const uint tgTid = simdInTg * 32u + lane;
    for (int d = int(tgTid); d < nD; d += int(totalThreads))
        v[d] = vOut[dofBase + d];
    threadgroup_barrier(STEEL_SOLVE_FENCE);
#if STEEL_FACTOR_ROWS
    if (leader) {
        steel_factor_velocity<lanes>(true, v, dofBase, nD, lane, dofArticulation, artDofStart, artDofCount, artLStart,
                                     Lbuf);
    }
    threadgroup_barrier(STEEL_SOLVE_FENCE);
#endif
#else
    constexpr bool leader = true;
    if (leader) {
        for (int d = int(lane); d < nD; d += lanes)
            v[d] = vOut[dofBase + d];
        if (lanes > 1)
            simdgroup_barrier(STEEL_SOLVE_FENCE);
#if STEEL_FACTOR_ROWS
        steel_factor_velocity<lanes>(true, v, dofBase, nD, lane, dofArticulation, artDofStart, artDofCount, artLStart,
                                     Lbuf);
#endif
    }
#endif
#if STEEL_FACTOR_ROWS
    // Rows in factor coordinates are their own response: J is Z.
    const device float* rowJ = rowY;
#else
    const device float* rowJ = rowJacobian;
#endif
#if STEEL_MINOR_ROWS
    const uint W = P.worldCount;
    const SteelMinorMeta solveMeta = {packedMeta, W
#if STEEL_COMPOUND_PATCH
        , rowBlockMeta
#endif
    };
    const SteelMinorEntries solveRows = {packedEntries, W};
    const SteelMinorF solveDiag = {packedFloats, W, 4u, 0u}, solveRhs = {packedFloats, W, 4u, 1u},
                      solveMu = {packedFloats, W, 4u, 2u}, solveStaticMu = {packedFloats, W, 4u, 3u};
    const SteelMinorF solveFlags = {packedFlags, W, 2u, 0u};
    const SteelMinorI solveType = {packedInts, W, 2u, 0u}, solveParent = {packedInts, W, 2u, 1u};
    const SteelMinorUnits solveUnits = {units, W};
    SteelMinorLambdas lambdas = {packedLambda, W};
#else
    const device int* solveMeta = rowBlockMeta;
#if STEEL_COMPACT_ROWS
    const SteelRowMajor solveRows = {rowY, P.worldCount, uint(rowCount[4u * P.worldCount + 2u + w]), w * MAX_ROWS};
#else
    const SteelRowMajor solveRows = {rowY, P.worldCount};
#endif
#if !STEEL_FACTOR_ROWS
    const SteelRowMajor solveJ = {rowJ, P.worldCount};
#endif
    const device float *solveDiag = rowDiag, *solveRhs = rowRhs, *solveMu = rowMu, *solveStaticMu = rowStaticMu;
    const device float* solveFlags = rowContactFlags;
    const device int *solveType = rowType, *solveParent = rowParent;
    const device int2* solveUnits = units;
#endif
#if STEEL_MINOR_ROWS
#elif STEEL_SERIAL_WORLD_DOFS > 0 || STEEL_DEVICE_SOLVE_LAMBDAS
    device float* lambdas = rowLambda;
#else
    threadgroup float* worldLambdas = sLambda + int(worldInTg) * MAX_ROWS;
#if STEEL_COLOR_GROUPS > 1
    for (int i = int(tgTid); i < m; i += int(totalThreads))
        worldLambdas[i] = rowLambda[w * MAX_ROWS + i];
    threadgroup_barrier(STEEL_SOLVE_FENCE);
#else
    if (leader) {
        for (int i = int(lane); i < m; i += lanes)
            worldLambdas[i] = rowLambda[w * MAX_ROWS + i];
        simdgroup_barrier(STEEL_SOLVE_FENCE);
    }
#endif
    SteelWorldLambdas lambdas = {worldLambdas, w * MAX_ROWS};
#endif
    const uint iterations = P.velocityPass
                                ? max(P.velocityIterations, rowCount[2 * P.worldCount + w] != 0 ? P.iterations : 0u)
                                : P.iterations;
#if STEEL_FACTOR_ROWS && !STEEL_ROW_TAIL && STEEL_COLOR_GROUPS == 1 && STEEL_SERIAL_WORLD_DOFS == 0 && STEEL_BLOCK_DOFS <= 16 && STEEL_WORLD_LANES == 32
    // Compact factor-row world: all lanes initialized v and worldLambdas in parallel; run the
    // sequential Gauss-Seidel sweeps on lane 0 with straight-line 128-bit row loads and zero
    // per-row simd_sum / simdgroup_barrier stalls (32x faster bilateral scan first).
    int myBilStart = m, myBilEnd = 0;
    for (int i = int(lane); i < m; i += lanes) {
        if (steel_closure_row(solveType[w * MAX_ROWS + i])) {
            myBilStart = min(myBilStart, i);
            myBilEnd = max(myBilEnd, i + 1);
        }
    }
    const int bilStart = steel_lane_min<lanes>(myBilStart);
    const int bilEnd = steel_lane_max<lanes>(myBilEnd);
    if (lane == 0 && nD > 0) {
        if (P.velocityPass == 0 && P.positionPhase == 0) {
            for (int i = 0; i < m; i++) {
                uint gi = w * MAX_ROWS + i;
                float lambda = lambdas[gi];
                if (lambda == 0)
                    continue;
                float2 entries[ROW_BATCH];
                STEEL_LANE_ROW_LOAD(entries, solveRows, int(gi))
                steel_lane_row_add(entries, lambda, v);
            }
        }
        steel_gs_iterations<1>(m, w, dofBase, 0u, iterations, P, solveMeta, solveRows, solveRows, solveDiag,
                               solveRhs, solveFlags, solveType, solveParent, solveMu, lambdas,
                               solveStaticMu, closureFactors, solveUnits, unitCount[w], v,
                               closureScratch
#if STEEL_HAS_NESTEROV
                               , momentumHistory
#endif
                               , bilStart, bilEnd);
    }
#else
    // Consume seeded impulses directly in the on-chip world velocity. A
    // separate warm-apply kernel would write these values to device memory
    // only for this kernel to gather them again.
#if STEEL_COLOR_GROUPS > 1 && !STEEL_FACTOR_ROWS
    if (P.velocityPass == 0 && P.positionPhase == 0) {
        for (int i = 0; i < m; i++) {
            uint gi = w * MAX_ROWS + uint(i);
            float lambda = lambdas[gi];
            if (lambda == 0.0f)
                continue;
            const int4 bm = ((const device int4*)rowBlockMeta)[gi * 2];
            const device float* R = solveRows.data + (uint(i) * P.worldCount + w) * ROW_STRIDE;
            if (bm.y > 0 && (uint(dofArticulation[bm.x]) % uint(STEEL_COLOR_GROUPS)) == simdInTg) {
                int base = bm.x - dofBase;
#pragma unroll
                for (int offset = 0; offset < BLOCK_DOFS; offset += 32) {
                    if (offset >= bm.y) break;
                    int d = offset + int(lane);
                    if (d < bm.y)
                        v[base + d] = fma(R[d], lambda, v[base + d]);
                }
            }
            if (bm.w > 0 && (uint(dofArticulation[bm.z]) % uint(STEEL_COLOR_GROUPS)) == simdInTg) {
                int base = bm.z - dofBase;
#pragma unroll
                for (int offset = 0; offset < BLOCK_DOFS; offset += 32) {
                    if (offset >= bm.w) break;
                    int d = offset + int(lane);
                    if (d < bm.w)
                        v[base + d] = fma(R[BLOCK_DOFS + d], lambda, v[base + d]);
                }
            }
        }
        threadgroup_barrier(STEEL_SOLVE_FENCE);
    }
#else
    if (leader && P.velocityPass == 0 && P.positionPhase == 0) {
        for (int i = 0; i < m; i++) {
            uint gi = w * MAX_ROWS + i;
            float lambda = lambdas[gi];
            if (lambda == 0)
                continue;
            steel_row_add<lanes>(int(gi), lambda, solveMeta, solveRows, dofBase, lane, v);
#if STEEL_FACTOR_ROWS
            if (lanes > 1)
                simdgroup_barrier(STEEL_SOLVE_FENCE);
#endif
        }
        if (lanes > 1)
            simdgroup_barrier(STEEL_SOLVE_FENCE);
    }
#endif
#if STEEL_COLOR_GROUPS <= 1 && STEEL_SERIAL_WORLD_DOFS == 0
    int myBilStart = m, myBilEnd = 0;
    for (int i = int(lane); i < m; i += lanes) {
        uint gi = w * MAX_ROWS + i;
        if (steel_closure_row(solveType[gi])) {
            int c = solveMeta[gi * 8 + 5];
            if (closureFactors[c * 36] >= 0.0f) {
                myBilStart = min(myBilStart, i);
                myBilEnd = max(myBilEnd, i + 1);
            }
        }
    }
    const int bilStart = steel_lane_min<lanes>(myBilStart);
    const int bilEnd = steel_lane_max<lanes>(myBilEnd);
#endif
#if STEEL_FACTOR_ROWS
    // Rows in factor coordinates are their own response: J is Z.
    steel_gs_iterations<lanes>(m, w, dofBase, lane, iterations, P, solveMeta, solveRows, solveRows, solveDiag,
                               solveRhs, solveFlags, solveType, solveParent, solveMu, lambdas,
                               solveStaticMu, closureFactors, solveUnits, unitCount[w], v,
                               closureScratch
#if STEEL_HAS_NESTEROV
                               , momentumHistory
#endif
#if STEEL_COLOR_GROUPS > 1
                               , simdInTg, unitCount[P.worldCount + 2 + w]
#elif STEEL_SERIAL_WORLD_DOFS == 0
                               , bilStart, bilEnd
#endif
                               );
#else
    steel_gs_iterations<lanes>(m, w, dofBase, lane, iterations, P, rowBlockMeta, solveJ, solveRows, rowDiag, rowRhs,
                               rowContactFlags, rowType, rowParent, rowMu, lambdas, rowStaticMu,
                               closureFactors, units, unitCount[w], v, closureScratch
#if STEEL_HAS_NESTEROV
                               , momentumHistory
#endif
#if STEEL_COLOR_GROUPS > 1
                               , simdInTg, unitCount[P.worldCount + 2 + w]
#elif STEEL_SERIAL_WORLD_DOFS == 0
                               , bilStart, bilEnd
#endif
                               );
#endif
#endif
#if STEEL_COLOR_GROUPS > 1
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
#if !STEEL_FACTOR_ROWS
#if !STEEL_DEVICE_SOLVE_LAMBDAS
    for (int i = int(tgTid); i < m; i += int(totalThreads))
        rowLambda[w * MAX_ROWS + i] = worldLambdas[i];
#endif
    for (int d = int(tgTid); d < nD; d += int(totalThreads))
        vOut[dofBase + d] = v[d];
#if STEEL_COUNT_RESIDENT
    if (simd_is_first())
        atomic_fetch_sub_explicit(resident, 1u, memory_order_relaxed);
#endif
    return;
#else
    if (!leader) {
#if STEEL_COUNT_RESIDENT
        if (simd_is_first())
            atomic_fetch_sub_explicit(resident, 1u, memory_order_relaxed);
#endif
        return;
    }
#endif
#endif
    // Scatter the solved velocity and impulses back.
    if (lanes > 1)
        simdgroup_barrier(STEEL_SOLVE_FENCE);
#if STEEL_SERIAL_WORLD_DOFS == 0 && !STEEL_DEVICE_SOLVE_LAMBDAS
    for (int i = int(lane); i < m; i += lanes)
        rowLambda[w * MAX_ROWS + i] = worldLambdas[i];
#endif
#if STEEL_FACTOR_ROWS
    steel_factor_velocity<lanes>(false, v, dofBase, nD, lane, dofArticulation, artDofStart, artDofCount, artLStart,
                                 Lbuf);
#endif
    for (int d = int(lane); d < nD; d += lanes)
        vOut[dofBase + d] = v[d];
#if STEEL_COUNT_RESIDENT
    if (simd_is_first())
        atomic_fetch_sub_explicit(resident, 1u, memory_order_relaxed);
#endif
}

#undef STEEL_SOLVE_FENCE

// The solve's inputs in world-minor order (STEEL_MINOR_ROWS), one thread an
// element of row r of world w, writing row * worlds + world: coalesced.
kernel void steel_pack_rows(constant Params& P [[buffer(0)]],
                            const device int* rowCount [[buffer(1)]],
                            const device int* rowBlockMeta [[buffer(2)]],
                            const device float* rowY [[buffer(3)]],
                            const device float* rowDiag [[buffer(4)]],
                            const device float* rowRhs [[buffer(5)]],
                            const device float* rowMu [[buffer(6)]],
                            const device float* rowStaticMu [[buffer(7)]],
                            const device float* rowContactFlags [[buffer(8)]],
                            const device int* rowType [[buffer(9)]],
                            const device int* rowParent [[buffer(10)]],
                            const device float* rowLambda [[buffer(11)]],
                            device int* packedMeta [[buffer(12)]],
                            device float2* packedEntries [[buffer(13)]],
                            device float* packedFloats [[buffer(14)]],
                            device float* packedFlags [[buffer(15)]],
                            device int* packedInts [[buffer(16)]],
                            device float* packedLambda [[buffer(17)]],
                            constant uint& flagRegions [[buffer(18)]],
                            uint t [[thread_position_in_grid]]) {
    const uint W = P.worldCount, rows = W * MAX_ROWS;
    if (t >= W * P.mappedMaxRows)
        return;
    uint row = t / W, w = t - row * W;
    if (int(row) >= rowCount[w])
        return;
    uint gi = w * MAX_ROWS + row;
    for (uint k = 0; k < 8; k++)
        packedMeta[(row * 8u + k) * W + w] = rowBlockMeta[gi * 8 + k];
    int entries = rowBlockMeta[gi * 8 + 7];
    const device float2* source = (const device float2*)(rowY + steel_row_slot(w, row, W) * ROW_STRIDE);
    for (int k = 0; k < max(entries, BLOCK_DOFS < 16 ? BLOCK_DOFS : 16); k++)
        packedEntries[(row * uint(BLOCK_DOFS) + uint(k)) * W + w] = k < entries ? source[k] : float2(0.0f);
    packedFloats[(row * 4u + 0u) * W + w] = rowDiag[gi];
    packedFloats[(row * 4u + 1u) * W + w] = rowRhs[gi];
    packedFloats[(row * 4u + 2u) * W + w] = rowMu[gi];
    packedFloats[(row * 4u + 3u) * W + w] = rowStaticMu[gi];
    for (uint r = 0; r < flagRegions; r++)
        packedFlags[(row * 2u + r) * W + w] = rowContactFlags[r * rows + gi];
    packedInts[(row * 2u + 0u) * W + w] = rowType[gi];
    packedInts[(row * 2u + 1u) * W + w] = rowParent[gi];
    packedLambda[t] = rowLambda[gi];
}

kernel void steel_unpack_impulses(constant Params& P [[buffer(0)]],
                                  const device int* rowCount [[buffer(1)]],
                                  const device float* packedLambda [[buffer(2)]],
                                  device float* rowLambda [[buffer(3)]],
                                  uint t [[thread_position_in_grid]]) {
    const uint W = P.worldCount;
    if (t >= W * P.mappedMaxRows)
        return;
    uint row = t / W, w = t - row * W;
    if (int(row) < rowCount[w])
        rowLambda[w * MAX_ROWS + row] = packedLambda[t];
}

inline bool steel_is_contact_child(int type) {
    return type == ROW_FRICTION || type == ROW_ROLLING || type == ROW_SPIN;
}

inline int steel_unit_end(int first, int rowCount, uint w, const device int* rowType, const device int* rowParent) {
    int end = first + 1;
    uint gi = w * MAX_ROWS + first;
    if (rowType[gi] != ROW_CONTACT)
        return end;
    while (end < rowCount) {
        uint child = w * MAX_ROWS + end;
        if (rowParent[child] != first || !steel_is_contact_child(rowType[child]))
            break;
        end++;
    }
    return end;
}

kernel void steel_warm_seed(constant Params& P [[buffer(0)]],
                            const device int* rowBlockMeta [[buffer(1)]],
                            const device int* rowCount [[buffer(2)]],
                            const device float* warmStore [[buffer(3)]],
                            device float* rowLambda [[buffer(4)]],
                            const device float* positionLambda [[buffer(5)]],
                            const device int* rowType [[buffer(6)]],
                            const device int* rowParent [[buffer(7)]],
                            const device float* rowContactFlags [[buffer(9)]],
                            const device float* rowRest [[buffer(10)]],
#if STEEL_RECORD_PULLBACK
                            device SteelWarmTransfer* transfer [[buffer(14)]],
                            constant uint& warmEnabled [[buffer(15)]],
#endif
                            uint tid [[thread_position_in_grid]]) {
    (void)rowParent;
    (void)rowContactFlags;
    if (steel_sparse_aborted(P))
        return;
    uint i = tid / P.worldCount;
    uint w = tid - i * P.worldCount;
    if (i >= P.mappedMaxRows || (int)i >= rowCount[w])
        return;
    uint gi = w * MAX_ROWS + i;
    int id = rowBlockMeta[gi * 8 + 4];
    float lambda = (P.contactWarmStart != 0 && id >= 0) ? warmStore[id] : 0.0f;
    int type = rowType[gi];
#if STEEL_WARM_CLOSURES
    // The closure tail now holds forces. The final block factor seeds them.
    if (steel_closure_row(type)) lambda = 0;
#endif
    // Limits and drives have a stable prefix. Both full and per-world resets
    // clear this position-pass snapshot along with contact history.
    if (type == ROW_DRIVE)
        lambda = clamp(positionLambda[gi], -rowRest[gi], rowRest[gi]);
#if STEEL_RECORD_PULLBACK
    bool drive = type == ROW_DRIVE;
    bool terminal = (type == ROW_CONTACT || type == ROW_FRICTION);
    bool fromDrive = drive && abs(positionLambda[gi]) < rowRest[gi];
    float slope = drive ? float(fromDrive) : float(warmEnabled);
    transfer[gi] = {float4(slope, 0, 0, 0), int4(drive ? int(i) : id, -1, int(drive), int(terminal))};
#endif
    rowLambda[gi] = lambda;
}

kernel void steel_warm_store(constant Params& P [[buffer(0)]],
                             const device int* rowBlockMeta [[buffer(1)]],
                             const device int* rowCount [[buffer(2)]],
                             const device float* rowLambda [[buffer(3)]],
                             device float* warmStore [[buffer(4)]],
                             device float* positionLambda [[buffer(5)]],
                             uint tid [[thread_position_in_grid]]) {
    if (steel_sparse_aborted(P))
        return;
    uint i = tid / P.worldCount;
    uint w = tid - i * P.worldCount;
    if (i >= P.mappedMaxRows || (int)i >= rowCount[w])
        return;
    uint gi = w * MAX_ROWS + i;
    float lambda = rowLambda[gi];
    positionLambda[gi] = lambda;
    int id = rowBlockMeta[gi * 8 + 4];
    if (id >= 0)
        warmStore[id] = lambda;
}

// Newton snapshots the terminal contact impulses; the separate position-pass
// snapshot still drives integration, observables and closure breakage.
kernel void steel_newton_warm_store(constant Params& P [[buffer(0)]],
                                     const device int* meta [[buffer(1)]], const device int* count [[buffer(2)]],
                                     const device int* type [[buffer(3)]], const device float* lambda [[buffer(4)]],
                                     device float* store [[buffer(5)]], uint tid [[thread_position_in_grid]]) {
    if (steel_sparse_aborted(P))
        return;
    uint i = tid / P.worldCount;
    uint w = tid - i * P.worldCount;
    if (i >= P.mappedMaxRows || int(i) >= count[w])
        return;
    uint g = w * MAX_ROWS + i;
    if (type[g] != ROW_CONTACT && type[g] != ROW_FRICTION)
        return;
    int id = meta[g * 8 + 4];
    if (id >= 0) store[id] = lambda[g];
}

// External collision streams carry only the active pair identities. Clear
// those compact blocks plus the small closure tail before storing this step,
// instead of streaming across worst-case pair capacity (often O(body^2)).
kernel void steel_warm_clear_active_history(const device int* pairIdentity [[buffer(0)]],
                                            device float* warmStore [[buffer(1)]],
                                            constant uint& pairCount [[buffer(2)]],
                                            constant uint& closureStart [[buffer(3)]],
                                            constant uint& closureRows [[buffer(4)]],
                                            const device int* sparseGrowFlag [[buffer(5)]],
                                            constant uint2& warmSlotLayout [[buffer(6)]],
                                            uint tid [[thread_position_in_grid]]) {
    if (*sparseGrowFlag != 0)
        return;
    uint contactRows = pairCount * WARM_ROWS_PER_PAIR;
    if (tid < contactRows) {
        uint pair = tid / WARM_ROWS_PER_PAIR;
        uint row = tid % WARM_ROWS_PER_PAIR;
        int identity = pairIdentity[pair];
        if (identity >= 0) {
            uint slotKey = steel_pair_slot(uint(identity), warmSlotLayout.x, warmSlotLayout.y);
            warmStore[slotKey * WARM_ROWS_PER_PAIR + row] = 0;
        }
    }
    if (tid < closureRows)
        warmStore[closureStart + tid] = 0;
}

#if STEEL_HAS_BREAKABLE_CLOSURES
// Fracture is an explicit topology update between substeps. The position
// solve produced impulses; convert them to force/torque using 1/dt, compare
// the authored wrench threshold, then suppress the closure on the next row
// build. No retry or hidden solve follows this decision.
kernel void steel_fracture_closures(constant Params& P [[buffer(0)]],
                                    device ClosureGPU* closures [[buffer(1)]],
                                    device float* warmStore [[buffer(2)]],
                                    const device ClosureRowInfo* closureRowStart [[buffer(3)]],
                                    uint c [[thread_position_in_grid]]) {
    // An aborted row build leaves the previous step's history untouched.
    if (steel_sparse_aborted(P)) return;
    float threshold = closures[c].fracture.x;
    if (threshold < 0 || closures[c].fracture.z != 0)
        return;
    int id = closures[c].meta.w;
    float invDt = 1.0f / max(P.dt, 1e-12f);
    ClosureRowInfo info = closureRowStart[c];
    float magnitudeSquared = 0;
    if (closures[c].fracture.y != 0) {
        for (int axis = 0; axis < 3; axis++) {
            float force = warmStore[id + axis] * info.scale0[axis] * invDt;
            magnitudeSquared += force * force;
        }
    }
    if (closures[c].meta.z != 0 || closures[c].fracture.w > 0 || closures[c].rA.w > 0) {
        for (int axis = 3; axis < 6; axis++) {
            float scale = axis == 3 ? info.scale0.w : info.scale1[axis - 4];
            float torque = warmStore[id + axis] * scale * invDt;
            magnitudeSquared += torque * torque;
        }
    }
    if (magnitudeSquared > threshold * threshold) {
        closures[c].fracture.z = 1;
        for (int axis = 0; axis < 6; axis++)
            warmStore[id + axis] = 0;
    }
}
#endif

#if STEEL_WARM_CLOSURES
// Keep Eᵀ diag(scale) λ / dt in the existing six world-local history slots.
// Linear and angular cable loads remain conjugate to their material strains.
// One thread owns a closure so a basis change cannot race another axis.
kernel void steel_store_closure_loads(constant Params& P [[buffer(0)]],
                                      const device ClosureGPU* closures [[buffer(1)]],
                                      device float* warmStore [[buffer(2)]],
                                      const device ClosureRowInfo* infos [[buffer(3)]],
                                      const device int* rowParent [[buffer(4)]],
                                      const device float* factors [[buffer(5)]],
                                      uint c [[thread_position_in_grid]]) {
    if (steel_sparse_aborted(P)) return;
    const device ClosureRowInfo& info = infos[c];
    int id = closures[c].meta.w;
    int first = info.meta.y;
    int n = 0;
    if (first >= 0 && info.meta.z == 0 && closures[c].fracture.z == 0)
        n = rowParent[info.meta.x * MAX_ROWS + first] - first;
    for (int offset = 0; offset < 6; offset += 3) {
        float3 load = 0;
        for (int a = offset; a < min(n, offset + 3); ++a) {
            if (factors[c * 36 + a * n + a] > 0)
                load += info.basis[a] * (warmStore[id + a] * steel_closure_scale(info, a) / P.dt);
        }
        for (int k = 0; k < 3; ++k) warmStore[id + offset + k] = load[k];
    }
}
#endif

kernel void steel_fill_zero(device float* buf [[buffer(0)]],
                            constant uint& count [[buffer(1)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid < count)
        buf[tid] = 0;
}

kernel void steel_fill_zero_unless_grown(device float* buf [[buffer(0)]],
                                         constant uint& count [[buffer(1)]],
                                         const device int* sparseGrowFlag [[buffer(2)]],
                                         uint tid [[thread_position_in_grid]]) {
    if (tid < count && *sparseGrowFlag == 0)
        buf[tid] = 0;
}

kernel void steel_copy_dofs(const device float* src [[buffer(0)]],
                            device float* dst [[buffer(1)]],
                            constant uint& count [[buffer(2)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid < count)
        dst[tid] = src[tid];
}

// ════════════════════════════════════════════════════════════════════════
// K7 — integrate: one thread per articulation (few joints each).
// ════════════════════════════════════════════════════════════════════════


// Rotation by the world angular velocity w over dt (SteelIntegrate.swift
// steelRotationStep): Newton's first-order update normalize(r + 0.5 (w, 0) r dt).
inline float4 steel_rotation_step(float4 r, float3 w, float dt) {
    return normalize(r + 0.5f * dt * qmul(float4(w, 0), r));
}

kernel void steel_integrate(constant Params& P [[buffer(0)]],
                            const device int* artJointStart [[buffer(1)]],
                            const device int* artDofStart [[buffer(2)]],
                            const device int* artRootIsFree [[buffer(3)]],
                            const device int* jointType [[buffer(4)]],
                            const device int* jointParent [[buffer(5)]],
                            const device int* jointChild [[buffer(6)]],
                            const device int* jointQStart [[buffer(7)]],
                            const device int* jointQdStart [[buffer(8)]],
                            const device XForm* jointXc [[buffer(9)]],
                            const device float4* bodyCom [[buffer(10)]],
                            const device float* positionVelocity [[buffer(11)]],
                            device float* q [[buffer(12)]],
                            device float* qd [[buffer(13)]],
                            const device float* solvedVelocity [[buffer(14)]],
                            const device int* artWorld [[buffer(15)]],
                            const device int* rowCount [[buffer(16)]],
                            device atomic_uint* runDiagnostics [[buffer(17)]],
                            const device float4* bodyInertia [[buffer(18)]],
                            const device float* dofParams [[buffer(19)]],
#if STEEL_HAS_CABLES
                            const device XForm* jointXp [[buffer(20)]],
                            const device XForm* bodyQ [[buffer(21)]],
                            const device float4* bodyComWorld [[buffer(22)]],
                            const device float4* artOrigin [[buffer(23)]],
                            const device float* jointS [[buffer(24)]],
                            const device int* jointAncestor [[buffer(25)]],
                            const device CableJointGPU* cableJoints [[buffer(26)]],
                            device float4* cableState [[buffer(27)]],
#endif
                            const device uint* bodyActive [[buffer(28)]],
                            const device uint* artAsleep [[buffer(30)]],
                            uint art [[thread_position_in_grid]]) {
    if (art >= P.articulationCount)
        return;
    const int rootJ = artJointStart[art];
    if (rootJ < artJointStart[art + 1] && bodyActive[jointChild[rootJ]] == 0u) {
        int ds = artDofStart[art], de = artDofStart[art + 1];
        for (int d = ds; d < de; ++d)
            qd[d] = 0;
        return;
    }
    // If sparse mapped row capacity overflowed below the virtual MAX_ROWS cap,
    // abort integration before mutating state so the host can map pages and replay.
    if (steel_sparse_aborted(P))
        return;
    const uint world = uint(artWorld[art]);
    // The first articulation records this world's first overflow. This
    // survives later steps with fewer contacts in the same command buffer.
    if (art == 0 || artWorld[art - 1] != int(world)) {
        uint emitted = uint(rowCount[world]);
        uint demanded = uint(rowCount[P.worldCount + world]);
        if (demanded > emitted && atomic_load_explicit(runDiagnostics + world * 4, memory_order_relaxed) == 0) {
            atomic_store_explicit(runDiagnostics + world * 4, demanded, memory_order_relaxed);
            atomic_store_explicit(runDiagnostics + world * 4 + 1, emitted, memory_order_relaxed);
            atomic_store_explicit(runDiagnostics + world * 4 + 3, P.stepIndex, memory_order_relaxed);
        }
    }
#if STEEL_HAS_KINEMATIC_BODIES
    const bool prescribed = (artRootIsFree[art] & 16) != 0;
    if (prescribed)
        return;
#else
    constexpr bool prescribed = false;
#endif
    // A sleeping articulation keeps its pose exactly and accumulates no
    // velocity, so gravity cannot sink it through its support while its
    // contact rows are absent. The contact island update produces the flag.
    if (!prescribed && artAsleep[art] != 0) {
        int ds = artDofStart[art], de = artDofStart[art + 1];
        for (int d = ds; d < de; ++d)
            qd[d] = 0;
        return;
    }
    const device float* finalVelocity = solvedVelocity;
    const float dt = P.dt;
    const int jStart = artJointStart[art];
    const int jEnd = artJointStart[art + 1];

#if STEEL_HAS_CABLES
    const bool isSpatialCable = (artRootIsFree[art] & 64) != 0;
    const bool isInextCableArt = (artRootIsFree[art] & 128) != 0;
    const uint carriedBase = 2u * P.jointCount;
    const uint posScratchBase = carriedBase + 2u * P.bodyCount;
    const uint validBase = posScratchBase + 2u * P.bodyCount;
    if (isSpatialCable || isInextCableArt) {
        // Compute pre-integration spatial twists & world-COM twists in topological order.
        // Store finalComTwists in cableState[carriedBase + 2*child] and posComTwists in cableState[posScratchBase + 2*child].
        float3 origin = artOrigin[art].xyz;
        for (int j = jStart; j < jEnd; ++j) {
            int anc = jointAncestor[j];
            int child = jointChild[j];
            float3 vpLin = float3(0.0f), vpAng = float3(0.0f);
            float3 vfLin = float3(0.0f), vfAng = float3(0.0f);
            if (anc >= 0) {
                int pBody = jointChild[anc];
                float3 pCom = bodyComWorld[pBody].xyz - origin;
                float3 pPosLin = cableState[posScratchBase + 2u * uint(pBody)].xyz;
                float3 pPosAng = cableState[posScratchBase + 2u * uint(pBody) + 1u].xyz;
                vpLin = pPosLin - cross(pPosAng, pCom);
                vpAng = pPosAng;
                float3 pFinLin = cableState[carriedBase + 2u * uint(pBody)].xyz;
                float3 pFinAng = cableState[carriedBase + 2u * uint(pBody) + 1u].xyz;
                vfLin = pFinLin - cross(pFinAng, pCom);
                vfAng = pFinAng;
            }
            for (int d = jointQdStart[j]; d < jointQdStart[j + 1]; ++d) {
                const device float* S = jointS + d * 6;
                float3 sl = float3(S[0], S[1], S[2]);
                float3 sa = float3(S[3], S[4], S[5]);
                float pv = positionVelocity[d], fv = finalVelocity[d];
                vpLin += pv * sl;
                vpAng += pv * sa;
                vfLin += fv * sl;
                vfAng += fv * sa;
            }
            float3 cCom = bodyComWorld[child].xyz - origin;
            cableState[posScratchBase + 2u * uint(child)] = float4(vpLin + cross(vpAng, cCom), 0.0f);
            cableState[posScratchBase + 2u * uint(child) + 1u] = float4(vpAng, 0.0f);
            cableState[carriedBase + 2u * uint(child)] = float4(vfLin + cross(vfAng, cCom), 0.0f);
            cableState[carriedBase + 2u * uint(child) + 1u] = float4(vfAng, 0.0f);
        }
    }
#endif

    for (int j = jStart; j < jEnd; j++) {
        int t = jointType[j];
        int ds = jointQdStart[j];
        int cs = jointQStart[j];
#if STEEL_HAS_KINEMATIC_BODIES
        if (bodyCom[jointChild[j]].w != 0) continue;
#endif
        if (t == JOINT_FIXED)
            continue;
        if (t == JOINT_PRISMATIC || t == JOINT_REVOLUTE) {
            q[cs] += positionVelocity[ds] * dt;
            float qdNew = finalVelocity[ds];
            qd[ds] = qdNew;
#if STEEL_HAS_GENERAL_JOINTS
        } else if (t == JOINT_D6) {
            for (int d = ds; d < jointQdStart[j + 1]; ++d) {
                q[cs + d - ds] += positionVelocity[d] * dt;
                qd[d] = finalVelocity[d];
            }
#endif
        } else if (t == JOINT_BALL) {
            float3 w = float3(positionVelocity[ds], positionVelocity[ds + 1], positionVelocity[ds + 2]);
            float4 r = steel_rotation_step(float4(q[cs], q[cs + 1], q[cs + 2], q[cs + 3]), w, dt);
            q[cs] = r.x;
            q[cs + 1] = r.y;
            q[cs + 2] = r.z;
            q[cs + 3] = r.w;
            float3 wFinal = float3(finalVelocity[ds], finalVelocity[ds + 1], finalVelocity[ds + 2]);
            qd[ds] = wFinal.x;
            qd[ds + 1] = wFinal.y;
            qd[ds + 2] = wFinal.z;
        } else if (t == JOINT_FREE) {
            bool isRoot = jointParent[j] < 0;
            // The predictor solves directly for public COM velocity; advance
            // with that velocity and reconstruct the free-root anchor.
            float3 v = float3(positionVelocity[ds], positionVelocity[ds + 1], positionVelocity[ds + 2]);
            float3 w = float3(positionVelocity[ds + 3], positionVelocity[ds + 4], positionVelocity[ds + 5]);
            float3 p = float3(q[cs], q[cs + 1], q[cs + 2]);
            float4 r = float4(q[cs + 3], q[cs + 4], q[cs + 5], q[cs + 6]);
            int child = jointChild[j];
            float3 rAc = xpoint(xinv(jointXc[j]), bodyCom[child].xyz);
            float4 rNew = steel_rotation_step(r, w, dt);
            if (isRoot) {
                float3 xComNew = p + qrot(r, rAc) + v * dt;
                p = xComNew - qrot(rNew, rAc);
            } else {
                p += (v - cross(w, qrot(r, rAc))) * dt;
            }
            q[cs] = p.x;
            q[cs + 1] = p.y;
            q[cs + 2] = p.z;
            q[cs + 3] = rNew.x;
            q[cs + 4] = rNew.y;
            q[cs + 5] = rNew.z;
            q[cs + 6] = rNew.w;
            float3 vStore = float3(finalVelocity[ds], finalVelocity[ds + 1], finalVelocity[ds + 2]);
            float3 wStore = float3(finalVelocity[ds + 3], finalVelocity[ds + 4], finalVelocity[ds + 5]);
            // Newton (kernels.py jcalc_integrate): explicit root damping after
            // the pose update, clamped at zero like PhysX.
            if (isRoot && !prescribed) {
                float4 material = bodyCom[P.bodyCount + child];
                vStore *= max(1 - material.y * dt, 0.0f);
                float angular = material.x >= 0 ? material.x : P.angularDamping;
                wStore *= max(1 - angular * dt, 0.0f);
            }
            qd[ds] = vStore.x;
            qd[ds + 1] = vStore.y;
            qd[ds + 2] = vStore.z;
            qd[ds + 3] = wStore.x;
            qd[ds + 4] = wStore.y;
            qd[ds + 5] = wStore.z;
#if STEEL_HAS_CABLES
        } else if (t == JOINT_CABLE) {
            int dc = jointQdStart[j + 1] - ds;
            if (dc == 3) {
                float3 w = float3(positionVelocity[ds], positionVelocity[ds + 1], positionVelocity[ds + 2]);
                float4 r = steel_rotation_step(float4(q[cs], q[cs + 1], q[cs + 2], q[cs + 3]), w, dt);
                q[cs] = r.x;
                q[cs + 1] = r.y;
                q[cs + 2] = r.z;
                q[cs + 3] = r.w;
                qd[ds] = finalVelocity[ds];
                qd[ds + 1] = finalVelocity[ds + 1];
                qd[ds + 2] = finalVelocity[ds + 2];
            } else {
                int parent = jointParent[j];
                int child = jointChild[j];
                if (isSpatialCable) {
                    float4 frame = jointXp[j].q;
                    float3 vp = float3(0.0f), wp = float3(0.0f), parentArm = float3(0.0f);
                    float4 dp = float4(0.0f, 0.0f, 0.0f, 1.0f);
                    float3 parentShift = float3(0.0f);
                    if (parent >= 0) {
                        frame = normalize(qmul(bodyQ[parent].q, frame));
                        float3 pLin = cableState[posScratchBase + 2u * uint(parent)].xyz;
                        float3 pAng = cableState[posScratchBase + 2u * uint(parent) + 1u].xyz;
                        vp = qrot(qconj(frame), pLin);
                        wp = qrot(qconj(frame), pAng);
                        parentArm = xpoint(xinv(jointXp[j]), bodyCom[parent].xyz);
                        if (bodyCom[parent].w == 0.0f) {
                            dp = rod_rotation_increment(wp, dt);
                            parentShift = dt * vp - rod_rotation_displacement(dp, parentArm);
                        }
                    }
                    float3 cLin = cableState[posScratchBase + 2u * uint(child)].xyz;
                    float3 cAng = cableState[posScratchBase + 2u * uint(child) + 1u].xyz;
                    float3 vc = qrot(qconj(frame), cLin);
                    float3 wc = qrot(qconj(frame), cAng);
                    float4 dcRot = rod_rotation_increment(wc, dt);
                    float3 x = float3(q[cs], q[cs + 1], q[cs + 2]);
                    float4 r = float4(q[cs + 3], q[cs + 4], q[cs + 5], q[cs + 6]);
                    float3 childArm = xpoint(xinv(jointXc[j]), bodyCom[child].xyz);
                    float3 childShift = dt * vc - rod_rotation_displacement(dcRot, qrot(r, childArm));
                    float3 x1 = qrot(qconj(dp), x + (childShift - parentShift));
                    float4 r1 = normalize(qmul(qmul(qconj(dp), dcRot), r));
                    float3 vpF = parent >= 0 ? qrot(qconj(frame), cableState[carriedBase + 2u * uint(parent)].xyz) : float3(0.0f);
                    float3 wpF = parent >= 0 ? qrot(qconj(frame), cableState[carriedBase + 2u * uint(parent) + 1u].xyz) : float3(0.0f);
                    float3 vcF = qrot(qconj(frame), cableState[carriedBase + 2u * uint(child)].xyz);
                    float3 wcF = qrot(qconj(frame), cableState[carriedBase + 2u * uint(child) + 1u].xyz);
                    float3 separation = x1 + qrot(r1, childArm) - parentArm;
                    float3 linear = qrot(qconj(dp), vcF - vpF) - cross(qrot(qconj(dp), wpF), separation);
                    float3 angular = qrot(qconj(dp), wcF - wpF);
                    q[cs] = x1.x;
                    q[cs + 1] = x1.y;
                    q[cs + 2] = x1.z;
                    q[cs + 3] = r1.x;
                    q[cs + 4] = r1.y;
                    q[cs + 5] = r1.z;
                    q[cs + 6] = r1.w;
                    qd[ds] = linear.x;
                    qd[ds + 1] = linear.y;
                    qd[ds + 2] = linear.z;
                    qd[ds + 3] = angular.x;
                    qd[ds + 4] = angular.y;
                    qd[ds + 5] = angular.z;
                } else {
                    float3 v = float3(positionVelocity[ds], positionVelocity[ds + 1], positionVelocity[ds + 2]);
                    float3 w = float3(positionVelocity[ds + 3], positionVelocity[ds + 4], positionVelocity[ds + 5]);
                    float3 p = float3(q[cs], q[cs + 1], q[cs + 2]);
                    float4 r = float4(q[cs + 3], q[cs + 4], q[cs + 5], q[cs + 6]);
                    float3 rAc = xpoint(xinv(jointXc[j]), bodyCom[child].xyz);
                    float4 rNew = steel_rotation_step(r, w, dt);
                    p += (v - cross(w, qrot(r, rAc))) * dt;
                    q[cs] = p.x;
                    q[cs + 1] = p.y;
                    q[cs + 2] = p.z;
                    q[cs + 3] = rNew.x;
                    q[cs + 4] = rNew.y;
                    q[cs + 5] = rNew.z;
                    q[cs + 6] = rNew.w;
                    for (int k = 0; k < 6; ++k)
                        qd[ds + k] = finalVelocity[ds + k];
                }
            }
#endif
        }
    }
#if STEEL_HAS_CABLES
    // Commit Dahl hysteresis history for tree cable joints at the newly integrated pose.
    for (int j = jStart; j < jEnd; ++j) {
        if (jointType[j] != JOINT_CABLE) continue;
        float limit = cableJoints[j].dahlParams.x;
        float decay = cableJoints[j].dahlParams.y;
        if (!(limit > 0.0f && decay > 0.0f)) continue;
        int cs = jointQStart[j], ds = jointQdStart[j];
        int dc = jointQdStart[j + 1] - ds;
        int qi = (dc == 3) ? cs : (cs + 3);
        float4 qj = float4(q[qi], q[qi + 1], q[qi + 2], q[qi + 3]);
        RodAngularMeasure ang = rod_angular_measure(qj);
        RodAngularMeasure ref = rod_angular_measure(cableJoints[j].restQ);
        float3 strain = rod_angle_delta(ang.alpha, ref.alpha);
        float3 delta = rod_angle_delta(strain, cableState[2 * j].xyz);
        float3 stress = float3(0.0f);
        if (cableState[2 * j].w != 0.0f) {
            int angBase = (dc == 3) ? ds : (ds + 3);
            for (int i = 0; i < 3; ++i) {
                float k = dofParams[7u * P.dofCount + uint(angBase + i)];
                float bound = limit * k;
                if (bound > 0.0f) {
                    float s = rod_advance_dahl_stress(cableState[2 * j + 1][i], delta[i], bound, decay);
                    stress[i] = clamp(s, -bound, bound);
                }
            }
        }
        cableState[2 * j] = float4(strain, 1.0f);
        cableState[2 * j + 1] = float4(stress, 0.0f);
    }
    if (isInextCableArt) {
        device float* expected = (device float*)(cableState + validBase + P.articulationCount);
        const int totalCoords = jointQStart[P.jointCount];
        for (int j = jStart; j < jEnd; ++j) {
            for (int cc = jointQStart[j]; cc < jointQStart[j + 1]; ++cc)
                expected[cc] = q[cc];
            for (int dd = jointQdStart[j]; dd < jointQdStart[j + 1]; ++dd)
                expected[totalCoords + dd] = qd[dd];
        }
        cableState[validBase + art] = float4(1.0f, 0.0f, 0.0f, 0.0f);
    }
#endif
    bool invalid = false;
    for (int j = jStart; j < jEnd; j++) {
        for (int c = jointQStart[j]; c < jointQStart[j + 1]; c++)
            invalid |= (as_type<uint>(q[c]) & 0x7f800000u) == 0x7f800000u;
        for (int d = jointQdStart[j]; d < jointQdStart[j + 1]; d++)
            invalid |= (as_type<uint>(qd[d]) & 0x7f800000u) == 0x7f800000u;
    }
    if (invalid)
        atomic_store_explicit(runDiagnostics + world * 4 + 2, 1u, memory_order_relaxed);
}

#if STEEL_PARENT_WRENCH && STEEL_OBSERVE
// Rows whose impulses act on bodies as Cartesian loads: contact normal, friction, rolling, spin
// and torsion rows, and the patch moment rows. Joint-space rows act through the acceleration.
inline bool steel_body_load_row(int type) {
    return type == ROW_CONTACT || type == ROW_FRICTION
           || type == ROW_ROLLING || type == ROW_SPIN || type == ROW_TORSION;
}

// Newton's eval_post_solve_parent_wrenches: the wrench each body receives through its inbound
// joint, from inverse dynamics of the substep's solved motion. A body's load is its loaded
// inertia times the solved acceleration, measured from the velocities the dynamics started from
// (after velocity-limit prescaling), plus the bias steel_dynamics formed (Coriolis, gravity, drag,
// and body wrenches except on kinematic bodies, as Newton's _compute_body_net_wrench), less the
// solved impulse / dt of each contact row on it. Joint-space rows
// (drives, limits, joint friction, mimics) enter through the acceleration. Subtrees accumulate
// child to parent. One thread per articulation owns its bodies' six float4 of `bodies`:
// 0-3 written by steel_dynamics, 4-5 scratch. Output per body: force xyz [N], then torque xyz
// [N m] about the body COM, world axes.
kernel void steel_parent_wrenches(constant Params& P [[buffer(0)]],
                                  const device int* artJointStart [[buffer(1)]],
                                  const device int* jointParent [[buffer(2)]],
                                  const device int* jointChild [[buffer(3)]],
                                  const device int* jointQdStart [[buffer(4)]],
                                  const device float* jointS [[buffer(5)]],
                                  const device float* qdWork [[buffer(6)]],
                                  const device float* solvedVelocity [[buffer(7)]],
                                  const device float4* bodyInertia [[buffer(8)]],
                                  const device float4* artOrigin [[buffer(9)]],
                                  const device int* artWorld [[buffer(10)]],
                                  const device int* jointArticulation [[buffer(11)]],
                                  const device int* rowCount [[buffer(12)]],
                                  const device int* rowType [[buffer(13)]],
                                  const device float* rowLambda [[buffer(14)]],
                                  device int* rowBlockMeta [[buffer(15)]],
                                  const device uint* artAsleep [[buffer(16)]],
                                  device float4* bodies [[buffer(17)]],
                                  device float* parentForce [[buffer(18)]],
                                  const device uint* bodyActive [[buffer(19)]],
                                  uint art [[thread_position_in_grid]]) {
    if (art >= P.articulationCount)
        return;
    const int rootJ = artJointStart[art];
    if (rootJ < artJointStart[art + 1] && bodyActive[jointChild[rootJ]] == 0u)
        return;
    // A sleeping articulation keeps the wrenches it last published, as Newton freezes them.
    if (artAsleep[art] != 0)
        return;
    const int jStart = artJointStart[art], jEnd = artJointStart[art + 1];
    const float invDt = 1.0f / P.dt;
    // Spatial acceleration about the articulation origin from the solved joint accelerations;
    // the velocity-product terms are in the bias.
    for (int j = jStart; j < jEnd; ++j) {
        const int parent = jointParent[j], child = jointChild[j];
        float3 linear = parent >= 0 ? bodies[6 * parent + 4].xyz : float3(0);
        float3 angular = parent >= 0 ? bodies[6 * parent + 5].xyz : float3(0);
        for (int d = jointQdStart[j]; d < jointQdStart[j + 1]; ++d) {
            const float qdd = (solvedVelocity[d] - qdWork[d]) * invDt;
            const device float* S = jointS + 6 * d;
            linear += float3(S[0], S[1], S[2]) * qdd;
            angular += float3(S[3], S[4], S[5]) * qdd;
        }
        bodies[6 * child + 4] = float4(linear, 0);
        bodies[6 * child + 5] = float4(angular, 0);
    }
    // Each body's own load at its COM. Children no longer need their parent's acceleration.
    for (int j = jStart; j < jEnd; ++j) {
        const int child = jointChild[j];
        device float4* body = bodies + 6 * child;
        const float3 com = body[2].xyz, alpha = body[5].xyz;
        const float4 rotation = body[3];
        const float3 inertial = qrot(rotation, bodyInertia[child].xyz * qrot(qconj(rotation), alpha));
        body[4] = float4(body[0].w * (body[4].xyz + cross(alpha, com)) + body[0].xyz, 0);
        body[5] = float4(body[1].w * inertial + body[1].xyz, 0);
    }
    // Contact rows of this world that act on this articulation's bodies.
    const int world = artWorld[art];
    const float3 origin = artOrigin[art].xyz;
    const device SteelObservedRow* observed = steel_observed_rows(P, rowBlockMeta);
    const int first = world * MAX_ROWS, count = min(rowCount[world], MAX_ROWS);
    for (int i = 0; i < count; ++i) {
        const int r = first + i;
        if (!steel_body_load_row(rowType[r]) || rowLambda[r] == 0)
            continue;
        const SteelObservedRow row = observed[r];
        for (int side = 0; side < 2; ++side) {
            // Body b is the child of joint b (SteelMetalSolver bodyJoint).
            const int body = side == 0 ? row.ids.x : row.ids.y;
            if (body < 0 || jointArticulation[body] != int(art))
                continue;
            // The row acts along `direction` on A at pointA and opposite on B at pointB.
            const float3 load = (side == 0 ? 1.0f : -1.0f) * (rowLambda[r] * invDt) * row.direction.xyz;
            device float4* target = bodies + 6 * body;
            if (row.ids.w != 0) {
                target[5] -= float4(load, 0);
                continue;
            }
            const float3 lever = (side == 0 ? row.pointA.xyz : row.pointB.xyz) - origin - target[2].xyz;
            target[4] -= float4(load, 0);
            target[5] -= float4(cross(lever, load), 0);
        }
    }
    // Children first: publish each subtree's load and move it to the parent's COM.
    for (int j = jEnd - 1; j >= jStart; --j) {
        const int parent = jointParent[j], child = jointChild[j];
        const float3 force = bodies[6 * child + 4].xyz, torque = bodies[6 * child + 5].xyz;
        device float* out = parentForce + 6 * child;
        for (int k = 0; k < 3; ++k) {
            out[k] = force[k];
            out[3 + k] = torque[k];
        }
        if (parent >= 0) {
            const float3 lever = bodies[6 * child + 2].xyz - bodies[6 * parent + 2].xyz;
            bodies[6 * parent + 4] += float4(force, 0);
            bodies[6 * parent + 5] += float4(torque + cross(lever, force), 0);
        }
    }
}
#endif


#endif // STEEL_LINKED_FLOW_LIBRARY
