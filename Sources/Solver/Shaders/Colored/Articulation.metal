// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Articulated bodies in reduced coordinates, shared by the prepare and solve stages.
//
// An articulation is a tree of links. Its state lives in `art`, a float buffer: joint coordinates at
// A_Q, joint velocities at A_QD, targets, sleep state, and one block of link_block floats per link
// at A_LINK holding everything the articulated-body algorithm derives for the link.
// Spatial vectors are (angular, linear) about the link's centre of mass, in world axes.

#if HAS_CABLE
struct ColoredRodAng {
    float3 alpha;
    float3 jw0;
    float3 jw1;
    float3 jw2;
};

inline ColoredRodAng colored_rod_angular_measure(float4 q) {
    float4 qn = normalize(q);
    float3 b = float3(2.0f * (qn.x * qn.z + qn.w * qn.y),
                      2.0f * (qn.y * qn.z - qn.w * qn.x),
                      1.0f - 2.0f * (qn.x * qn.x + qn.y * qn.y));
    float c = clamp(b.z, -1.0f, 1.0f);
    float theta = acos(c);
    float sinHalfSq = max(0.5f * (1.0f - c), 0.0f);
    float3 bend = float3(0.0f);
    float4 qBend = float4(0.0f, 0.0f, 0.0f, 1.0f);
    float3 jw0 = float3(1.0f, 0.0f, 0.0f);
    float3 jw1 = float3(0.0f, 1.0f, 0.0f);
    float3 jw2 = float3(0.0f, 0.0f, 1.0f);

    if (theta > 1.0e-5f && sinHalfSq > 1.0e-10f) {
        float2 u = float2(-b.y, b.x);
        float uLen = length(u);
        if (uLen > 1.0e-7f) {
            float2 n2 = u / uLen;
            bend = float3(theta * n2.x, theta * n2.y, 0.0f);
            float sh = sin(0.5f * theta);
            float ch = cos(0.5f * theta);
            qBend = float4(n2.x * sh, n2.y * sh, 0.0f, ch);
            float halfTheta = 0.5f * theta;
            float cotHalf = (halfTheta > 1.0e-5f) ? (cos(halfTheta) / max(sin(halfTheta), 1.0e-6f)) : 0.0f;
            float alpha = 1.0f - halfTheta * cotHalf;
            float3 a = float3(n2.x, n2.y, 0.0f);
            float3x3 K = float3x3(float3(0.0f, a.z, -a.y),
                                  float3(-a.z, 0.0f, a.x),
                                  float3(a.y, -a.x, 0.0f));
            float3x3 K2 = K * K;
            float3x3 JrInv = float3x3(1.0f) + 0.5f * theta * K + alpha * K2;
            jw0 = float3(JrInv[0][0], JrInv[1][0], JrInv[2][0]);
            jw1 = float3(JrInv[0][1], JrInv[1][1], JrInv[2][1]);
            float tanHalf = tan(min(halfTheta, 1.56f));
            jw2 = float3(-n2.y * tanHalf, n2.x * tanHalf, 1.0f);
        }
    }
    float4 qTwist = multiply(conjugate(qBend), qn);
    if (qTwist.w < 0.0f) qTwist = -qTwist;
    float twist = 2.0f * atan2(qTwist.z, max(qTwist.w, 1.0e-7f));
    ColoredRodAng out;
    out.alpha = float3(bend.x, bend.y, twist);
    out.jw0 = jw0;
    out.jw1 = jw1;
    out.jw2 = jw2;
    return out;
}

inline float3 colored_rod_angle_delta(float3 a, float3 ref) {
    float3 d = a - ref;
    constexpr float twoPi = 6.28318530717958647692f;
    d.z -= twoPi * round(d.z / twoPi);
    return d;
}

inline float2 colored_rod_dahl_terms(float prevStress, float delta, float epsMax, float tau, float k, float rate) {
    float bound = epsMax * k;
    if (bound <= 0.0f || tau <= 0.0f) return float2(0.0f);
    float dir = delta > 0.0f ? 1.0f : (delta < 0.0f ? -1.0f : 0.0f);
    float x = fabs(delta) / tau;
    float frac = (x < 1.0e-3f) ? (x * (1.0f - 0.5f * x)) : (1.0f - exp(-x));
    float stress = prevStress + (dir * bound - prevStress) * frac;
    float loaded = (rate != 0.0f) ? ((rate > 0.0f ? 1.0f : -1.0f) * stress) : fabs(stress);
    return float2(stress, max(0.0f, (bound - loaded) / tau));
}
#endif

// Offsets inside a link block.
enum LinkField : uint {
    link_motion = 0,     // JM motion subspace columns S
    link_force = 36,     // U = I^A S
    link_d_inverse = 72, // D^-1, JM x JM
    link_inertia = 108,  // articulated inertia blocks A, B, C
    link_bias_acceleration = 135,
    link_bias_force = 141,
    link_velocity = 147,     // spatial velocity, also scratch
    link_response = 153,     // split centre-of-mass response, 6 x 6 row-major
    link_acceleration = 189, // spatial acceleration, also scratch
    link_joint_bias = 195,   // joint bias u, JM
    link_force_scratch = 201,
    link_velocity_change = 207,
    link_origin = 213,
    link_rotation = 216,
    link_centre = 220,       // centre of mass, world
    link_test_impulse = 223, // generalized test impulse, JM
    link_joint_arm = 229,    // centre of mass minus the joint's child origin, world
    link_response_unsplit = 232,
    link_block = 268,
};
constant uint path_dofs = MAXPATH * JM;

struct Spatial {
    float3 angular;
    float3 linear;
};
static inline Spatial spatial_zero() {
    return Spatial{float3(0), float3(0)};
}
static inline Spatial operator+(Spatial x, Spatial y) {
    return Spatial{x.angular + y.angular, x.linear + y.linear};
}
static inline Spatial operator-(Spatial x, Spatial y) {
    return Spatial{x.angular - y.angular, x.linear - y.linear};
}
static inline Spatial operator*(Spatial x, float s) {
    return Spatial{x.angular * s, x.linear * s};
}
// Motion dotted with force.
static inline float dot(Spatial motion, Spatial force) {
    return dot(motion.angular, force.angular) + dot(motion.linear, force.linear);
}
static inline Spatial cross_motion(Spatial v, Spatial m) {
    return Spatial{cross(v.angular, m.angular), cross(v.angular, m.linear) + cross(v.linear, m.angular)};
}
static inline Spatial cross_force(Spatial v, Spatial f) {
    return Spatial{cross(v.angular, f.angular) + cross(v.linear, f.linear), cross(v.angular, f.linear)};
}
// Point shifts by r = child centre - parent centre: motion parent to child, force child to parent.
static inline Spatial shift_motion(Spatial m, float3 r) {
    return Spatial{m.angular, m.linear + cross(m.angular, r)};
}
static inline Spatial shift_force(Spatial f, float3 r) {
    return Spatial{f.angular + cross(r, f.linear), f.linear};
}
static inline float3x3 skew(float3 r) {
    return float3x3(float3(0, r.z, -r.y), float3(-r.z, 0, r.x), float3(r.y, -r.x, 0));
}
static inline float3x3 outer(float3 x, float3 y) {
    return float3x3(x * y.x, x * y.y, x * y.z);
}

// A twist or a wrench at a body's centre of mass.
struct Twist {
    float3 linear, angular;
};

static inline float3x3 inverse(float3x3 m) {
    const float3 a = m[0], b = m[1], c = m[2];
    const float3 r0 = cross(b, c), r1 = cross(c, a), r2 = cross(a, b);
    return transpose(float3x3(r0, r1, r2)) * (1.0f / dot(a, r0));
}

#if HAS_FREE_ARMATURE
// At a standalone free joint Newton's solve origin is the body's centre of mass. Its spatial
// inertia has two independent blocks there. The six rotor diagonals are in parent-anchor axes.
struct FreeRotor {
    float3x3 axes;
    float3 linear, angular;
    bool active;
};
static inline FreeRotor free_rotor(Bodies bodies, int b) {
    const device float4* table = bodies.scene_f + SF_FREE_ARMATURE + 3u * uint(b);
    return FreeRotor{rotation_matrix(table[2]), table[0].xyz, table[1].xyz, table[0].w > 0};
}
static inline float3x3 rotated_diagonal(float3x3 R, float3 d) {
    return float3x3(R[0] * d.x, R[1] * d.y, R[2] * d.z) * transpose(R);
}
static inline float3x3 rotor_inverse_mass(Bodies table, int b, FreeRotor rotor) {
    return rotated_diagonal(rotor.axes, 1.0f / (table.mass(b) + rotor.linear));
}
static inline float3x3 rotor_inverse_inertia(Bodies table, int b, float3x3 R, FreeRotor rotor) {
    return inverse(R * table.inertia(b) * transpose(R) + rotated_diagonal(rotor.axes, rotor.angular));
}
#endif

struct Matrix6 {
    float m[36];
};

// Inverse of the leading n x n block of a symmetric positive definite JM x JM matrix
// (Gauss-Jordan, row-major). D is destroyed.
static inline Matrix6 invert_spd(thread Matrix6& D, uint n) {
    Matrix6 inverse = {};
    for (uint i = 0; i < n; i++) {
        inverse.m[i * JM + i] = 1.0f;
    }
    for (uint c = 0; c < n; c++) {
        const float diag = D.m[c * JM + c];
        const float pivot = diag > 1e-20f ? (1.0f / diag) : 0.0f;
        for (uint k = 0; k < n; k++) {
            D.m[c * JM + k] *= pivot;
            inverse.m[c * JM + k] *= pivot;
        }
        for (uint r = 0; r < n; r++) {
            if (r == c) {
                continue;
            }
            const float f = D.m[r * JM + c];
            if (f == 0) {
                continue;
            }
            for (uint k = 0; k < n; k++) {
                D.m[r * JM + k] -= f * D.m[c * JM + k];
                inverse.m[r * JM + k] -= f * inverse.m[c * JM + k];
            }
        }
    }
    return inverse;
}

static inline float art_shfl(float v, uint col, uint baseLane) {
    return simd_shuffle(v, ushort(baseLane + col));
}
static inline void art_matmul6(thread const float rowA[6], thread const float rowB[6],
                               uint baseLane, thread float out[6]) {
    for (uint c = 0; c < 6u; ++c) out[c] = 0.0f;
    for (uint k = 0; k < 6u; ++k) {
        const float aik = rowA[k];
        for (uint c = 0; c < 6u; ++c)
            out[c] = fma(aik, art_shfl(rowB[c], k, baseLane), out[c]);
    }
}
static inline void art_transpose6(thread const float rowA[6], uint r, uint baseLane, thread float out[6]) {
    for (uint c = 0; c < 6u; ++c) {
        for (uint k = 0; k < 6u; ++k) {
            const float v = art_shfl(rowA[c], k, baseLane);
            if (r == c) out[k] = v;
        }
    }
}
static inline void art_matmul6_AT(thread const float rowA[6], thread const float rowB[6],
                                  uint r, uint baseLane, thread float out[6]) {
    float rowAT[6];
    art_transpose6(rowA, r, baseLane, rowAT);
    art_matmul6(rowAT, rowB, baseLane, out);
}
// Left-multiply rowM (in [linear; angular] order) by T_f(e) = [[I, 0], [[e]_x, I]].
static inline void art_shift_force_left(thread const float rowM[6], float3 e, uint r, uint baseLane, thread float out[6]) {
    for (uint c = 0; c < 6u; ++c) {
        const float3 top = float3(art_shfl(rowM[c], 0u, baseLane),
                                  art_shfl(rowM[c], 1u, baseLane),
                                  art_shfl(rowM[c], 2u, baseLane));
        const float3 cr = cross(e, top);
        out[c] = (r < 3u) ? rowM[c] : (rowM[c] + cr[r - 3u]);
    }
}

struct Articulations {
    const device float4* scene_f;
    const device uint* scene_u;
    device float* art;
    constant StepParams& params;

    Bodies bodies() const { return Bodies{scene_f}; }

    // Link table: six float4 per link.
    //   0: joint type, parent link (-1 root), first dof, body
    //   1: joint position in the parent link frame, dof count
    //   2: joint orientation in the parent link frame
    //   3: joint position in the child link frame, first coordinate
    //   4: joint orientation in the child link frame
    //   5: joint axis, number of linear dofs (D6)
    uint link_record(uint link) const { return SF_LINK + link * 6u; }
    uint link_type(uint link) const { return uint(scene_f[link_record(link)].x); }
    int link_parent(uint link) const { return int(scene_f[link_record(link)].y); }
    uint link_dof(uint link) const { return uint(scene_f[link_record(link)].z); }
    int link_body(uint link) const { return int(scene_f[link_record(link)].w); }
    uint link_dof_count(uint link) const { return uint(scene_f[link_record(link) + 1u].w); }
    uint link_coordinate(uint link) const { return uint(scene_f[link_record(link) + 3u].w); }

    // Dof table: five float4 per dof.
    float4 dof_drive(uint dof) const { return scene_f[SF_DOF + dof * 5u]; }      // armature, stiffness, damping, effort
    float4 dof_limit(uint dof) const { return scene_f[SF_DOF + dof * 5u + 1u]; } // lower, upper, limited, link
    float4 dof_passive(uint dof) const {
        return scene_f[SF_DOF + dof * 5u + 2u];
    } // damping, friction, velocity limit (< 0 none), scalar
    float3 dof_axis(uint dof) const { return scene_f[SF_DOF + dof * 5u + 3u].xyz; }
    bool dof_is_scalar(uint dof) const { return scene_f[SF_DOF + dof * 5u + 2u].w > 0.5f; }
    float2 dof_spring(uint dof) const { return scene_f[SF_DOF + dof * 5u + 4u].xy; } // stiffness, rest position
    bool dof_drives_as_row(uint dof) const {
#if PER_DOF_DRIVE_MODE
        const float mode = scene_f[SF_DOF + dof * 5u + 4u].z;
        if (mode != 0.0f)
            return mode > 0.0f;
#endif
        return DRIVE_ROWS == 1u;
    }
    bool dof_has_positive_drive(uint dof) const {
        const float4 drive = dof_drive(dof);
        return (drive.y > 0 || drive.z > 0) && (params.dt * params.dt * drive.y + params.dt * drive.z) > 0.0f;
    }
    // A dof whose velocity limit rides the fused drive clamp.
    bool dof_is_fused(uint dof) const {
        return dof_drives_as_row(dof) && FUSE_VLIM == 1u && dof_has_positive_drive(dof);
    }

    // Articulation record: first link, link count, first dof, dof count.
    uint4 articulation(uint a) const {
        return uint4(scene_u[SU_ART + a * 4u], scene_u[SU_ART + a * 4u + 1u], scene_u[SU_ART + a * 4u + 2u],
                     scene_u[SU_ART + a * 4u + 3u]);
    }
    bool has_constraint(uint a) const { return scene_u[SU_ACON + a] != 0u; }

    // Sleep state per node (free body b is node b, articulation a is node NB + a): age, asleep,
    // union-find parent, flags.
    int node_of(int body) const {
        if (body < 0) {
            return -1;
        }
        const uint kind = bodies().kind(body);
        if (kind == body_free) {
            return body;
        }
        if (kind == body_link || kind == body_immovable) {
            return int(NB) + bodies().articulation(body);
        }
        return -1;
    }
    bool node_asleep(int node) const { return SLEEP == 1u && node >= 0 && art[A_SLP + uint(node) * 4u + 1u] > 0.5f; }
    // The first transition after reset still needs one solve for its cached reaction.
    bool node_solve_asleep(int node) const {
        return node_asleep(node);
    }


    // Link block access.
    uint block(uint link) const { return A_LINK + link * link_block; }
    float3 load3(uint o) const { return float3(art[o], art[o + 1u], art[o + 2u]); }
    void store3(uint o, float3 v) {
        art[o] = v.x;
        art[o + 1u] = v.y;
        art[o + 2u] = v.z;
    }
    Spatial load_spatial(uint o) const { return Spatial{load3(o), load3(o + 3u)}; }
    void store_spatial(uint o, Spatial s) {
        store3(o, s.angular);
        store3(o + 3u, s.linear);
    }
    float3x3 load_matrix(uint o) const { return float3x3(load3(o), load3(o + 3u), load3(o + 6u)); }
    void store_matrix(uint o, float3x3 m) {
        store3(o, m[0]);
        store3(o + 3u, m[1]);
        store3(o + 6u, m[2]);
    }
    Spatial motion_column(uint link, uint k) const { return load_spatial(block(link) + link_motion + k * 6u); }
    Spatial force_column(uint link, uint k) const { return load_spatial(block(link) + link_force + k * 6u); }
    float d_inverse(uint link, uint r, uint c) const { return art[block(link) + link_d_inverse + r * JM + c]; }
    float4 rotation(uint link) const {
        return float4(load3(block(link) + link_rotation), art[block(link) + link_rotation + 3u]);
    }
    // The articulated inertia at offset o applied to a motion vector.
    Spatial apply_inertia(uint o, Spatial m) const {
        const float3x3 A = load_matrix(o), B = load_matrix(o + 9u), C = load_matrix(o + 18u);
        return Spatial{A * m.angular + B * m.linear, transpose(B) * m.angular + C * m.linear};
    }
    // Centre of the link minus centre of its parent.
    float3 arm_from_parent(uint link) const {
        const int parent = link_parent(link);
        if (parent < 0) {
            return float3(0);
        }
        return load3(block(link) + link_centre) - load3(block(uint(parent)) + link_centre);
    }
#if STABLE_ABA
    // Joseph form of the same articulated-inertia Schur complement. With
    // K = D^-1 U^T and P = I_6 - S K, P^T I P + K^T R K avoids subtracting
    // nearly equal inertia blocks along long trees and at spherical joints. R is the physical
    // armature, passive damping and implicit drive diagonal already in D.
    void reduce_inertia(uint dofs, thread const Spatial* S, thread const Spatial* U,
                        thread const Matrix6& DI, thread const float* diagonal,
                        thread float3x3& angular, thread float3x3& coupling, thread float3x3& linear) const {
        const float3x3 A0 = angular, B0 = coupling, C0 = linear;
        const float3x3 B0T = transpose(B0);
        Spatial gain[6], transform[6], response[6];
        for (uint r = 0; r < dofs; ++r) {
            gain[r] = spatial_zero();
            for (uint c = 0; c < dofs; ++c) {
                gain[r] = gain[r] + U[c] * DI.m[r * JM + c];
            }
        }
        for (uint direction = 0; direction < 6; ++direction) {
            Spatial motion = spatial_zero();
            if (direction < 3) {
                motion.angular[direction] = 1.0f;
            } else {
                motion.linear[direction - 3] = 1.0f;
            }
            for (uint r = 0; r < dofs; ++r) {
                const float coefficient = direction < 3 ? gain[r].angular[direction] : gain[r].linear[direction - 3];
                motion = motion - S[r] * coefficient;
            }
            transform[direction] = motion;
            response[direction] = Spatial{A0 * motion.angular + B0 * motion.linear,
                                          B0T * motion.angular + C0 * motion.linear};
        }
        for (uint r = 0; r < 6; ++r) {
            for (uint c = r; c < 6; ++c) {
                float value = dot(transform[r], response[c]);
                for (uint k = 0; k < dofs; ++k) {
                    const float a = r < 3 ? gain[k].angular[r] : gain[k].linear[r - 3];
                    const float b = c < 3 ? gain[k].angular[c] : gain[k].linear[c - 3];
                    value += diagonal[k] * a * b;
                }
                if (c < 3) {
                    angular[c][r] = angular[r][c] = value;
                } else if (r < 3) {
                    coupling[c - 3][r] = value;
                } else {
                    linear[c - 3][r - 3] = linear[r - 3][c - 3] = value;
                }
            }
        }
    }

    // Reduced articulated inertia in Joseph form: (I - U D^-1 S^T) I_a (I - S D^-1 U^T) + U D^-1 M_mat D^-1 U^T.
    void reduce_inertia_matrix(uint dofs, thread const Spatial* S, thread const Spatial* U,
                               thread const Matrix6& DI, thread const Matrix6& M_mat,
                               thread float3x3& angular, thread float3x3& coupling, thread float3x3& linear) const {
        const float3x3 A0 = angular, B0 = coupling, C0 = linear;
        const float3x3 B0T = transpose(B0);
        Spatial gain[6], transform[6], response[6];
        for (uint r = 0; r < dofs; ++r) {
            gain[r] = spatial_zero();
            for (uint c = 0; c < dofs; ++c) {
                gain[r] = gain[r] + U[c] * DI.m[r * JM + c];
            }
        }
        for (uint direction = 0; direction < 6; ++direction) {
            Spatial motion = spatial_zero();
            if (direction < 3) {
                motion.angular[direction] = 1.0f;
            } else {
                motion.linear[direction - 3] = 1.0f;
            }
            for (uint r = 0; r < dofs; ++r) {
                const float coefficient = direction < 3 ? gain[r].angular[direction] : gain[r].linear[direction - 3];
                motion = motion - S[r] * coefficient;
            }
            transform[direction] = motion;
            response[direction] = Spatial{A0 * motion.angular + B0 * motion.linear,
                                          B0T * motion.angular + C0 * motion.linear};
        }
        float Mgain[36];
        for (uint k = 0; k < dofs; ++k) {
            for (uint c = 0; c < 6; ++c) {
                float mb = 0.0f;
                for (uint l = 0; l < dofs; ++l) {
                    const float b = c < 3 ? gain[l].angular[c] : gain[l].linear[c - 3];
                    mb = fma(M_mat.m[k * JM + l], b, mb);
                }
                Mgain[k * 6u + c] = mb;
            }
        }
        for (uint r = 0; r < 6; ++r) {
            for (uint c = r; c < 6; ++c) {
                float value = dot(transform[r], response[c]);
                for (uint k = 0; k < dofs; ++k) {
                    const float a = r < 3 ? gain[k].angular[r] : gain[k].linear[r - 3];
                    value = fma(a, Mgain[k * 6u + c], value);
                }
                if (c < 3) {
                    angular[c][r] = angular[r][c] = value;
                } else if (r < 3) {
                    coupling[c - 3][r] = value;
                } else {
                    linear[c - 3][r - 3] = linear[r - 3][c - 3] = value;
                }
            }
        }
    }
#endif
    // Add a child's articulated inertia, shifted to the parent's point, into the parent's block.
    void add_shifted_inertia(uint o, float3x3 A, float3x3 B, float3x3 C, float3 r) {
        const float3x3 R = skew(r);
        store_matrix(o, load_matrix(o) + A - B * R + R * transpose(B) - R * C * R);
        store_matrix(o + 9u, load_matrix(o + 9u) + B + R * C);
        store_matrix(o + 18u, load_matrix(o + 18u) + C);
    }

    // Link poses, centres of mass and world motion subspaces from the joint coordinates.
    void forward_kinematics(uint a) {
        const uint4 info = articulation(a);
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k;
            const uint record = link_record(link);
            float3 parent_position = float3(0);
            float4 parent_rotation = float4(0, 0, 0, 1);
            const int parent = link_parent(link);
            if (parent >= 0) {
                parent_position = load3(block(uint(parent)) + link_origin);
                parent_rotation = rotation(uint(parent));
            }
            const float3 joint_position = parent_position + rotate(parent_rotation, scene_f[record + 1u].xyz);
            const float4 joint_rotation = multiply(parent_rotation, scene_f[record + 2u]);
            const float3 axis = scene_f[record + 5u].xyz;
            float4 q = float4(0, 0, 0, 1);
            float3 p = float3(0);
            const uint type = link_type(link);
            const uint qs = A_Q + link_coordinate(link);
            if (type == JT_REVOLUTE) {
                q = axis_angle(axis, art[qs]);
            }
            if (type == JT_PRISMATIC) {
                p = axis * art[qs];
            }
            if (type == JT_BALL || (type == JT_CABLE && link_dof_count(link) == 3u)) {
                q = normalize(float4(art[qs], art[qs + 1u], art[qs + 2u], art[qs + 3u]));
            }
            const uint d0 = link_dof(link);
            const uint linear_dofs = uint(scene_f[record + 5u].w);
            const uint angular_dofs = link_dof_count(link) - linear_dofs;
            float3 angular_axis[3] = {}; // D6 rotation axes in the joint frame, as Newton transports them
            if (type == JT_D6) {
                for (uint c = 0; c < linear_dofs; c++) {
                    p += dof_axis(d0 + c) * art[qs + c];
                }
                const uint iq = qs + linear_dofs;
                if (angular_dofs == 1u) {
                    angular_axis[0] = dof_axis(d0 + linear_dofs);
                    q = axis_angle(angular_axis[0], art[iq]);
                }
                if (angular_dofs == 2u) {
                    const float3 x0 = normalize(dof_axis(d0 + linear_dofs));
                    const float3 x2 = normalize(cross(x0, dof_axis(d0 + linear_dofs + 1u)));
                    angular_axis[0] = x0;
                    const float4 q0 = axis_angle(x0, art[iq]);
                    angular_axis[1] = rotate(q0, cross(x2, x0));
                    q = multiply(axis_angle(angular_axis[1], art[iq + 1u]), q0);
                }
                if (angular_dofs == 3u) {
                    angular_axis[0] = dof_axis(d0 + linear_dofs);
                    const float4 q0 = axis_angle(angular_axis[0], art[iq]);
                    angular_axis[1] = rotate(q0, dof_axis(d0 + linear_dofs + 1u));
                    const float4 q1 = axis_angle(angular_axis[1], art[iq + 1u]);
                    angular_axis[2] = rotate(multiply(q1, q0), dof_axis(d0 + linear_dofs + 2u));
                    q = multiply(axis_angle(angular_axis[2], art[iq + 2u]), multiply(q1, q0));
                }
            }
            if (type == JT_FREE || type == JT_DISTANCE || (type == JT_CABLE && link_dof_count(link) == 6u)) {
                p = float3(art[qs], art[qs + 1u], art[qs + 2u]);
                q = normalize(float4(art[qs + 3u], art[qs + 4u], art[qs + 5u], art[qs + 6u]));
            }
            const float4 child_rotation = multiply(joint_rotation, q);
            const float3 child_position = joint_position + rotate(joint_rotation, p);
            const float4 child_frame_inverse = conjugate(scene_f[record + 4u]);
            const float4 link_q = normalize(multiply(child_rotation, child_frame_inverse));
            const float3 link_p =
                child_position + rotate(child_rotation, -rotate(child_frame_inverse, scene_f[record + 3u].xyz));
            const uint L = block(link);
            store3(L + link_origin, link_p);
            store3(L + link_rotation, link_q.xyz);
            art[L + link_rotation + 3u] = link_q.w;
            const float3 centre = link_p + rotate(link_q, bodies().centre_local(link_body(link)));
            store3(L + link_centre, centre);

            const float3 axis_world = rotate(joint_rotation, axis);
            const float3 from_joint = centre - joint_position;
            for (uint c = 0; c < JM; c++) {
                store_spatial(L + link_motion + c * 6u, spatial_zero());
            }
            if (type == JT_REVOLUTE) {
                store_spatial(L + link_motion, Spatial{axis_world, cross(axis_world, from_joint)});
            }
            if (type == JT_PRISMATIC) {
                store_spatial(L + link_motion, Spatial{float3(0), axis_world});
            }
            if (type == JT_BALL || (type == JT_CABLE && link_dof_count(link) == 3u)) {
                for (uint c = 0; c < 3u; c++) {
                    float3 e = float3(0);
                    e[c] = 1.0f;
                    const float3 ew = rotate(joint_rotation, e);
                    store_spatial(L + link_motion + c * 6u, Spatial{ew, cross(ew, from_joint)});
                }
            }
            const float3 from_child = centre - child_position;
            store3(L + link_joint_arm, from_child);
            if (type == JT_D6) {
                for (uint c = 0; c < linear_dofs; c++) {
                    store_spatial(L + link_motion + c * 6u,
                                  Spatial{float3(0), rotate(joint_rotation, dof_axis(d0 + c))});
                }
                for (uint c = 0; c < angular_dofs; c++) {
                    const float3 ew = rotate(joint_rotation, angular_axis[c]);
                    store_spatial(L + link_motion + (linear_dofs + c) * 6u, Spatial{ew, cross(ew, from_child)});
                }
            }
            if (type == JT_FREE || type == JT_DISTANCE || (type == JT_CABLE && link_dof_count(link) == 6u)) {
                // Joint velocity is (translation rate, angular velocity) of the joint frame, in the
                // parent joint frame.
                for (uint c = 0; c < 3u; c++) {
                    float3 e = float3(0);
                    e[c] = 1.0f;
                    const float3 ew = rotate(joint_rotation, e);
                    store_spatial(L + link_motion + c * 6u, Spatial{float3(0), ew});
                    store_spatial(L + link_motion + (c + 3u) * 6u, Spatial{ew, cross(ew, from_child)});
                }
            }
        }
    }

    float joint_effort(uint link, uint r, float inertia, thread float& augmentation) const {
        const uint d = link_dof(link) + r;
        const float dt = params.dt * float(max(params.amort.y, 1u));
        const float4 drive = dof_drive(d);
        const float damping = max(dof_passive(d).x, 0.0f);
        augmentation = drive.x + dt * damping;
        float tau = -damping * art[A_QD + d] + art[A_JF + d];
        // Free-root input effort is conjugate to the COM velocity. The floating tree
        // integrates the pivot velocity; its angular columns also move the COM.
        if (JM == 6u && r >= 3u && link_type(link) == JT_FREE) {
            const float3 local_force = load3(A_JF + link_dof(link));
            if (any(local_force != 0.0f)) {
                const float3 world_force = rotate(scene_f[link_record(link) + 2u], local_force);
                tau += dot(motion_column(link, r).linear, world_force);
            }
        }
        // The passive spring is explicit, as in Steel.
        const float2 spring = dof_spring(d);
        if (spring.x != 0) {
            tau += spring.x * (spring.y - art[A_Q + link_coordinate(link) + r]);
        }
        const float drive_diag = drive.y * dt * dt + drive.z * dt;
        if (!dof_drives_as_row(d) && (drive.y > 0 || drive.z > 0) && drive_diag > 0.0f) {
            const float q = art[A_Q + link_coordinate(link) + r], qd = art[A_QD + d];
            const float error = art[A_TGT + d] - q;
            const float target_rate = art[A_TGTV + d];
#if DRIVE_SCALED
            {
                float effort = drive.y * (error - dt * qd) + drive.z * (target_rate - qd);
                float scaled_diag = drive_diag;
                if (drive.w > 0.0f && abs(effort) > drive.w) {
                    scaled_diag *= drive.w / abs(effort);
                    effort = clamp(effort, -drive.w, drive.w);
                }
                augmentation += scaled_diag;
                tau += effort;
            }
#elif CLIP_AUGMENTED_DRIVE
            if (scene_f[SF_DOF + d * 5u + 4u].w > 0.5f) {
                augmentation += drive_diag;
                const float effort = drive.y * (error - dt * qd) + drive.z * (target_rate - qd);
                tau += clamp(effort, -drive.w, drive.w);
            } else
#endif
#if !DRIVE_SCALED
            {
                // Saturate on the torque the implicit step applies (through this dof's effective
                // inertia m), not the explicit PD torque: a stiff gain on a light joint overstates
                // it, and the drive would chatter between the effort bounds.
                const float m = max(inertia + augmentation, 1e-9f);
                const float next_rate = (m * qd + dt * (drive.y * error + drive.z * target_rate))
                                        / (m + drive_diag);
                const float implicit_torque =
                    drive.y * (error - dt * next_rate) + drive.z * (target_rate - next_rate);
                if (abs(implicit_torque) <= drive.w || drive.w <= 0) {
                    augmentation += drive_diag;
                    tau += drive.y * error - dt * drive.y * qd + drive.z * (target_rate - qd);
                } else {
                    tau += clamp(implicit_torque, -drive.w, drive.w);
                }
            }
#endif
        }
        return tau;
    }

    // S and r from the factorization pose are part of the inverse mass operator.
    // Constraint Jacobians and bias forces always use the current pose.
    Spatial factor_axis(uint link, uint r) const {
#if MASS_INTERVAL > 1
        return load_spatial(A_MASS_AXES + 6u * (link_dof(link) + r));
#else
        return motion_column(link, r);
#endif
    }
    float3 factor_arm(uint link) const {
#if MASS_INTERVAL > 1
        return load3(A_MASS_ARM + 3u * link);
#else
        return arm_from_parent(link);
#endif
    }

    // The articulated-body factorization of one articulation: articulated inertias, U = I^A S and
    // D^-1 with the implicit drives folded into D, then the free joint velocities the solve starts
    // from (A_QDH).
    void factor(uint a, float3 gravity) {
        const uint4 info = articulation(a);
        const float dt = params.dt * float(max(params.amort.y, 1u));
        const Bodies body_table = bodies();

        // Outward: link velocities, velocity-product accelerations, isolated inertias and bias forces.
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k, L = block(link);
            const int parent = link_parent(link);
            const uint dofs = link_dof_count(link), d0 = A_QD + link_dof(link);
            Spatial from_parent = spatial_zero();
            if (parent >= 0) {
                from_parent = shift_motion(load_spatial(block(uint(parent)) + link_velocity), arm_from_parent(link));
            }
            Spatial joint = spatial_zero();
            for (uint c = 0; c < dofs; c++) {
                joint = joint + motion_column(link, c) * art[d0 + c];
            }
            const Spatial v = from_parent + joint;
            store_spatial(L + link_velocity, v);
            Spatial bias = cross_motion(from_parent, joint);
            const uint type = link_type(link);
            if (type == JT_D6) {
                // Rotation axes transported by earlier D6 angles: d(a_k)/dt = sum over j < k of a_j x a_k qd_j.
                const uint linear_dofs = uint(scene_f[link_record(link) + 5u].w);
                float3 ca = float3(0);
                for (uint j = linear_dofs; j < dofs; j++) {
                    for (uint i = j + 1u; i < dofs; i++) {
                        ca += cross(motion_column(link, j).angular, motion_column(link, i).angular) * art[d0 + j]
                              * art[d0 + i];
                    }
                }
                bias = bias + Spatial{ca, cross(ca, load3(L + link_joint_arm))};
            }
            if (type == JT_FREE || type == JT_DISTANCE || type == JT_D6 || (type == JT_CABLE && dofs == 6u)) {
                // Translation rates are the joint origin's classical velocity; with rotation dofs
                // after them, the spatial acceleration differs by omega_j x v_o.
                const uint linear_dofs = type == JT_D6 ? uint(scene_f[link_record(link) + 5u].w) : 3u;
                float3 vo = float3(0), wj = float3(0);
                for (uint c = 0; c < dofs; c++) {
                    const Spatial column = motion_column(link, c);
                    const float rate = art[d0 + c];
                    if (c < linear_dofs) {
                        vo += column.linear * rate;
                    } else {
                        wj += column.angular * rate;
                    }
                }
                bias = bias + Spatial{float3(0), -cross(wj, vo)};
            }
            store_spatial(L + link_bias_acceleration, bias);

            const int b = link_body(link);
            const float mass = body_table.mass(b);
            const float3x3 R = rotation_matrix(rotation(link));
            store_matrix(L + link_inertia, R * body_table.inertia(b) * transpose(R));
            store_matrix(L + link_inertia + 9u, float3x3(float3(0), float3(0), float3(0)));
            store_matrix(L + link_inertia + 18u, float3x3(float3(mass, 0, 0), float3(0, mass, 0), float3(0, 0, mass)));
            Spatial force = cross_force(v, apply_inertia(L + link_inertia, v));
            // A body with gravity disabled cancels its share of the base-acceleration gravity.
            if ((body_table.flags(b) & 2u) != 0u) {
                force = force + Spatial{float3(0), mass * gravity};
            }
            // Applied wrench at the link's centre of mass.
            force = force + Spatial{-load3(A_BF + uint(b) * 8u + 4u), -load3(A_BF + uint(b) * 8u)};
            // Mouse spring on a grabbed link: the free body's point spring (5 Hz, at most about 6 g)
            // as a force at the grab point. The rest of the articulation only adds mass, so the link
            // follows more softly than a free body would.
            if (params.pick_target.w > 0.5f && uint(params.pick_local.w) == uint(b)) {
                const float3 r = rotate(rotation(link), params.pick_local.xyz);
                const float3 x = load3(L + link_centre) + r;
                const float wn = 2.0f * 3.14159265f * 5.0f;
                float3 acceleration =
                    wn * wn * (params.pick_target.xyz - x) - 2.0f * wn * (v.linear + cross(v.angular, r));
                if (length(acceleration) > 60.0f) {
                    acceleration *= 60.0f / length(acceleration);
                }
                const float3x3 inverse_inertia = R * body_table.inverse_inertia(b) * transpose(R);
                const float3x3 S = skew(r);
                const float im = body_table.inverse_mass(b);
                const float3x3 K =
                    float3x3(float3(im, 0, 0), float3(0, im, 0), float3(0, 0, im)) - S * inverse_inertia * S;
                const float3 c0 = cross(K[1], K[2]), c1 = cross(K[2], K[0]), c2 = cross(K[0], K[1]);
                const float3 F = transpose(float3x3(c0, c1, c2)) * acceleration / dot(K[0], c0);
                force = force + Spatial{-cross(r, F), -F};
            }
            store_spatial(L + link_bias_force, force);
        }

#if MASS_INTERVAL > 1
        const uint last_mass_step = as_type<uint>(art[A_MASS_STEP + a]);
        if (art[A_MASS_DT + a] == dt && (params.color_step - last_mass_step) < uint(MASS_INTERVAL)) {
            // RNEA at qdd = 0 forms the current gravitational, velocity and applied
            // generalized forces. Apply the stored joint-space inverse to this RHS.
            float tau[NDA], qdd[NDA];
            for (uint k = 0; k < info.y; k++) {
                const uint link = info.x + k, L = block(link);
                const int parent = link_parent(link);
                const Spatial parent_acc = parent < 0 ? Spatial{float3(0), -gravity}
                    : shift_motion(load_spatial(block(uint(parent)) + link_acceleration), arm_from_parent(link));
                const Spatial bias = parent_acc + load_spatial(L + link_bias_acceleration);
                store_spatial(L + link_acceleration, bias);
                store_spatial(L + link_force_scratch, load_spatial(L + link_bias_force) + apply_inertia(L + link_inertia, bias));
            }
            for (uint k = info.y; k > 0; k--) {
                const uint link = info.x + k - 1u, L = block(link);
                const Spatial force = load_spatial(L + link_force_scratch);
                for (uint r = 0; r < link_dof_count(link); r++) {
                    const uint d = link_dof(link) + r;
                    float augmentation;
                    tau[d - info.z] = joint_effort(link, r, art[A_MASS_DIAG + d], augmentation)
                                      - dot(motion_column(link, r), force);
                }
                const int parent = link_parent(link);
                if (parent >= 0) {
                    const uint out = block(uint(parent)) + link_force_scratch;
                    store_spatial(out, load_spatial(out) + shift_force(force, arm_from_parent(link)));
                }
            }
            solve_generalized(a, tau, qdd);
            for (uint k = 0; k < info.y; k++) {
                const uint link = info.x + k, L = block(link);
                const int parent = link_parent(link);
                Spatial acc = parent < 0 ? Spatial{float3(0), -gravity}
                    : shift_motion(load_spatial(block(uint(parent)) + link_acceleration), arm_from_parent(link));
                acc = acc + load_spatial(L + link_bias_acceleration);
                for (uint r = 0; r < link_dof_count(link); r++) {
                    const uint d = link_dof(link) + r;
                    float dd = qdd[d - info.z];
#if PRESCRIBED_JOINTS
                    if ((body_table.flags(link_body(link)) & 1u) != 0u) dd = 0;
#endif
                    art[A_QDH + d] = art[A_QD + d] + dt * dd;
                    acc = acc + motion_column(link, r) * dd;
                }
                store_spatial(L + link_acceleration, acc);
                store_spatial(L + link_force_scratch, spatial_zero());
                if (JFL == 1u)
                    store_spatial(L + link_bias_force, load_spatial(L + link_bias_force) + apply_inertia(L + link_inertia, acc));
            }
            if (JFL == 1u) {
                for (uint k = info.y; k > 0; k--) {
                    const uint link = info.x + k - 1u;
                    const Spatial force = load_spatial(block(link) + link_bias_force);
                    const float magnitude = length(force.linear) + length(force.angular);
                    for (uint r = 0; r < link_dof_count(link); r++) {
                        const uint d = link_dof(link) + r;
                        art[A_JFL + d] = scene_f[SF_DOF + d * 5u + 3u].w * magnitude;
                    }
                    const int parent = link_parent(link);
                    if (parent >= 0) {
                        const uint out = block(uint(parent)) + link_bias_force;
                        store_spatial(out, load_spatial(out) + shift_force(force, arm_from_parent(link)));
                    }
                }
            }
            return;
        }
        art[A_MASS_DT + a] = dt;
        art[A_MASS_STEP + a] = as_type<float>(params.color_step);
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k;
            store3(A_MASS_ARM + 3u * link, arm_from_parent(link));
            for (uint r = 0; r < link_dof_count(link); r++)
                store_spatial(A_MASS_AXES + 6u * (link_dof(link) + r), motion_column(link, r));
        }
#endif

        // Inward: joint-space inertia D with implicit drives, its inverse, the joint bias, and the
        // articulated inertia and bias force handed to the parent.
        for (uint kk = 0; kk < info.y; kk++) {
            const uint link = info.x + info.y - 1u - kk, L = block(link);
            const uint n = link_dof_count(link);
            const Spatial bias_force = load_spatial(L + link_bias_force);
            Matrix6 D = {};
            float u[6] = {};
#if STABLE_ABA
            float diagonal[6] = {};
#endif
            float3x3 A = load_matrix(L + link_inertia), B = load_matrix(L + link_inertia + 9u),
                     C = load_matrix(L + link_inertia + 18u);
            const float3x3 BT = transpose(B);
            Spatial S_col[6], U_col[6];
            for (uint c = 0; c < n; c++) {
                const Spatial sc = motion_column(link, c);
                const Spatial uc = Spatial{A * sc.angular + B * sc.linear, BT * sc.angular + C * sc.linear};
                S_col[c] = sc;
                U_col[c] = uc;
                store_spatial(L + link_force + c * 6u, uc);
            }
#if HAS_CABLE
            const bool is_cable = (link_type(link) == JT_CABLE);
            Matrix6 cable_mat = {};
            if (is_cable) {
                const uint d0 = link_dof(link);
                const uint qs = A_Q + link_coordinate(link);
                const float4 qRest = scene_f[SF_CABLE + link * 2u];
                const float4 dahlP = scene_f[SF_CABLE + link * 2u + 1u];
                const bool hasDahl = (dahlP.x > 0.0f && dahlP.y > 0.0f);
                const uint angOff = (n == 6u) ? 3u : 0u;
                const float4 qj = float4(art[qs + angOff], art[qs + angOff + 1u], art[qs + angOff + 2u], art[qs + angOff + 3u]);
                const ColoredRodAng ang = colored_rod_angular_measure(qj);
                const ColoredRodAng ref = colored_rod_angular_measure(qRest);
                const float3 a0 = colored_rod_angle_delta(ang.alpha, ref.alpha);
                float3 prevStress = float3(0.0f);
                float3 delta0 = float3(0.0f);
#if HAS_CABLE_DAHL
                if (hasDahl) {
                    const uint ds = A_CABLE_DAHL + link * 8u;
                    if (art[ds + 3u] == 0.0f) {
                        art[ds + 0u] = a0.x; art[ds + 1u] = a0.y; art[ds + 2u] = a0.z; art[ds + 3u] = 1.0f;
                        art[ds + 4u] = 0.0f; art[ds + 5u] = 0.0f; art[ds + 6u] = 0.0f; art[ds + 7u] = 0.0f;
                    }
                    delta0 = colored_rod_angle_delta(a0, float3(art[ds], art[ds + 1u], art[ds + 2u]));
                    prevStress = float3(art[ds + 4u], art[ds + 5u], art[ds + 6u]);
                }
#endif
                float cableTau[6] = {};
                if (n == 6u) {
                    for (uint i = 0; i < 3u; ++i) {
                        const float4 drv = dof_drive(d0 + i);
                        const float k = max(dof_spring(d0 + i).x, drv.y);
                        const float cD = max(dof_passive(d0 + i).x, drv.z);
                        const float dEff = cD + dt * k;
                        const float p_i = art[qs + i];
                        const float v_i = art[A_QD + d0 + i];
                        cableTau[i] = -(k * p_i + dEff * v_i);
                        cable_mat.m[i * JM + i] = drv.x + dt * dEff;
                    }
                }
                const float3 w = float3(art[A_QD + d0 + angOff], art[A_QD + d0 + angOff + 1u], art[A_QD + d0 + angOff + 2u]);
                const float3 rateAng = float3(dot(ang.jw0, w), dot(ang.jw1, w), dot(ang.jw2, w));
                const float3 jwRows[3] = {ang.jw0, ang.jw1, ang.jw2};
                float3 forceAng = float3(0.0f);
                for (uint i = 0; i < 3u; ++i) {
                    const float4 drv = dof_drive(d0 + angOff + i);
                    const float k = max(dof_spring(d0 + angOff + i).x, drv.y);
                    const float cD = max(dof_passive(d0 + angOff + i).x, drv.z);
                    const float2 dahl = hasDahl ? colored_rod_dahl_terms(prevStress[i], delta0[i], dahlP.x, dahlP.y, k, rateAng[i]) : float2(0.0f);
                    const float dEff = cD + dt * (k + dahl.y);
                    forceAng[i] = -(k * a0[i] + dahl.x + dEff * rateAng[i]);
                    const float hd = dt * dEff;
                    const float3 jr = jwRows[i];
                    for (uint rr = 0; rr < 3u; ++rr)
                        for (uint cc = 0; cc < 3u; ++cc)
                            cable_mat.m[(angOff + rr) * JM + (angOff + cc)] += hd * jr[rr] * jr[cc];
                    cable_mat.m[(angOff + i) * JM + (angOff + i)] += drv.x;
                }
                const float3 loadAng = ang.jw0 * forceAng.x + ang.jw1 * forceAng.y + ang.jw2 * forceAng.z;
                cableTau[angOff + 0u] = loadAng.x;
                cableTau[angOff + 1u] = loadAng.y;
                cableTau[angOff + 2u] = loadAng.z;
                for (uint r = 0; r < n; r++) {
                    const uint d = d0 + r;
                    for (uint c = 0; c < n; c++) {
                        D.m[r * JM + c] = dot(S_col[r], U_col[c]) + cable_mat.m[r * JM + c];
                    }
                    u[r] = cableTau[r] + art[A_JF + d] - dot(S_col[r], bias_force);
                }
            } else
#endif
            for (uint r = 0; r < n; r++) {
                const uint d = link_dof(link) + r;
                for (uint c = 0; c < n; c++) {
                    D.m[r * JM + c] = dot(S_col[r], U_col[c]);
                }
                const float inertia = D.m[r * JM + r];
                float augmentation;
                const float tau = joint_effort(link, r, inertia, augmentation);
                D.m[r * JM + r] += augmentation;
#if STABLE_ABA
                diagonal[r] = augmentation;
#endif
#if MASS_INTERVAL > 1
                art[A_MASS_DIAG + d] = inertia;
#endif
                u[r] = tau - dot(S_col[r], bias_force);
            }
            const Matrix6 inverse = invert_spd(D, n);
            for (uint i = 0; i < JM * JM; i++) {
                art[L + link_d_inverse + i] = inverse.m[i];
            }
            for (uint r = 0; r < JM; r++) {
                art[L + link_joint_bias + r] = u[r];
            }
            const int parent = link_parent(link);
            if (parent < 0) {
                continue;
            }
#if STABLE_ABA
            const bool stable_reduction = n > 0u && (info.w > 64u || link_type(link) == JT_BALL || link_type(link) == JT_CABLE);
            if (stable_reduction) {
#if HAS_CABLE
                if (is_cable) {
                    reduce_inertia_matrix(n, S_col, U_col, inverse, cable_mat, A, B, C);
                } else
#endif
                {
                    reduce_inertia(n, S_col, U_col, inverse, diagonal, A, B, C);
                }
            }
#endif
            Spatial through_joint = spatial_zero();
            for (uint r = 0; r < n; r++) {
                const Spatial Ur = U_col[r];
                float du = 0;
                for (uint c = 0; c < n; c++) {
                    const float w = inverse.m[r * JM + c];
#if STABLE_ABA
                    if (!stable_reduction)
#endif
                    {
                        const Spatial Uc = U_col[c];
                        A -= w * outer(Ur.angular, Uc.angular);
                        B -= w * outer(Ur.angular, Uc.linear);
                        C -= w * outer(Ur.linear, Uc.linear);
                    }
                    du += w * u[c];
                }
                through_joint = through_joint + Ur * du;
            }
            store_matrix(L + link_inertia, A);
            store_matrix(L + link_inertia + 9u, B);
            store_matrix(L + link_inertia + 18u, C);
            const Spatial bias_acc = load_spatial(L + link_bias_acceleration);
            const Spatial handed =
                bias_force + Spatial{A * bias_acc.angular + B * bias_acc.linear,
                                     transpose(B) * bias_acc.angular + C * bias_acc.linear} + through_joint;
            const uint P0 = block(uint(parent));
            const float3 r = arm_from_parent(link);
            add_shifted_inertia(P0 + link_inertia, A, B, C, r);
            store_spatial(P0 + link_bias_force, load_spatial(P0 + link_bias_force) + shift_force(handed, r));
        }

        // Outward: accelerations and the free joint velocities.
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k, L = block(link);
            const int parent = link_parent(link);
            Spatial from_parent = Spatial{float3(0), -gravity};
            if (parent >= 0) {
                from_parent =
                    shift_motion(load_spatial(block(uint(parent)) + link_acceleration), arm_from_parent(link));
            }
            const Spatial a1 = from_parent + load_spatial(L + link_bias_acceleration);
            const uint n = link_dof_count(link);
            Spatial acceleration = a1;
            for (uint r = 0; r < n; r++) {
                float qdd = 0;
                for (uint c = 0; c < n; c++) {
                    qdd += d_inverse(link, r, c) * (art[L + link_joint_bias + c] - dot(force_column(link, c), a1));
                }
                const uint d = link_dof(link) + r;
#if PRESCRIBED_JOINTS
                if ((bodies().flags(link_body(link)) & 1u) != 0u) qdd = 0;
#endif
                art[A_QDH + d] = art[A_QD + d] + dt * qdd;
                acceleration = acceleration + motion_column(link, r) * qdd;
            }
            store_spatial(L + link_acceleration, acceleration);
            if (JFL == 1u) {
                // Load-dependent joint friction: the force and torque the joint transmits under the
                // free dynamics raise its friction bound.
                const Spatial transmitted =
                    apply_inertia(L + link_inertia, acceleration) + load_spatial(L + link_bias_force);
                const float magnitude = length(transmitted.linear) + length(transmitted.angular);
                for (uint r = 0; r < n; r++) {
                    const uint d = link_dof(link) + r;
                    art[A_JFL + d] = scene_f[SF_DOF + d * 5u + 3u].w * magnitude;
                }
            }
        }
    }

#if MASS_INTERVAL > 1
    // The links from `link` up to its root: path[0] is the link, path[count - 1] the root.
    uint path_to_root(uint link, thread uint* path) const {
        uint count = 0;
        int l = int(link);
        while (l >= 0 && count < MAXPATH) {
            path[count] = uint(l);
            count++;
            l = link_parent(uint(l));
        }
        return count;
    }

    // Response of the path's first link to a spatial impulse F on it, or to a generalized impulse
    // tau at local dof `test_dof` of path link `test_link`. Returns the link's spatial velocity
    // change and the tested dof's rate change, and fills joint_bias (the joint biases u along the
    // path) for the split term. Only the root path moves the link.
    struct PathResponse {
        Spatial velocity;
        float rate;
    };
    PathResponse respond_along_path(Spatial F,
                                    int test_link,
                                    uint test_dof,
                                    float tau,
                                    thread float* joint_bias,
                                    thread const uint* path,
                                    uint count) const {
        Spatial applied = F, p = spatial_zero();
        for (uint i = 0; i < count; i++) {
            const uint link = path[i];
            const uint n = link_dof_count(link);
            float u[6] = {};
            for (uint r = 0; r < n; r++) {
                const float t = (int(link) == test_link && r == test_dof) ? tau : 0.0f;
                u[r] = t - dot(factor_axis(link, r), p);
                u[r] += dot(motion_column(link, r), applied);
                joint_bias[i * JM + r] = u[r];
            }
            for (uint r = 0; r < n; r++) {
                float du = 0;
                for (uint c = 0; c < n; c++) {
                    du += d_inverse(link, r, c) * u[c];
                }
                p = p + force_column(link, r) * du;
            }
            p = shift_force(p, factor_arm(link));
            applied = shift_force(applied, arm_from_parent(link));
        }
        Spatial dv = spatial_zero();
        PathResponse out{spatial_zero(), 0};
        for (uint ii = 0; ii < count; ii++) {
            const uint i = count - 1u - ii;
            const uint link = path[i];
            const uint n = link_dof_count(link);
            dv = shift_motion(dv, factor_arm(link));
            out.velocity = shift_motion(out.velocity, arm_from_parent(link));
            float dq[6] = {};
            for (uint r = 0; r < n; r++) {
                for (uint c = 0; c < n; c++) {
                    dq[r] += d_inverse(link, r, c) * (joint_bias[i * JM + c] - dot(force_column(link, c), dv));
                }
            }
            for (uint r = 0; r < n; r++) {
                dv = dv + factor_axis(link, r) * dq[r];
                out.velocity = out.velocity + motion_column(link, r) * dq[r];
                if (int(link) == test_link && r == test_dof) {
                    out.rate = dq[r];
                }
            }
        }
        return out;
    }

    // The centre-of-mass response of a link to the six unit impulses (force x, y, z, then torque),
    // written to the link block twice: exact (link_response_unsplit), and with Steel's split term
    // (n_j - 1) u_j^T D_j^-1 u_j added for every path joint shared with other contact-bearing
    // links, because a sweep is Jacobi across links.
    void compute_response(uint link, thread const uint* sharing) {
        uint path[MAXPATH] = {};
        const uint count = path_to_root(link, path);
        float joint_bias[6 * path_dofs] = {}; // [impulse][path dof]
        float DI[36] = {};
        Spatial dv[6];
        for (uint e = 0; e < 6u; e++) {
            Spatial impulse = spatial_zero();
            if (e < 3u) impulse.linear[e] = 1; else impulse.angular[e - 3u] = 1;
            dv[e] = respond_along_path(impulse, -1, 0u, 0.0f, joint_bias + e * path_dofs, path, count).velocity;
        }
        float W[36] = {};
        for (uint e = 0; e < 6u; e++) {
            W[0u * 6u + e] = dv[e].linear.x;
            W[1u * 6u + e] = dv[e].linear.y;
            W[2u * 6u + e] = dv[e].linear.z;
            W[3u * 6u + e] = dv[e].angular.x;
            W[4u * 6u + e] = dv[e].angular.y;
            W[5u * 6u + e] = dv[e].angular.z;
        }
        for (uint k = 0; k < 36u; k++) {
            art[block(link) + link_response_unsplit + k] = W[k];
        }
        for (uint i = 0; i < count; i++) {
            const float extra = float(sharing[i]) - 1.0f;
            if (extra <= 0) {
                continue;
            }
            const uint pl = path[i];
            const uint n = link_dof_count(pl);
            for (uint x = 0; x < n * JM; x++) {
                DI[x] = art[block(pl) + link_d_inverse + x];
            }
            // t[cc] = D^-1 u_cc, then u_r . t[cc].
            float t[36] = {};
            for (uint cc = 0; cc < 6u; cc++) {
                for (uint x = 0; x < n; x++) {
                    float v = 0;
                    for (uint y = 0; y < n; y++) {
                        v += DI[x * JM + y] * joint_bias[cc * path_dofs + i * JM + y];
                    }
                    t[cc * 6u + x] = v;
                }
            }
            for (uint rr = 0; rr < 6u; rr++) {
                for (uint cc = 0; cc < 6u; cc++) {
                    float sv = 0;
                    for (uint x = 0; x < n; x++) {
                        sv += joint_bias[rr * path_dofs + i * JM + x] * t[cc * 6u + x];
                    }
                    W[rr * 6u + cc] += extra * sv;
                }
            }
        }
        for (uint k = 0; k < 36u; k++) {
            art[block(link) + link_response + k] = W[k];
        }
    }

    // Diagonal of H^-1 for local dof r of a link (for joint-limit rows).
    float inverse_inertia_diagonal(uint link, uint r) const {
        uint path[MAXPATH] = {};
        const uint count = path_to_root(link, path);
        float joint_bias[path_dofs] = {};
        return respond_along_path(spatial_zero(), int(link), r, 1.0f, joint_bias, path, count).rate;
    }
#else
    // O(N) top-down split and unsplit response recursion across 6 SIMD lanes (r = 0..5):
    //   R_unsplit[c] = B_c^T * R_unsplit[p] * B_c + S_c D_c^-1 S_c^T
    //   R_split[c]   = B_c^T * R_split[p]   * B_c + max(sharing[c], 1) * S_c D_c^-1 S_c^T
    // where B_c = T_f(r_c) * (I - U_c D_c^-1 S_c^T). Algebraically identical to the per-link
    // root walk with zero stack spilling and O(N) total work.
    template <typename Sharing>
    void compute_articulation_responses_simd(uint a, uint r, uint baseLane, Sharing joint_sharing) {
        const uint4 info = articulation(a);
        bool split_differs = false;
        for (uint k = 0; k < info.y; ++k) {
            const uint link = info.x + k;
            const uint L = block(link);
            const uint n = link_dof_count(link);
            const int parent = link_parent(link);
            const float wgt = float(max(atomic_load_explicit(&joint_sharing[link], memory_order_relaxed), 1u));
            if (wgt > 1.0f) split_differs = true;

            float rowS[6] = {0, 0, 0, 0, 0, 0};
            float rowU[6] = {0, 0, 0, 0, 0, 0};
            float rowDI[6] = {0, 0, 0, 0, 0, 0};
            const uint compOff = (r < 3u) ? (3u + r) : (r - 3u);
            for (uint c = 0; c < n; ++c) {
                rowS[c] = art[L + link_motion + c * 6u + compOff];
                rowU[c] = art[L + link_force  + c * 6u + compOff];
            }
            if (r < n) {
                for (uint c = 0; c < n; ++c) {
                    rowDI[c] = art[L + link_d_inverse + r * JM + c];
                }
            }
            float rowSDinv[6] = {0, 0, 0, 0, 0, 0};
            float rowUDinv[6] = {0, 0, 0, 0, 0, 0};
            for (uint j = 0; j < n; ++j) {
                const float sj = rowS[j];
                const float uj = rowU[j];
                for (uint c = 0; c < n; ++c) {
                    const float dij = art_shfl(rowDI[c], j, baseLane);
                    rowSDinv[c] = fma(sj, dij, rowSDinv[c]);
                    rowUDinv[c] = fma(uj, dij, rowUDinv[c]);
                }
            }
            float rowLocal[6];
            float rowP[6];
            for (uint col = 0; col < 6u; ++col) {
                float lv = 0.0f;
                float pv = 0.0f;
                for (uint j = 0; j < n; ++j) {
                    const float scolj = art_shfl(rowS[j], col, baseLane);
                    lv = fma(rowSDinv[j], scolj, lv);
                    pv = fma(rowUDinv[j], scolj, pv);
                }
                rowLocal[col] = lv;
                rowP[col] = (col == r ? 1.0f : 0.0f) - pv;
            }
            float rowUnsplit[6];
            float rowSplit[6];
            if (parent >= 0) {
                const float3 e = arm_from_parent(link);
                float rowB[6];
                art_shift_force_left(rowP, e, r, baseLane, rowB);
                const uint pBlock = block(uint(parent));
                float rowRp[6];
                for (uint col = 0; col < 6u; ++col) {
                    rowRp[col] = art[pBlock + link_response_unsplit + r * 6u + col];
                }
                float rowBtRp[6];
                art_matmul6_AT(rowB, rowRp, r, baseLane, rowBtRp);
                art_matmul6(rowBtRp, rowB, baseLane, rowUnsplit);
                for (uint col = 0; col < 6u; ++col) {
                    rowUnsplit[col] += rowLocal[col];
                }
                if (split_differs) {
                    for (uint col = 0; col < 6u; ++col) {
                        rowRp[col] = art[pBlock + link_response + r * 6u + col];
                    }
                    art_matmul6_AT(rowB, rowRp, r, baseLane, rowBtRp);
                    art_matmul6(rowBtRp, rowB, baseLane, rowSplit);
                    for (uint col = 0; col < 6u; ++col) {
                        rowSplit[col] = fma(wgt, rowLocal[col], rowSplit[col]);
                    }
                } else {
                    for (uint col = 0; col < 6u; ++col) {
                        rowSplit[col] = rowUnsplit[col];
                    }
                }
            } else {
                for (uint col = 0; col < 6u; ++col) {
                    rowUnsplit[col] = rowLocal[col];
                    rowSplit[col] = wgt * rowLocal[col];
                }
            }
            for (uint col = 0; col < 6u; ++col) {
                art[L + link_response_unsplit + r * 6u + col] = rowUnsplit[col];
                art[L + link_response + r * 6u + col] = rowSplit[col];
            }
        }
    }

    // O(1) diagonal of H^-1 for local dof r of a link using the parent's exact unsplit response:
    //   (H^-1)_{dd} = (D_c^-1)_{rr} + q_r^T * R_unsplit[parent] * q_r
    // where q_r = shift_force(U_c * (D_c^-1 e_r), r_c).
    float inverse_inertia_diagonal(uint link, uint r) const {
        const int parent = link_parent(link);
        const float diag = d_inverse(link, r, r);
        if (parent < 0) {
            return diag;
        }
        const uint n = link_dof_count(link);
        Spatial u_col = spatial_zero();
        for (uint k = 0; k < n; ++k) {
            u_col = u_col + force_column(link, k) * d_inverse(link, r, k);
        }
        const Spatial q_s = shift_force(u_col, arm_from_parent(link));
        const float q[6] = {q_s.linear.x, q_s.linear.y, q_s.linear.z,
                            q_s.angular.x, q_s.angular.y, q_s.angular.z};
        const uint pResp = block(uint(parent)) + link_response_unsplit;
        float extra = 0.0f;
        for (uint i = 0; i < 6u; ++i) {
            float rq = 0.0f;
            for (uint j = 0; j < 6u; ++j) {
                rq = fma(art[pResp + i * 6u + j], q[j], rq);
            }
            extra = fma(q[i], rq, extra);
        }
        return diag + extra;
    }
#endif

    // Dense rows over an articulation's dofs, for contacts between two of its links: J is three
    // rows of NDA entries, and the response is H^-1 J^T.

    // Add the Jacobian of the velocity of link `link` at point p along three directions.
    void add_point_jacobian(
        uint link, float3 p, float sign, float3 d0, float3 d1, float3 d2, uint first_dof, device float* J) const {
        int l = int(link);
        while (l >= 0) {
            const uint k = uint(l);
            const float3 c = load3(block(k) + link_centre);
            for (uint r = 0; r < link_dof_count(k); r++) {
                const Spatial S = motion_column(k, r);
                const float3 v = S.linear + cross(S.angular, p - c);
                const uint i = link_dof(k) + r - first_dof;
                J[i] += sign * dot(d0, v);
                J[NDA + i] += sign * dot(d1, v);
                J[2u * NDA + i] += sign * dot(d2, v);
            }
            l = link_parent(k);
        }
    }
    // Add the Jacobian of the angular velocity of a link along two directions.
    void add_angular_jacobian(uint link, float sign, float3 d0, float3 d1, uint first_dof, device float* J) const {
        int l = int(link);
        while (l >= 0) {
            const uint k = uint(l);
            for (uint r = 0; r < link_dof_count(k); r++) {
                const float3 w = motion_column(k, r).angular;
                const uint i = link_dof(k) + r - first_dof;
                J[i] += sign * dot(d0, w);
                J[NDA + i] += sign * dot(d1, w);
            }
            l = link_parent(k);
        }
    }
    // Zero-stack generalized solve using caller-provided threadgroup scratch (6 * info.y floats).
    // Stores intermediate joint biases u in-place inside `out` between inward and outward passes,
    // allowing many dense contacts on the same articulation to run concurrently in on-chip SRAM.
    void solve_generalized_tg(uint a, const device float* tau, device float* out, threadgroup float* scratch) const {
        const uint4 info = articulation(a);
        for (uint k = 0; k < info.y * 6u; k++) {
            scratch[k] = 0.0f;
        }
        for (uint kk = 0; kk < info.y; kk++) {
            const uint k = info.y - 1u - kk, link = info.x + k;
            const uint n = link_dof_count(link);
            const uint dofOff = link_dof(link) - info.z;
            const Spatial p = Spatial{float3(scratch[k * 6u + 0u], scratch[k * 6u + 1u], scratch[k * 6u + 2u]),
                                      float3(scratch[k * 6u + 3u], scratch[k * 6u + 4u], scratch[k * 6u + 5u])};
            float u[6] = {};
            for (uint r = 0; r < n; r++) {
                u[r] = tau[dofOff + r] - dot(factor_axis(link, r), p);
                out[dofOff + r] = u[r];
            }
            const int parent = link_parent(link);
            if (parent >= 0) {
                Spatial pp = p;
                for (uint r = 0; r < n; r++) {
                    float du = 0.0f;
                    for (uint c = 0; c < n; c++) {
                        du = fma(d_inverse(link, r, c), u[c], du);
                    }
                    pp = pp + force_column(link, r) * du;
                }
                const Spatial shifted = shift_force(pp, factor_arm(link));
                const uint pk = (uint(parent) - info.x) * 6u;
                scratch[pk + 0u] += shifted.angular.x;
                scratch[pk + 1u] += shifted.angular.y;
                scratch[pk + 2u] += shifted.angular.z;
                scratch[pk + 3u] += shifted.linear.x;
                scratch[pk + 4u] += shifted.linear.y;
                scratch[pk + 5u] += shifted.linear.z;
            }
        }
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k;
            const int parent = link_parent(link);
            Spatial dv = spatial_zero();
            if (parent >= 0) {
                const uint pk = (uint(parent) - info.x) * 6u;
                const Spatial pv = Spatial{float3(scratch[pk + 0u], scratch[pk + 1u], scratch[pk + 2u]),
                                           float3(scratch[pk + 3u], scratch[pk + 4u], scratch[pk + 5u])};
                dv = shift_motion(pv, factor_arm(link));
            }
            const uint n = link_dof_count(link);
            const uint dofOff = link_dof(link) - info.z;
            float rhs[6];
            for (uint c = 0; c < n; c++) {
                rhs[c] = out[dofOff + c] - dot(force_column(link, c), dv);
            }
            for (uint r = 0; r < n; r++) {
                float dq = 0.0f;
                for (uint c = 0; c < n; c++) {
                    dq = fma(d_inverse(link, r, c), rhs[c], dq);
                }
                dv = dv + factor_axis(link, r) * dq;
                out[dofOff + r] = dq;
            }
            scratch[k * 6u + 0u] = dv.angular.x;
            scratch[k * 6u + 1u] = dv.angular.y;
            scratch[k * 6u + 2u] = dv.angular.z;
            scratch[k * 6u + 3u] = dv.linear.x;
            scratch[k * 6u + 4u] = dv.linear.y;
            scratch[k * 6u + 5u] = dv.linear.z;
        }
    }
    // Zero-stack generalized solve using the articulation's link scratch fields (caller must
    // serialize per articulation `a`). Leaves link_force_scratch zeroed for the solve stage.
    void solve_generalized_device(uint a, const device float* tau, device float* out) {
        const uint4 info = articulation(a);
        for (uint k = 0; k < info.y; k++) {
            store_spatial(block(info.x + k) + link_force_scratch, spatial_zero());
        }
        for (uint kk = 0; kk < info.y; kk++) {
            const uint k = info.y - 1u - kk, link = info.x + k, L = block(link);
            const uint n = link_dof_count(link);
            const Spatial p = load_spatial(L + link_force_scratch);
            float u[6] = {};
            for (uint r = 0; r < n; r++) {
                u[r] = tau[link_dof(link) + r - info.z] - dot(factor_axis(link, r), p);
                art[L + link_joint_bias + r] = u[r];
            }
            const int parent = link_parent(link);
            if (parent >= 0) {
                Spatial pp = p;
                for (uint r = 0; r < n; r++) {
                    float du = 0;
                    for (uint c = 0; c < n; c++) {
                        du = fma(d_inverse(link, r, c), u[c], du);
                    }
                    pp = pp + force_column(link, r) * du;
                }
                const uint P0 = block(uint(parent)) + link_force_scratch;
                store_spatial(P0, load_spatial(P0) + shift_force(pp, factor_arm(link)));
            }
        }
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k, L = block(link);
            const int parent = link_parent(link);
            Spatial dv = spatial_zero();
            if (parent >= 0) {
                dv = shift_motion(load_spatial(block(uint(parent)) + link_velocity_change), factor_arm(link));
            }
            const uint n = link_dof_count(link);
            float rhs[6];
            for (uint c = 0; c < n; c++) {
                rhs[c] = art[L + link_joint_bias + c] - dot(force_column(link, c), dv);
            }
            for (uint r = 0; r < n; r++) {
                float dq = 0.0f;
                for (uint c = 0; c < n; c++) {
                    dq = fma(d_inverse(link, r, c), rhs[c], dq);
                }
                dv = dv + factor_axis(link, r) * dq;
                out[link_dof(link) + r - info.z] = dq;
            }
            store_spatial(L + link_velocity_change, dv);
            store_spatial(L + link_force_scratch, spatial_zero());
        }
    }
    // Joint velocity change of an articulation for a generalized impulse tau (NDA entries each).
    // Uses only private scratch, so any thread may call it (used by Solve.metal build_joint_response).
    void solve_generalized(uint a, thread const float* tau, thread float* out) const {
        const uint4 info = articulation(a);
        Spatial scratch[MAXLP];
        float biases[MAXLP * JM];
        for (uint k = 0; k < info.y; k++) {
            scratch[k] = spatial_zero();
        }
        for (uint kk = 0; kk < info.y; kk++) {
            const uint k = info.y - 1u - kk, link = info.x + k;
            const uint n = link_dof_count(link);
            float u[6] = {};
            for (uint r = 0; r < n; r++) {
                u[r] = tau[link_dof(link) + r - info.z] - dot(factor_axis(link, r), scratch[k]);
                biases[k * JM + r] = u[r];
            }
            const int parent = link_parent(link);
            if (parent >= 0) {
                Spatial pp = scratch[k];
                for (uint r = 0; r < n; r++) {
                    float du = 0;
                    for (uint c = 0; c < n; c++) {
                        du += d_inverse(link, r, c) * u[c];
                    }
                    pp = pp + force_column(link, r) * du;
                }
                const uint pk = uint(parent) - info.x;
                scratch[pk] = scratch[pk] + shift_force(pp, factor_arm(link));
            }
        }
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k;
            const int parent = link_parent(link);
            Spatial dv = spatial_zero();
            if (parent >= 0) {
                dv = shift_motion(scratch[uint(parent) - info.x], factor_arm(link));
            }
            const uint n = link_dof_count(link);
            float dq[6] = {};
            for (uint r = 0; r < n; r++) {
                for (uint c = 0; c < n; c++) {
                    dq[r] += d_inverse(link, r, c) * (biases[k * JM + c] - dot(force_column(link, c), dv));
                }
            }
            for (uint r = 0; r < n; r++) {
                dv = dv + factor_axis(link, r) * dq[r];
                out[link_dof(link) + r - info.z] = dq[r];
            }
            scratch[k] = dv;
        }
    }

};

// Re-evaluate COM twists at the published coordinates and rates. This query uses a private
// articulation scratch plane, so observing a body cannot change a cached mass factor or contact.
kernel void read_articulated_twists(const device float4* scene_f [[buffer(0)]],
                                    const device uint* scene_u [[buffer(1)]],
                                    device float* art [[buffer(2)]],
                                    device float4* output [[buffer(3)]],
                                    constant StepParams& params [[buffer(4)]],
                                    uint a [[thread_position_in_grid]]) {
    if (a >= NA) return;
    Articulations links{scene_f, scene_u, art, params};
    links.forward_kinematics(a);
    const uint4 info = links.articulation(a);
    for (uint k = 0; k < info.y; ++k) {
        const uint link = info.x + k;
        const int parent = links.link_parent(link);
        Spatial v = spatial_zero();
        if (parent >= 0) {
            const uint b = uint(links.link_body(uint(parent)));
            v = shift_motion(Spatial{output[2 * b + 1].xyz, output[2 * b].xyz}, links.arm_from_parent(link));
        }
        for (uint r = 0; r < links.link_dof_count(link); ++r) {
            v = v + links.motion_column(link, r) * art[A_QD + links.link_dof(link) + r];
        }
        const uint b = uint(links.link_body(link));
        output[2 * b] = float4(v.linear, 0);
        output[2 * b + 1] = float4(v.angular, 0);
    }
}
