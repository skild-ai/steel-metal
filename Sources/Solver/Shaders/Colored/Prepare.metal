// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Prepare: everything the solve needs, built from the sorted contacts.
//
// At a detection (reduce_detected) the contacts are grouped into units, the runs of contacts of
// one body pair, each unit's contacts are reduced, and the ones kept are given rows. Every substep
// (prepare) then does articulation kinematics and factorization and the sleep islands, and builds
// one row record per contact with its normal, tangents, effective masses, bias and warm-start
// impulse, the friction patches and anchors, and the dense rows of joints and same-articulation
// contacts. Each is one threadgroup, or on a scene of thousands of bodies a sequence of dispatches
// the host issues, with the loops over contacts in reduce_wide and prepare_wide.



// What reaches a link in a substep. A link with either needs its response; only contacts count
// toward the rows that links of one articulation share a sweep with.
enum LinkTouch : uint { link_has_contact = 1, link_needs_response = 2 };

struct Prepare {
    const device float4* scene_f;
    const device uint* scene_u;
    device float4* poses;
    device float4* twists;
    device atomic_uint* counters;
    device float4* contacts;
    device atomic_uint* schedule;
    device float4* rows;
    // What the links answer to each row (Common.metal, ResponseBase).
    device float4* responses;
    device atomic_uint* warm;
    device atomic_uint* stats;
    Articulations links;
    constant StepParams& params;
    // Shared by the threadgroup.
    threadgroup uint* scan_values;           // one per worker
    threadgroup atomic_uint* color_count;    // per color: rows, then the running fill position
    threadgroup uint* group_sums;            // prefix-sum scratch, one per SIMD group
    BODY_SCRATCH atomic_uint* link_touched;  // per body: what reaches this link (LinkTouch)
    BODY_SCRATCH atomic_uint* joint_sharing; // per link: contact-bearing links below its joint
    threadgroup uint& shared_word;
    threadgroup atomic_uint& islands_changed;
    threadgroup uint& unit_total;
    threadgroup atomic_uint& shared_count; // bodies with several rows in some batch
    // While a row of a batch is built: the two bodies of the row being built, and how
    // many rows of its color each of them carries (1 for a body that is not shared).
    int2 sides = int2(-2);
    float2 multiplicity = float2(1.0f);
    // Colors before the batches, as the last detection chose them.
    uint exact_colors = NCOL;
    // The rows of the closures between bodies (Common.metal, ClosureRecord).
    device float4* pins = nullptr;

    Bodies bodies() const { return Bodies{scene_f}; }
    device float* art() const { return links.art; }

    // A value written by one worker, read by all after a barrier.
    uint publish(uint worker, uint value) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (worker == 0u) {
            shared_word = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return shared_word;
    }

    // Colors.
    //
    // Two rows that touch the same moving body cannot be solved in the same color, so a sweep is
    // as long as the most rows any body carries. A side nothing moves (the world, an immovable or
    // kinematic body) conflicts with nothing (Common.metal, contact_conflict_body).
    //
    // Contacts are colored when they are detected (ContactRefresh.metal), about once per frame,
    // and the layout serves every substep until the next detection. Only the contacts within
    // their gaps take colors, greedy first fit in a fixed hashed order of the contacts, so a
    // speculative candidate never pushes a touching one to a later color. The exact colors hold rows that conflict with nothing in
    // their color: plain Gauss-Seidel. A candidate that comes within its gap after the detection
    // waits in the tail, which follows every other color and is solved one row after another in
    // row order (place_tail; Solve.metal, sweep_colors): Gauss-Seidel too.
    //
    // A body that carries more contacts than the palette's exact colors (a tray under a pile)
    // would stretch every sweep for everything else, one color per contact. Only for such outliers
    // the surplus is dealt over NBATCH batches after the exact colors. In a batch a body may carry
    // several rows: each solves against its own share of the body (with m rows of the body in the
    // batch the row sees the body's response m times larger, as if the body were split into m
    // parts), and the body takes the mean of its parts' velocity changes when the batch ends
    // (Solve.metal). A body with one row in a batch is solved exactly there.
    uint rows_in_batch(int body, uint color) const {
        return load(&schedule[S_SHCNT + uint(body) * NBATCH + (color - exact_colors)]);
    }
    uint contact_color(uint contact) const { return min(uint(contacts[MAXC * 5u + contact].w), NCOL - 1u); }


    // How many rows each body has in each batch, for the shares: every row whose contact took the
    // batch at the detection, in contact or not, so that a body counted once is never written by
    // two rows of the batch (the batches hold only contacts within their gaps at the detection).
    // Then the bodies with more than one row in some batch, which the solve gives accumulators;
    // the order of that list does not matter. S_META + 6 gets their number.
    void count_batches(uint worker, uint row_total) {
        if (worker == 0u) {
            atomic_store_explicit(&shared_count, 0u, memory_order_relaxed);
        }
        for (uint i = worker; i < NB * NBATCH; i += PWG) {
            store(&schedule[S_SHCNT + i], 0u);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const Bodies table = bodies();
        for (uint row = worker; row < row_total; row += PWG) {
            const uint color = load(&schedule[S_PCOL + row]);
            if (color < exact_colors || color == tail_color) {
                continue;
            }
            const uint pair = unit_pair(load(&schedule[S_RUNIT + row]));
            const int a = table.contact_conflict_body(int(pair & 0xffffu) - 1);
            const int b = table.contact_conflict_body(int(pair >> 16) - 1);
            if (a >= 0) fetch_add(&schedule[S_SHCNT + uint(a) * NBATCH + (color - exact_colors)], 1u);
            if (b >= 0) fetch_add(&schedule[S_SHCNT + uint(b) * NBATCH + (color - exact_colors)], 1u);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint body = worker; body < NB; body += PWG) {
            bool shared = false;
            for (uint batch = 0; batch < NBATCH; batch++) {
                shared = shared || load(&schedule[S_SHCNT + body * NBATCH + batch]) > 1u;
            }
            if (shared) {
                store(&schedule[S_SHLIST + atomic_fetch_add_explicit(&shared_count, 1u, memory_order_relaxed)], body);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (worker == 0u) {
            store(&schedule[S_META + 6u], atomic_load_explicit(&shared_count, memory_order_relaxed));
        }
    }

    // Inclusive prefix sum of scan_values over the threadgroup: one SIMD prefix sum per group, then
    // one over the group totals.
    void prefix_sum(uint worker) {
        const uint inclusive = simd_prefix_inclusive_sum(scan_values[worker]);
        if (worker % 32u == 31u) {
            group_sums[worker / 32u] = inclusive;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (worker < 32u) {
            const uint total = worker < PWG / 32u ? group_sums[worker] : 0u;
            group_sums[worker] = simd_prefix_exclusive_sum(total);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan_values[worker] = inclusive + group_sums[worker / 32u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // How many rows of the current row's color a body carries (see "Colors").
    float share_of(int body) const {
        return body == sides.x ? multiplicity.x : (body == sides.y ? multiplicity.y : 1.0f);
    }
    static Twist scaled(Twist twist, float scale) { return Twist{twist.linear * scale, twist.angular * scale}; }

    // The twist a body takes from a wrench at its centre of mass, as the row being built sees it:
    // a shared body responds with its share of the row's color.
    Twist respond(int body, float3 force, float3 torque) const {
        if (body < 0) {
            return Twist{float3(0), float3(0)};
        }
        const Bodies table = bodies();
        if (table.kind(body) == body_free) {
            const float3x3 R = rotation_matrix(poses[P_BODY + uint(body) * 2u + 1u]);
#if HAS_FREE_ARMATURE
            const FreeRotor rotor = free_rotor(table, body);
            if (rotor.active) {
                return scaled(Twist{rotor_inverse_mass(table, body, rotor) * force,
                                    rotor_inverse_inertia(table, body, R, rotor) * torque}, share_of(body));
            }
#endif
            return scaled(
                Twist{force * table.inverse_mass(body), R * (table.inverse_inertia(body) * (transpose(R) * torque))},
                share_of(body));
        }
        return scaled(respond_link(links.block(uint(table.link(body))) + link_response, force, torque), share_of(body));
    }
    Twist respond_unsplit(int body, float3 force, float3 torque) const {
        if (body < 0 || bodies().kind(body) != body_link) {
            return respond(body, force, torque);
        }
        return scaled(respond_link(links.block(uint(bodies().link(body))) + link_response_unsplit, force, torque),
                      share_of(body));
    }

    void contact_response(int a, int b, float3 force_a, float3 torque_a, float3 force_b, float3 torque_b,
                          thread Twist& answer_a, thread Twist& answer_b) const {
        answer_a = respond(a, force_a, torque_a);
        answer_b = respond(b, force_b, torque_b);
    }

    // Keeps what a row's bodies answer to one of its directions, for the bodies whose answer the
    // solve cannot work out itself: articulation links (Common.metal, ResponseBase).
    void store_response(uint row, int a, int b, uint base, Twist of_a, Twist of_b) {
        const uint o = row * RSP + base;
        if (a >= 0 && bodies().kind(a) == body_link) {
            responses[o] = float4(of_a.linear, 0);
            responses[o + 1u] = float4(of_a.angular, 0);
        }
        if (b >= 0 && bodies().kind(b) == body_link) {
            responses[o + 2u] = float4(of_b.linear, 0);
            responses[o + 3u] = float4(of_b.angular, 0);
        }
    }

    // Sets the shares for the row at `row`, whose bodies are a and b. Only rows in batches have
    // any: in an exact color every body carries one row.
    void enter_row(uint row, int a, int b) {
        const uint color = min(load(&schedule[S_PCOL + row]), NCOL - 1u);
        sides = int2(a, b);
        multiplicity = float2(1.0f);
        // Exact colors and the tail have no shares.
        if (color < exact_colors || color == tail_color) {
            return;
        }
        if (a >= 0) {
            multiplicity.x = float(max(rows_in_batch(a, color), 1u));
        }
        if (b >= 0) {
            multiplicity.y = float(max(rows_in_batch(b, color), 1u));
        }
    }

    Twist respond_link(uint matrix, float3 force, float3 torque) const {
        const float x[6] = {force.x, force.y, force.z, torque.x, torque.y, torque.z};
        float o[6] = {};
        for (uint r = 0; r < 6u; r++) {
            float s = 0;
            for (uint c = 0; c < 6u; c++) {
                s += links.art[matrix + r * 6u + c] * x[c];
            }
            o[r] = s;
        }
        return Twist{float3(o[0], o[1], o[2]), float3(o[3], o[4], o[5])};
    }
    // A body's twist at the start of the step.
    Twist start_twist(int body) const {
        if (body < 0) {
            return Twist{float3(0), float3(0)};
        }
        const uint kind = bodies().kind(body);
        if (kind == body_free) {
            return Twist{twists[uint(body) * 2u].xyz, twists[uint(body) * 2u + 1u].xyz};
        }
        if (kind == body_link) {
            const uint o = links.block(uint(bodies().link(body))) + link_velocity;
            return Twist{links.load3(o + 3u), links.load3(o)};
        }
        return Twist{float3(0), float3(0)};
    }

    Twist predicted_twist(int body) const {
        if (body < 0) return Twist{float3(0), float3(0)};
        const Bodies table = bodies();
        const uint kind = table.kind(body);
        if (kind == body_free) {
            const uint b = uint(body);
            float3 v = twists[b * 2u].xyz;
            float3 w = twists[b * 2u + 1u].xyz;
            const uint flags = table.flags(body);
            const bool asleep = SLEEP && links.art[A_SLP + b * 4u + 1u] > 0.5f;
            const float dt_block = params.dt * float(max(params.amort.y, 1u));
            const float3 grav = (!asleep && flags == 0u) ? world_gravity(params, poses, scene_f, body) : float3(0);
            const float3 force = links.load3(A_BF + b * 8u);
            const float3 moment = links.load3(A_BF + b * 8u + 4u);
            if ((flags & 1u) == 0u) {
                const float4 q = poses[P_BODY + b * 2u + 1u];
                const float3x3 R = rotation_matrix(q);
#if HAS_FREE_ARMATURE
                const FreeRotor rotor = free_rotor(table, body);
                if (rotor.active) {
                    const float3x3 L = rotor_inverse_mass(table, body, rotor);
                    const float3x3 A = rotor_inverse_inertia(table, body, R, rotor);
                    const float3 transport = cross(w, v);
                    const float3 F = force + table.mass(body) * (grav - transport);
                    v += dt_block * (L * F + transport);
                    w += dt_block * (A * moment);
                } else
#endif
                {
                    v += grav * dt_block;
                    if (any(force != float3(0)) || any(moment != float3(0))) {
                        v += force * table.inverse_mass(body) * dt_block;
                        w += R * (table.inverse_inertia(body) * (transpose(R) * moment)) * dt_block;
                    }
                }
                if (params.pick_target.w > 0.5f && uint(params.pick_local.w) == b) {
                    const float3 c = poses[P_BODY + b * 2u].xyz;
                    float3x3 inverse_inertia = R * table.inverse_inertia(body) * transpose(R);
                    float3x3 inverse_mass = float3x3(table.inverse_mass(body));
#if HAS_FREE_ARMATURE
                    if (rotor.active) {
                        inverse_mass = rotor_inverse_mass(table, body, rotor);
                        inverse_inertia = rotor_inverse_inertia(table, body, R, rotor);
                    }
#endif
                    const float3 r = rotate(q, params.pick_local.xyz);
                    const float wn = 2.0f * 3.14159265f * 5.0f;
                    float3 dv = (wn * wn * (params.pick_target.xyz - (c + r)) - 2.0f * wn * (v + cross(w, r))) * dt_block;
                    const float limit = 60.0f * dt_block;
                    if (length(dv) > limit) {
                        dv *= limit / length(dv);
                    }
                    const float3x3 S = skew(r);
                    const float3x3 K = inverse_mass - S * inverse_inertia * S;
                    const float3 c0 = cross(K[1], K[2]), c1 = cross(K[2], K[0]), c2 = cross(K[0], K[1]);
                    const float det = dot(K[0], c0);
                    if (abs(det) > 1e-12f) {
                        const float3 j = transpose(float3x3(c0, c1, c2)) * dv / det;
                        v += inverse_mass * j;
                        w += inverse_inertia * cross(r, j);
                    }
                }
            }
            return Twist{v, w};
        }
        if (kind == body_link) {
            const uint o = links.block(uint(table.link(body))) + link_acceleration;
            return Twist{links.load3(o + 3u), links.load3(o)};
        }
        return Twist{float3(0), float3(0)};
    }

    // Steel's rule: a contact rebounds when it closes faster than the restitution threshold and is
    // at the surface, or reaches it this step.
    bool restitution_fires(float restitution, float phi, float normal_speed) const {
        if (REST == 0u || restitution <= 0 || normal_speed >= -params.restitution_speed) {
            return false;
        }
        return phi <= 1e-6f || phi + params.dt * normal_speed <= 1e-6f;
    }

    // A bilateral dense block at offset o of art: `count` unclamped rows of J (already written at
    // art + o + DHDR), their responses Y = H^-1 J^T, effective masses and right-hand sides.
    void store_bilateral(uint o, uint articulation, uint count, float3 rhs) {
        device float* art = links.art;
        const uint4 info = links.articulation(articulation);
        for (uint r = 0; r < count; r++) {
            device float* Jr = art + o + DHDR + r * NDA;
            device float* Yr = art + o + DHDR + 3u * NDA + r * NDA;
            links.solve_generalized_device(articulation, Jr, Yr);
            float diagonal = 0;
            for (uint k = 0; k < info.w; k++) {
                diagonal += Jr[k] * Yr[k];
            }
            art[o + 5u + r] = diagonal > 1e-12f && diagonal + F_CFM > 0 ? 1.0f / (diagonal + F_CFM) : 0.0f;
        }
        art[o] = float(articulation);
        art[o + 1u] = 0;
        art[o + 2u] = 0;
        art[o + 4u] = rhs.x;
        art[o + 22u] = rhs.y;
        art[o + 23u] = rhs.z;
        art[o + 9u] = 0;
        art[o + 10u] = 0;
        art[o + 11u] = 0;
        art[o + 21u] = float(count);
    }

    // Steel's sleeping. Nodes (free bodies and articulations) joined by contacts form islands; an
    // island sleeps once every member has been quiet, supported and undriven for the quiet time.
    // Roots hook to the smaller root and paths compress until no contact joins two islands, so an
    // island's root is its lowest node. Island flags gather on the root: 1 supported, 2 vetoed
    // (moving, driven, picked, or owning a loop or mimic), 4 a member too young to sleep.
    uint island_root(uint node) const {
        uint r = node;
        for (uint k = 0; k < NB + NA; k++) {
            const uint parent = atomic_load_explicit(&schedule[S_UF + r], memory_order_relaxed);
            if (parent == r) {
                break;
            }
            r = parent;
        }
        return r;
    }
    int sleep_contact_node(int b) const {
        if ((bodies().flags(b) & 1u) != 0u) return -1;
        const int node = links.node_of(b);
        if (node >= int(NB) && links.articulation(uint(node) - NB).w == 0u) return -1;
        return node;
    }

    bool moving_kinematic(int b) const {
        if (b < 0 || !bodies().is_fixed(b)) return false;
        const uint i = uint(b) * 2u;
        if (any(twists[i].xyz != 0.0f) || any(twists[i + 1u].xyz != 0.0f)) return true;
        const float4 previous = poses[P_PREV + i + 1u];
        const float3 travel = poses[P_PREV + i].xyz - poses[P_BODY + i].xyz;
        return dot(previous, previous) > 0.5f &&
            (dot(travel, travel) > 1e-12f ||
             abs(dot(previous, poses[P_BODY + i + 1u])) < 0.9999999f);
    }

    void sleep_islands(uint worker) {
        device float* art = links.art;
        const Bodies table = bodies();
        const uint nodes = NB + NA;
        for (uint n = worker; n < nodes; n += PWG) {
            const bool wasAsleep = art[A_SLP + n * 4u + 1u] > 0.5f;
            const uint previous = as_type<uint>(art[A_SLP + n * 4u + 2u]);
            store(&schedule[S_UF + n], wasAsleep ? previous : n);
            store(&schedule[S_UFF + n], wasAsleep ? 0u : sleep_previously_awake);
        }
        if (worker == 0u) {
            store(&schedule[S_META + 5u], 0u);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Closure owners remain awake for the lifetime of the topology. Their
        // contact neighbors inherit the veto when node flags are gathered.
        for (uint i = worker; i < NPIN; i += PWG) {
            const int2 ends = int2(scene_f[SF_PIN + i * 4u].xy);
            for (uint side = 0; side < 2; ++side) {
                const int node = links.node_of(ends[side]);
                if (node >= 0) {
                    atomic_fetch_or_explicit(&schedule[S_UFF + uint(node)], sleep_vetoed, memory_order_relaxed);
                }
            }
        }
        const uint count = min(load(&counters[1]), uint(MAXC));
        for (uint c = worker; c < count; c += PWG) {
            const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
            const int na = sleep_contact_node(ids.a()), nb = sleep_contact_node(ids.b());
            const int supported = sleep_supported_node(na, nb, sleep_is_supported_contact(contacts[c * 5u].w) && within_gap(c, false));
            if (within_gap(c, false)) {
                if (na >= 0 && moving_kinematic(ids.b())) {
                    atomic_fetch_or_explicit(&schedule[S_UFF + uint(na)], sleep_vetoed, memory_order_relaxed);
                }
                if (nb >= 0 && moving_kinematic(ids.a())) {
                    atomic_fetch_or_explicit(&schedule[S_UFF + uint(nb)], sleep_vetoed, memory_order_relaxed);
                }
            }
            if (supported >= 0) {
                atomic_fetch_or_explicit(&schedule[S_UFF + uint(supported)], sleep_supported,
                                         memory_order_relaxed); // rests on static geometry
            }
        }
        while (true) {
            if (worker == 0u) {
                atomic_store_explicit(&islands_changed, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = worker; c < count; c += PWG) {
                const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
                const int na = sleep_contact_node(ids.a()), nb = sleep_contact_node(ids.b());
                if (na < 0 || nb < 0 || !within_gap(c, false)) {
                    continue;
                }
                const uint ra = island_root(uint(na)), rb = island_root(uint(nb));
                if (ra != rb) {
                    atomic_fetch_min_explicit(&schedule[S_UF + max(ra, rb)], min(ra, rb), memory_order_relaxed);
                    atomic_store_explicit(&islands_changed, 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint n = worker; n < nodes; n += PWG) {
                store(&schedule[S_UF + n], island_root(n));
            }
            threadgroup_barrier(mem_flags::mem_device);
            if (publish(worker, atomic_load_explicit(&islands_changed, memory_order_relaxed)) == 0u) {
                break;
            }
        }
        for (uint n = worker; n < nodes; n += PWG) {
            bool moving = false, fixed = false, veto = false;
            if (n < NB) {
                if (table.kind(int(n)) != body_free) {
                    continue;
                }
                if (art[A_SLP + n * 4u + 1u] < 0.5f) {
                    const float3 lin = twists[n * 2u].xyz;
                    const float3 ang = twists[n * 2u + 1u].xyz;
#if SLEEP_MOTION
                    const float invMass = table.inverse_mass(int(n));
                    if (invMass > 0.0f) {
                        const uint po = A_SLP_POSE + n * 8u;
                        const float4 bodyPos = poses[P_BODY + n * 2u];
                        const float4 bodyRot = poses[P_BODY + n * 2u + 1u];
                        const float3 comWorld = bodyPos.xyz + rotate(bodyRot, table.centre_local(int(n)));
                        const float3x3 I = table.inertia(int(n));
                        float dispSq;
                        if (art[po + 3u] > 0.5f) {
                            const float3 refCom = float3(art[po], art[po + 1u], art[po + 2u]);
                            const float4 refRot = float4(art[po + 4u], art[po + 5u], art[po + 6u], art[po + 7u]);
                            dispSq = sleep_material_displacement_sq(refCom, refRot, comWorld, bodyRot, I, invMass);
                        } else {
                            dispSq = sleep_first_order_displacement_sq(lin, rotate_inverse(bodyRot, ang), params.dt, I, invMass);
                        }
                        moving = !isfinite(dot(lin, lin)) || !isfinite(dot(ang, ang))
                                 || !sleep_displacement_quiet(dispSq, F_SLEEP_MOTION_SQ);
                    } else {
                        moving = !sleep_motion_quiet(lin, ang, F_SLEEP_LIN, F_SLEEP_ANG);
                    }
#else
                    moving = !sleep_motion_quiet(lin, ang, F_SLEEP_LIN, F_SLEEP_ANG);
#endif
                }
                veto = (table.flags(int(n)) & 1u) != 0u
                       || (params.pick_target.w > 0.5f && uint(params.pick_local.w) == n)
                       || any(links.load3(A_BF + n * 8u) != 0.0f)
                       || any(links.load3(A_BF + n * 8u + 4u) != 0.0f);
            } else {
                const uint4 info = links.articulation(n - NB);
                const uint rootType = links.link_type(info.x);
                fixed = REQUIRE_SLEEP_SUPPORT ? rootType == JT_FIXED : (rootType != JT_FREE && rootType != JT_DISTANCE);
                veto = info.w == 0u;
                for (uint k = 0; k < info.y; k++) {
                    const uint link = info.x + k;
                    const Spatial v = links.load_spatial(links.block(link) + link_velocity);
                    const uint b = uint(links.link_body(link));
                    if (art[A_SLP + n * 4u + 1u] < 0.5f) {
#if SLEEP_MOTION
                        const float invMass = table.inverse_mass(int(b));
                        if (invMass > 0.0f) {
                            const uint po = A_SLP_POSE + b * 8u;
                            const float4 bodyPos = poses[P_BODY + b * 2u];
                            const float4 bodyRot = poses[P_BODY + b * 2u + 1u];
                            const float3 comWorld = bodyPos.xyz + rotate(bodyRot, table.centre_local(int(b)));
                            const float3x3 I = table.inertia(int(b));
                            float dispSq;
                            if (art[po + 3u] > 0.5f) {
                                const float3 refCom = float3(art[po], art[po + 1u], art[po + 2u]);
                                const float4 refRot = float4(art[po + 4u], art[po + 5u], art[po + 6u], art[po + 7u]);
                                dispSq = sleep_material_displacement_sq(refCom, refRot, comWorld, bodyRot, I, invMass);
                            } else {
                                dispSq = sleep_first_order_displacement_sq(
                                    v.linear, rotate_inverse(bodyRot, v.angular), params.dt, I, invMass);
                            }
                            if (!isfinite(dot(v.linear, v.linear)) || !isfinite(dot(v.angular, v.angular))
                                || !sleep_displacement_quiet(dispSq, F_SLEEP_MOTION_SQ)) {
                                moving = true;
                            }
                        } else if (!sleep_motion_quiet(v.linear, v.angular, F_SLEEP_LIN, F_SLEEP_ANG)) {
                            moving = true;
                        }
#else
                        if (!sleep_motion_quiet(v.linear, v.angular, F_SLEEP_LIN, F_SLEEP_ANG)) {
                            moving = true;
                        }
#endif
                    }
                    if ((table.flags(int(b)) & 1u) != 0u
                        || (params.pick_target.w > 0.5f && uint(params.pick_local.w) == b)
                        || any(links.load3(A_BF + b * 8u) != 0.0f)
                        || any(links.load3(A_BF + b * 8u + 4u) != 0.0f)) {
                        veto = true;
                    }
                }
                for (uint d = info.z; d < info.z + info.w; d++) {
                    const float4 drive = links.dof_drive(d);
                    const bool isCableDof = links.link_type(uint(scene_f[SF_DOF + d * 5u + 1u].w)) == JT_CABLE;
                    if ((!isCableDof && (drive.y > 0 || drive.z > 0 || links.dof_spring(d).x != 0)) || art[A_JF + d] != 0) {
                        veto = true;
                    }
                }
                if (links.has_constraint(n - NB)) {
                    veto = true;
                }
            }
            const bool worldChanged = art[A_SLP + n * 4u + 3u] != 0.0f;
            art[A_SLP + n * 4u + 3u] = 0.0f;
            const int gravityBody = n < NB ? int(n) : links.link_body(links.articulation(n - NB).x);
            const uint flags = sleep_node_flags(fixed, sleep_needs_support(world_gravity(params, poses, scene_f, gravityBody), REQUIRE_SLEEP_SUPPORT), moving || veto || worldChanged)
                               | (load(&schedule[S_UFF + n]) & (sleep_supported | sleep_vetoed | sleep_previously_awake));
            atomic_fetch_or_explicit(&schedule[S_UFF + load(&schedule[S_UF + n])], flags, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Ages reset in vetoed or unsupported islands and otherwise grow to the quiet time.
        for (uint n = worker; n < nodes; n += PWG) {
            if (n < NB && table.kind(int(n)) != body_free) {
                continue;
            }
            const uint root = load(&schedule[S_UF + n]);
            const uint flags = load(&schedule[S_UFF + root]);
            const float oldAge = sleep_initial_age(art[A_SLP + n * 4u], art[A_SLP + n * 4u + 1u] > 0.5f, flags);
            const float age = sleep_advance_age(oldAge, params.dt * float(max(params.amort.y, 1u)), F_SLEEP_TIME, flags);
            art[A_SLP + n * 4u] = age;
#if SLEEP_MOTION
            if (n < NB) {
                const uint po = A_SLP_POSE + n * 8u;
                if (age == 0.0f || art[po + 3u] < 0.5f) {
                    const float4 bodyPos = poses[P_BODY + n * 2u];
                    const float4 bodyRot = poses[P_BODY + n * 2u + 1u];
                    const float3 comWorld = bodyPos.xyz + rotate(bodyRot, table.centre_local(int(n)));
                    art[po] = comWorld.x;
                    art[po + 1u] = comWorld.y;
                    art[po + 2u] = comWorld.z;
                    art[po + 3u] = 1.0f;
                    art[po + 4u] = bodyRot.x;
                    art[po + 5u] = bodyRot.y;
                    art[po + 6u] = bodyRot.z;
                    art[po + 7u] = bodyRot.w;
                }
            } else {
                const uint4 info = links.articulation(n - NB);
                for (uint k = 0; k < info.y; k++) {
                    const uint b = uint(links.link_body(info.x + k));
                    const uint po = A_SLP_POSE + b * 8u;
                    if (age == 0.0f || art[po + 3u] < 0.5f) {
                        const float4 bodyPos = poses[P_BODY + b * 2u];
                        const float4 bodyRot = poses[P_BODY + b * 2u + 1u];
                        const float3 comWorld = bodyPos.xyz + rotate(bodyRot, table.centre_local(int(b)));
                        art[po] = comWorld.x;
                        art[po + 1u] = comWorld.y;
                        art[po + 2u] = comWorld.z;
                        art[po + 3u] = 1.0f;
                        art[po + 4u] = bodyRot.x;
                        art[po + 5u] = bodyRot.y;
                        art[po + 6u] = bodyRot.z;
                        art[po + 7u] = bodyRot.w;
                    }
                }
            }
#endif
            if (age < F_SLEEP_TIME) {
                atomic_fetch_or_explicit(&schedule[S_UFF + root], sleep_pending, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint n = worker; n < nodes; n += PWG) {
            if (n < NB && table.kind(int(n)) != body_free) {
                continue;
            }
            const uint root = load(&schedule[S_UF + n]);
            art[A_SLP + n * 4u + 2u] = as_type<float>(root);
            const bool asleep = sleep_is_ready(load(&schedule[S_UFF + root]));
            // A body that falls asleep or wakes changes which pairs have rows (run).
            if ((art[A_SLP + n * 4u + 1u] > 0.5f) != asleep) {
                atomic_store_explicit(&islands_changed, 1u, memory_order_relaxed);
            }
            art[A_SLP + n * 4u + 1u] = asleep ? 1.0f : 0.0f;
            if (asleep) {
                fetch_add(&schedule[S_META + 5u], 1u);
            }
        }
    }

    // Body-pair contact reduction (Newton's ContactReductionConfig with body pairs, no hysteresis).
    // Contacts of a body pair are grouped by the shapes' reduction groups, the direction bin of the
    // normal and a cell of the position in that bin's plane; each group keeps its extremes.
    ReductionKey reduction_key(uint contact) const { return colored_reduction_key(contacts, scene_f, poses, contact); }

    // Schedule tables (in `schedule`): per unit its first row (S_USTART), size (S_USIZE) and body
    // pair key (S_UKEY); S_OSTART and S_KEPT map a unit's rows back to their contacts.
    uint unit_start(uint unit) const { return load(&schedule[S_USTART + unit]); }
    uint unit_size(uint unit) const { return load(&schedule[S_USIZE + unit]); }
    uint unit_pair(uint unit) const { return load(&schedule[S_UKEY + unit]); }

    // The unit whose rows include position p: the last unit starting at or before p.
    uint unit_containing(uint p, uint units) const {
        uint lo = 0u, hi = units;
        for (uint it = 0; it < 32u && hi - lo > 1u; it++) {
            const uint mid = (lo + hi) / 2u;
            if (unit_start(mid) <= p) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }
    // The unshared friction coefficients of a contact's two shapes, in body-pair order.
    float2 shape_friction(uint contact) const { return contacts[MAXC * 5u + contact].xy; }
    uint contact_pair(uint contact) const {
        const auto ids = ManifoldContactIDs::from_storage(contacts[contact * 5u + 2u]);
        return ids.words.x;
    }
    bool pair_asleep(int a, int b) const {
        if (bodies().is_inactive(a) || bodies().is_inactive(b)) {
            return true;
        }
        if (SLEEP == 0u) {
            return false;
        }
        const int na = sleep_contact_node(a), nb = sleep_contact_node(b);
        return (na < 0 || links.node_solve_asleep(na)) && (nb < 0 || links.node_solve_asleep(nb));
    }

    // One spin row per load group. TO+5 holds row indices (next group, next member,
    // last member, first active group); the exclusive end index terminates each list.
    // Build after the tangent rows so a torsion patch spends exactly its anchors' load.
    void build_torsion(uint unit) {
        const uint first = unit_start(unit);
        const uint end = first + min(unit_size(unit), MAXC - min(first, uint(MAXC)));
        if (first == end) return;
        const uint pair = unit_pair(unit);
        const int a = int(pair & 0xffffu) - 1, b = int(pair >> 16) - 1;
        if (load(&schedule[S_META + 6u]) != 0u && load(&schedule[S_UTC + unit]) > exact_colors) {
            const uint last = load(&schedule[S_UTP + unit]);
            if (last < MAXC) enter_row(last, a, b);
        }
        const Bodies table = bodies();
        const bool articulated = (a >= 0 && table.kind(a) >= 2u) || (b >= 0 && table.kind(b) >= 2u);
        uint head = end, tail = end;
        for (uint i = first; i < end; ++i) {
            const uint o = i * ROWS;
            rows[o + TO + 5u] = float4(end, end, i, end);
            // Normal and sliding can warm-start. Recompute spin from their current load budget.
            rows[o + TO + 2u].w = 0;
            if (!articulated || rows[o + 1u].w == inert_bias) continue;
            const bool touching = rows[o + 6u].w <= 1.0e-5f;
            const bool pooled = PATCH && rows[o + PO].w != 1;
            if (!pooled && (!touching || rows[o + TO + 3u].w <= 0 || rows[o + 2u].w <= 0)) continue;
            uint group = end;
            if (pooled) {
                const uint owner = patch_owner(rows[o + PO + 3u]);
                for (uint g = head; g < end; g = uint(rows[g * ROWS + TO + 5u].x)) {
                    if (patch_owner(rows[g * ROWS + PO + 3u]) == owner) {
                        group = g;
                        break;
                    }
                }
            }
            if (!PATCH) {
                const uint c = contact_of_row(i, unit);
                const uint2 shapes = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]).words.yz;
                const float3 n = rows[o].xyz, p = rows[o + TO + 4u].xyz;
                for (uint g = head; g < end; g = uint(rows[g * ROWS + TO + 5u].x)) {
                    const uint other = contact_of_row(g, unit);
                    if (any(shapes != ManifoldContactIDs::from_storage(contacts[other * 5u + 2u]).words.yz)) continue;
                    bool coplanar = true;
                    for (uint m = g; m < end; m = uint(rows[m * ROWS + TO + 5u].y)) {
                        const uint member = m * ROWS;
                        if (dot(n, rows[member].xyz) < 0.999f || abs(dot(n, p - rows[member + TO + 4u].xyz)) > 1.0e-5f) {
                            coplanar = false;
                            break;
                        }
                    }
                    if (coplanar) { group = g; break; }
                }
            }
            if (group == end) {
                if (tail == end) head = i;
                else rows[tail * ROWS + TO + 5u].x = float(i);
                tail = i;
            } else {
                const uint last = uint(rows[group * ROWS + TO + 5u].z);
                rows[last * ROWS + TO + 5u].y = float(i);
                rows[group * ROWS + TO + 5u].z = float(i);
            }
        }
        uint active = end, lastActive = end;
        for (uint g = head; g < end;) {
            const uint L = g * ROWS;
            const uint next = uint(rows[L + TO + 5u].x);
            float radius = 0, mu = 0;
            uint lead = end;
            for (uint m = g; m < end; m = uint(rows[m * ROWS + TO + 5u].y)) {
                const uint o = m * ROWS;
                radius = max(radius, rows[o + TO + 3u].w);
                if (lead == end && rows[o + 6u].w <= 1.0e-5f) lead = m;
                if ((!PATCH || rows[o + PO].w != 0) && rows[o + 2u].w > 0) {
                    mu = contacts[contact_of_row(m, unit) * 5u + 1u].w;
                }
            }
            if (radius > 0 && mu > 0 && lead < end) {
                const float3 normal = rows[lead * ROWS].xyz;
                Twist Ma, Mb;
                contact_response(a, b, float3(0), -normal, float3(0), normal, Ma, Mb);
                const float k = dot(-normal, Ma.angular) + dot(normal, Mb.angular);
                if (k > 1e-12f) {
                    rows[L + TO] = float4(Ma.linear, mu);
                    rows[L + TO + 1u] = float4(Ma.angular, 1.0f / (k + F_CFM));
                    rows[L + TO + 2u] = float4(Mb.linear, 0);
                    rows[L + TO + 3u] = float4(Mb.angular, radius);
                    rows[L + TO + 4u] = float4(normal, 0);
                    if (lastActive == end) active = g;
                    else rows[lastActive * ROWS + TO + 5u].x = float(g);
                    lastActive = g;
                    rows[L + TO + 5u].x = float(end);
                }
            }
            g = next;
        }
        rows[first * ROWS + TO + 5u].w = float(active);
        sides = int2(-2);
        multiplicity = float2(1.0f);
    }

    // Each body pair exclusively owns its contiguous values for the duration of
    // prepare. Only the open-addressed directory and the point-warmstart table
    // need atomics. Ordinary reads let the shader coalesce history vectors.
    device uint* history_values() const { return reinterpret_cast<device uint*>(warm); }
    uint history_word(uint i) const { return history_values()[i]; }
    void set_history(uint i, uint v) { history_values()[i] = v; }
    float3 history_vector(uint i) const { return float3(*reinterpret_cast<device packed_float3*>(history_values()+i)); }
    struct PreviousAnchor {
        float3 center, separation, error, normal, support;
        uint2 shapes;
    };

    float3 anchor_world(int body, float3 local) const {
        if (body < 0) return local;
        return poses[P_BODY + 2u * uint(body)].xyz + rotate(poses[P_BODY + 2u * uint(body) + 1u], local);
    }

    uint2 previous_patch(uint pair) const {
        uint h = hash(pair) % AH;
        for (uint probe = 0; probe < AH; ++probe, h = (h + 1u) % AH) {
            const uint entry = warm_word(AK + params.parity * AH + h);
            if (!entry) break;
            const uint vo = patch_record(params.parity, entry - 1u);
            if (history_word(vo) == pair) return uint2(entry - 1u, history_word(vo + 25u));
        }
        return uint2(0);
    }

    void publish_patch(uint pair, uint first) {
        const uint gen = 1u - params.parity;
        uint h = hash(pair) % AH;
        for (uint probe = 0; probe < AH;) {
            uint empty = 0;
            if (atomic_compare_exchange_weak_explicit(warm + AK + gen * AH + h,
                    &empty, first + 1u, memory_order_relaxed, memory_order_relaxed)) {
                const uint idx = fetch_add(&schedule[S_AH_COUNT + gen], 1u);
                if (idx < uint(MAXU)) {
                    store(&schedule[S_AH_SLOTS + gen * uint(MAXU) + idx], h);
                }
                return;
            }
            if (empty != 0u) { ++probe; h = (h + 1u) % AH; }
        }
    }

    float patch_shape_radius(uint shape) const {
        return scene_f[SF_PATCH_RADIUS + shape / 4u][shape % 4u];
    }

    bool patch_shapes_adjacent(uint sa, uint sb, int body) const {
        if (sa == sb) return true;
        if (body < 0) return false; // Newton's pair key distinguishes each world shape.
        const float r = patch_shape_radius(sa) + patch_shape_radius(sb);
        const float3 delta = scene_f[SF_SHAPE + sa * 7u + 1u].xyz - scene_f[SF_SHAPE + sb * 7u + 1u].xyz;
        return friction_anchor::adjacent(delta, r);
    }

    uint2 patch_shapes(uint c) const {
        const auto ids = ManifoldContactIDs::from_storage(contacts[5u * c + 2u]);
        const uint2 shapes = ids.words.yz;
        // Detector feature IDs retain query order while its normal, body pair and raw
        // friction pair follow body order. Attach history geometry to that same body.
        return int(scene_f[SF_SHAPE + 7u * shapes.x].x) == ids.a() ? shapes : shapes.yx;
    }
    bool patch_adjacent(uint2 s, uint2 t, int a, int b) const {
        return patch_shapes_adjacent(s.x, t.x, a) && patch_shapes_adjacent(s.y, t.y, b);
    }

    // The two material anchors start at the same world location. Store one local
    // anchor and reconstruct the second from the previous poses; their two real
    // support witnesses are independent and stored in their own body frames.
    PreviousAnchor read_anchor(uint h, int a, int b, float4 qa) const {
        const uint vo = patch_record(params.parity, h);
        const float3 local = history_vector(vo + 2u);
        const float3 pa = anchor_world(a, local);
        float3 previous = local;
        if (a >= 0) previous = poses[P_PREV + 2u * uint(a)].xyz
            + rotate(poses[P_PREV + 2u * uint(a) + 1u], local);
        float3 pb = previous;
        if (b >= 0) {
            const float3 lb = rotate_inverse(poses[P_PREV + 2u * uint(b) + 1u],
                                             previous - poses[P_PREV + 2u * uint(b)].xyz);
            pb = anchor_world(b, lb);
        }
        return {0.5f * (pa + pb), pb - pa, rotate(qa, history_vector(vo + 5u)), rotate(qa, history_vector(vo + 11u)),
                anchor_world(b, history_vector(vo + 17u)) - anchor_world(a, history_vector(vo + 14u)),
                uint2(history_word(vo + 20u), history_word(vo + 21u))};
    }

    // Reduction has released S_SLOT's 26 words per witness before build_rows runs.
    // Use its first 15 words to transform each old sticking spring once in parallel
    // across the current pair's witness lanes. Both frame generations stay immutable
    // here. Rows losing their family reservation can still match this geometry.
    struct PreviousGeometry { packed_float3 center, separation, error, normal, support; };
    device PreviousGeometry* previous_geometry(uint index) const {
        return reinterpret_cast<device PreviousGeometry*>(schedule + S_SLOT + index * 26u);
    }
    void cache_previous(uint row, uint unit) {
        const uint count = unit_size(unit);
        if (count < 8u) return;
        const uint pair = unit_pair(unit);
        const uint begin = unit_start(unit);
        const int a = int(pair & 0xffffu) - 1;
        const int b = int(pair >> 16) - 1;
        if (pair_asleep(a, b)) return;
        const uint2 range = previous_patch(pair);
        const float4 qa = a >= 0 ? poses[P_BODY + uint(a) * 2u + 1u] : float4(0, 0, 0, 1);
        for (uint i = range.x + row - begin; i < range.y; i += count) {
            if (!(history_word(patch_record(params.parity, i) + 1u) & patch_valid)) continue;
            const auto value = read_anchor(i, a, b, qa);
            *previous_geometry(i) = {
                packed_float3(value.center),
                packed_float3(value.separation),
                packed_float3(value.error),
                packed_float3(value.normal),
                packed_float3(value.support),
            };
        }
    }

    PreviousAnchor previous_anchor(uint i, int a, int b, float4 qa, bool cached) const {
        if (!cached) return read_anchor(i, a, b, qa);
        const auto v = *previous_geometry(i);
        return {
            float3(v.center),
            float3(v.separation),
            float3(v.error),
            float3(v.normal),
            float3(v.support),
            read_patch_shapes(params.parity, i),
        };
    }

    // The narrow phase's directional reduction has finished using S_SLOT. For
    // compact compounds (up to 64 witnesses) each witness lane now checks its
    // seed's geometric gates and bounding-sphere adjacencies into 64-bit masks
    // in words 22..25 of S_SLOT (disjoint from PreviousGeometry in words 0..14).
    // The pair lane can then flood the exact connected component with integer
    // masks, retaining ordered region ownership.
    bool parallel_compound(uint count) const { return count > 6u && count <= 64u; }
    uint graph_word(uint row) const { return S_SLOT + row * 26u + 22u; }
    ulong load_graph_mask(uint word) const {
        return ulong(load(schedule + word)) | (ulong(load(schedule + word + 1u)) << 32u);
    }
    void cache_connections(uint row, uint unit) {
        const uint count = unit_size(unit);
        if (!parallel_compound(count)) return;
        const uint seed = contact_of_row(row, unit);
        const auto ids = ManifoldContactIDs::from_storage(contacts[seed * 5u + 2u]);
        const Bodies table = bodies();
        const int a = ids.a();
        const int b = ids.b();
        if (pair_asleep(a, b)) return;
        const bool angular = ANG && (a < 0 || table.kind(a) < 2u) && (b < 0 || table.kind(b) < 2u);
        const float r = max(min(table.patch_radius(a), table.patch_radius(b)), friction_anchor::minimum_radius);
        const float2 mu = shape_friction(seed);
        const float2 am = angular ? contacts[seed * 5u + 3u].yz : float2(0);
        const bool seed_torsion = TORS == 1u && contacts[seed * 5u + 3u].w > 0.0f;
        const float3 normal = contacts[seed * 5u + 1u].xyz;
        const float3 point = contacts[seed * 5u].xyz;
        const uint2 seed_shapes = patch_shapes(seed);
        const uint kept = S_KEPT + load(schedule + S_OSTART + unit);
        ulong compatible = 0ull;
        ulong adjacent = 0ull;
        for (uint k = 0; k < count; ++k) {
            const uint c = load(schedule + kept + k);
            if (contacts[c * 5u].w > contacts[MAXC * 5u + c].z) continue;
            const ulong bit = 1ull << k;
            const float2 c_angular = angular ? contacts[c * 5u + 3u].yz : float2(0);
            const bool c_torsion = TORS == 1u && contacts[c * 5u + 3u].w > 0.0f;
            if (friction_anchor::region(contacts[c * 5u + 1u].xyz, normal, contacts[c * 5u].xyz - point,
                                        shape_friction(c), mu, c_angular, am, r, c_torsion, seed_torsion)) {
                compatible |= bit;
            }
            if (patch_adjacent(seed_shapes, patch_shapes(c), a, b)) {
                adjacent |= bit;
            }
        }
        const uint w = graph_word(row);
        store(schedule + w, uint(compatible));
        store(schedule + w + 1u, uint(compatible >> 32u));
        store(schedule + w + 2u, uint(adjacent));
        store(schedule + w + 3u, uint(adjacent >> 32u));
    }

    struct PatchContacts {
        thread Prepare& p;
        uint kept;
        int a, b;
        float gap_limit;
        bool free_angular;
        uint contact(uint i) const { return load(p.schedule + kept + i); }
        uint2 shapes(uint i) const { return p.patch_shapes(contact(i)); }
        float2 mu(uint i) const { return p.shape_friction(contact(i)); }
        float2 angular(uint i) const { return free_angular ? p.contacts[5u * contact(i) + 3u].yz : float2(0); }
        bool has_torsion(uint i) const { return TORS == 1u && p.contacts[5u * contact(i) + 3u].w > 0.0f; }
        float3 normal(uint i) const { return p.rows[i * ROWS].xyz; }
        float3 center(uint i) const { return p.rows[i * ROWS + PO + 2u].xyz; }
        float gap(uint i) const { return p.rows[i * ROWS + PO + 2u].w; }
        bool eligible(uint i) const { return gap(i) <= gap_limit; }
        bool adjacent(uint2 s, uint2 t) const { return p.patch_adjacent(s, t, a, b); }
        uint owner(uint i) const { return as_type<uint>(p.rows[i * ROWS + PO + 3u].x); }
        bool available(uint i) const { return owner(i) == MAXC; }
        void claim(uint i, uint seed) { p.rows[i * ROWS + PO + 3u].x = as_type<float>(seed); }
        uint next(uint i) const { return as_type<uint>(p.rows[i * ROWS + PO + 3u].y); }
        void link(uint i, uint next) { p.rows[i * ROWS + PO + 3u].y = as_type<float>(next); }
    };

    // Persistent friction patches. A unit's coplanar contacts with agreeing normals and materials
    // form a region; the region's friction acts at one or two anchors that share its load, and each
    // anchor carries its tangential displacement and impulse from the matching anchor of the
    // previous step.
    void build_patch(uint unit) {
        const uint first_row = unit_start(unit);
        const uint n = min(unit_size(unit), MAXC - min(first_row, uint(MAXC)));
        if (n == 0u) {
            return;
        }
        const uint end = first_row + n;
        const uint pair = unit_pair(unit);
        const int a = int(pair & 0xffffu) - 1, b = int(pair >> 16) - 1;
        float3 ca = float3(0), cb = float3(0);
        float4 qa = float4(0, 0, 0, 1);
        if (a >= 0) {
            ca = poses[P_BODY + uint(a) * 2u].xyz;
            qa = poses[P_BODY + uint(a) * 2u + 1u];
        }
        if (b >= 0) {
            cb = poses[P_BODY + uint(b) * 2u].xyz;
        }
        const Bodies table = bodies();
        const float r = max(min(table.patch_radius(a), table.patch_radius(b)), friction_anchor::minimum_radius);
        const uint kept = S_KEPT + load(&schedule[S_OSTART + unit]) - first_row;
        const uint2 previous = previous_patch(pair);
        const uint next = 1u - params.parity;
        const bool sleeping = pair_asleep(a, b);
        bool repeat = sleeping;
        uint old = previous.x;
        float nearest = INFINITY;
        uint2 first_shapes = patch_shapes(load(schedule + kept + first_row));
        bool shared_static = false;
        for (uint i = first_row; i < end; ++i) {
            const uint c = load(schedule + kept + i);
            const uint rec = patch_record(next, i);
            const uint2 shapes = patch_shapes(c);
            const bool present = contacts[5u * c].w <= contacts[MAXC * 5u + c].z;
            set_history(rec, pair);
            set_history(rec + 1u, present ? patch_present : 0u);
            set_history(rec + 20u, shapes.x);
            set_history(rec + 21u, shapes.y);
            set_history(rec + 24u, MAXC); // region owner, or unassigned
            rows[i * ROWS + PO + 3u] = as_type<float4>(uint4(present ? uint(MAXC) : ~0u, end, MAXC, pair));
            if (!present) continue;
            nearest = min(nearest, contacts[5u * c].w);
            shared_static |= (a < 0 && shapes.x != first_shapes.x) || (b < 0 && shapes.y != first_shapes.y);
            if (repeat) {
                while (old < previous.y && !(history_word(patch_record(params.parity, old) + 1u) & patch_present)) {
                    ++old;
                }
                repeat = old < previous.y && all(read_patch_shapes(params.parity, old) == shapes);
                if (repeat) {
                    // Remember the new row for this old contact, so even an owner that is not an
                    // anchor is remapped when another body pair changes the sorted offset.
                    const uint flags = patch_record(params.parity, old) + 1u;
                    set_history(flags, (history_word(flags) & patch_flags) | (i << patch_row_shift));
                    ++old;
                }
            }
        }
        while (repeat && old < previous.y && !(history_word(patch_record(params.parity, old) + 1u) & patch_present)) {
            ++old;
        }
        repeat = repeat && old == previous.y;
        set_history(patch_record(next, first_row) + 25u, end);
        publish_patch(pair, first_row);
        if (repeat) {
            // Repeated frozen pairs have no rows; copy the previously established spring unchanged.
            old = previous.x;
            for (uint i = first_row; i < end; ++i) {
                const uint rec = patch_record(next, i);
                if (!(history_word(rec + 1u) & patch_present)) continue;
                while (!(history_word(patch_record(params.parity, old) + 1u) & patch_present)) ++old;
                const uint prior = patch_record(params.parity, old++);
                const uint owner = history_word(prior + 24u);
                if (owner < MAXC) {
                    set_history(rec + 24u, history_word(patch_record(params.parity, owner) + 1u) >> patch_row_shift);
                }
                if (!(history_word(prior + 1u) & patch_valid)) continue;
                for (uint w = 2; w < 24u; ++w) {
                    set_history(rec + w, history_word(prior + w));
                }
                set_history(rec + 1u, patch_present | patch_valid);
            }
            return;
        }
        // Index the valid former anchors once, in contact order. Most old rows only
        // supplied normals. The temporary high bits of their flags contain the next
        // candidate, so each new anchor scans only previous springs in its body pair.
        uint first_previous = previous.y;
        for (uint j = previous.y; j > previous.x;) {
            const uint f = patch_record(params.parity, --j) + 1u;
            const uint flags = history_word(f);
            if (!(flags & patch_valid)) continue;
            set_history(f, (flags & (patch_present | patch_valid)) | (first_previous << patch_row_shift));
            first_previous = j;
        }
        uint groups = 0;
        ulong claimed = 0ull;
        for (uint seed = first_row; seed < end; ++seed) {
            if (as_type<uint>(rows[seed * ROWS + PO + 3u].x) != MAXC) continue;
            ++groups;
            const uint cseed = load(schedule + kept + seed);
            const uint2 seed_shapes = patch_shapes(cseed);
            const float2 mu_seed = shape_friction(cseed);
            const bool free_angular = ANG && (a < 0 || table.kind(a) < 2u) && (b < 0 || table.kind(b) < 2u);
            float pair_gap = nearest;
            if (shared_static) {
                pair_gap = INFINITY;
                for (uint i = first_row; i < end; ++i) {
                    const uint c = load(schedule + kept + i);
                    const uint2 shapes = patch_shapes(c);
                    if ((a >= 0 || seed_shapes.x == shapes.x) && (b >= 0 || seed_shapes.y == shapes.y)
                        && (history_word(patch_record(next, i) + 1u) & patch_present)) {
                        pair_gap = min(pair_gap, contacts[5u * c].w);
                    }
                }
            }
            const float anchor_gap = max(pair_gap, 0.0f) + friction_anchor::touch_tolerance * r;
            PatchContacts data{*this, kept, a, b, anchor_gap, free_angular};
            uint members;
            if (parallel_compound(n)) {
                const ulong bit = 1ull << (seed - first_row);
                ulong mask = bit;
                ulong wave = bit;
                const ulong allowed = load_graph_mask(graph_word(seed)) & ~claimed;
                while (wave) {
                    const uint q = first_row + uint(ctz(wave));
                    wave &= wave - 1ull;
                    const ulong connected = load_graph_mask(graph_word(q) + 2u) & allowed & ~mask;
                    wave |= connected;
                    mask |= connected;
                }
                claimed |= mask;
                uint tail = seed;
                data.claim(seed, seed);
                for (ulong rest = mask & ~bit; rest; rest &= rest - 1ull) {
                    const uint m = first_row + uint(ctz(rest));
                    data.claim(m, seed);
                    data.link(tail, m);
                    tail = m;
                }
                data.link(tail, end);
                members = n <= 32u ? uint(mask >> (seed - first_row)) : 0u;
            } else {
                members = friction_anchor::flood(data, seed, end, r);
            }
            const auto footprint = friction_anchor::footprint(data, seed, end, r, members);
            for (uint i = seed; i < end; i = data.next(i)) {
                const uint o = i * ROWS;
                set_history(patch_record(next, i) + 24u, seed);
                rows[o + PO].w = 0;
                if (!data.eligible(i)) {
                    rows[o + 2u].w = 0;
                    rows[o + 6u].yz = 0;
                }
            }
            build_region(footprint, seed, end, kept, pair, a, b, ca, cb, qa, r, mu_seed,
                         uint2(first_previous, previous.y), n >= 8u);
        }
        if (groups > 1u) {
            for (uint i = first_row; i < end; ++i) {
                rows[i * ROWS + PO + 3u].x = as_type<float>(as_type<uint>(rows[i * ROWS + PO + 3u].x) | patch_multi);
                rows[i * ROWS + PO + 1u].w = as_type<float>(as_type<uint>(rows[i * ROWS + PO + 1u].w) | patch_multi);
            }
        }
    }

    uint2 read_patch_shapes(uint generation, uint row) const {
        const uint r = patch_record(generation, row);
        return uint2(history_word(r + 20u), history_word(r + 21u));
    }

    void build_region(friction_anchor::Footprint footprint, uint seed, uint end, uint kept, uint pair,
                      int a, int b, float3 ca, float3 cb, float4 qa, float r, float2 mu_seed, uint2 previous, bool cached) {
        const uint first = footprint.first;
        const uint second = footprint.second;
        const uint anchors = footprint.count;
        const bool carry_only = footprint.carry_only;
        const float3 loc0 = footprint.location0;
        const float3 loc1 = footprint.location1;
        // Members keep no friction of their own; anchors keep their contact-matched warm start.
        float region_load = 0;
        for (uint i = seed; i < end; i = as_type<uint>(rows[i * ROWS + PO + 3u].y)) {
            if (rows[i * ROWS + PO].w != 0) {
                continue;
            }
            region_load += rows[i * ROWS + 6u].x + row_adhesive_pull(rows, i * ROWS);
            if (i != first && !(anchors == 2u && i == second)) {
                rows[i * ROWS + 6u] = float4(rows[i * ROWS + 6u].x, 0, 0, rows[i * ROWS + 6u].w);
            }
        }
        for (uint k = 0; k < anchors; k++) {
            const uint i = k == 1u ? second : first;
            const uint o = i * ROWS;
            const float3 location = k == 1u ? loc1 : loc0;
            const float3 nn = rows[o].xyz, t1 = rows[o + 1u].xyz, t2 = rows[o + 2u].xyz;
            const float3 fra = location - ca, frb = location - cb;
            if (load(&schedule[S_META + 6u]) != 0u) {
                enter_row(i, a, b);
            }
            // Tangent rows at the anchor.
            Twist Ma[2], Mb[2];
            const float3 directions[2] = {t1, t2};
            for (uint q = 0; q < 2u; q++) {
                const float3 d = directions[q];
                contact_response(a, b, -d, -cross(fra, d), d, cross(frb, d), Ma[q], Mb[q]);
                store_response(i, a, b, response_tangent1 + q * 4u, Ma[q], Mb[q]);
            }
            float K[4] = {};
            for (uint x = 0; x < 2u; x++) {
                for (uint y = 0; y < 2u; y++) {
                    const float3 d = directions[x];
                    K[x * 2u + y] = dot(-d, Ma[y].linear) + dot(-cross(fra, d), Ma[y].angular) + dot(d, Mb[y].linear)
                                    + dot(cross(frb, d), Mb[y].angular);
                }
            }
            const float scale = max(K[0] + K[3], 1e-30f);
            const float k00 = K[0] + 1e-6f * scale, k01 = 0.5f * (K[1] + K[2]), k11 = K[3] + 1e-6f * scale;
            const float det = k00 * k11 - k01 * k01;
            rows[o + 5u] = float4(k11 / det, -k01 / det, k00 / det, rows[o + 5u].w);
            rows[o + 2u] = float4(t2, rows[o + 2u].w / float(anchors));
            // Displacement carried from the matching anchor of the previous step.
            float3 displacement = float3(0), impulse = float3(0);
            bool carried = false;
            const uint c = load(&schedule[kept + i]);
            const uint2 shapes = patch_shapes(c);
            const uint sa = shapes.x, sb = shapes.y;
            const float current_gap = rows[o + 6u].w;
            const float support_limit = max(0.0f, min(params.contact_gap,
                scene_f[SF_SHAPE + sa * 7u].w + scene_f[SF_SHAPE + sb * 7u].w));
            const float3 motion = previous.y > previous.x
                ? anchor_motion(poses, b, location) - anchor_motion(poses, a, location)
                : float3(0);
            uint chosen = MAXC;
            float best = INFINITY;
            for (uint j = previous.x;
                 j < previous.y;
                 j = history_word(patch_record(params.parity, j) + 1u) >> patch_row_shift) {
                const uint rec = patch_record(params.parity, j);
                const float2 prev_mu = as_type<float2>(uint2(history_word(rec + 22u), history_word(rec + 23u)));
                if ((history_word(rec + 1u) & patch_used) || any(prev_mu != mu_seed)) continue;
                const auto sample = previous_anchor(j, a, b, qa, cached);
                if (dot(sample.normal, nn) < friction_anchor::normal_cosine) continue;
                const float3 offset = sample.center - location;
                const float distance = length_squared(offset);
                if (!friction_anchor::nearby(sample.separation, offset, nn, distance, best, r)
                    || !friction_anchor::within_support(dot(sample.support, nn), current_gap, support_limit, r, carry_only)
                    || !friction_anchor::carries(friction_anchor::transport(sample.error, sample.normal, nn), motion, nn, r)) {
                    continue;
                }
                bool adjacent = patch_adjacent(sample.shapes, shapes, a, b);
                for (uint m = seed; !adjacent && m < end; m = as_type<uint>(rows[m * ROWS + PO + 3u].y)) {
                    adjacent = patch_adjacent(sample.shapes, patch_shapes(load(schedule + kept + m)), a, b);
                }
                if (adjacent) {
                    best = distance;
                    chosen = j;
                }
            }
            if (chosen < MAXC) {
                const uint rec = patch_record(params.parity, chosen);
                set_history(rec + 1u, history_word(rec + 1u) | patch_used);
                const auto sample = previous_anchor(chosen, a, b, qa, cached);
                const uint owner = history_word(rec + 24u);
                carried = true;
                displacement = friction_anchor::transport(sample.error, sample.normal, nn);
                for (uint j = previous.x;
                     j < previous.y;
                     j = history_word(patch_record(params.parity, j) + 1u) >> patch_row_shift) {
                    const uint other = patch_record(params.parity, j);
                    if (j == chosen || !(history_word(other + 1u) & patch_valid) || history_word(other + 24u) != owner) {
                        continue;
                    }
                    const auto partner = previous_anchor(j, a, b, qa, cached);
                    if (dot(partner.normal, nn) >= friction_anchor::normal_cosine
                        && friction_anchor::within_support(dot(partner.support, nn), current_gap, support_limit, r, false)) {
                        displacement = friction_anchor::resample(
                            displacement,
                            friction_anchor::transport(partner.error, partner.normal, nn),
                            sample.center,
                            partner.center,
                            location,
                            nn,
                            r);
                    }
                    break;
                }
                displacement = friction_anchor::tangent(displacement + motion, nn);
                impulse = rotate(qa, history_vector(rec + 8u));
            }
            if (carry_only && !carried) continue;
            // Warm start: the carried anchor impulse, else the contact's, projected onto the
            // anchor's share of the region's cone.
            if (!carry_only && params.warm_scale > 0) {
                float2 lw = rows[o + 6u].yz;
                if (carried) {
                    lw = float2(dot(impulse, t1), dot(impulse, t2)) * params.warm_scale;
                }
                const float bound = max(rows[o + 2u].w * region_load, 0.0f);
                if (length(lw) > bound) {
                    lw *= bound / length(lw);
                }
                rows[o + 6u] = float4(rows[o + 6u].x, lw, rows[o + 6u].w);
            }
            rows[o + PO] = float4(fra, rows[o+1u].w == inert_bias ? float(patch_skipped) : (carry_only ? float(patch_carried) : 2.0f));
            // Retain the static leaf with the anchor so a later geometry edit can retire that surface.
            uint tag = k;
            if (a < 0 || b < 0) tag |= ((a < 0 ? sa : sb) + 1u) << 1u;
            rows[o + PO + 1u] = float4(frb, as_type<float>(tag));
            rows[o + PO + 2u] = float4(displacement, 0);
            rows[o + PO + 3u].z = as_type<float>(chosen);
        }
        sides = int2(-2);
        multiplicity = float2(1.0f);
    }

    // Cooperative variant of build_patch for large body-pair units (n > large_patch_threshold) on a
    // single threadgroup. Produces the exact same regions, ascending links, anchor locations, and
    // carried previous-anchor matches as build_patch, while parallelizing initialization,
    // region flooding, and previous-anchor lookup across all PWG threads.
    static inline uint sortable_float(float f) {
        const uint bits = as_type<uint>(f);
        return bits ^ ((bits >> 31u) != 0u ? 0xffffffffu : 0x80000000u);
    }
    static inline float unsortable_float(uint u) {
        return as_type<float>(u ^ ((u >> 31u) != 0u ? 0x80000000u : 0xffffffffu));
    }
    void build_patch_cooperative(uint worker, uint unit, bool publish) {
        const uint first_row = unit_start(unit);
        const uint n = min(unit_size(unit), MAXC - min(first_row, uint(MAXC)));
        if (n == 0u) return;
        const uint end = first_row + n;
        const uint pair = unit_pair(unit);
        const int a = int(pair & 0xffffu) - 1, b = int(pair >> 16) - 1;
        float3 ca = float3(0), cb = float3(0);
        float4 qa = float4(0, 0, 0, 1);
        if (a >= 0) {
            ca = poses[P_BODY + uint(a) * 2u].xyz;
            qa = poses[P_BODY + uint(a) * 2u + 1u];
        }
        if (b >= 0) {
            cb = poses[P_BODY + uint(b) * 2u].xyz;
        }
        const Bodies table = bodies();
        const float r = max(min(table.patch_radius(a), table.patch_radius(b)), friction_anchor::minimum_radius);
        const uint kept = S_KEPT + load(&schedule[S_OSTART + unit]) - first_row;
        const uint2 previous = previous_patch(pair);
        const uint next = 1u - params.parity;
        const bool sleeping = pair_asleep(a, b);
        const uint2 first_shapes = patch_shapes(load(schedule + kept + first_row));

        float local_nearest = INFINITY;
        uint local_shared_static = 0u;
        for (uint i = first_row + worker; i < end; i += PWG) {
            const uint c = load(schedule + kept + i);
            const uint rec = patch_record(next, i);
            const uint2 shapes = patch_shapes(c);
            const bool present = contacts[5u * c].w <= contacts[MAXC * 5u + c].z;
            set_history(rec, pair);
            set_history(rec + 1u, present ? patch_present : 0u);
            set_history(rec + 20u, shapes.x);
            set_history(rec + 21u, shapes.y);
            set_history(rec + 24u, MAXC);
            rows[i * ROWS + PO + 3u] = as_type<float4>(uint4(present ? uint(MAXC) : ~0u, end, MAXC, pair));
            if (present) {
                local_nearest = min(local_nearest, contacts[5u * c].w);
                local_shared_static |= uint((a < 0 && shapes.x != first_shapes.x) || (b < 0 && shapes.y != first_shapes.y));
            }
        }
        for (uint delta = 16u; delta > 0u; delta >>= 1u) {
            local_nearest = min(local_nearest, simd_shuffle_down(local_nearest, delta));
            local_shared_static |= simd_shuffle_down(local_shared_static, delta);
        }
        if ((worker & 31u) == 0u) {
            scan_values[worker >> 5u] = as_type<uint>(local_nearest);
            group_sums[worker >> 5u] = local_shared_static;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (worker == 0u) {
            float mn = as_type<float>(scan_values[0]);
            uint ss = group_sums[0];
            for (uint g = 1u; g < PWG / 32u; ++g) {
                mn = min(mn, as_type<float>(scan_values[g]));
                ss |= group_sums[g];
            }
            scan_values[0] = as_type<uint>(mn);
            group_sums[0] = ss;
            set_history(patch_record(next, first_row) + 25u, end);
            if (publish) publish_patch(pair, first_row);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const float nearest = as_type<float>(scan_values[0]);
        const bool shared_static = group_sums[0] != 0u;
        const bool fast_static_gap = shared_static && uint(NS) <= uint(MAXC);
        if (fast_static_gap) {
            const uint inf_key = sortable_float(INFINITY);
            for (uint s = worker; s < uint(NS); s += PWG) {
                store(schedule + S_SLOT + s * 26u + 18u, inf_key);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            for (uint i = first_row + worker; i < end; i += PWG) {
                const uint c = load(schedule + kept + i);
                if (history_word(patch_record(next, i) + 1u) & patch_present) {
                    const uint2 shapes = patch_shapes(c);
                    const uint s_static = a < 0 ? shapes.x : shapes.y;
                    atomic_fetch_min_explicit(schedule + S_SLOT + s_static * 26u + 18u,
                                              sortable_float(contacts[5u * c].w), memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sleeping) {
            if (worker == 0u) {
                bool repeat = true;
                uint old = previous.x;
                for (uint i = first_row; i < end && repeat; ++i) {
                    const uint rec = patch_record(next, i);
                    if (!(history_word(rec + 1u) & patch_present)) continue;
                    const uint2 shapes = uint2(history_word(rec + 20u), history_word(rec + 21u));
                    while (old < previous.y && !(history_word(patch_record(params.parity, old) + 1u) & patch_present)) {
                        ++old;
                    }
                    repeat = old < previous.y && all(read_patch_shapes(params.parity, old) == shapes);
                    if (repeat) {
                        const uint flags = patch_record(params.parity, old) + 1u;
                        set_history(flags, (history_word(flags) & patch_flags) | (i << patch_row_shift));
                        ++old;
                    }
                }
                while (repeat && old < previous.y && !(history_word(patch_record(params.parity, old) + 1u) & patch_present)) {
                    ++old;
                }
                repeat = repeat && old == previous.y;
                if (repeat) {
                    old = previous.x;
                    for (uint i = first_row; i < end; ++i) {
                        const uint rec = patch_record(next, i);
                        if (!(history_word(rec + 1u) & patch_present)) continue;
                        while (!(history_word(patch_record(params.parity, old) + 1u) & patch_present)) ++old;
                        const uint prior = patch_record(params.parity, old++);
                        const uint owner = history_word(prior + 24u);
                        if (owner < MAXC) {
                            set_history(rec + 24u, history_word(patch_record(params.parity, owner) + 1u) >> patch_row_shift);
                        }
                        if (!(history_word(prior + 1u) & patch_valid)) continue;
                        for (uint w = 2; w < 24u; ++w) {
                            set_history(rec + w, history_word(prior + w));
                        }
                        set_history(rec + 1u, patch_present | patch_valid);
                    }
                }
                shared_word = uint(repeat);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (shared_word != 0u) return;
        }

        // Collect valid previous anchors in ascending order into S_SLOT[p * 26 + 15]
        // (words 0..14 hold PreviousGeometry; words 24..25 hold graph_word for n <= 32).
        uint prev_count = 0u;
        for (uint base = previous.x; base < previous.y; base += PWG) {
            const uint j = base + worker;
            const bool valid = j < previous.y && (history_word(patch_record(params.parity, j) + 1u) & patch_valid) != 0u;
            scan_values[worker] = uint(valid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix_sum(worker);
            if (valid) store(schedule + S_SLOT + (prev_count + scan_values[worker] - 1u) * 26u + 15u, j);
            prev_count += scan_values[PWG - 1u];
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        const bool free_angular = ANG && (a < 0 || table.kind(a) < 2u) && (b < 0 || table.kind(b) < 2u);
        uint groups = 0u;
        uint cursor = first_row;
        while (true) {
            if (worker == 0u) {
                while (cursor < end && as_type<uint>(rows[cursor * ROWS + PO + 3u].x) != MAXC) ++cursor;
                shared_word = cursor;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint seed = shared_word;
            if (seed >= end) break;
            ++groups;
            cursor = seed + 1u;

            const uint cseed = load(schedule + kept + seed);
            const uint2 seed_shapes = patch_shapes(cseed);
            const float2 mu_seed = shape_friction(cseed);
            float pair_gap = nearest;
            if (fast_static_gap) {
                const uint s_static = a < 0 ? seed_shapes.x : seed_shapes.y;
                pair_gap = unsortable_float(load(schedule + S_SLOT + s_static * 26u + 18u));
            } else if (shared_static) {
                float local_gap = INFINITY;
                for (uint i = first_row + worker; i < end; i += PWG) {
                    const uint c = load(schedule + kept + i);
                    const uint2 shapes = patch_shapes(c);
                    if ((a >= 0 || seed_shapes.x == shapes.x) && (b >= 0 || seed_shapes.y == shapes.y)
                        && (history_word(patch_record(next, i) + 1u) & patch_present)) {
                        local_gap = min(local_gap, contacts[5u * c].w);
                    }
                }
                for (uint delta = 16u; delta > 0u; delta >>= 1u) {
                    local_gap = min(local_gap, simd_shuffle_down(local_gap, delta));
                }
                if ((worker & 31u) == 0u) scan_values[worker >> 5u] = as_type<uint>(local_gap);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (worker == 0u) {
                    float mg = as_type<float>(scan_values[0]);
                    for (uint g = 1u; g < PWG / 32u; ++g) mg = min(mg, as_type<float>(scan_values[g]));
                    scan_values[0] = as_type<uint>(mg);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pair_gap = as_type<float>(scan_values[0]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float anchor_gap = max(pair_gap, 0.0f) + friction_anchor::touch_tolerance * r;
            PatchContacts data{*this, kept, a, b, anchor_gap, free_angular};
            const float3 seed_n = data.normal(seed);
            const float3 seed_origin = data.center(seed);
            const float2 seed_angular = data.angular(seed);
            const bool seed_torsion = data.has_torsion(seed);

            // Compact all unclaimed, region-compatible rows > seed in ascending order into S_SLOT[k * 26 + 16].
            uint cand_count = 0u;
            for (uint base = seed + 1u; base < end; base += PWG) {
                const uint i = base + worker;
                const bool match = i < end && data.available(i)
                    && friction_anchor::region(data.normal(i), seed_n, data.center(i) - seed_origin,
                                               data.mu(i), mu_seed, data.angular(i), seed_angular, r,
                                               data.has_torsion(i), seed_torsion);
                const uint sg_any = uint(simd_any(match));
                if ((worker & 31u) == 0u) group_sums[worker >> 5u] = sg_any;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (worker == 0u) {
                    uint any_hit = 0u;
                    for (uint g = 0u; g < PWG / 32u; ++g) any_hit |= group_sums[g];
                    shared_word = any_hit;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (shared_word == 0u) continue;
                scan_values[worker] = uint(match);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix_sum(worker);
                if (match) store(schedule + S_SLOT + (cand_count + scan_values[worker] - 1u) * 26u + 16u, i);
                cand_count += scan_values[PWG - 1u];
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }

            uint first_a = seed;
            uint second_a = seed;
            uint anchors = 1u;
            bool carry_only = false;
            float3 loc0 = seed_origin;
            float3 loc1 = seed_origin;
            float region_load = 0;

            if (cand_count == 0u) {
                carry_only = !data.eligible(seed);
                if (worker == 0u) {
                    data.claim(seed, seed);
                    data.link(seed, end);
                    const uint o = seed * ROWS;
                    set_history(patch_record(next, seed) + 24u, seed);
                    rows[o + PO].w = 0;
                    if (carry_only) {
                        rows[o + 2u].w = 0;
                        rows[o + 6u].yz = 0;
                    }
                    region_load = rows[o + 6u].x + row_adhesive_pull(rows, o);
                }
            } else {
                if (worker == 0u) {
                    data.claim(seed, seed);
                    store(schedule + S_SLOT + 17u, seed);
                    atomic_store_explicit(&shared_count, 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                uint frontier_start = 0u, frontier_end = 1u;
                while (frontier_start < frontier_end) {
                    for (uint k = worker; k < cand_count; k += PWG) {
                        const uint i = load(schedule + S_SLOT + k * 26u + 16u);
                        if (!data.available(i)) continue;
                        const uint2 si = data.shapes(i);
                        bool hit = false;
                        for (uint f = frontier_start; f < frontier_end; ++f) {
                            if (data.adjacent(data.shapes(load(schedule + S_SLOT + f * 26u + 17u)), si)) {
                                hit = true;
                                break;
                            }
                        }
                        if (hit) {
                            data.claim(i, seed);
                            const uint slot = atomic_fetch_add_explicit(&shared_count, 1u, memory_order_relaxed);
                            store(schedule + S_SLOT + slot * 26u + 17u, i);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    frontier_start = frontier_end;
                    frontier_end = atomic_load_explicit(&shared_count, memory_order_relaxed);
                }

                if (worker == 0u) {
                    uint tail = seed;
                    for (uint k = 0; k < cand_count; ++k) {
                        const uint i = load(schedule + S_SLOT + k * 26u + 16u);
                        if (data.owner(i) == seed) {
                            data.link(tail, i);
                            tail = i;
                        }
                    }
                    data.link(tail, end);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                // Footprint and region setup on worker 0; broadcast footprint via scan_values[0..9].
                if (worker == 0u) {
                    const auto fp = friction_anchor::footprint(data, seed, end, r, 0u);
                    scan_values[0] = fp.first;
                    scan_values[1] = fp.second;
                    scan_values[2] = fp.count;
                    scan_values[3] = uint(fp.carry_only);
                    scan_values[4] = as_type<uint>(fp.location0.x);
                    scan_values[5] = as_type<uint>(fp.location0.y);
                    scan_values[6] = as_type<uint>(fp.location0.z);
                    scan_values[7] = as_type<uint>(fp.location1.x);
                    scan_values[8] = as_type<uint>(fp.location1.y);
                    scan_values[9] = as_type<uint>(fp.location1.z);
                    for (uint i = seed; i < end; i = data.next(i)) {
                        const uint o = i * ROWS;
                        set_history(patch_record(next, i) + 24u, seed);
                        rows[o + PO].w = 0;
                        if (!data.eligible(i)) {
                            rows[o + 2u].w = 0;
                            rows[o + 6u].yz = 0;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                first_a = scan_values[0];
                second_a = scan_values[1];
                anchors = scan_values[2];
                carry_only = scan_values[3] != 0u;
                loc0 = float3(as_type<float>(scan_values[4]), as_type<float>(scan_values[5]), as_type<float>(scan_values[6]));
                loc1 = float3(as_type<float>(scan_values[7]), as_type<float>(scan_values[8]), as_type<float>(scan_values[9]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (worker == 0u) {
                    for (uint i = seed; i < end; i = as_type<uint>(rows[i * ROWS + PO + 3u].y)) {
                        if (rows[i * ROWS + PO].w != 0) continue;
                        region_load += rows[i * ROWS + 6u].x + row_adhesive_pull(rows, i * ROWS);
                        if (i != first_a && !(anchors == 2u && i == second_a)) {
                            rows[i * ROWS + 6u] = float4(rows[i * ROWS + 6u].x, 0, 0, rows[i * ROWS + 6u].w);
                        }
                    }
                }
            }

            for (uint k = 0; k < anchors; k++) {
                const uint i = k == 1u ? second_a : first_a;
                const uint o = i * ROWS;
                const float3 location = k == 1u ? loc1 : loc0;
                const float3 nn = rows[o].xyz, t1 = rows[o + 1u].xyz, t2 = rows[o + 2u].xyz;
                const float3 fra = location - ca, frb = location - cb;
                const uint c = load(&schedule[kept + i]);
                const uint2 shapes = patch_shapes(c);
                const uint sa = shapes.x, sb = shapes.y;
                const float current_gap = rows[o + 6u].w;
                const float support_limit = max(0.0f, min(params.contact_gap,
                    scene_f[SF_SHAPE + sa * 7u].w + scene_f[SF_SHAPE + sb * 7u].w));
                const float3 motion = prev_count > 0u
                    ? anchor_motion(poses, b, location) - anchor_motion(poses, a, location)
                    : float3(0);

                // Parallel scan over prev_count valid previous anchors with exact tie-breaking.
                uint chosen = MAXC;
                if (prev_count > 0u) {
                    uint local_chosen = MAXC;
                    float local_best = INFINITY;
                    for (uint p = worker; p < prev_count; p += PWG) {
                        const uint j = load(schedule + S_SLOT + p * 26u + 15u);
                        const uint rec = patch_record(params.parity, j);
                        const float2 prev_mu = as_type<float2>(uint2(history_word(rec + 22u), history_word(rec + 23u)));
                        if ((history_word(rec + 1u) & patch_used) || any(prev_mu != mu_seed)) continue;
                        const auto sample = previous_anchor(j, a, b, qa, true);
                        if (dot(sample.normal, nn) < friction_anchor::normal_cosine) continue;
                        const float3 offset = sample.center - location;
                        const float distance = length_squared(offset);
                        if (!friction_anchor::nearby(sample.separation, offset, nn, distance, local_best, r)
                            || !friction_anchor::within_support(dot(sample.support, nn), current_gap, support_limit, r, carry_only)
                            || !friction_anchor::carries(friction_anchor::transport(sample.error, sample.normal, nn), motion, nn, r)) {
                            continue;
                        }
                        bool adjacent = patch_adjacent(sample.shapes, shapes, a, b);
                        if (!adjacent && cand_count > 0u) {
                            for (uint m = seed; !adjacent && m < end; m = as_type<uint>(rows[m * ROWS + PO + 3u].y)) {
                                adjacent = patch_adjacent(sample.shapes, patch_shapes(load(schedule + kept + m)), a, b);
                            }
                        }
                        if (adjacent) {
                            local_best = distance;
                            local_chosen = j;
                        }
                    }
                    for (uint delta = 16u; delta > 0u; delta >>= 1u) {
                        const float od = simd_shuffle_down(local_best, delta);
                        const uint oj = simd_shuffle_down(local_chosen, delta);
                        if (od < local_best || (od == local_best && oj < local_chosen)) {
                            local_best = od;
                            local_chosen = oj;
                        }
                    }
                    if ((worker & 31u) == 0u) {
                        scan_values[worker >> 5u] = as_type<uint>(local_best);
                        group_sums[worker >> 5u] = local_chosen;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (worker == 0u) {
                        float best = as_type<float>(scan_values[0]);
                        chosen = group_sums[0];
                        for (uint g = 1u; g < PWG / 32u; ++g) {
                            const float od = as_type<float>(scan_values[g]);
                            const uint oj = group_sums[g];
                            if (od < best || (od == best && oj < chosen)) {
                                best = od;
                                chosen = oj;
                            }
                        }
                    }
                }
                if (worker == 0u) {

                    if (load(&schedule[S_META + 6u]) != 0u) enter_row(i, a, b);
                    Twist Ma[2], Mb[2];
                    const float3 directions[2] = {t1, t2};
                    for (uint q = 0; q < 2u; q++) {
                        const float3 d = directions[q];
                        contact_response(a, b, -d, -cross(fra, d), d, cross(frb, d), Ma[q], Mb[q]);
                        store_response(i, a, b, response_tangent1 + q * 4u, Ma[q], Mb[q]);
                    }
                    float K[4] = {};
                    for (uint x = 0; x < 2u; x++) {
                        for (uint y = 0; y < 2u; y++) {
                            const float3 d = directions[x];
                            K[x * 2u + y] = dot(-d, Ma[y].linear) + dot(-cross(fra, d), Ma[y].angular) + dot(d, Mb[y].linear)
                                            + dot(cross(frb, d), Mb[y].angular);
                        }
                    }
                    const float scale = max(K[0] + K[3], 1e-30f);
                    const float k00 = K[0] + 1e-6f * scale, k01 = 0.5f * (K[1] + K[2]), k11 = K[3] + 1e-6f * scale;
                    const float det = k00 * k11 - k01 * k01;
                    rows[o + 5u] = float4(k11 / det, -k01 / det, k00 / det, rows[o + 5u].w);
                    rows[o + 2u] = float4(t2, rows[o + 2u].w / float(anchors));

                    float3 displacement = float3(0), impulse = float3(0);
                    bool carried = false;
                    if (chosen < MAXC) {
                        const uint rec = patch_record(params.parity, chosen);
                        set_history(rec + 1u, history_word(rec + 1u) | patch_used);
                        const auto sample = previous_anchor(chosen, a, b, qa, true);
                        const uint owner = history_word(rec + 24u);
                        carried = true;
                        displacement = friction_anchor::transport(sample.error, sample.normal, nn);
                        for (uint p = 0; p < prev_count; ++p) {
                            const uint j = load(schedule + S_SLOT + p * 26u + 15u);
                            const uint other = patch_record(params.parity, j);
                            if (j == chosen || !(history_word(other + 1u) & patch_valid) || history_word(other + 24u) != owner) {
                                continue;
                            }
                            const auto partner = previous_anchor(j, a, b, qa, true);
                            if (dot(partner.normal, nn) >= friction_anchor::normal_cosine
                                && friction_anchor::within_support(dot(partner.support, nn), current_gap, support_limit, r, false)) {
                                displacement = friction_anchor::resample(
                                    displacement,
                                    friction_anchor::transport(partner.error, partner.normal, nn),
                                    sample.center,
                                    partner.center,
                                    location,
                                    nn,
                                    r);
                            }
                            break;
                        }
                        displacement = friction_anchor::tangent(displacement + motion, nn);
                        impulse = rotate(qa, history_vector(rec + 8u));
                    }
                    if (!carry_only || carried) {
                        if (!carry_only && params.warm_scale > 0) {
                            float2 lw = rows[o + 6u].yz;
                            if (carried) {
                                lw = float2(dot(impulse, t1), dot(impulse, t2)) * params.warm_scale;
                            }
                            const float bound = max(rows[o + 2u].w * region_load, 0.0f);
                            if (length(lw) > bound) {
                                lw *= bound / length(lw);
                            }
                            rows[o + 6u] = float4(rows[o + 6u].x, lw, rows[o + 6u].w);
                        }
                        rows[o + PO] = float4(fra, rows[o + 1u].w == inert_bias ? float(patch_skipped) : (carry_only ? float(patch_carried) : 2.0f));
                        uint tag = k;
                        if (a < 0 || b < 0) tag |= ((a < 0 ? sa : sb) + 1u) << 1u;
                        rows[o + PO + 1u] = float4(frb, as_type<float>(tag));
                        rows[o + PO + 2u] = float4(displacement, 0);
                        rows[o + PO + 3u].z = as_type<float>(chosen);
                    }
                    sides = int2(-2);
                    multiplicity = float2(1.0f);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        }
        if (groups > 1u) {
            for (uint i = first_row + worker; i < end; i += PWG) {
                rows[i * ROWS + PO + 3u].x = as_type<float>(as_type<uint>(rows[i * ROWS + PO + 3u].x) | patch_multi);
                rows[i * ROWS + PO + 1u].w = as_type<float>(as_type<uint>(rows[i * ROWS + PO + 1u].w) | patch_multi);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Run cooperative patch building for any large body-pair unit (n > large_patch_threshold).
    static constant uint large_patch_threshold = 64u;
    void list_patch_units(uint worker, uint units) {
        for (uint unit = worker; unit < units; unit += PWG) {
            const uint n = min(unit_size(unit), MAXC - min(unit_start(unit), uint(MAXC)));
            if (n == 0u) continue;
#if !WIDE
            if (n > large_patch_threshold) {
                const uint idx = fetch_add(&schedule[S_PATCH_COUNT + 1u], 1u);
                if (idx < uint(MAXU)) store(&schedule[S_PATCH_LARGE + idx], unit);
            } else {
                const uint idx = fetch_add(&schedule[S_PATCH_COUNT], 1u);
                if (idx < uint(MAXU)) store(&schedule[S_PATCH_ACTIVE + idx], unit);
            }
#else
            const uint idx = fetch_add(&schedule[S_PATCH_COUNT], 1u);
            if (idx < uint(MAXU)) store(&schedule[S_PATCH_ACTIVE + idx], unit);
#endif
        }
    }
    void build_large_patches(uint worker, uint units, uint row_total, bool only_batched) {
        const uint large_count = min(load(&schedule[S_PATCH_COUNT + 1u]), uint(MAXU));
        for (uint idx = 0u; idx < large_count; ++idx) {
            const uint unit = load(&schedule[S_PATCH_LARGE + idx]);
            if (only_batched && (load(&schedule[S_UTP + unit]) >= row_total
                                 || load(&schedule[S_UTC + unit]) <= exact_colors)) {
                continue;
            }
            build_patch_cooperative(worker, unit, !only_batched);
        }
    }
    uint warm_word(uint o) const { return atomic_load_explicit(&warm[o], memory_order_relaxed); }
    float3 warm_vector(uint o) const {
        return float3(as_type<float>(warm_word(o)), as_type<float>(warm_word(o + 1u)),
                      as_type<float>(warm_word(o + 2u)));
    }

    // Contact impedance (from contact_hertz): loaded rows (phi <= 0) are softened by 1 / (1 + g);
    // speculative rows stay rigid.
    float row_weight(float phi) const {
        if (phi > 0 || params.contact_impedance <= 0) {
            return 1.0f;
        }
        return 1.0f / (1.0f + params.contact_impedance);
    }

    // What every substep starts from. The half of the warm-start and anchor tables it writes is
    // as large as the scene's capacities, not its contacts, so a scene of thousands of bodies
    // clears it over many threadgroups (prepare_wide) and this threadgroup leaves it alone.
    void clear_tables(uint worker) {
        if (WIDE == 0u) {
            clear_warm_tables(worker, PWG);
            threadgroup_barrier(mem_flags::mem_device);
        }
        for (uint i = worker; i < NBP; i += PWG) {
            atomic_store_explicit(&link_touched[i], 0u, memory_order_relaxed);
        }
        if (worker == 0u) {
            const uint write_gen = 1u - params.parity;
            store(&schedule[S_META + 3u], 0u);
            store(&schedule[S_WH_COUNT + write_gen], 0u);
            if (PATCH == 1u) {
                store(&schedule[S_AH_COUNT + write_gen], 0u);
                store(&schedule[S_PATCH_COUNT], 0u);
                store(&schedule[S_PATCH_COUNT + 1u], 0u);
            }
        }
    }
    void clear_warm_tables(uint first, uint stride) {
        const uint write_gen = 1u - params.parity;
        const uint read_gen = params.parity;
        const uint warm_base = write_gen * WH;
        const uint wh_cap = uint(MAXC) + uint(MAXDENSE);
        const uint wh_write = load(&schedule[S_WH_COUNT + write_gen]);
        if (wh_write <= wh_cap) {
            for (uint i = first; i < wh_write; i += stride) {
                const uint h = load(&schedule[S_WH_SLOTS + write_gen * wh_cap + i]);
                atomic_store_explicit(&warm[warm_base + h], 0u, memory_order_relaxed);
            }
        } else {
            for (uint i = first; i < WH; i += stride) {
                atomic_store_explicit(&warm[warm_base + i], 0u, memory_order_relaxed);
            }
        }
        const uint wh_prev = load(&schedule[S_WH_COUNT + read_gen]);
        if (wh_prev <= wh_cap) {
            for (uint i = first; i < wh_prev; i += stride) {
                const uint h = load(&schedule[S_WH_SLOTS + read_gen * wh_cap + i]);
                store(&schedule[S_WWIN + h], 0u);
            }
        } else {
            for (uint i = first; i < WH; i += stride) {
                store(&schedule[S_WWIN + i], 0u);
            }
        }
        if (PATCH == 1u) {
            const uint ah_write = load(&schedule[S_AH_COUNT + write_gen]);
            if (ah_write <= uint(MAXU)) {
                for (uint i = first; i < ah_write; i += stride) {
                    const uint h = load(&schedule[S_AH_SLOTS + write_gen * uint(MAXU) + i]);
                    atomic_store_explicit(&warm[AK + write_gen * AH + h], 0u, memory_order_relaxed);
                }
            } else {
                for (uint i = first; i < AH; i += stride) {
                    atomic_store_explicit(&warm[AK + write_gen * AH + i], 0u, memory_order_relaxed);
                }
            }
        }
    }
    // Baked joint targets (60 Hz samples), interpolated at every substep so the drives see a smooth
    // path at any substep count. They are sampled at the substep's midpoint half a frame back, so a
    // frame's substeps average to that frame's sample: the timing of a target held per frame, as
    // Newton applies it. TGT_HELD scenes hold each frame's sample instead (paths tuned that way).
    // Every copy of the scene follows the one path, on its own leading dofs.
    void play_targets(uint first) {
        device float* art = links.art;
        for (uint driven = first; driven < NCOPY * params.driven; driven += PWG) {
            const uint copy = driven / params.driven, worker = driven % params.driven;
            const uint q = copy * NQC + worker, dof = copy * NDC + worker;
            const float ramp = (params.phase + (float(params.substep) + 0.5f) * params.dt) * 60.0f - 0.5f;
            const float frame =
                clamp(TGT_HELD == 1u ? params.phase * 60.0f : ramp, 0.0f, float(params.path_frames - 1u));
            const uint a = uint(frame);
            const uint b = min(a + 1u, params.path_frames - 1u);
            const float pa = scene_f[SF_PATH + (a * params.driven + worker) / 4u][(a * params.driven + worker) % 4u];
            const float pb = scene_f[SF_PATH + (b * params.driven + worker) / 4u][(b * params.driven + worker) % 4u];
            float value = mix(pa, pb, frame - float(a));
            if (worker < params.integral_count) {
                if (params.substep == 0u) {
                    const float error = clamp(value - art[A_Q + q], -0.08f, 0.08f);
                    art[A_INT + dof] = clamp(art[A_INT + dof] + 3.0f * params.frame_dt * error, -0.12f, 0.12f);
                }
                value += art[A_INT + dof];
            }
            art[A_TGT + dof] = value;
        }
        // A scene's built-in controller, every substep.
        if (CTRL_KIND == 1u && first == 0u) {
            const float4 c = scene_f[SF_CTRL];
            art[A_TGTV + CTRL_B] = c.y * clamp(art[A_Q + CTRL_A] / c.x, 0.0f, 1.0f);
        }
    }

    // One worker per articulation: velocity-limit prescale, the lists of limit and friction rows
    // that exist this step, then kinematics and the factorization.
    void prepare_articulation(uint a) {
        device float* art = links.art;
        const uint4 info = links.articulation(a);
        if (info.y > 0u && bodies().is_inactive(links.link_body(info.x))) {
            for (uint k = 0; k < info.w; k++) {
                art[A_QD + info.z + k] = 0.0f;
                art[A_QDH + info.z + k] = 0.0f;
            }
            return;
        }
        if (VLIM_ON == 1u) {
            // Scale the scalar dof velocities so the most exceeded limit is met. Driven dofs are
            // left to the fused clamp when drives are rows.
            float ratio = 1.0f;
            for (uint k = 0; k < info.w; k++) {
                const uint d = info.z + k;
                const float limit = links.dof_passive(d).z;
                if (limit < 0 || links.dof_is_fused(d)) {
                    continue;
                }
                const float speed = abs(art[A_QD + d]);
                if (speed > limit) {
                    ratio = min(ratio, limit / speed);
                }
            }
            if (ratio < 1.0f) {
                for (uint k = 0; k < info.w; k++) {
                    const uint d = info.z + k;
                    if (links.dof_is_scalar(d) && !links.dof_is_fused(d)) {
                        art[A_QD + d] *= ratio;
                    }
                }
            }
            // A dof's velocity-limit rows exist only near its limit this step.
            bool any_row = false;
            for (uint k = 0; k < info.w; k++) {
                const uint d = info.z + k;
                const bool on = abs(art[A_QD + d]) >= F_VLIM_FRAC * links.dof_passive(d).z;
                art[A_VLG + d] = on ? 1.0f : 0.0f;
                any_row = any_row || (on && links.dof_passive(d).z >= 0 && links.dof_is_scalar(d));
            }
            art[A_AVL + a] = any_row ? 1.0f : 0.0f;
        }
        // A limit row exists only within the activation gap (plus 2 dt |qd| when speed-aware) of
        // its bound. The row sweeps visit only the dofs listed here.
        uint listed = 0u;
        for (uint k = 0; k < info.w; k++) {
            const uint d = info.z + k;
            const float4 limit = links.dof_limit(d);
            bool on = false;
            if (limit.z > 0.5f) {
                const uint link = uint(limit.w), cs = A_Q + links.link_coordinate(link);
                {
                    const float q = art[cs + d - links.link_dof(link)];
                    const float dt_block = params.dt * float(max(params.amort.y, 1u));
                    const float gap = F_JL_GAP + F_JL_SPEED * dt_block * abs(art[A_QD + d]);
                    on = q <= limit.x + gap || q >= limit.y - gap;
                }
            }
            art[A_LG + d] = on ? 1.0f : 0.0f;
            const bool row =
                on || links.dof_passive(d).y > 0 || JFL == 1u || (links.dof_drives_as_row(d) && links.dof_has_positive_drive(d));
            if (row && (links.dof_is_scalar(d) || links.link_type(uint(limit.w)) == JT_BALL || on)) {
                art[A_RL + info.z + listed] = float(d);
                listed++;
            }
        }
        art[A_RLN + a] = float(listed);
        links.forward_kinematics(a);
        links.factor(a, world_gravity(params, poses, scene_f, links.link_body(info.x)));
        if (params.amort.y > 1u) {
            for (uint k = 0; k < info.y; k++) {
                const uint link = info.x + k, L = links.block(link);
                const int parent = links.link_parent(link);
                const uint dofs = links.link_dof_count(link), d0 = A_QDH + links.link_dof(link);
                Spatial from_parent = spatial_zero();
                if (parent >= 0) {
                    from_parent = shift_motion(links.load_spatial(links.block(uint(parent)) + link_acceleration),
                                               links.arm_from_parent(link));
                }
                Spatial joint = spatial_zero();
                for (uint c = 0; c < dofs; c++) {
                    joint = joint + links.motion_column(link, c) * art[d0 + c];
                }
                links.store_spatial(L + link_acceleration, from_parent + joint);
            }
        }
    }

    // Free bodies: which velocity-limit rows exist this step.
    void gate_free_body_limits(uint worker) {
        device float* art = links.art;
        for (uint b = worker; b < NB; b += PWG) {
            if (bodies().kind(int(b)) != body_free) {
                continue;
            }
            const float4 limit = bodies().limits(int(b));
            const float3 v = twists[b * 2u].xyz, w = twists[b * 2u + 1u].xyz;
            for (uint k = 0; k < 3u; k++) {
                art[A_VLG + ND + b * 6u + k] = abs(v[k]) >= F_VLIM_FRAC * limit.y ? 1.0f : 0.0f;
                art[A_VLG + ND + b * 6u + 3u + k] = abs(w[k]) >= F_VLIM_FRAC * limit.z ? 1.0f : 0.0f;
            }
        }
    }

    // A worker's share of the sorted contacts, where its same-articulation contacts go, and where
    // their torsion rows go.
    struct Share {
        uint first, end, dense_slot, dense_total, torsion_slot, torsion_total;
    };

    // Whether a live same-articulation contact has a torsion row (build_dense_contact): touching,
    // with friction and a torsion radius.
    bool dense_torsion(uint c) const {
        if (TORS != 1u) return false;
        const float phi = contacts[c * 5u].w;
        const float mu = contacts[c * 5u + 1u].w;
        return phi <= 1.0e-5f && mu > 0 && contacts[c * 5u + 3u].w > 0;
    }

    // Contact classes written to S_CSLOT by the first pass over the contacts.
    enum : uint { class_no_rows = 0xfffffffeu, class_dense = 0xffffffffu, class_head = 1u };

    // Group the sorted contacts by body pair. The sort leaves a pair's contacts adjacent, so a unit
    // is a run of one pair key and its slot is the run's rank, which repeats from run to run.
    // Contacts between two links of one articulation become dense rows instead.
    Share group_contacts(uint worker, uint contact_count) {
        const Bodies table = bodies();
        const uint per_thread = (contact_count + PWG - 1u) / PWG;
        const uint first = min(worker * per_thread, contact_count), end = min(first + per_thread, contact_count);
        uint heads = 0u, dense = 0u;
        uint previous = (first > 0u && first < end) ? contact_pair(first - 1u) : 0xffffffffu;
        for (uint c = first; c < end; c++) {
            const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
            const int a = ids.a(), b = ids.b();
            const uint pair = uint(a + 1) | (uint(b + 1) << 16);
            uint contact_class = 0u;
            if (table.dense_contact(a, b)) {
                contact_class = class_dense;
                const bool live = !links.node_solve_asleep(links.node_of(a)) && within_gap(c);
                if (live) {
                    dense++;
                }
                store(&schedule[S_CLOCAL + c], live ? 1u : 0u);
            } else {
                contact_class = (c == 0u || previous != pair) ? uint(class_head) : 0u;
                if (contact_class != 0u) {
                    heads++;
                }
            }
            store(&schedule[S_CSLOT + c], contact_class);
            previous = pair;
        }
        // Two prefix sums: the dense contacts before this chunk, then the unit heads.
        scan_values[worker] = dense;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_sum(worker);
        const Share share{first, end, scan_values[worker] - dense, scan_values[PWG - 1u], 0u, 0u};
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan_values[worker] = heads;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_sum(worker);
        uint unit = scan_values[worker] - heads;
        if (worker == PWG - 1u) {
            // The host reads the peak number of body pairs found: past MAXU the rest get no rows.
            atomic_fetch_max_explicit(&stats[9], scan_values[worker], memory_order_relaxed);
#if FAMILY_STATUS
            if (scan_values[worker] > MAXU) flag_global_contact_loss(counters);
#endif
            unit_total = min(scan_values[worker], uint(MAXU));
        }
        // A chunk that starts inside a run finds the run's first contact.
        uint run_start = first;
        if (first < end && load(&schedule[S_CSLOT + first]) == 0u) {
            for (uint k = 0; k < MAXC && run_start > 0u && contact_pair(run_start - 1u) == contact_pair(first); k++) {
                run_start--;
            }
        }
        for (uint c = first; c < end; c++) {
            const uint contact_class = load(&schedule[S_CSLOT + c]);
            if (contact_class >= class_no_rows) {
                continue;
            }
            const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
            const int a = ids.a(), b = ids.b();
            if (contact_class == class_head) {
                unit++;
                run_start = c;
            }
            const uint u = unit - 1u;
            if (u >= MAXU) {
                store(&schedule[S_CSLOT + c], class_no_rows);
                continue;
            }
            if (c == run_start) {
                // The run's first contact names the unit and counts it.
                const uint pair = contact_pair(c);
                uint size = 1u;
                while (c + size < contact_count && contact_pair(c + size) == pair) {
                    size++;
                }
                store(&schedule[S_UKEY + u], pair);
                store(&schedule[S_USIZE + u], size);
            }
            store(&schedule[S_CSLOT + c], u);
            store(&schedule[S_CLOCAL + c], c - run_start);
            // A speculative broad-phase candidate contributes to the mass split
            // only once it produces a live contact row in this substep.
            if (!within_gap(c)) continue;
            if (a >= 0 && table.kind(a) == body_link) {
                atomic_fetch_or_explicit(&link_touched[uint(a)], uint(link_has_contact), memory_order_relaxed);
            }
            if (b >= 0 && table.kind(b) == body_link) {
                atomic_fetch_or_explicit(&link_touched[uint(b)], uint(link_has_contact), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return share;
    }
    // In a substep that keeps the grouping of the last detection: which dense contacts are live
    // now, where each thread's share of them goes, and which links the contacts reach.
    Share regroup_contacts(uint worker, uint contact_count) {
        const Bodies table = bodies();
        const uint per_thread = (contact_count + PWG - 1u) / PWG;
        const uint first = min(worker * per_thread, contact_count), end = min(first + per_thread, contact_count);
        uint dense = 0u, torsion = 0u;
        for (uint c = first; c < end; c++) {
            const uint contact_class = load(&schedule[S_CSLOT + c]);
            const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
            const int a = ids.a(), b = ids.b();
            if (contact_class == class_dense) {
                const bool live = !links.node_solve_asleep(links.node_of(a)) && within_gap(c);
                if (live) {
                    dense++;
                    torsion += uint(dense_torsion(c));
                }
                store(&schedule[S_CLOCAL + c], live ? 1u : 0u);
            } else if (contact_class < class_no_rows && within_gap(c)) {
                if (a >= 0 && table.kind(a) == body_link) {
                    atomic_fetch_or_explicit(&link_touched[uint(a)], uint(link_has_contact), memory_order_relaxed);
                }
                if (b >= 0 && table.kind(b) == body_link) {
                    atomic_fetch_or_explicit(&link_touched[uint(b)], uint(link_has_contact), memory_order_relaxed);
                }
            }
        }
        // A prefix sum of the dense contacts gives each its slot. Their torsion rows follow the
        // mimics in contact order, by a prefix sum of their own carried in the high half of the
        // same words (both counts are below MAXC, which is below 2^16 when this applies).
        const bool packed = TORS == 1u && MAXC < 65536u;
        const uint mine = packed ? dense | (torsion << 16) : dense;
        scan_values[worker] = mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_sum(worker);
        const uint before = scan_values[worker] - mine, all = scan_values[PWG - 1u];
        Share share{first, end, packed ? before & 0xffffu : before, packed ? all & 0xffffu : all,
                    packed ? before >> 16 : 0u, packed ? all >> 16 : 0u};
        if (TORS == 1u && !packed) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            scan_values[worker] = torsion;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix_sum(worker);
            share.torsion_slot = scan_values[worker] - torsion;
            share.torsion_total = scan_values[PWG - 1u];
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return share;
    }

    // Link responses for the contact-bearing links, with Steel's joint split: n_j counts the
    // contact-bearing links whose root path crosses joint j. Then the H^-1 diagonals of dofs that
    // can have a row.
    void link_responses(uint worker) {
        device float* art = links.art;
        for (uint link = worker; link < NL; link += PWG) {
            const uint touched = atomic_load_explicit(&link_touched[uint(links.link_body(link))], memory_order_relaxed);
            if ((touched & link_has_contact) == 0u) {
                continue;
            }
            int j = int(link);
            while (j >= 0) {
                atomic_fetch_add_explicit(&joint_sharing[uint(j)], 1u, memory_order_relaxed);
                j = links.link_parent(uint(j));
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if MASS_INTERVAL > 1
        for (uint link = worker; link < NL; link += PWG) {
            if (atomic_load_explicit(&link_touched[uint(links.link_body(link))], memory_order_relaxed) == 0u) {
                continue;
            }
            uint path[MAXPATH] = {};
            const uint count = links.path_to_root(link, path);
            uint sharing[MAXPATH] = {};
            for (uint i = 0; i < count; i++) {
                // A joint above a link that only a closure holds is shared with no contact-bearing
                // link at all; its response is then split as for one.
                sharing[i] = max(atomic_load_explicit(&joint_sharing[path[i]], memory_order_relaxed), 1u);
            }
            links.compute_response(link, sharing);
        }
#else
        const uint simd_id = worker / 32u;
        const uint lane_id = worker & 31u;
        if (NA <= PWG / 32u) {
            if (simd_id < NA && lane_id < 6u) {
                links.compute_articulation_responses_simd(simd_id, lane_id, 0u, joint_sharing);
            }
        } else {
            const uint slot = lane_id / 6u;
            if (slot < 5u) {
                const uint r = lane_id - slot * 6u;
                const uint base_lane = slot * 6u;
                const uint stride = (PWG / 32u) * 5u;
                for (uint a = simd_id * 5u + slot; a < NA; a += stride) {
                    links.compute_articulation_responses_simd(a, r, base_lane, joint_sharing);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
#endif
        for (uint d = worker; d < ND; d += PWG) {
            const float4 limit = links.dof_limit(d), passive = links.dof_passive(d);
            if (limit.z > 0.5f || passive.y > 0 || passive.z >= 0 || scene_f[SF_DOF + d * 5u + 3u].w > 0
                || (links.dof_drives_as_row(d) && links.dof_has_positive_drive(d))) {
                const uint link = uint(limit.w);
                art[A_HINV + d] = links.inverse_inertia_diagonal(link, d - links.link_dof(link));
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Unit starts from unit sizes: a prefix sum over the units, in chunks of one per worker.
    void unit_starts_from_sizes(uint worker, uint units) {
        const uint per_thread = (units + PWG - 1u) / PWG;
        uint sum = 0u;
        for (uint k = 0; k < per_thread; k++) {
            const uint i = worker * per_thread + k;
            if (i < units) {
                sum += unit_size(i);
            }
        }
        scan_values[worker] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_sum(worker);
        uint offset = scan_values[worker] - sum;
        for (uint k = 0; k < per_thread; k++) {
            const uint i = worker * per_thread + k;
            if (i < units) {
                store(&schedule[S_USTART + i], offset);
                offset += unit_size(i);
            }
        }
        if (worker == 0u) {
            store(&schedule[S_USTART + units], scan_values[PWG - 1u]);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }


    // The body-pair reduction of a detection, as eight passes, each a loop over every `stride`-th
    // contact or unit from `first`, with everything of one pass finished before the next: list each
    // unit's contacts; key them by reduction group; find each group's leader, its first member in
    // the unit; let the contacts contest their group's thirteen slots by score, then by identity
    // among ties; keep the winners (compliant contacts are never reduced); pack each unit's
    // survivors; and mark, in S_ROWOF, the contacts kept and every contact inside one articulation,
    // for the refresh stage.
    void reduce_pass(uint pass, uint first, uint stride) {
        const uint units = load(&schedule[S_META]), contact_count = load(&schedule[S_META + 2u]);
        const uint listed = min(unit_start(units), uint(MAXC));
        if (pass == 0u) {
            for (uint c = first; c < contact_count; c += stride) {
                store(&schedule[S_ROWOF + c], 0u);
                const uint unit = load(&schedule[S_CSLOT + c]);
                if (unit >= class_no_rows) {
                    continue;
                }
                store(&schedule[S_CORDER + unit_start(unit) + load(&schedule[S_CLOCAL + c])], c);
            }
#if CONTACT_REDUCTION == 2
            for (uint unit = first; unit < units; unit += stride) {
                if (unit_size(unit) > 32u) {
                    store(&schedule[S_RHT_FLAG], 1u);
                }
            }
#endif
        } else if (pass == 1u) {
#if CONTACT_REDUCTION == 2
            for (uint p = first; p < listed; p += stride) {
                const ReductionKey key = reduction_key(load(&schedule[S_CORDER + p]));
                store(&schedule[S_RK0 + p], key.group.x);
                store(&schedule[S_RK1 + p], key.group.y);
                store(&schedule[S_RK2 + p], key.group.z);
                rows[p] = float4(key.position.x, key.position.y, key.gap, as_type<float>(key.identity));
            }
            if (uint(RH) > 0u && load(&schedule[S_RHT_FLAG]) != 0u && listed > 0u) {
                const uint rh = min(uint(RH), 1u << (32u - clz(max(listed * 2u, 255u))));
                for (uint i = first; i < rh; i += stride) {
                    store(&schedule[S_RHT + i], 0u);
                }
            }
#else
            for (uint p = first; p < listed; p += stride)
                store(&schedule[S_LEAD + p], 1u);
#endif
            for (uint unit = first; unit < units; unit += stride) {
                store(&schedule[S_OSTART + unit], unit_start(unit));
            }
#if CONTACT_REDUCTION == 2
        } else if (pass == 2u) {
            const bool use_rht = uint(RH) > 0u && load(&schedule[S_RHT_FLAG]) != 0u && listed > 0u;
            const uint rh = use_rht ? min(uint(RH), 1u << (32u - clz(max(listed * 2u, 255u)))) : 0u;
            for (uint p = first; p < listed; p += stride) {
                const uint unit = unit_containing(p, units);
                const uint start = unit_start(unit);
                const uint k0 = load(&schedule[S_RK0 + p]), k1 = load(&schedule[S_RK1 + p]),
                           k2 = load(&schedule[S_RK2 + p]);
                uint leader = p;
                bool found = false;
                if (use_rht && unit_size(unit) > 32u) {
                    uint h = (unit * 2654435761u) ^ (k0 * 2246822519u) ^ (k1 * 3266489917u) ^ (k2 * 668265263u);
                    h ^= h >> 16u;
                    h *= 0x85ebca6bu;
                    h ^= h >> 13u;
                    h *= 0xc2b2ae35u;
                    h ^= h >> 16u;
                    h &= (rh - 1u);
                    uint probe = 0u;
                    while (probe < 64u) {
                        uint expected = 0u;
                        if (atomic_compare_exchange_weak_explicit(&schedule[S_RHT + h], &expected, p + 1u,
                                                                  memory_order_relaxed, memory_order_relaxed)) {
                            leader = p;
                            found = true;
                            break;
                        }
                        if (expected == 0u) {
                            continue;
                        }
                        const uint m = expected - 1u;
                        if (unit_containing(m, units) == unit && load(&schedule[S_RK2 + m]) == k2
                            && load(&schedule[S_RK0 + m]) == k0 && load(&schedule[S_RK1 + m]) == k1) {
                            leader = m;
                            found = true;
                            break;
                        }
                        h = (h + 1u) & (rh - 1u);
                        probe++;
                    }
                }
                if (!found) {
                    for (uint m = start; m < p; m++) {
                        if (load(&schedule[S_RK2 + m]) == k2 && load(&schedule[S_RK0 + m]) == k0
                            && load(&schedule[S_RK1 + m]) == k1) {
                            leader = m;
                            break;
                        }
                    }
                }
                store(&schedule[S_LEAD + p], leader);
                if (leader == p) {
                    for (uint q = 0; q < 26u; q++) {
                        store(&schedule[S_SLOT + p * 26u + q], 0u);
                    }
                }
            }
        } else if (pass <= 5u) {
            for (uint p = first; p < listed; p += stride) {
                const float4 rp = rows[p];
                const ReductionKey key = {uint3(0u), rp.xy, rp.z, as_type<uint>(rp.w)};
                const uint slots = S_SLOT + load(&schedule[S_LEAD + p]) * 26u;
                const uint qmax = rp.z > 0.0f ? 7u : 13u;
                bool wins = false;
                for (uint q = 0; q < qmax; q++) {
                    const uint2 v = reduction_score(key, q);
                    if (v.y == 0u) {
                        continue;
                    }
                    if (pass == 3u) {
                        atomic_fetch_max_explicit(&schedule[slots + q * 2u], v.x, memory_order_relaxed);
                        continue;
                    }
                    if (v.x != load(&schedule[slots + q * 2u])) {
                        continue;
                    }
                    if (pass == 4u) {
                        atomic_fetch_max_explicit(&schedule[slots + q * 2u + 1u], v.y, memory_order_relaxed);
                        continue;
                    }
                    if (v.y == load(&schedule[slots + q * 2u + 1u])) {
                        wins = true;
                        break;
                    }
                }
                if (pass == 5u) {
                    store(&schedule[S_LEAD + p], (wins || COMPL == 1u) ? 1u : 0u);
                }
            }
#elif CONTACT_REDUCTION == 1
        } else if (pass == 2u && COMPL == 0u) {
            const FlatSupportPoints points{contacts, schedule + S_CORDER, schedule + S_LEAD};
            for (uint unit = first; unit < units; unit += stride) {
                const int start = int(unit_start(unit)), end = int(min(unit_start(unit) + unit_size(unit), listed));
                if (end - start <= REDUCE_KEEP) continue;
                const uint2 shapes = points.shapes(start);
                bool compound = false;
                for (int p = start + 1; p < end && !compound; ++p)
                    compound = any(points.shapes(p) != shapes);
                if (compound) reduce_support_polygon(points, start, end);
            }
#endif
        } else if (pass == 6u) {
            for (uint unit = first; unit < units; unit += stride) {
                const uint n = unit_size(unit), start = unit_start(unit);
                uint kept = 0u;
                for (uint j = 0; j < n; j++) {
                    if (start + j >= MAXC) {
                        break;
                    }
                    if (load(&schedule[S_LEAD + start + j]) != 0u) {
                        store(&schedule[S_KEPT + start + kept], load(&schedule[S_CORDER + start + j]));
                        kept++;
                    }
                }
                store(&schedule[S_USIZE + unit], kept);
            }
        } else if (pass == 7u) {
            for (uint unit = first; unit < units; unit += stride) {
                const uint start = load(&schedule[S_OSTART + unit]);
                for (uint j = 0; j < unit_size(unit) && start + j < MAXC; j++) {
                    store(&schedule[S_ROWOF + load(&schedule[S_KEPT + start + j])], 1u);
                }
            }
            for (uint c = first; c < contact_count; c += stride) {
                if (load(&schedule[S_CSLOT + c]) == class_dense) {
                    store(&schedule[S_ROWOF + c], 1u);
                }
            }
        }
    }

    // A row's role in its unit's friction patches, in the w of its first patch record: 0 a member
    // that carries no friction of its own, 1 a contact on its own, 2 an anchor, and patch_inert a
    // candidate that is not in contact.
    enum : uint { patch_inert = 3u, patch_carried = 4u, patch_skipped = 5u };

    // Whether a contact of the frame's list is within the gap its shapes allow in this substep
    // (ContactRefresh.metal keeps that gap after the contact records). The others are candidates:
    // they get inert rows and count for nothing else.
    bool within_gap(uint contact, bool use_predicted = true) const {
#if FAMILY_STATUS
        if (load(counters + FAMILY_STATUS + contact) != 0u) return false;
#endif
        const float phi = contacts[contact * 5u].w;
        const float margin = contacts[MAXC * 5u + contact].z;
        if (phi <= margin) return true;
        if (params.amort.y <= 1u || margin < -1e10f) return false;
        const auto ids = ManifoldContactIDs::from_storage(contacts[contact * 5u + 2u]);
        const int a = ids.a(), b = ids.b();
        const float3 p = contacts[contact * 5u].xyz, n = contacts[contact * 5u + 1u].xyz;
        const float half_gap = 0.5f * phi;
        float3 ca = float3(0), cb = float3(0);
        if (a >= 0) ca = poses[P_BODY + uint(a) * 2u].xyz;
        if (b >= 0) cb = poses[P_BODY + uint(b) * 2u].xyz;
        const Twist ta = start_twist(a), tb = start_twist(b);
        float closing = -dot(n, (tb.linear + cross(tb.angular, p + n * half_gap - cb))
                              - (ta.linear + cross(ta.angular, p - n * half_gap - ca)));
        if (use_predicted) {
            const Twist pa = predicted_twist(a), pb = predicted_twist(b);
            const float pred_closing = -dot(n, (pb.linear + cross(pb.angular, p + n * half_gap - cb))
                                             - (pa.linear + cross(pa.angular, p - n * half_gap - ca)));
            closing = max(closing, pred_closing);
        }
        const float dt_block = params.dt * float(params.amort.y);
        const float g = max(length(world_gravity(params, poses, scene_f, a)),
                            length(world_gravity(params, poses, scene_f, b)));
        const float reach = max(closing, 0.0f) * dt_block + 0.5f * g * dt_block * dt_block;
        return phi <= margin + reach;
    }

    float pull_impulse(ManifoldContactIDs ids) const {
#if ADHESION
        const float a = scene_f[SF_SHAPE + ids.words.y * 7u + 5u].w;
        const float b = scene_f[SF_SHAPE + ids.words.z * 7u + 5u].w;
        return (a + b) * params.dt;
#else
        return 0.0f;
#endif
    }

    // The contact a row was built from.
    uint contact_of_row(uint row, uint unit) const {
        return load(&schedule[S_KEPT + load(&schedule[S_OSTART + unit]) + row - unit_start(unit)]);
    }
    // The warm-start impulse of a contact from the previous substep's table: (normal, world friction).
    float4 warm_start(uint contact, uint row) const {
        const ContactIdentity id = ManifoldContactIDs::from_storage(contacts[5u * contact + 2u]).identity();
        const ContactHistoryTable table = contact_history(warm);
        table.identify(1u - params.parity, row, id);
        const uint h = table.find(params.parity, id);
        if (h == WH) return float4(0);
        const uint vo = 2u * WH + (params.parity * WH + h) * 4u;
        return float4(as_type<float>(warm_word(vo)), warm_vector(vo + 1u)) * params.warm_scale;
    }
    // The bias of a contact row: Baumgarte for penetration, capped by the bodies' depenetration
    // speed; a speculative approach for a gap.
    float contact_bias(float phi, int a, int b) const {
        if (phi < 0) {
            return max(params.contact_beta * phi / params.dt, -bodies().depenetration_cap(a, b));
        }
        return params.speculative_scale * phi / params.dt;
    }

    // One row record per kept contact. A record is ROWS float4:
    //   0: normal, effective normal mass          1: tangent 1, bias
    //   2: tangent 2, friction coefficient        3: arm on a, feature key low half
    //   4: arm on b, feature key high half        5: inverse tangent matrix (3), regularization weight
    //   6: normal impulse, tangent impulses, gap for the velocity pass (1e30 when rebounding)
    //   7-9: angular friction coefficients, inverse rolling matrix and impulses, when the scene
    //        has them (row_angular)
    // followed by the patch (PO), torsion (TO), elliptic (EO), compliance (CO) and friction-mode
    // (FMO) blocks the scene's options add. What the bodies answer to the row is not in the record
    // (Common.metal, ResponseBase).
    void build_row(uint row, uint unit) {
        const Bodies table = bodies();
        const uint c = contact_of_row(row, unit);
        const float4 c0 = contacts[c * 5u], c1 = contacts[c * 5u + 1u];
        const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
        const int a = ids.a(), b = ids.b();
        const uint key = ids.words.w;
        const float3 p = c0.xyz, n = c1.xyz;
        const float phi = c0.w;
        const float mu = c1.w;
        float3 t1 = cross(n, float3(1, 0, 0));
        if (dot(t1, t1) < 0.1f) {
            t1 = cross(n, float3(0, 1, 0));
        }
        t1 = normalize(t1);
        const float3 t2 = cross(n, t1);
        float3 ca = float3(0), cb = float3(0);
        if (a >= 0) {
            ca = poses[P_BODY + uint(a) * 2u].xyz;
        }
        if (b >= 0) {
            cb = poses[P_BODY + uint(b) * 2u].xyz;
        }
        const float half_gap = 0.5f * phi;
        const float3 ra = p - n * half_gap - ca, rb = p + n * half_gap - cb;
        const float3 fa = ra, fb = rb;
        const uint o = row * ROWS;
        if (!within_gap(c) || pair_asleep(a, b)) {
            // A candidate that is not in contact now, or a pair that is asleep: a row that does
            // nothing, in the place the contact keeps for the frame. The solve skips it by its bias, which also keeps it from
            // seeding a patch or a torsion cluster.
            rows[o] = float4(n, 0);
            rows[o + 1u] = float4(t1, inert_bias);
            rows[o + 2u] = float4(t2, 0);
            rows[o + 3u] = float4(ra, float(key & 0xffffu));
            rows[o + 4u] = float4(rb, float(key >> 16));
            rows[o + 5u] = float4(0);
            rows[o + 6u] = float4(0, 0, 0, phi);
            store(&schedule[S_RREST + row], 0u);
            store(&schedule[S_RSPRING + row], as_type<uint>(1.0f));
#if ADHESION
            rows[o + ADHO] = float4(0);
#endif
            if (ANG == 1u) {
                rows[o + row_angular] = float4(0);
                rows[o + row_angular + 1u] = float4(0);
                rows[o + row_angular + 2u] = float4(0);
            }
            if (EXTRA == 1u) {
                rows[o + PO] = float4(fa, float(patch_inert));
                rows[o + PO + 1u] = float4(fb, 0);
                rows[o + PO + 2u] = float4(p, PATCH == 1u ? phi : 0.0f);
            }
            if (TORS == 1u) {
                rows[o + TO + 3u] = float4(0);
                rows[o + TO + 4u] = float4(p, 0);
            }
            return;
        }
        const float3 directions[3] = {n, t1, t2};
        Twist Ma[3], Mb[3];
        for (uint r = 0; r < 3u; r++) {
            const float3 d = directions[r];
            const float3 aa = r == 0u ? ra : fa, ab = r == 0u ? rb : fb;
            contact_response(a, b, -d, -cross(aa, d), d, cross(ab, d), Ma[r], Mb[r]);
            store_response(row, a, b, r * 4u, Ma[r], Mb[r]);
        }
        // K_ij = J_i M^-1 J_j^T.
        float K[9] = {};
        for (uint r = 0; r < 3u; r++) {
            for (uint s = 0; s < 3u; s++) {
                const float3 d = directions[r];
                const float3 aa = r == 0u ? ra : fa, ab = r == 0u ? rb : fb;
                K[r * 3u + s] = dot(-d, Ma[s].linear) + dot(-cross(aa, d), Ma[s].angular) + dot(d, Mb[s].linear)
                                + dot(cross(ab, d), Mb[s].angular);
            }
        }
        if (EXTRA == 1u) {
            rows[o + PO] = float4(fa, 1.0f);
            rows[o + PO + 1u] = float4(fb, 0);
            rows[o + PO + 2u] = float4(p, PATCH == 1u ? phi : 0.0f);
        }
        if (TORS == 1u) {
            rows[o + TO + 3u] = float4(0, 0, 0, contacts[c * 5u + 3u].w);
            rows[o + TO + 4u] = float4(p, 0);
        }
        if (FMODE > 0u) {
            rows[o + FMO] = float4(K[0], 0.5f * (K[1] + K[3]), 0.5f * (K[2] + K[6]), 0);
            rows[o + FMO + 1u] = float4(K[4], 0.5f * (K[5] + K[7]), K[8], 0);
        }
        // A row with no response (along a joint axis against the world, say) is inert.
        const float scale = max(K[0] + K[4] + K[8], 1e-30f);
        float normal_mass = 0;
        if (K[0] > 1e-6f * scale && K[0] > 1e-12f) {
            normal_mass = 1.0f / (K[0] + F_CFM);
        }
        const float k00 = K[4] + 1e-6f * scale + F_CFM, k01 = 0.5f * (K[5] + K[7]), k11 = K[8] + 1e-6f * scale + F_CFM;
        const float det = k00 * k11 - k01 * k01;
        float bias = contact_bias(phi, a, b);
        // Restitution from the closing speed before the step: a firing row targets the rebound and
        // stays rigid.
        const float restitution = contacts[c * 5u + 3u].x;
        bool rebounds = false;
        if (restitution > 0) {
            const Twist va = start_twist(a), vb = start_twist(b);
            const float closing = dot(n, (vb.linear + cross(vb.angular, rb)) - (va.linear + cross(va.angular, ra)));
            rebounds = restitution_fires(restitution, phi, closing);
            if (rebounds) {
                bias = restitution * closing;
            }
        }
        const float4 warm_impulse = warm_start(c, row);
        const float pull = normal_mass > 0 ? pull_impulse(ids) : 0.0f;
#if ADHESION
        rows[o + ADHO] = float4(pull, 0, 0, 0);
        const float ln = max(warm_impulse.x, -pull);
#else
        const float ln = warm_impulse.x;
#endif
        float2 lt = float2(dot(warm_impulse.yzw, t1), dot(warm_impulse.yzw, t2));
        const float cone = mu * (ln + pull), slide = length(lt);
        if (slide > cone) {
            lt *= cone / max(slide, 1e-12f);
        }
        float mass = normal_mass, row_bias = bias;
        if (COMPL == 1u) {
            // Compliant contact: a spring and damper along the normal. The shapes' stiffness and
            // damping belong to the pair, so they are split over the pair's kept points.
            const float4 kc = contacts[c * 5u + 4u] / float(max(unit_size(unit), 1u));
            float gamma = 0;
            if (kc.x > 0) {
                const float damping = phi <= 0 ? kc.y : 0.0f;
                const float den = params.dt * kc.x + damping;
                gamma = 1.0f / (params.dt * den);
                row_bias = kc.x * phi / den;
                if (normal_mass > 0) {
                    mass = 1.0f / (1.0f / normal_mass + gamma);
                }
            }
            rows[o + CO] = float4(gamma, 0, 0, 0);
        }
        rows[o] = float4(n, mass);
        rows[o + 1u] = float4(t1, row_bias);
        rows[o + 2u] = float4(t2, mu);
        rows[o + 3u] = float4(ra, float(key & 0xffffu));
        rows[o + 4u] = float4(rb, float(key >> 16));
        // Steel regularizes a split row against its unsplit diagonal, so the split changes the
        // step and not the fixed point: w' = w d / (w d + (1 - w) d_unsplit).
        const bool need_spring = (phi <= 0.0f) || (params.amort.y > 1u);
        float w_spring = need_spring ? row_weight(0.0f) : 1.0f;
        if (w_spring < 1.0f
            && ((a >= 0 && table.kind(a) == body_link) || (b >= 0 && table.kind(b) == body_link))) {
            const Twist ua = respond_unsplit(a, -n, -cross(ra, n)), ub = respond_unsplit(b, n, cross(rb, n));
            const float unsplit =
                dot(-n, ua.linear) + dot(-cross(ra, n), ua.angular) + dot(n, ub.linear) + dot(cross(rb, n), ub.angular);
            if (unsplit > 0 && K[0] != unsplit) {
                w_spring = w_spring * K[0] / (w_spring * K[0] + (1.0f - w_spring) * unsplit);
            }
        }
        const float weight = (phi > 0.0f) ? 1.0f : w_spring;
        rows[o + 5u] = float4(k11 / det, -k01 / det, k00 / det, rebounds ? 1.0f : weight);
        rows[o + 6u] = float4(ln, lt, rebounds ? 1e30f : phi);
        store(&schedule[S_RREST + row], REST == 1u ? as_type<uint>(restitution) : 0u);
        store(&schedule[S_RSPRING + row], as_type<uint>(w_spring));
        if (ANG == 1u) {
            build_angular_rows(o, c, a, b, fa, fb, directions, Ma, Mb);
        }
    }

    // Torsional (about the normal) and rolling (about the tangents) rows: angular-only Jacobians.
    void build_angular_rows(uint o,
                            uint c,
                            int a,
                            int b,
                            float3 fa,
                            float3 fb,
                            thread const float3* directions,
                            thread const Twist* Ma,
                            thread const Twist* Mb) {
        const float4 material = contacts[c * 5u + 3u];
        float KA[9] = {};
        Twist MA[3], MB[3];
        for (uint r = 0; r < 3u; r++) {
            const float3 d = directions[r];
            contact_response(a, b, float3(0), -d, float3(0), d, MA[r], MB[r]);
            store_response(o / ROWS, a, b, response_spin + r * 4u, MA[r], MB[r]);
        }
        for (uint r = 0; r < 3u; r++) {
            for (uint s = 0; s < 3u; s++) {
                KA[r * 3u + s] = dot(-directions[r], MA[s].angular) + dot(directions[r], MB[s].angular);
            }
        }
        const float spin = KA[0] + F_CFM;
        const float r00 = KA[4] + F_CFM + 1e-9f, r01 = 0.5f * (KA[5] + KA[7]), r11 = KA[8] + F_CFM + 1e-9f;
        const float rd = r00 * r11 - r01 * r01;
        rows[o + row_angular] = float4(material.y, material.z, KA[0] > 1e-12f && spin > 0 ? 1.0f / spin : 0.0f, 0);
        rows[o + row_angular + 1u] = rd > 0 && r00 > 0 ? float4(r11 / rd, -r01 / rd, r00 / rd, 0) : float4(0);
        rows[o + row_angular + 2u] = float4(0);
        if (ANG_ART == 1u) {
            // The raw 5 x 5 response over (t1, t2, spin, roll 1, roll 2), upper triangle, for the
            // elliptic friction block.
            Twist JA[5], JB[5], RA[5], RB[5];
            for (uint q = 0; q < 2u; q++) {
                const float3 d = directions[q + 1u];
                JA[q] = Twist{-d, -cross(fa, d)};
                JB[q] = Twist{d, cross(fb, d)};
                RA[q] = Ma[q + 1u];
                RB[q] = Mb[q + 1u];
            }
            for (uint q = 0; q < 3u; q++) {
                JA[q + 2u] = Twist{float3(0), -directions[q]};
                JB[q + 2u] = Twist{float3(0), directions[q]};
                RA[q + 2u] = MA[q];
                RB[q + 2u] = MB[q];
            }
            float H[16] = {};
            uint i = 0u;
            for (uint x = 0; x < 5u; x++) {
                for (uint y = x; y < 5u; y++) {
                    H[i] = dot(JA[x].linear, RA[y].linear) + dot(JA[x].angular, RA[y].angular)
                           + dot(JB[x].linear, RB[y].linear) + dot(JB[x].angular, RB[y].angular);
                    i++;
                }
            }
            for (uint q = 0; q < 4u; q++) {
                rows[o + EO + q] = float4(H[q * 4u], H[q * 4u + 1u], H[q * 4u + 2u], H[q * 4u + 3u]);
            }
            // The spectrum of the block the solve minimizes over, diag(mu) H diag(mu) with its dead
            // rows replaced by identity rows: five eigenvalues, then the eigenvectors, row by row.
            // With it a visit of the block costs a few vector products instead of factorizations.
            const float mu[5] = {rows[o + 2u].w, rows[o + 2u].w, material.y, material.z, material.z};
            float largest = 0;
            uint diagonal[5] = {0u, 5u, 9u, 12u, 14u};
            for (uint k = 0; k < 5u; k++) {
                largest = max(largest, H[diagonal[k]]);
            }
            bool live[5];
            for (uint k = 0; k < 5u; k++) {
                live[k] = mu[k] > 0 && H[diagonal[k]] > 1e-12f * largest;
            }
            float A[25], V[25], values[5];
            i = 0u;
            for (uint x = 0; x < 5u; x++) {
                for (uint y = x; y < 5u; y++) {
                    const float h = (live[x] && live[y]) ? H[i] * mu[x] * mu[y] : (x == y ? 1.0f : 0.0f);
                    A[x * 5u + y] = h;
                    A[y * 5u + x] = h;
                    i++;
                }
            }
            symmetric_eigen5(A, V, values);
            float packed[32] = {};
            for (uint k = 0; k < 5u; k++) {
                packed[k] = values[k];
            }
            for (uint k = 0; k < 25u; k++) {
                packed[5u + k] = V[k];
            }
            for (uint q = 0; q < 8u; q++) {
                rows[o + EO + 4u + q] =
                    float4(packed[q * 4u], packed[q * 4u + 1u], packed[q * 4u + 2u], packed[q * 4u + 3u]);
            }
            rows[o + EO + 12u] = float4(0);
        }
    }

    // The eigenvalues and eigenvectors of a symmetric 5 x 5 matrix by cyclic Jacobi rotations:
    // A = V diag(values) V', with the eigenvectors in V's columns. A is used up.
    static void symmetric_eigen5(thread float* A, thread float* V, thread float* values) {
        for (uint k = 0; k < 25u; k++) {
            V[k] = (k % 6u == 0u) ? 1.0f : 0.0f;
        }
        for (uint sweep = 0; sweep < 8u; sweep++) {
            float off = 0, on = 0;
            for (uint p = 0; p < 5u; p++) {
                on += A[p * 6u] * A[p * 6u];
                for (uint q = p + 1u; q < 5u; q++) {
                    off += A[p * 5u + q] * A[p * 5u + q];
                }
            }
            if (off <= 1e-14f * on) {
                break;
            }
            for (uint p = 0; p < 4u; p++) {
                for (uint q = p + 1u; q < 5u; q++) {
                    const float apq = A[p * 5u + q];
                    if (abs(apq) <= 1e-20f) {
                        continue;
                    }
                    const float theta = (A[q * 6u] - A[p * 6u]) / (2.0f * apq);
                    const float t = (theta >= 0 ? 1.0f : -1.0f) / (abs(theta) + sqrt(theta * theta + 1.0f));
                    const float c = rsqrt(t * t + 1.0f), sn = t * c;
                    for (uint k = 0; k < 5u; k++) {
                        const float akp = A[k * 5u + p], akq = A[k * 5u + q];
                        A[k * 5u + p] = c * akp - sn * akq;
                        A[k * 5u + q] = sn * akp + c * akq;
                    }
                    for (uint k = 0; k < 5u; k++) {
                        const float apk = A[p * 5u + k], aqk = A[q * 5u + k];
                        A[p * 5u + k] = c * apk - sn * aqk;
                        A[q * 5u + k] = sn * apk + c * aqk;
                    }
                    for (uint k = 0; k < 5u; k++) {
                        const float vkp = V[k * 5u + p], vkq = V[k * 5u + q];
                        V[k * 5u + p] = c * vkp - sn * vkq;
                        V[k * 5u + q] = sn * vkp + c * vkq;
                    }
                }
            }
        }
        for (uint k = 0; k < 5u; k++) {
            values[k] = A[k * 6u];
        }
    }

#if FAMILY_STATUS
    // Newton colors one contact block at a time. Its size includes the normal, the friction
    // pair at an eligible anchor, and any angular rows. Patch preparation determines those
    // roles in this substep, even when the broad phase reused the candidate stream.
    uint block_length(uint row, uint c) const {
        const uint o = row * ROWS;
        uint n = 1u;
        const bool friction = (PATCH == 0u || rows[o + PO].w == 2.0f || rows[o + PO].w == 1.0f);
        if (friction) {
            n += 2u;
            if (ANG && (PATCH == 0u || rows[o + PO].w == 1.0f || (as_type<uint>(rows[o + PO + 1u].w) & 1u) == 0u)) {
                n += uint(rows[o + row_angular].x > 0) + 2u * uint(rows[o + row_angular].y > 0);
            }
        }
        if (TORS && contacts[c * 5u + 3u].w > 0) ++n;
        return n;
    }

#endif
    // Lays the rows out by color, after a detection or when a body falls asleep or wakes. Each row
    // takes its contact's color (S_PCOL). The rows of the exact colors go into color order
    // (S_PORD), each color from its start (S_CSTART); the tail follows the last exact color used
    // (S_META + 8), and place_tail fills it in every substep. Each unit learns its last row in
    // that order (S_UTP), where its torsion row is solved. The rows of a pair that is asleep are
    // not solved: they get no place.
    void color_rows(uint worker, uint contact_count, uint units, uint row_total) {
        for (uint c = worker; c < contact_count; c += PWG) {
            store(&schedule[S_ROWOF + c], 0xffffffffu);
        }
        for (uint i = worker; i < NCOL + 2u; i += PWG) {
            atomic_store_explicit(&color_count[i], 0u, memory_order_relaxed);
        }
        for (uint i = worker; i < fill_groups * fill_stride; i += PWG) {
            scan_values[i] = 0u;
        }
        for (uint unit = worker; unit < units; unit += PWG) {
            store(&schedule[S_UTC + unit], 0u);
            store(&schedule[S_UTP + unit], 0u);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = worker; row < row_total; row += PWG) {
            const uint unit = unit_containing(row, units);
            const uint c = contact_of_row(row, unit);
            store(&schedule[S_RUNIT + row], unit);
            store(&schedule[S_RCON + row], c);
            if (c < contact_count) {
                store(&schedule[S_ROWOF + c], row);
            }
            const uint pair = unit_pair(unit);
            if (pair_asleep(int(pair & 0xffffu) - 1, int(pair >> 16) - 1)) {
                store(&schedule[S_PCOL + row], 0u);
                continue;
            }
            const uint color = contact_color(c);
            store(&schedule[S_PCOL + row], color);
            if (color != tail_color) {
                atomic_fetch_add_explicit(&color_count[color], 1u, memory_order_relaxed);
            }
            // (last exact color + 1, contact): the largest is the unit's last row in color order,
            // where its torsion row is solved. A unit with no row of an exact color has it on its
            // last row in the tail.
            const uint key = color == tail_color ? c + 1u : ((color + 1u) << 24) | c;
            atomic_fetch_max_explicit(&schedule[S_UTP + unit], key, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint unit = worker; unit < units; unit += PWG) {
            const uint packed = load(&schedule[S_UTP + unit]);
            store(&schedule[S_UTC + unit], packed >> 24);
            store(&schedule[S_UTP + unit],
                  packed == 0u ? 0xffffffffu
                               : load(&schedule[S_ROWOF + (packed >= (1u << 24) ? packed & 0xffffffu : packed - 1u)]));
        }
        if (worker == 0u) {
            // The exact colors' starts; the tail starts where they end.
            uint start = 0u, used = 0u;
            for (uint color = 0; color < tail_color; color++) {
                const uint n = atomic_load_explicit(&color_count[color], memory_order_relaxed);
                store(&schedule[S_CSTART + color], start);
                atomic_store_explicit(&color_count[color], start, memory_order_relaxed);
                start += n;
                if (n > 0u) {
                    used = color + 1u;
                }
            }
            for (uint color = used; color <= NCOL + 1u; color++) {
                store(&schedule[S_CSTART + color], start);
            }
            store(&schedule[S_META + 1u], used);
            store(&schedule[S_META + 8u], used);
        }
        // Meanwhile the fill groups count the rows of each color in their parts of the rows.
        fill_order(worker, row_total, false);
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each fill group's first position in each color: the color's start, then the rows of
        // that color in the parts before it.
        for (uint color = worker; color < tail_color; color += PWG) {
            uint position = atomic_load_explicit(&color_count[color], memory_order_relaxed);
            for (uint g = 0; g < fill_groups; g++) {
                const uint n = scan_values[g * fill_stride + color];
                scan_values[g * fill_stride + color] = position;
                position += n;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fill_order(worker, row_total, true);
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The rows of the exact colors in color order (S_PORD) are in row order within each color, so
    // the order is a function of the colors alone and not of which thread placed a row first. The
    // momentum step's sums run over the slots in this order.
    //
    // fill_groups SIMD groups (the second onwards: the first holds the worker that sizes the
    // colors; up to eight, as many as scan_values holds counts for) each take a contiguous part of
    // the rows, 32 at a time. A row's place among the rows of its color in those 32 is the number
    // of lower lanes holding the same color. The first call counts each group's rows per color
    // into scan_values; the second places the rows from each group's first position in their
    // color (color_rows sets those in between).
    enum : uint {
        fill_stride = NCOL + 2u,
        fill_room = PWG / 32u - 1u < PWG / fill_stride ? PWG / 32u - 1u : PWG / fill_stride,
        fill_groups = fill_room < 8u ? fill_room : 8u,
    };
    static_assert(fill_groups >= 1u, "the fill groups' counts live in scan_values");
    void fill_order(uint worker, uint row_total, bool place) {
        const uint group = worker / 32u, lane = worker % 32u;
        if (group == 0u || group > fill_groups) return;
        const uint g = group - 1u;
        const uint part = (row_total + fill_groups * 32u - 1u) / (fill_groups * 32u) * 32u;
        const uint begin = min(g * part, row_total), end = min(begin + part, row_total);
        threadgroup uint* counts = scan_values + g * fill_stride;
        for (uint base = begin; base < end; base += 32u) {
            const uint row = base + lane;
            uint color = 0xffffffffu;
            if (row < end) {
                const uint pair = unit_pair(load(&schedule[S_RUNIT + row]));
                const uint candidate = load(&schedule[S_PCOL + row]);
                if (candidate != tail_color && !pair_asleep(int(pair & 0xffffu) - 1, int(pair >> 16) - 1)) {
                    color = candidate;
                }
            }
            uint rank = 0u;
            bool last = true;
            for (ushort j = 0; j < 32; j++) {
                const uint other = simd_shuffle(color, j);
                rank += uint(other == color && j < lane);
                last = last && !(other == color && j > lane);
            }
            if (place && color != 0xffffffffu) {
                const uint slot = counts[color] + rank;
                if (slot < MAXC) {
                    store(&schedule[S_PORD + slot], row);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (color != 0xffffffffu && last) {
                counts[color] += rank + 1u;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Every substep: the tail, after the exact colors and the batches, in row order. Its rows are
    // those of the contacts that were not within their gaps at the detection and are within them
    // now, and the last row of a unit with no row of an exact color, which its torsion row is
    // solved with. The solve
    // takes them one after another (Solve.metal, sweep_colors), so they may share bodies.
    void place_tail(uint worker, uint row_total) {
        const uint tail = load(&schedule[S_META + 8u]);
        const uint start = load(&schedule[S_CSTART + tail]);
        const uint per_thread = (row_total + PWG - 1u) / PWG;
        const uint first = min(worker * per_thread, row_total), end = min(first + per_thread, row_total);
        uint mine = 0u;
        for (uint row = first; row < end; ++row) {
            mine += uint(in_tail(row));
        }
        scan_values[worker] = mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_sum(worker);
        uint slot = start + scan_values[worker] - mine;
        const uint n = scan_values[PWG - 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = first; row < end; ++row) {
            if (in_tail(row)) {
                if (slot < MAXC) store(&schedule[S_PORD + slot], row);
                ++slot;
            }
        }
        for (uint color = tail + 1u + worker; color <= NCOL + 1u; color += PWG) {
            store(&schedule[S_CSTART + color], min(start + n, uint(MAXC)));
        }
        if (worker == 0u) {
            store(&schedule[S_META + 1u], n > 0u ? tail + 1u : tail);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool in_tail(uint row) const {
        if (load(&schedule[S_PCOL + row]) != tail_color) return false;
        if (within_gap(load(&schedule[S_RCON + row]))) return true;
        if (TORS != 1u) return false;
        const uint unit = load(&schedule[S_RUNIT + row]);
        if (row != load(&schedule[S_UTP + unit])) return false;
        // Only keep an inactive torsion-anchor row in the tail if another row of its unit is touching.
        const uint first = unit_start(unit), end = min(first + unit_size(unit), uint(MAXC));
        for (uint r = first; r < end; ++r) {
            if (r != row && within_gap(load(&schedule[S_RCON + r]))) return true;
        }
        return false;
    }


    uint loop_row_count() const {
        uint rows_needed = 0u;
        for (uint k = 0; k < NLOOP; k++) {
            rows_needed += scene_f[SF_LOOP + k * 5u].w > 0.5f ? 2u : 1u;
        }
        return rows_needed;
    }

    // A contact between two links of one articulation: normal and friction over the articulation's
    // generalized coordinates at `slot`, and its torsion row at `torsion_slot` when it has one
    // (dense_torsion; regroup_contacts places them).
    void build_dense_contact(uint c, uint slot, uint torsion_slot, threadgroup float* tg_scratch) {
        device float* art = links.art;
        const Bodies table = bodies();
        const float4 c0 = contacts[c * 5u], c1 = contacts[c * 5u + 1u];
        const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
        const int a = ids.a(), b = ids.b();
        const uint key = ids.words.w;
        const float3 p = c0.xyz, n = c1.xyz;
        const float phi = c0.w;
        const float mu = c1.w;
        const float torsion_radius = TORS == 1u ? contacts[c * 5u + 3u].w : 0.0f;
        float3 t1 = cross(n, float3(1, 0, 0));
        if (dot(t1, t1) < 0.1f) {
            t1 = cross(n, float3(0, 1, 0));
        }
        t1 = normalize(t1);
        const float3 t2 = cross(n, t1);
        const uint articulation = uint(table.articulation(a));
        const uint4 info = links.articulation(articulation);
        const uint o = A_DENSE + slot * DPS;
        device float* J = art + o + DHDR;
        for (uint r = 0; r < 3u; r++) {
            for (uint k = 0; k < info.w; k++) {
                J[r * NDA + k] = 0.0f;
            }
        }
        links.add_point_jacobian(uint(table.link(b)), p, 1.0f, n, t1, t2, info.z, J);
        links.add_point_jacobian(uint(table.link(a)), p, -1.0f, n, t1, t2, info.z, J);
#if OBSERVE
        art[o + DOBS] = float(c);
#endif
        float K[9] = {};
        for (uint r = 0; r < 3u; r++) {
            device float* Jr = J + r * NDA;
            device float* Yr = J + 3u * NDA + r * NDA;
            if (tg_scratch != nullptr) {
                links.solve_generalized_tg(articulation, Jr, Yr, tg_scratch);
            } else {
                links.solve_generalized_device(articulation, Jr, Yr);
            }
            for (uint s = 0; s < 3u; s++) {
                float sum = 0;
                for (uint k = 0; k < info.w; k++) {
                    sum += J[s * NDA + k] * Yr[k];
                }
                K[s * 3u + r] = sum;
            }
        }
#if DENSE_CONE
        links.store3(o + DCONE, float3(K[0], 0.5f * (K[1] + K[3]), 0.5f * (K[2] + K[6])));
        links.store3(o + DCONE + 3u, float3(K[4], 0.5f * (K[5] + K[7]), K[8]));
#endif
        const float scale = max(K[0] + K[4] + K[8], 1e-30f);
        float normal_mass = 0;
        if (K[0] > 1e-6f * scale && K[0] > 1e-12f) {
            normal_mass = 1.0f / (K[0] + F_CFM);
        }
        const float k00 = K[4] + 1e-6f * scale + F_CFM, k01 = 0.5f * (K[5] + K[7]), k11 = K[8] + 1e-6f * scale + F_CFM;
        const float det = k00 * k11 - k01 * k01;
        float bias = contact_bias(phi, a, b);
        const float restitution = contacts[c * 5u + 3u].x;
        bool rebounds = false;
        if (restitution > 0) {
            float closing = 0;
            for (uint k = 0; k < info.w; k++) {
                closing += J[k] * art[A_QD + info.z + k];
            }
            rebounds = restitution_fires(restitution, phi, closing);
            if (rebounds) {
                bias = restitution * closing;
            }
        }
        const float4 warm_impulse = warm_start(c, MAXC + slot);
        const float pull = normal_mass > 0 ? pull_impulse(ids) : 0.0f;
#if ADHESION
        art[o + DADH] = pull;
        const float ln = max(warm_impulse.x, -pull);
#else
        const float ln = warm_impulse.x;
#endif
        float2 lt = float2(dot(warm_impulse.yzw, t1), dot(warm_impulse.yzw, t2));
        const float limit = mu * (ln + pull);
        if (length(lt) > limit) {
            lt *= limit / max(length(lt), 1e-12f);
        }
        art[o] = float(articulation);
        art[o + 1u] = float(key & 0xffffu);
        art[o + 2u] = float(key >> 16);
        art[o + 3u] = mu;
        art[o + 4u] = bias;
        art[o + 5u] = normal_mass;
        art[o + 6u] = k11 / det;
        art[o + 7u] = -k01 / det;
        art[o + 8u] = k00 / det;
        art[o + 9u] = ln;
        art[o + 10u] = lt.x;
        art[o + 11u] = lt.y;
        links.store3(o + 12u, t1);
        links.store3(o + 15u, t2);
        links.store3(o + 18u, n);
        art[o + 21u] = 0;
        art[o + 23u] = REST == 1u ? restitution : 0.0f;
        const float w_spring = row_weight(0.0f);
        art[o + 24u] = rebounds ? 1.0f : (phi > 0.0f ? 1.0f : w_spring);
        art[o + 22u] = rebounds ? 1e30f : phi;
        art[o + 25u] = table.depenetration_cap(a, b);
        art[o + 26u] = w_spring;
        if (dense_torsion(c) && torsion_slot < MAXDENSE) {
            const uint to = A_DENSE + torsion_slot * DPS;
            device float* Jt = art + to + DHDR;
            device float* yt = art + to + DHDR + 3u * NDA;
            for (uint k = 0; k < info.w; k++) {
                Jt[k] = 0.0f;
                Jt[NDA + k] = 0.0f;
            }
            links.add_angular_jacobian(uint(table.link(b)), 1.0f, n, float3(0), info.z, Jt);
            links.add_angular_jacobian(uint(table.link(a)), -1.0f, n, float3(0), info.z, Jt);
            if (tg_scratch != nullptr) {
                links.solve_generalized_tg(articulation, Jt, yt, tg_scratch);
            } else {
                links.solve_generalized_device(articulation, Jt, yt);
            }
            float kt = 0.0f;
            for (uint k = 0; k < info.w; k++) {
                kt += Jt[k] * yt[k];
            }
            // A torsion row the articulation cannot turn belongs to no articulation (NA).
            art[to] = float(kt > 1e-12f ? articulation : uint(NA));
            art[to + 9u] = 0.0f;
            art[to + 10u] = 0.0f;
            art[to + 11u] = 0.0f;
            art[to + 21u] = -1.0f;
            if (kt > 1e-12f) {
                art[to + 3u] = mu;
                art[to + 5u] = 1.0f / (kt + F_CFM);
                art[to + 22u] = torsion_radius;
                art[to + 23u] = float(slot);
            }
        }
    }

    void disable_bilateral(uint slot) {
        const uint row = A_DENSE + slot * DPS;
        links.art[row] = float(NA); // no articulation owns this reserved slot
        links.art[row + 9u] = links.art[row + 10u] = links.art[row + 11u] = 0;
        links.art[row + 21u] = 1.0f;
    }

    // A loop closure: three point rows at the midpoint of the two anchors, plus two alignment rows
    // for a revolute closure. A world parent contributes no dofs.
    void build_loop_closure(uint i, uint first_slot) {
        const float4 L0 = scene_f[SF_LOOP + i * 5u];
        const int parent = int(L0.x);
        const uint child = uint(L0.y), articulation = uint(L0.z);
        const bool revolute = L0.w > 0.5f;
        uint slot = first_slot;
        for (uint k = 0; k < i; k++) {
            slot += scene_f[SF_LOOP + k * 5u].w > 0.5f ? 2u : 1u;
        }
        if (slot + (revolute ? 1u : 0u) >= MAXDENSE) {
            return;
        }
        const float4 parent_frame = scene_f[SF_LOOP + i * 5u + 1u];
        if (parent_frame.w != 0.0f
#if FAMILY_STATUS
            || !load(counters + family_loops + i)
#endif
        ) {
            disable_bilateral(slot);
            if (revolute)
                disable_bilateral(slot + 1u);
            return;
        }
        float3 anchor_parent = parent_frame.xyz;
        float4 rotation_parent = float4(0, 0, 0, 1);
        if (parent >= 0) {
            rotation_parent = links.rotation(uint(parent));
            anchor_parent =
                links.load3(links.block(uint(parent)) + link_origin) + rotate(rotation_parent, anchor_parent);
        }
        const float4 rotation_child = links.rotation(child);
        const float3 anchor_child =
            links.load3(links.block(child) + link_origin) + rotate(rotation_child, scene_f[SF_LOOP + i * 5u + 2u].xyz);
        const float3 midpoint = 0.5f * (anchor_parent + anchor_child);
        const uint4 info = links.articulation(articulation);
        const uint row = A_DENSE + slot * DPS;
        device float* J = links.art + row + DHDR;
        for (uint r = 0; r < 3u; r++) {
            for (uint k = 0; k < info.w; k++) {
                J[r * NDA + k] = 0.0f;
            }
        }
        const float3 ex = float3(1, 0, 0), ey = float3(0, 1, 0), ez = float3(0, 0, 1);
        links.add_point_jacobian(child, midpoint, 1.0f, ex, ey, ez, info.z, J);
        if (parent >= 0) {
            links.add_point_jacobian(uint(parent), midpoint, -1.0f, ex, ey, ez, info.z, J);
        }
        store_bilateral(row, articulation, 3u, params.beta * (anchor_child - anchor_parent) / params.dt);
#if OBSERVE
        links.art[row + DOBS] = -1.0f;
        links.art[row + DOBS + 1u] = parent >= 0 ? float(links.link_body(uint(parent))) : -1.0f;
        links.art[row + DOBS + 2u] = float(links.link_body(child));
        links.store3(row + DOBS + 3u, midpoint);
#endif
        if (revolute) {
            const float3 axis_parent = rotate(rotation_parent, scene_f[SF_LOOP + i * 5u + 3u].xyz);
            const float3 axis_child = rotate(rotation_child, scene_f[SF_LOOP + i * 5u + 4u].xyz);
            float3 e1 = cross(axis_parent, float3(1, 0, 0));
            if (dot(e1, e1) < 1e-6f) {
                e1 = cross(axis_parent, float3(0, 1, 0));
            }
            e1 = normalize(e1);
            const float3 e2 = cross(axis_parent, e1);
            const uint angular_row = A_DENSE + (slot + 1u) * DPS;
            device float* Ja = links.art + angular_row + DHDR;
            for (uint r = 0; r < 2u; r++) {
                for (uint k = 0; k < info.w; k++) {
                    Ja[r * NDA + k] = 0.0f;
                }
            }
            links.add_angular_jacobian(child, 1.0f, e1, e2, info.z, Ja);
            if (parent >= 0) {
                links.add_angular_jacobian(uint(parent), -1.0f, e1, e2, info.z, Ja);
            }
            // The hinge holds a line and may align toward either axis direction.
            const float3 error = cross(axis_parent, axis_child) * (dot(axis_parent, axis_child) < 0 ? -1.0f : 1.0f);
            store_bilateral(angular_row, articulation, 2u,
                            params.beta * float3(dot(e1, error), dot(e2, error), 0) / params.dt);
#if OBSERVE
            links.art[angular_row + DOBS] = -2.0f;
            links.art[angular_row + DOBS + 1u] = links.art[row + DOBS + 1u];
            links.art[angular_row + DOBS + 2u] = links.art[row + DOBS + 2u];
            links.store3(angular_row + DOBS + 3u, e1);
            links.store3(angular_row + DOBS + 6u, e2);
#endif
        }
    }

    // A mimic row: follower rate minus ratio times leader rate, with Baumgarte on the coordinates.
    void build_mimic(uint i, uint slot) {
        if (slot >= MAXDENSE) {
            return;
        }
        const float4 M0 = scene_f[SF_MIMIC + i * 2u], M1 = scene_f[SF_MIMIC + i * 2u + 1u];
        if (M1.w != 0.0f
#if FAMILY_STATUS
            || !load(counters + family_mimics + i)
#endif
        ) {
            disable_bilateral(slot);
            return;
        }
        const uint articulation = uint(M0.x);
        const uint4 info = links.articulation(articulation);
        const uint row = A_DENSE + slot * DPS;
        device float* J = links.art + row + DHDR;
        for (uint k = 0; k < info.w; k++) {
            J[k] = 0.0f;
        }
        J[uint(M0.y)] = 1.0f;
        J[uint(M0.z)] -= M0.w;
        const float phi = links.art[A_Q + uint(M1.x)] - M0.w * links.art[A_Q + uint(M1.y)] - M1.z;
        store_bilateral(row, articulation, 1u, float3(params.beta * phi / params.dt, 0, 0));
#if OBSERVE
        links.art[row + DOBS] = -3.0f; // Mimic is generalized work, reported through the inbound joints.
#endif
    }

    // At a detection, before the candidates are stored (ContactRefresh.metal): groups the sorted
    // contacts into units, one per body pair, reduces each unit's contacts, and gives every contact
    // kept its row. This is the grouping the frame's substeps use: the contact list keeps its
    // shape until the next detection. In S_ROWOF it marks the contacts kept, and every contact
    // inside one articulation, for the refresh stage. Sleeping is ignored here: a pair that is
    // asleep has its unit and rows, which stay inert and unscheduled until it wakes (color_rows).
    // The grouping's first part: the units and where each one's contacts start.
    void open_detection(uint worker) {
        const uint contact_count = min(load(&counters[1]), uint(MAXC));
        group_contacts(worker, contact_count);
        const uint units = unit_total;
        if (worker == 0u) {
            store(&schedule[S_META], units);
            store(&schedule[S_META + 2u], contact_count);
            store(&schedule[S_RHT_FLAG], 0u);
        }
        unit_starts_from_sizes(worker, units);
    }
    void group_detection(uint worker) {
        if (load(&counters[3]) == 0u) {
            return;
        } // no detection this substep
        open_detection(worker);
        for (uint pass = 0; pass < reduce_passes; pass++) {
            if ((CONTACT_REDUCTION != 2 && pass >= 3u && pass <= 5u) || (CONTACT_REDUCTION == 0 && pass == 2u))
                continue;
            reduce_pass(pass, worker, PWG);
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // The units' rows: one per contact kept.
        unit_starts_from_sizes(worker, load(&schedule[S_META]));
    }

    // A substep's prepare, in three parts. `open` is everything up to the rows: sleeping, targets,
    // the articulations, and what follows from which contacts there are. `build_rows` and
    // `build_unit_rows` build each row and each unit's torsion and patch rows; they are plain
    // loops, which a scene of thousands of bodies runs over many threadgroups (prepare_wide).
    // `close` builds the rows inside articulations.
    //
    // Which contacts there are changes only at a detection, which groups them into units and
    // rows once (group_detection). Which of those rows are solved changes only then and when a
    // body falls asleep or wakes, so the rows' order by color is laid out in those substeps alone;
    // the others rebuild the rows' numbers in the same places.
    Share open(uint worker) {
#if FAMILY_STATUS
        const uint candidates = min(load(counters + 1u), uint(MAXC));
        for (uint c = worker; c < candidates; c += PWG) store(counters + FAMILY_STATUS + c, 0u);
        threadgroup_barrier(mem_flags::mem_device);
#endif
        exact_colors = min(load(&schedule[S_META + 7u]), uint(NCOL));
        clear_tables(worker);
        if (worker == 0u) {
            atomic_store_explicit(&islands_changed, 0u, memory_order_relaxed);
        }
        if (SLEEP == 1u) {
            sleep_islands(worker);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool reschedule = publish(worker, (load(&schedule[S_META + 4u]) != 0u
                                                 || atomic_load_explicit(&islands_changed, memory_order_relaxed) != 0u)
                                                    ? 1u
                                                    : 0u)
                                != 0u;
        play_targets(worker);
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = worker; i < NLP; i += PWG) {
            atomic_store_explicit(&joint_sharing[i], 0u, memory_order_relaxed);
        }
        for (uint a = worker; a < NA; a += PWG) {
            prepare_articulation(a);
        }
        if (params.amort.y > 1u) {
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (params.free_speed_limits) {
            gate_free_body_limits(worker);
        }

        mark_closure_links(worker);
        const uint contact_count = min(load(&counters[1]), uint(MAXC));
        const Share share = regroup_contacts(worker, contact_count);
        link_responses(worker);
        const uint units = load(&schedule[S_META]);
        const uint row_total = min(unit_start(units), uint(MAXC));
        if (reschedule) {
            color_rows(worker, contact_count, units, row_total);
            count_batches(worker, row_total);
        }
        place_tail(worker, row_total);
        if (PATCH == 1u) {
            list_patch_units(worker, units);
        }
        return share;
    }
    // The links a closure holds answer it, so they need their responses like the links a contact
    // reaches. They are marked apart (link_needs_response): a closure's impulse is propagated
    // before the contacts' rows act, so it is not one of the rows the links share a sweep with.
    void mark_closure_links(uint worker) {
        const Bodies table = bodies();
        for (uint i = worker; i < NPIN; i += PWG) {
            const float4 head = scene_f[SF_PIN + i * 4u];
            const int a = int(head.x), b = int(head.y);
            if (a >= 0 && table.kind(a) == body_link) {
                atomic_fetch_or_explicit(&link_touched[uint(a)], uint(link_needs_response), memory_order_relaxed);
            }
            if (table.kind(b) == body_link) {
                atomic_fetch_or_explicit(&link_touched[uint(b)], uint(link_needs_response), memory_order_relaxed);
            }
        }
    }

    // What a body's twist takes from a closure's wrench at its centre of mass. The world and a
    // link that nothing can move take nothing. A link answers with its articulation's whole
    // response: the closures of a color share no articulation, and the solve propagates a
    // color's impulses through the articulations before anything else acts on them.
    Twist closure_answer(int body, float3 force, float3 torque) const {
        if (body < 0 || bodies().kind(body) == body_immovable) {
            return Twist{float3(0), float3(0)};
        }
        return respond_unsplit(body, force, torque);
    }

    // A closure's row for this substep (Common.metal, ClosureRecord). Its directions are the
    // world axes for the held points and weld, or the two forbidden hinge directions.
    // An impulse acts on b and, reversed, on a.
    void build_closure(uint i) {
        device float4* row = pins + i * PINR;
        if (row[pin_state].x != 0.0f) {
            return;
        }
        const uint record = SF_PIN + i * 4u;
        const float4 head = scene_f[record];
        if ((uint(head.z) & pin_disabled) != 0u)
            return;
        const int a = int(head.x), b = int(head.y);
        const bool weld = (uint(head.z) & pin_weld) != 0u;
        // A pin can carry an inertia and a damping of its bodies' relative rotation: three angular
        // rows as soft as that impedance, which pull the relative rate toward the share of it the
        // inertia keeps.
        const bool resists = (uint(head.z) & pin_resists_rotation) != 0u;
        const float inertia = scene_f[record + 3u].x;
        const float impedance = inertia + params.dt * scene_f[record + 3u].y;
#if PIN_HINGES
        const bool hinge = (uint(head.z) & pin_hinge) != 0u;
#else
        constexpr bool hinge = false;
#endif
        const uint directions = hinge ? 5u : (weld || resists ? 6u : 3u);
        float4 qa = float4(0, 0, 0, 1);
        const float4 qb = poses[P_BODY + uint(b) * 2u + 1u];
        float3 arm_a = float3(0), point_a = scene_f[record + 1u].xyz;
        if (a >= 0) {
            qa = poses[P_BODY + uint(a) * 2u + 1u];
            arm_a = rotate(qa, point_a);
            point_a = poses[P_BODY + uint(a) * 2u].xyz + arm_a;
        }
        const float3 arm_b = rotate(qb, scene_f[record + 2u].xyz);
        const float3 gap = poses[P_BODY + uint(b) * 2u].xyz + arm_b - point_a;
        // How far b is turned from where the weld holds it, as a rotation vector.
        float3 turn = float3(0);
        if (weld) {
            float4 error = multiply(qb, conjugate(multiply(qa, scene_f[record + 3u])));
            if (error.w < 0.0f) {
                error = -error;
            }
            turn = 2.0f * error.xyz;
        }

#if PIN_HINGES
        float3x3 hingeBasis;
        if (hinge) {
            const float3 localA = scene_f[SF_PIN_AXIS + i * 2u].xyz;
            const float3 localB = scene_f[SF_PIN_AXIS + i * 2u + 1u].xyz;
            hingeBasis = pin_hinge_basis(localA, qa);
            const float3 aAxis = hingeBasis[2], bAxis = rotate(qb, localB);
            const float3 misalignment = cross(aAxis, bAxis) * (dot(aAxis, bAxis) < 0 ? -1.0f : 1.0f);
            turn = float3(dot(hingeBasis[0], misalignment), dot(hingeBasis[1], misalignment), 0);
        }
#endif
        sides = int2(-2);
        multiplicity = float2(1.0f);
        float response[36];
        for (uint k = 0; k < directions; k++) {
            float3 d = float3(0);
            d[k % 3u] = 1.0f;
            const bool linear = k < 3u;
#if PIN_HINGES
            if (hinge && !linear)
                d = hingeBasis[k - 3u];
#endif
            const Twist ma = closure_answer(a, linear ? -d : float3(0), linear ? -cross(arm_a, d) : -d);
            const Twist mb = closure_answer(b, linear ? d : float3(0), linear ? cross(arm_b, d) : d);
            row[pin_answer_a + 2u * k] = float4(ma.linear, 0);
            row[pin_answer_a + 2u * k + 1u] = float4(ma.angular, 0);
            row[pin_answer_b + 2u * k] = float4(mb.linear, 0);
            row[pin_answer_b + 2u * k + 1u] = float4(mb.angular, 0);
            const float3 dv = (mb.linear + cross(mb.angular, arm_b)) - (ma.linear + cross(ma.angular, arm_a));
            const float3 dw = mb.angular - ma.angular;
            for (uint r = 0; r < directions; r++) {
                float value = r < 3u ? dv[r] : dw[r - 3u];
#if PIN_HINGES
                if (hinge && r >= 3u)
                    value = dot(hingeBasis[r - 3u], dw);
#endif
                response[r * 6u + k] = value;
            }
        }
        // A closure is as soft as a fraction of what its bodies answer, which keeps a chain's sag
        // independent of its links' masses.
        float soft[6] = {0, 0, 0, 0, 0, 0};
        for (uint k = 0; k < directions; k++) {
            soft[k] = (resists && k >= 3u ? 1.0f / impedance : F_PIN_GAMMA * response[k * 6u + k]) + F_CFM;
            response[k * 6u + k] += soft[k];
        }
        // Invert the response in place (Gauss-Jordan; it is symmetric and positive).
        float inverse[36];
        for (uint r = 0; r < 6u; r++) {
            for (uint c = 0; c < 6u; c++) {
                inverse[r * 6u + c] = r == c && r < directions ? 1.0f : 0.0f;
            }
        }
        for (uint p = 0; p < directions; p++) {
            const float scale = 1.0f / response[p * 6u + p];
            for (uint c = 0; c < directions; c++) {
                response[p * 6u + c] *= scale;
                inverse[p * 6u + c] *= scale;
            }
            for (uint r = 0; r < directions; r++) {
                if (r == p) {
                    continue;
                }
                const float factor = response[r * 6u + p];
                for (uint c = 0; c < directions; c++) {
                    response[r * 6u + c] -= factor * response[p * 6u + c];
                    inverse[r * 6u + c] -= factor * inverse[p * 6u + c];
                }
            }
        }
        row[0] = float4(arm_a, 0);
        row[1] = float4(arm_b, float(directions));
        // The errors close at the contacts' rate, the linear one no faster than 2 m/s.
        const float rate = params.beta / params.dt;
        row[pin_bias] = float4(gap * min(rate, 2.0f / max(length(gap), 1e-9f)), 0);
        if (resists) {
            const float3 rate_before = start_twist(b).angular - start_twist(a).angular;
            row[pin_bias + 1u] = float4(-rate_before * (inertia / impedance), 1);
        } else {
            row[pin_bias + 1u] = float4(turn * rate, 0);
        }
        for (uint f = 0; f < 36u; f += 4u) {
            row[pin_inverse + f / 4u] = float4(inverse[f], inverse[f + 1u], inverse[f + 2u], inverse[f + 3u]);
        }
        row[pin_soft] = float4(soft[0], soft[1], soft[2], soft[3]);
        row[pin_soft + 1u] = float4(soft[4], soft[5], 0, 0);
    }

    // Every `stride`-th row from `first`.
    void build_rows(uint first, uint stride) {
        const uint row_total = min(unit_start(load(&schedule[S_META])), uint(MAXC));
        if (load(&schedule[S_META + 6u]) != 0u) {
            for (uint row = first; row < row_total; row += stride) {
                const uint unit = load(&schedule[S_RUNIT + row]);
                const uint pair = unit_pair(unit);
                enter_row(row, int(pair & 0xffffu) - 1, int(pair >> 16) - 1);
                build_row(row, unit);
                if (PATCH == 1u) {
                    cache_previous(row, unit);
                    cache_connections(row, unit);
                }
            }
            sides = int2(-2);
            multiplicity = float2(1.0f);
            return;
        }
        for (uint row = first; row < row_total; row += stride) {
            const uint unit = load(&schedule[S_RUNIT + row]);
            build_row(row, unit);
            if (PATCH == 1u) {
                cache_previous(row, unit);
                cache_connections(row, unit);
            }
        }
    }
    // Every `stride`-th unit from `first`: its torsion row, or its friction patches.
    void build_unit_rows(uint first, uint stride, bool patches) {
        if (patches) {
            const uint active = min(load(&schedule[S_PATCH_COUNT]), uint(MAXU));
            for (uint idx = first; idx < active; idx += stride) {
                build_patch(load(&schedule[S_PATCH_ACTIVE + idx]));
            }
        } else {
            const uint units = load(&schedule[S_META]);
            for (uint unit = first; unit < units; unit += stride) {
                build_torsion(unit);
            }
        }
    }
#if FAMILY_STATUS
    // Constraint family budgets. Each world admits rows against its families' caps in a fixed
    // order of priority: its joint rows (limits, drives and dry friction of each dof, then loop
    // closures, mimics and closures), then its contacts in contact order, then velocity limits.
    // Each of the three is a stream of requests: its items are numbered in that order, and an
    // item asks for a width of rows from one family, or for nothing. A stream admits greedily: an
    // item is taken while its width fits what is left of the cap, and a smaller later item may
    // still fit after a larger one did not.
    //
    // The threadgroup admits a stream together: each thread owns a contiguous run of its items.
    // A prefix sum of the widths gives each item its running total, and every item before the
    // first that overflows fits. That item is rejected; what is left of the cap is then less than
    // its width (at most seven rows), so each further round admits the items that fit what is
    // left, up to the next one that does not, and leaves strictly less: a stream takes at most
    // eight rounds, each a prefix sum and a minimum over the threadgroup.
    enum : uint { stream_joints = 0u, stream_contacts = 1u, stream_speeds = 2u };
    // A cached contact request (S_FREQ): width, family, the rejection mark, and the world.
    enum : uint { request_width = 0xfu, request_rejected = 0x80u };

    uint family_owner(int a, int b = -1) const {
#if FAMILY_WORLDS > 1
        const Bodies table = bodies();
        const int owner = table.is_fixed(a) ? b : a;
        return owner < 0 ? 0u : scene_u[SU_FAMILY_OWNER + uint(owner)];
#else
        return 0u;
#endif
    }
    uint articulation_owner(uint a) const { return family_owner(links.link_body(links.articulation(a).x)); }

    uint speed_dofs() const { return VLIM_ON ? uint(ND) : 0u; }
    bool free_speeds() const { return params.free_speed_limits; }
    uint stream_length(uint stream) const {
        if (stream == stream_joints) return 4u * ND + NLOOP + NMIMIC + NPIN;
        if (stream == stream_contacts) return min(load(counters + 1u), uint(MAXC));
        return speed_dofs() + (free_speeds() ? 6u * NB : 0u);
    }
    static uint request(uint family, uint width) { return (family << 4) | width; }

    // What item i of a joint stream asks of `world`: the rows a dof would solve (its lower and
    // upper limits, its drive, its dry friction), a loop closure's, a mimic's or a closure's.
    uint joint_request(uint i, uint world) const {
        if (i < 4u * ND) {
            const uint d = i / 4u, k = i % 4u;
            const float4 limit = links.dof_limit(d);
            const uint link = uint(limit.w), kind = links.link_type(link);
            const uint a = uint(bodies().articulation(links.link_body(link)));
            if (articulation_owner(a) != world || links.node_solve_asleep(int(NB + a))) return 0u;
            if (k < 2u) {
                if (links.art[A_LG + d] <= 0.5f) return 0u;
                const uint ci = A_Q + links.link_coordinate(link);
                float q = links.art[ci + d - links.link_dof(link)];
                float qd = abs(links.art[A_QD + d]);
                bool radial = false;
                const float dt_block = params.dt * float(max(params.amort.y, 1u));
                const float gap = F_JL_GAP + F_JL_SPEED * dt_block * qd;
                const bool active = k == 0u ? ((radial ? limit.x > 0 : limit.x > -1e10f) && q <= limit.x + gap)
                                            : (limit.y < 1e10f && (!radial || limit.y >= 0) && q >= limit.y - gap);
                return active ? request(0u, 1u) : 0u;
            }
            if (k == 2u) {
                return links.dof_drives_as_row(d) && links.dof_has_positive_drive(d) ? request(0u, 1u) : 0u;
            }
            const float friction = links.dof_passive(d).y + (JFL ? links.art[A_JFL + d] : 0.0f);
            return (links.dof_is_scalar(d) || kind == JT_BALL) && friction > 0 ? request(0u, 1u) : 0u;
        }
        i -= 4u * ND;
        if (i < NLOOP) {
            const float4 head = scene_f[SF_LOOP + i * 5u];
            if (family_owner(links.link_body(uint(head.y))) != world) return 0u;
            // A disabled loop emits no rows, so it takes none of the budget.
            const bool live = scene_f[SF_LOOP + i * 5u + 1u].w == 0.0f;
            return live ? request(0u, head.w > 0.5f ? 5u : 3u) : 0u;
        }
        i -= NLOOP;
        if (i < NMIMIC) {
            const uint art = uint(scene_f[SF_MIMIC + 2u * i].x);
            return family_owner(links.link_body(links.articulation(art).x)) == world ? request(0u, 1u) : 0u;
        }
        i -= NMIMIC;
        const float4 head = scene_f[SF_PIN + i * 4u];
        if (family_owner(int(head.x), int(head.y)) != world) return 0u;
        const uint flags = uint(head.z);
        // Nor does a disabled or broken closure.
        const bool live = (flags & pin_disabled) == 0u && pins[i * PINR + pin_state].x == 0.0f;
        return live ? request(0u, (flags & pin_hinge) ? 5u : ((flags & (pin_weld | pin_resists_rotation)) ? 6u : 3u)) : 0u;
    }
    // A joint stream starts by clearing the admissions of every joint row the world owns.
    void clear_joint_admissions(uint worker, uint world) {
        for (uint d = worker; d < ND; d += PWG) {
            const uint a = uint(bodies().articulation(links.link_body(uint(links.dof_limit(d).w))));
            if (articulation_owner(a) == world) store(counters + family_dofs + d, 0u);
        }
        for (uint i = worker; i < NLOOP; i += PWG) {
            if (family_owner(links.link_body(uint(scene_f[SF_LOOP + i * 5u].y))) == world) store(counters + family_loops + i, 0u);
        }
        for (uint i = worker; i < NMIMIC; i += PWG) {
            const uint art = uint(scene_f[SF_MIMIC + 2u * i].x);
            if (family_owner(links.link_body(links.articulation(art).x)) == world) store(counters + family_mimics + i, 0u);
        }
        for (uint i = worker; i < NPIN; i += PWG) {
            const float4 head = scene_f[SF_PIN + i * 4u];
            if (family_owner(int(head.x), int(head.y)) == world) store(counters + family_pins + i, 0u);
        }
    }
    // What item i of a velocity-limit stream asks: two rows of a dof's limit, then of a free
    // body's limit along each axis.
    uint speed_request(uint i, uint world) const {
        if (i < speed_dofs()) {
            const uint link = uint(links.dof_limit(i).w);
            if (family_owner(links.link_body(link)) != world) return 0u;
            if (!links.dof_is_scalar(i) || links.dof_is_fused(i) || links.dof_passive(i).z < 0 ||
                links.art[A_VLG + i] < 0.5f) return 0u;
            return request(0u, 2u);
        }
        i -= speed_dofs();
        const uint b = i / 6u, k = i % 6u;
        const Bodies table = bodies();
        if (table.kind(int(b)) != body_free || table.is_fixed(int(b)) || family_owner(int(b)) != world) return 0u;
        const float4 bounds = table.limits(int(b));
        if ((k < 3 ? bounds.y : bounds.z) <= 0 || links.art[A_VLG + ND + b * 6u + k] < 0.5f) return 0u;
        return request(1u, 2u);
    }
    uint stream_request(uint stream, uint i, uint world) const {
        if (stream == stream_joints) return joint_request(i, world);
        if (stream == stream_speeds) return speed_request(i, world);
        const uint cached = load(&schedule[S_FREQ + i]);
        return (cached & request_width) != 0u && (cached >> 8) == world ? (cached & 0x3fu) : 0u;
    }
    // The decision on one request. A contact's rejection is only marked here and applied once
    // every world is done, because rejecting a row rewrites what its width was read from.
    void decide(uint stream, uint i, bool admitted) {
        if (stream == stream_contacts) {
            if (!admitted) atomic_fetch_or_explicit(&schedule[S_FREQ + i], uint(request_rejected), memory_order_relaxed);
        } else if (stream == stream_speeds) {
            if (!admitted) links.art[i < speed_dofs() ? A_VLG + i : A_VLG + ND + (i - speed_dofs())] = 0;
        } else if (admitted) {
            if (i < 4u * ND) {
                const uint bits[4] = {1u, 2u, family_drive, family_friction};
                atomic_fetch_or_explicit(counters + family_dofs + i / 4u, bits[i % 4u], memory_order_relaxed);
                return;
            }
            i -= 4u * ND;
            if (i < NLOOP) { store(counters + family_loops + i, 1u); return; }
            i -= NLOOP;
            if (i < NMIMIC) { store(counters + family_mimics + i, 1u); return; }
            store(counters + family_pins + (i - NMIMIC), 1u);
        }
    }

    // Exclusive prefix sums of three values over the threadgroup, and their totals; or, with
    // `minimum`, the least of each over the threadgroup (in both results). The SIMD groups'
    // results meet in scan_values.
    template <bool minimum>
    uint3 combine3(uint worker, uint3 value, thread uint3& total) {
        const uint lane = worker % 32u, group = worker / 32u;
        const uint3 inclusive = minimum ? uint3(simd_min(value.x), simd_min(value.y), simd_min(value.z))
            : uint3(simd_prefix_inclusive_sum(value.x), simd_prefix_inclusive_sum(value.y), simd_prefix_inclusive_sum(value.z));
        if (lane == 31u) {
            scan_values[group] = inclusive.x;
            scan_values[32u + group] = inclusive.y;
            scan_values[64u + group] = inclusive.z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint3 before = minimum ? uint3(0xffffffffu) : uint3(0u), all = before;
        for (uint g = 0; g < PWG / 32u; ++g) {
            const uint3 t(scan_values[g], scan_values[32u + g], scan_values[64u + g]);
            if (minimum) {
                all = min(all, t);
            } else {
                all += t;
                if (g < group) before += t;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = all;
        return minimum ? all : before + inclusive - value;
    }

    // Admits one stream of `world` (see above). `used` and `requested` carry the rows of each
    // family (A, F, P) the world's earlier streams took and asked for.
    void admit_stream(uint worker, uint stream, uint world, thread uint3& used, thread uint3& requested) {
        const uint n = stream_length(stream);
        const uint per_thread = (n + PWG - 1u) / PWG;
        const uint first = min(worker * per_thread, n), end = min(first + per_thread, n);
        const uint3 cap(FAMILY_A, FAMILY_F, FAMILY_P);
        uint3 mine(0u), total;
        for (uint i = first; i < end; ++i) {
            const uint r = stream_request(stream, i, world);
            if ((r & request_width) != 0u) mine[r >> 4] += r & request_width;
        }
        combine3<false>(worker, mine, total);
        requested += total;
        uint3 room = cap - used, start(0u);
        bool3 open = total != 0u;
        while (any(open)) {
            // The widths, in each open family from its start, of the items that fit what is left.
            uint3 fitting(0u), sums;
            for (uint i = first; i < end; ++i) {
                const uint r = stream_request(stream, i, world);
                const uint w = r & request_width, f = r >> 4;
                if (w != 0u && open[f] && i >= start[f] && w <= room[f]) fitting[f] += w;
            }
            const uint3 carry = combine3<false>(worker, fitting, sums);
            // The first of them whose running total overflows.
            uint3 running = carry, overflow(0xffffffffu), admitted_before(0u);
            for (uint i = first; i < end; ++i) {
                const uint r = stream_request(stream, i, world);
                const uint w = r & request_width, f = r >> 4;
                if (w == 0u || !open[f] || i < start[f] || w > room[f] || overflow[f] != 0xffffffffu) continue;
                if (running[f] + w > room[f]) {
                    overflow[f] = i;
                    admitted_before[f] = running[f];
                } else {
                    running[f] += w;
                }
            }
            uint3 first_overflow;
            combine3<true>(worker, overflow, first_overflow);
            // Before it, an item is admitted if it fits; it is rejected.
            for (uint i = first; i < end; ++i) {
                const uint r = stream_request(stream, i, world);
                const uint w = r & request_width, f = r >> 4;
                if (w == 0u || !open[f] || i < start[f] || i > first_overflow[f]) continue;
                decide(stream, i, i < first_overflow[f] && w <= room[f]);
            }
            // What is left of each cap: the owner of the overflowing item knows what was admitted before it.
            uint3 owned(0xffffffffu), taken;
            for (uint f = 0; f < 3u; ++f) {
                if (overflow[f] != 0xffffffffu && overflow[f] == first_overflow[f]) owned[f] = admitted_before[f];
            }
            combine3<true>(worker, owned, taken);
            for (uint f = 0; f < 3u; ++f) {
                if (!open[f]) continue;
                if (first_overflow[f] == 0xffffffffu) {
                    room[f] -= sums[f];
                    open[f] = false;
                } else {
                    room[f] -= taken[f];
                    start[f] = first_overflow[f] + 1u;
                }
            }
            // Each decided item was read before its decision; the next round reads past them.
            threadgroup_barrier(mem_flags::mem_device);
        }
        used = cap - room;
    }

    // Reservation follows patch construction because the anchor count determines each
    // block's width. Suppress a rejected row's response while keeping the spring that
    // the geometry pass already established. A later active step can consume it.
    void reject_contact_row(uint row) {
        const uint unit = load(schedule + S_RUNIT + row);
        if (PATCH == 0u) {
            build_row(row, unit);
            return;
        }
        device float4* patch = rows + row * ROWS + PO;
        float4 lever = patch[0];
        const float4 other = patch[1], displacement = patch[2], members = patch[3];
        build_row(row, unit);
        if (lever.w == 2.0f || lever.w == float(patch_carried)) lever.w = float(patch_skipped);
        patch[0] = lever;
        patch[1] = other;
        patch[2] = displacement;
        patch[3] = members;
    }

    // PATCH and angular preparation have assigned each contact its scalar-row cost.
    // Compact dense contacts on the ordinary regroup pass; inactive unit rows keep
    // their stable slot but the solve recognizes their inert bias.
    void reserve_contact_families(uint worker, uint units) {
        const uint count = min(load(counters + 1u), uint(MAXC));
        const uint row_count = min(unit_start(units), uint(MAXC));
        const Bodies table = bodies();
        // Each contact's request, once: its world, family and block width.
        for (uint c = worker; c < count; c += PWG) {
            uint cached = 0u;
            if (within_gap(c)) {
                const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
                const int a = ids.a(), b = ids.b();
                const bool dense = load(schedule + S_CSLOT + c) == class_dense;
                const uint row = load(schedule + S_ROWOF + c);
                if (!pair_asleep(a, b) && (dense || row < row_count)) {
                    const bool linked = (!table.is_fixed(a) && table.kind(a) == body_link)
                                     || (!table.is_fixed(b) && table.kind(b) == body_link);
                    const uint family = dense ? 0u : (FAMILY_PROP ? 2u : (linked ? 0u : 1u));
                    const uint width = dense ? 3u
                                             : block_length(row, c);
                    cached = (family_owner(a, b) << 8) | request(family, width);
                }
            }
            store(&schedule[S_FREQ + c], cached);
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint world = 0; world < FAMILY_WORLDS; ++world) {
            clear_joint_admissions(worker, world);
            threadgroup_barrier(mem_flags::mem_device);
            uint3 used(0u), requested(0u);
            admit_stream(worker, stream_joints, world, used, requested);
            admit_stream(worker, stream_contacts, world, used, requested);
            admit_stream(worker, stream_speeds, world, used, requested);
            if (worker == 0u) {
                for (uint f = 0; f < 3u; f++) {
                    if (used[f] != requested[f]) {
                        atomic_fetch_or_explicit(counters + FAMILY_FLAGS + world, 1u << f, memory_order_relaxed);
                        if (FAMILY_RESPONDS_GLOBAL && world == 0u)
                            atomic_fetch_or_explicit(counters + FAMILY_FLAGS + FAMILY_WORLDS, 1u << f, memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint c = worker; c < count; c += PWG) {
            if ((load(&schedule[S_FREQ + c]) & request_rejected) == 0u) continue;
            store(counters + FAMILY_STATUS + c, 1u);
            if (load(schedule + S_CSLOT + c) != class_dense) reject_contact_row(load(schedule + S_ROWOF + c));
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
#endif
    void close(uint worker, Share share, threadgroup float* dense_scratch, uint dense_scratch_floats) {
        const uint units = load(&schedule[S_META]);
#if FAMILY_STATUS
        reserve_contact_families(worker, units);
        share = regroup_contacts(worker, min(load(counters + 1u), uint(MAXC)));
#endif
        // Dense rows keep fixed slots (contacts in contact order, then loop closures, then mimics,
        // then the contacts' torsion rows in contact order), so the dense sweep order repeats from
        // run to run.
        const uint loop_rows = loop_row_count();
        const uint torsion_base = share.dense_total + loop_rows + NMIMIC;
        if (worker == 0u) {
            store(&schedule[S_META + 3u], torsion_base + share.torsion_total);
        }
        threadgroup_barrier(mem_flags::mem_device);
        // Stage live dense contact records in S_SLOT (free after reduction/patches), then run up to
        // (dense_scratch_floats / (6 * MAXLP)) dense contacts in parallel using on-chip SRAM
        // (falling back to per-articulation device scratch only when 6 * MAXLP exceeds the budget).
        const uint live_dense = min(share.dense_total, uint(MAXDENSE));
        const Bodies table = bodies();
        if (live_dense > 0u) {
            for (uint c = share.first; c < share.end; c++) {
                if (load(&schedule[S_CSLOT + c]) != class_dense || load(&schedule[S_CLOCAL + c]) == 0u) {
                    continue;
                }
                const uint slot = share.dense_slot;
                share.dense_slot++;
                const bool torsion = dense_torsion(c);
                if (slot < MAXDENSE) {
                    const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
                    store(&schedule[S_SLOT + slot * 3u], c);
                    store(&schedule[S_SLOT + slot * 3u + 1u], torsion ? torsion_base + share.torsion_slot : 0xffffffffu);
                    store(&schedule[S_SLOT + slot * 3u + 2u], uint(table.articulation(ids.a())));
                }
                share.torsion_slot += uint(torsion);
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
        const uint slice_stride = 6u * uint(MAXLP);
        const uint tg_workers = (slice_stride > 0u && dense_scratch_floats >= slice_stride)
            ? min(uint(PWG), dense_scratch_floats / slice_stride) : 0u;
        if (live_dense > 0u && tg_workers > 0u) {
            if (worker < tg_workers) {
                threadgroup float* my_scratch = dense_scratch + worker * slice_stride;
                for (uint slot = worker; slot < live_dense; slot += tg_workers) {
                    const uint c = load(&schedule[S_SLOT + slot * 3u]);
                    const uint torsion_slot = load(&schedule[S_SLOT + slot * 3u + 1u]);
                    build_dense_contact(c, slot, torsion_slot, my_scratch);
                }
            }
        }
        if ((live_dense > 0u && tg_workers == 0u) || NLOOP > 0u || NMIMIC > 0u) {
            for (uint a = worker; a < NA; a += PWG) {
                if (tg_workers == 0u) {
                    for (uint slot = 0u; slot < live_dense; slot++) {
                        if (load(&schedule[S_SLOT + slot * 3u + 2u]) == a) {
                            const uint c = load(&schedule[S_SLOT + slot * 3u]);
                            const uint torsion_slot = load(&schedule[S_SLOT + slot * 3u + 1u]);
                            build_dense_contact(c, slot, torsion_slot, nullptr);
                        }
                    }
                }
#if NLOOP > 0
                for (uint i = 0u; i < NLOOP; i++) {
                    if (uint(scene_f[SF_LOOP + i * 5u].z) == a) {
                        build_loop_closure(i, share.dense_total);
                    }
                }
#endif
#if NMIMIC > 0
                for (uint i = 0u; i < NMIMIC; i++) {
                    if (uint(scene_f[SF_MIMIC + i * 2u].x) == a) {
                        build_mimic(i, share.dense_total + loop_rows + i);
                    }
                }
#endif
            }
        }
        for (uint i = worker; i < NPIN; i += PWG) {
            build_closure(i);
        }
    }
    void run(uint worker, threadgroup float* dense_scratch, uint dense_scratch_floats) {
        const Share share = open(worker);
        build_rows(worker, PWG);
        if (PATCH == 1u) {
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            build_unit_rows(worker, PWG, true);
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint units = load(&schedule[S_META]);
            build_large_patches(worker, units, min(unit_start(units), uint(MAXC)), false);
        }
        if (TORS == 1u) {
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            build_unit_rows(worker, PWG, false);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        close(worker, share, dense_scratch, dense_scratch_floats);
    }
};

#if WIDE

// One threadgroup: the parts of a substep's prepare before and after its rows are built, on a
// scene of thousands of bodies, where the host sequences prepare (PrepareStep).
kernel void prepare(const device float4* scene_f [[buffer(0)]],
                    const device uint* scene_u [[buffer(1)]],
                    device float4* poses [[buffer(2)]],
                    device float4* twists [[buffer(3)]],
                    device atomic_uint* counters [[buffer(4)]],
                    device float4* contacts [[buffer(6)]],
                    device atomic_uint* schedule [[buffer(7)]],
                    device float4* rows [[buffer(8)]],
                    device float4* responses [[buffer(13)]],
                    device atomic_uint* warm [[buffer(9)]],
                    device atomic_uint* stats [[buffer(11)]],
                    device float* art [[buffer(10)]],
                    device atomic_uint* body_scratch [[buffer(12)]],
                    device float4* pin_rows [[buffer(19)]],
#if WIDE_BATCHED
                    constant StepParams* parameterPlanes [[buffer(15)]],
#else
                    constant StepParams& params [[buffer(15)]],
#endif
                    constant PrepareStep& step [[buffer(16)]],
                    uint thread_index [[thread_index_in_threadgroup]],
                    uint3 batchGroup [[threadgroup_position_in_grid]],
                    constant ulong* planeStrides [[buffer(20)]]) {
#if WIDE_BATCHED
    // The first block carries the viewer pick. All other worlds share the unpicked block.
    constant StepParams& params = parameterPlanes[min(batchGroup.z, 1u)];
#endif
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], batchGroup.z);
    poses = batch_plane(poses, planeStrides[2], batchGroup.z);
    twists = batch_plane(twists, planeStrides[3], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    contacts = batch_plane(contacts, planeStrides[6], batchGroup.z);
    schedule = batch_plane(schedule, planeStrides[7], batchGroup.z);
    rows = batch_plane(rows, planeStrides[8], batchGroup.z);
    responses = batch_plane(responses, planeStrides[13], batchGroup.z);
    warm = batch_plane(warm, planeStrides[9], batchGroup.z);
    stats = batch_plane(stats, planeStrides[11], batchGroup.z);
    art = batch_plane(art, planeStrides[10], batchGroup.z);
    body_scratch = batch_plane(body_scratch, planeStrides[12], batchGroup.z);
    pin_rows = batch_plane(pin_rows, planeStrides[19], batchGroup.z);
    threadgroup uint scan_values[PWG];
    threadgroup atomic_uint color_count[NCOL + 2u];
    threadgroup uint group_sums[32];
#if BIG
    device atomic_uint* link_touched = body_scratch;
    device atomic_uint* joint_sharing = body_scratch + NBP;
#else
    threadgroup atomic_uint link_touched[NBP];
    threadgroup atomic_uint joint_sharing[NLP];
#endif
    threadgroup uint shared_word;
    threadgroup atomic_uint islands_changed;
    threadgroup uint unit_total;
    threadgroup atomic_uint shared_count;
#if BIG || (PWG + NCOL + 2 + 32 + NBP + NLP) <= 3072
    constexpr uint dense_tg_floats = 4096u;
#else
    constexpr uint dense_tg_floats = 1u;
#endif
    threadgroup float dense_scratch[dense_tg_floats];
    Prepare stage{scene_f,      scene_u,       poses,       twists,
                  counters,     contacts,      schedule,    rows,
                  responses,    warm,          stats,       Articulations{scene_f, scene_u, art, params},
                  params,       scan_values,   color_count, group_sums,
                  link_touched, joint_sharing, shared_word, islands_changed,
                  unit_total,   shared_count};
    stage.pins = pin_rows;
    if (step.part == prepare_open) {
        stage.open(thread_index);
    } else {
        stage.exact_colors = min(load(&schedule[S_META + 7u]), uint(NCOL));
        stage.close(thread_index, stage.regroup_contacts(thread_index, min(load(&counters[1]), uint(MAXC))),
                    dense_scratch, dense_tg_floats);
    }
}

// The warm-start tables' clearing, the rows of a substep, or its units' torsion or patch rows, over step.groups threadgroups: each
// thread takes every (step.groups * wide_threads)-th one, so all are built whatever number of
// threadgroups the host chose. A row is built from its contact and its two bodies alone, and a
// unit's torsion and patches from the unit's own rows.
kernel void prepare_wide(const device float4* scene_f [[buffer(0)]],
                         const device uint* scene_u [[buffer(1)]],
                         device float4* poses [[buffer(2)]],
                         device float4* twists [[buffer(3)]],
                         device atomic_uint* counters [[buffer(4)]],
                         device float4* contacts [[buffer(6)]],
                         device atomic_uint* schedule [[buffer(7)]],
                         device float4* rows [[buffer(8)]],
                         device float4* responses [[buffer(13)]],
                         device atomic_uint* warm [[buffer(9)]],
                         device atomic_uint* stats [[buffer(11)]],
                         device float* art [[buffer(10)]],
                         device atomic_uint* body_scratch [[buffer(12)]],
#if WIDE_BATCHED
                         constant StepParams* parameterPlanes [[buffer(15)]],
#else
                         constant StepParams& params [[buffer(15)]],
#endif
                         constant PrepareStep& step [[buffer(16)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint thread_index [[thread_index_in_threadgroup]],
                         constant ulong* planeStrides [[buffer(20)]]) {
#if WIDE_BATCHED
    constant StepParams& params = parameterPlanes[min(group.z, 1u)];
#endif
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], group.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], group.z);
    poses = batch_plane(poses, planeStrides[2], group.z);
    twists = batch_plane(twists, planeStrides[3], group.z);
    counters = batch_plane(counters, planeStrides[4], group.z);
    contacts = batch_plane(contacts, planeStrides[6], group.z);
    schedule = batch_plane(schedule, planeStrides[7], group.z);
    rows = batch_plane(rows, planeStrides[8], group.z);
    responses = batch_plane(responses, planeStrides[13], group.z);
    warm = batch_plane(warm, planeStrides[9], group.z);
    stats = batch_plane(stats, planeStrides[11], group.z);
    art = batch_plane(art, planeStrides[10], group.z);
    body_scratch = batch_plane(body_scratch, planeStrides[12], group.z);
    threadgroup uint scan_values[PWG];
    threadgroup atomic_uint color_count[NCOL + 2u];
    threadgroup uint group_sums[32];
#if BIG
    device atomic_uint* link_touched = body_scratch;
    device atomic_uint* joint_sharing = body_scratch + NBP;
#else
    threadgroup atomic_uint link_touched[NBP];
    threadgroup atomic_uint joint_sharing[NLP];
#endif
    threadgroup uint shared_word;
    threadgroup atomic_uint islands_changed;
    threadgroup uint unit_total;
    threadgroup atomic_uint shared_count;
    Prepare stage{scene_f,      scene_u,       poses,       twists,
                  counters,     contacts,      schedule,    rows,
                  responses,    warm,          stats,       Articulations{scene_f, scene_u, art, params},
                  params,       scan_values,   color_count, group_sums,
                  link_touched, joint_sharing, shared_word, islands_changed,
                  unit_total,   shared_count};
    stage.exact_colors = min(load(&schedule[S_META + 7u]), uint(NCOL));
    const uint first = group.x * wide_threads + thread_index, stride = step.groups * wide_threads;
    if (step.part == prepare_clear) {
        stage.clear_warm_tables(first, stride);
    } else if (step.part == prepare_rows) {
        stage.build_rows(first, stride);
    } else {
        stage.build_unit_rows(first, stride, step.part == prepare_patches);
    }
}

#else

// One threadgroup of PWG threads.
kernel void prepare(const device float4* scene_f [[buffer(0)]],
                    const device uint* scene_u [[buffer(1)]],
                    device float4* poses [[buffer(2)]],
                    device float4* twists [[buffer(3)]],
                    device atomic_uint* counters [[buffer(4)]],
                    device float4* contacts [[buffer(6)]],
                    device atomic_uint* schedule [[buffer(7)]],
                    device float4* rows [[buffer(8)]],
                    device float4* responses [[buffer(13)]],
                    device atomic_uint* warm [[buffer(9)]],
                    device atomic_uint* stats [[buffer(11)]],
                    device float* art [[buffer(10)]],
                    device atomic_uint* body_scratch [[buffer(12)]],
                    device float4* pin_rows [[buffer(19)]],
                    constant StepParams& params [[buffer(15)]],
                    uint thread_index [[thread_index_in_threadgroup]],
                    uint3 batchGroup [[threadgroup_position_in_grid]],
                    constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], batchGroup.z);
    poses = batch_plane(poses, planeStrides[2], batchGroup.z);
    twists = batch_plane(twists, planeStrides[3], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    contacts = batch_plane(contacts, planeStrides[6], batchGroup.z);
    schedule = batch_plane(schedule, planeStrides[7], batchGroup.z);
    rows = batch_plane(rows, planeStrides[8], batchGroup.z);
    responses = batch_plane(responses, planeStrides[13], batchGroup.z);
    warm = batch_plane(warm, planeStrides[9], batchGroup.z);
    stats = batch_plane(stats, planeStrides[11], batchGroup.z);
    art = batch_plane(art, planeStrides[10], batchGroup.z);
    body_scratch = batch_plane(body_scratch, planeStrides[12], batchGroup.z);
    pin_rows = batch_plane(pin_rows, planeStrides[19], batchGroup.z);
    threadgroup uint scan_values[PWG];
    threadgroup atomic_uint color_count[NCOL + 2u];
    threadgroup uint group_sums[32];
#if BIG
    device atomic_uint* link_touched = body_scratch;
    device atomic_uint* joint_sharing = body_scratch + NBP;
#else
    threadgroup atomic_uint link_touched[NBP];
    threadgroup atomic_uint joint_sharing[NLP];
#endif
    threadgroup uint shared_word;
    threadgroup atomic_uint islands_changed;
    threadgroup uint unit_total;
    threadgroup atomic_uint shared_count;
#if BIG || (PWG + NCOL + 2 + 32 + NBP + NLP) <= 3072
    constexpr uint dense_tg_floats = 4096u;
#else
    constexpr uint dense_tg_floats = 1u;
#endif
    threadgroup float dense_scratch[dense_tg_floats];
    Prepare stage{scene_f,      scene_u,       poses,       twists,
                  counters,     contacts,      schedule,    rows,
                  responses,    warm,          stats,       Articulations{scene_f, scene_u, art, params},
                  params,       scan_values,   color_count, group_sums,
                  link_touched, joint_sharing, shared_word, islands_changed,
                  unit_total,   shared_count};
    stage.pins = pin_rows;
    stage.run(thread_index, dense_scratch, dense_tg_floats);
}

#endif

#if WIDE

// One threadgroup, at a detection on a scene of thousands of bodies, where the host sequences the
// grouping: its first part, and after the reduction's passes (reduce_wide) the rows of the units.
kernel void reduce_detected(const device float4* scene_f [[buffer(0)]],
                            const device uint* scene_u [[buffer(1)]],
                            device float4* poses [[buffer(2)]],
                            device float4* twists [[buffer(3)]],
                            device atomic_uint* counters [[buffer(4)]],
                            device float4* contacts [[buffer(6)]],
                            device atomic_uint* schedule [[buffer(7)]],
                            device float4* rows [[buffer(8)]],
                            device float4* responses [[buffer(13)]],
                            device atomic_uint* warm [[buffer(9)]],
                            device atomic_uint* stats [[buffer(11)]],
                            device float* art [[buffer(10)]],
                            device atomic_uint* body_scratch [[buffer(12)]],
                            constant StepParams& params [[buffer(15)]],
                            constant PrepareStep& step [[buffer(16)]],
                            uint thread_index [[thread_index_in_threadgroup]],
                            uint3 batchGroup [[threadgroup_position_in_grid]],
                            constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], batchGroup.z);
    poses = batch_plane(poses, planeStrides[2], batchGroup.z);
    twists = batch_plane(twists, planeStrides[3], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    contacts = batch_plane(contacts, planeStrides[6], batchGroup.z);
    schedule = batch_plane(schedule, planeStrides[7], batchGroup.z);
    rows = batch_plane(rows, planeStrides[8], batchGroup.z);
    responses = batch_plane(responses, planeStrides[13], batchGroup.z);
    warm = batch_plane(warm, planeStrides[9], batchGroup.z);
    stats = batch_plane(stats, planeStrides[11], batchGroup.z);
    art = batch_plane(art, planeStrides[10], batchGroup.z);
    body_scratch = batch_plane(body_scratch, planeStrides[12], batchGroup.z);
    threadgroup uint scan_values[PWG];
    threadgroup atomic_uint color_count[NCOL + 2u];
    threadgroup uint group_sums[32];
#if BIG
    device atomic_uint* link_touched = body_scratch;
    device atomic_uint* joint_sharing = body_scratch + NBP;
#else
    threadgroup atomic_uint link_touched[NBP];
    threadgroup atomic_uint joint_sharing[NLP];
#endif
    threadgroup uint shared_word;
    threadgroup atomic_uint islands_changed;
    threadgroup uint unit_total;
    threadgroup atomic_uint shared_count;
    Prepare stage{scene_f,      scene_u,       poses,       twists,
                  counters,     contacts,      schedule,    rows,
                  responses,    warm,          stats,       Articulations{scene_f, scene_u, art, params},
                  params,       scan_values,   color_count, group_sums,
                  link_touched, joint_sharing, shared_word, islands_changed,
                  unit_total,   shared_count};
    if (load(&counters[3]) == 0u) {
        return;
    } // no detection this substep
    if (step.part == reduce_group) {
        stage.open_detection(thread_index);
    } else {
        stage.unit_starts_from_sizes(thread_index, load(&schedule[S_META]));
    }
}

// One pass of the reduction (step.part) over step.groups threadgroups: each thread takes every
// (step.groups * wide_threads)-th contact or unit.
kernel void reduce_wide(const device float4* scene_f [[buffer(0)]],
                        const device uint* scene_u [[buffer(1)]],
                        device float4* poses [[buffer(2)]],
                        device float4* twists [[buffer(3)]],
                        device atomic_uint* counters [[buffer(4)]],
                        device float4* contacts [[buffer(6)]],
                        device atomic_uint* schedule [[buffer(7)]],
                        device float4* rows [[buffer(8)]],
                        device float4* responses [[buffer(13)]],
                        device atomic_uint* warm [[buffer(9)]],
                        device atomic_uint* stats [[buffer(11)]],
                        device float* art [[buffer(10)]],
                        device atomic_uint* body_scratch [[buffer(12)]],
                        constant StepParams& params [[buffer(15)]],
                        constant PrepareStep& step [[buffer(16)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint thread_index [[thread_index_in_threadgroup]],
                        constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], group.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], group.z);
    poses = batch_plane(poses, planeStrides[2], group.z);
    twists = batch_plane(twists, planeStrides[3], group.z);
    counters = batch_plane(counters, planeStrides[4], group.z);
    contacts = batch_plane(contacts, planeStrides[6], group.z);
    schedule = batch_plane(schedule, planeStrides[7], group.z);
    rows = batch_plane(rows, planeStrides[8], group.z);
    responses = batch_plane(responses, planeStrides[13], group.z);
    warm = batch_plane(warm, planeStrides[9], group.z);
    stats = batch_plane(stats, planeStrides[11], group.z);
    art = batch_plane(art, planeStrides[10], group.z);
    body_scratch = batch_plane(body_scratch, planeStrides[12], group.z);
    threadgroup uint scan_values[PWG];
    threadgroup atomic_uint color_count[NCOL + 2u];
    threadgroup uint group_sums[32];
#if BIG
    device atomic_uint* link_touched = body_scratch;
    device atomic_uint* joint_sharing = body_scratch + NBP;
#else
    threadgroup atomic_uint link_touched[NBP];
    threadgroup atomic_uint joint_sharing[NLP];
#endif
    threadgroup uint shared_word;
    threadgroup atomic_uint islands_changed;
    threadgroup uint unit_total;
    threadgroup atomic_uint shared_count;
    Prepare stage{scene_f,      scene_u,       poses,       twists,
                  counters,     contacts,      schedule,    rows,
                  responses,    warm,          stats,       Articulations{scene_f, scene_u, art, params},
                  params,       scan_values,   color_count, group_sums,
                  link_touched, joint_sharing, shared_word, islands_changed,
                  unit_total,   shared_count};
    if (load(&counters[3]) == 0u) {
        return;
    } // no detection this substep
    stage.reduce_pass(step.part, group.x * wide_threads + thread_index, step.groups * wide_threads);
}

#else

// One threadgroup of PWG threads, at a detection: groups the contacts and reduces them.
kernel void reduce_detected(const device float4* scene_f [[buffer(0)]],
                            const device uint* scene_u [[buffer(1)]],
                            device float4* poses [[buffer(2)]],
                            device float4* twists [[buffer(3)]],
                            device atomic_uint* counters [[buffer(4)]],
                            device float4* contacts [[buffer(6)]],
                            device atomic_uint* schedule [[buffer(7)]],
                            device float4* rows [[buffer(8)]],
                            device float4* responses [[buffer(13)]],
                            device atomic_uint* warm [[buffer(9)]],
                            device atomic_uint* stats [[buffer(11)]],
                            device float* art [[buffer(10)]],
                            device atomic_uint* body_scratch [[buffer(12)]],
#if REDUCE_RUNS
                            const device ReductionKey* keys [[buffer(14)]],
#endif
                            constant StepParams& params [[buffer(15)]],
                            uint thread_index [[thread_index_in_threadgroup]],
                            uint3 batchGroup [[threadgroup_position_in_grid]],
                            constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], batchGroup.z);
    poses = batch_plane(poses, planeStrides[2], batchGroup.z);
    twists = batch_plane(twists, planeStrides[3], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    contacts = batch_plane(contacts, planeStrides[6], batchGroup.z);
    schedule = batch_plane(schedule, planeStrides[7], batchGroup.z);
    rows = batch_plane(rows, planeStrides[8], batchGroup.z);
    responses = batch_plane(responses, planeStrides[13], batchGroup.z);
    warm = batch_plane(warm, planeStrides[9], batchGroup.z);
    stats = batch_plane(stats, planeStrides[11], batchGroup.z);
    art = batch_plane(art, planeStrides[10], batchGroup.z);
    body_scratch = batch_plane(body_scratch, planeStrides[12], batchGroup.z);
    threadgroup uint scan_values[PWG];
    threadgroup atomic_uint color_count[NCOL + 2u];
    threadgroup uint group_sums[32];
#if BIG
    device atomic_uint* link_touched = body_scratch;
    device atomic_uint* joint_sharing = body_scratch + NBP;
#else
    threadgroup atomic_uint link_touched[NBP];
    threadgroup atomic_uint joint_sharing[NLP];
#endif
    threadgroup uint shared_word;
    threadgroup atomic_uint islands_changed;
    threadgroup uint unit_total;
    threadgroup atomic_uint shared_count;
    Prepare stage{scene_f,      scene_u,       poses,       twists,
                  counters,     contacts,      schedule,    rows,
                  responses,    warm,          stats,       Articulations{scene_f, scene_u, art, params},
                  params,       scan_values,   color_count, group_sums,
                  link_touched, joint_sharing, shared_word, islands_changed,
                  unit_total,   shared_count};
#if REDUCE_RUNS
    if (load(counters + 3u) == 0u)
        return;
    if (load(counters + 14u) == 0u) {
        keys = batch_const_plane(keys, planeStrides[14], batchGroup.z);
        const device uint* survivors = reinterpret_cast<const device uint*>(keys + MAXC);
        stage.open_detection(thread_index);
        const uint units = load(schedule + S_META), count = load(schedule + S_META + 2u);
        stage.reduce_pass(0u, thread_index, PWG);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint unit = thread_index; unit < units; unit += PWG) {
            const uint start = stage.unit_start(unit);
            const uint end = min(start + stage.unit_size(unit), uint(MAXC));
            uint kept = 0u;
            store(schedule + S_OSTART + unit, start);
            for (uint p = start; p < end; ++p) {
                const uint c = load(schedule + S_CORDER + p);
                if (survivors[c] != 0u) {
                    store(schedule + S_KEPT + start + kept++, c);
                    store(schedule + S_ROWOF + c, 1u);
                }
            }
            store(schedule + S_USIZE + unit, kept);
        }
        for (uint c = thread_index; c < count; c += PWG) {
            if (load(schedule + S_CSLOT + c) == Prepare::class_dense)
                store(schedule + S_ROWOF + c, 1u);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        stage.unit_starts_from_sizes(thread_index, units);
        return;
    }
#endif
    stage.group_detection(thread_index);
}

#endif
