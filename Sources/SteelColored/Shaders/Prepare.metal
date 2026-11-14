// Stage 6: everything the solve needs, built from the sorted contacts in one threadgroup.
//
// In order: articulation kinematics and factorization, sleep islands, body-pair contact reduction,
// contact units (runs of contacts of one body pair) and their greedy colors, then one row record
// per contact with its normal, tangents, effective masses, bias and warm-start impulse, friction
// patches and anchors, and the dense rows of joints and same-articulation contacts.

constant float3 reduction_bins[20] = {
    float3(-0.57095543f, 0.75026579f, 0.33333337f), float3(-0.64404845f, 0.17218052f, 0.74535593f),
    float3(-0.86918069f, -0.36525859f, 0.33333330f), float3(-0.93522697f, -0.11932883f, -0.33333339f),
    float3(-0.75091368f, 0.57010308f, -0.33333336f), float3(0.36427171f, 0.86959472f, -0.33333337f),
    float3(-0.17291149f, 0.64385240f, -0.74535609f), float3(0.47113684f, 0.47167205f, 0.74535599f),
    float3(0.11826704f, 0.93536185f, 0.33333335f), float3(0.17291155f, -0.64385245f, 0.74535603f),
    float3(0.0f, 0.0f, 1.0f), float3(-0.11826707f, -0.93536184f, -0.33333335f),
    float3(-0.36427169f, -0.86959473f, 0.33333337f), float3(0.0f, 0.0f, -1.0f),
    float3(-0.47113677f, -0.47167196f, -0.74535609f), float3(0.93522695f, 0.11932898f, 0.33333339f),
    float3(0.75091367f, -0.57010306f, 0.33333340f), float3(0.57095545f, -0.75026579f, -0.33333334f),
    float3(0.64404840f, -0.17218051f, -0.74535597f), float3(0.86918063f, 0.36525872f, -0.33333332f)};

// A twist or a wrench at a body's centre of mass.
struct Twist { float3 linear, angular; };
// A contact's reduction key: (smaller group, larger group, direction bin and cell), its position in
// the bin's plane, signed gap and a 31-bit identity of the position.
struct ReductionKey { uint3 group; float2 position; float gap; uint identity; };

// Maps floats to unsigned integers that sort the same way.
static inline uint sortable(float f) {
    const uint i = as_type<uint>(f);
    return i ^ (((i >> 31) != 0u ? 0xffffffffu : 0u) | 0x80000000u);
}

struct Prepare {
    const device float4* scene_f;
    const device uint* scene_u;
    device float4* poses;
    device float4* twists;
    device atomic_uint* counters;
    device float4* contacts;
    device atomic_uint* schedule;
    device float4* rows;
    device atomic_uint* warm;
    Articulations links;
    constant StepParams& params;
    // Shared by the threadgroup.
    threadgroup uint* unit_key;                 // per walk slot: the two bodies, or all ones to skip
    threadgroup uint* unit_color;
    threadgroup uint* body_colors;              // per body: the colors its units use, NCOLW words
    threadgroup uint* scan_values;              // one per thread
    threadgroup atomic_uint* color_count;       // per color, then the tail and one spare
    threadgroup uint* group_sums;               // prefix-sum scratch, one per SIMD group
    threadgroup atomic_uint* link_touched;      // per body: a contact reaches this link
    threadgroup atomic_uint* joint_sharing;     // per link: contact-bearing links below its joint
    threadgroup uint& shared_word;
    threadgroup atomic_uint& islands_changed;
    threadgroup uint& unit_total;
    threadgroup uint& walk_total;
    threadgroup uint& contact_total;
    threadgroup uint2& overflow_range;

    Bodies bodies() const { return Bodies{scene_f}; }
    device float* art() const { return links.art; }

    void sync() const { threadgroup_barrier(mem_flags::mem_threadgroup); }
    void sync_device() const { threadgroup_barrier(mem_flags::mem_device); }
    // A value written by one thread, read by all after a barrier.
    uint publish(uint thread, uint value) {
        sync();
        if (thread == 0u) { shared_word = value; }
        sync();
        return shared_word;
    }

    // Greedy first-fit edge coloring: the lowest color neither body uses, which both then hold.
    // World geometry (a negative body) never conflicts. NCOL means every color is taken.
    uint first_free_color(int a, int b) {
        for (uint w = 0; w < NCOLW; w++) {
            uint used = 0u;
            if (a >= 0) { used |= body_colors[uint(a) * NCOLW + w]; }
            if (b >= 0) { used |= body_colors[uint(b) * NCOLW + w]; }
            if (used != 0xffffffffu) {
                const uint k = ctz(~used);
                if (a >= 0) { body_colors[uint(a) * NCOLW + w] |= 1u << k; }
                if (b >= 0) { body_colors[uint(b) * NCOLW + w] |= 1u << k; }
                return w * 32u + k;
            }
        }
        return NCOL;
    }
    // Color unit_key[0 ..< n] in order, on one thread: the walk keeps a unit's points and a body's
    // units together, so its dependency chains are long and parallel rounds would cost more
    // barriers than they save.
    void color_in_order(uint thread, uint n) {
        sync();
        if (thread == 0u) {
            for (uint i = 0; i < n; i++) {
                const uint key = unit_key[i];
                if (key != 0xffffffffu) { unit_color[i] = first_free_color(int(key & 0xffffu) - 1, int(key >> 16) - 1); }
            }
        }
        sync();
    }

    // Inclusive prefix sum of scan_values over the threadgroup: one SIMD prefix sum per group, then
    // one over the group totals.
    void prefix_sum(uint thread) {
        const uint inclusive = simd_prefix_inclusive_sum(scan_values[thread]);
        if (thread % 32u == 31u) { group_sums[thread / 32u] = inclusive; }
        sync();
        if (thread < 32u) {
            const uint total = thread < PWG / 32u ? group_sums[thread] : 0u;
            group_sums[thread] = simd_prefix_exclusive_sum(total);
        }
        sync();
        scan_values[thread] = inclusive + group_sums[thread / 32u];
        sync();
    }

    // Twist change of a body for a wrench at its centre of mass. Links use the tree response with
    // Steel's split term.
    Twist respond(int body, float3 force, float3 torque) const {
        if (body < 0) { return Twist{float3(0), float3(0)}; }
        const Bodies table = bodies();
        if (table.kind(body) == body_free) {
            const float3x3 R = rotation_matrix(poses[P_BODY + uint(body) * 2u + 1u]);
            return Twist{force * table.inverse_mass(body), R * (table.inverse_inertia(body) * (transpose(R) * torque))};
        }
        return respond_link(links.block(uint(table.link(body))) + link_response, force, torque);
    }
    // As respond, with a link's exact (unsplit) tree response.
    Twist respond_unsplit(int body, float3 force, float3 torque) const {
        if (body < 0 || bodies().kind(body) != body_link) { return respond(body, force, torque); }
        return respond_link(links.block(uint(bodies().link(body))) + link_response_unsplit, force, torque);
    }
    Twist respond_link(uint matrix, float3 force, float3 torque) const {
        const float x[6] = {force.x, force.y, force.z, torque.x, torque.y, torque.z};
        float o[6] = {};
        for (uint r = 0; r < 6u; r++) {
            float s = 0;
            for (uint c = 0; c < 6u; c++) { s += links.art[matrix + r * 6u + c] * x[c]; }
            o[r] = s;
        }
        return Twist{float3(o[0], o[1], o[2]), float3(o[3], o[4], o[5])};
    }
    // A body's twist at the start of the step.
    Twist start_twist(int body) const {
        if (body < 0) { return Twist{float3(0), float3(0)}; }
        const uint kind = bodies().kind(body);
        if (kind == body_free) { return Twist{twists[uint(body) * 2u].xyz, twists[uint(body) * 2u + 1u].xyz}; }
        if (kind == body_link) {
            const uint o = links.block(uint(bodies().link(body))) + link_velocity;
            return Twist{links.load3(o + 3u), links.load3(o)};
        }
        return Twist{float3(0), float3(0)};
    }

    uint contact_feature(uint contact) const {
        const float4 ids = contacts[contact * 5u + 2u];
        return uint(ids.z) | (uint(ids.w) << 16);
    }
    // Steel's rule: a contact rebounds when it closes faster than the restitution threshold and is
    // at the surface, or reaches it this step.
    bool restitution_fires(float restitution, float phi, float normal_speed) const {
        if (REST == 0u || restitution <= 0 || normal_speed >= -F_REST_SPEED) { return false; }
        return phi <= 1e-6f || phi + params.dt * normal_speed <= 1e-6f;
    }

    // A bilateral dense block at offset o of art: `count` unclamped rows of J, their responses
    // Y = H^-1 J^T, effective masses and right-hand sides.
    void store_bilateral(uint o, uint articulation, thread const float* J, uint count, float3 rhs) {
        device float* art = links.art;
        const uint4 info = links.articulation(articulation);
        for (uint r = 0; r < count; r++) {
            float tau[NDA] = {};
            float y[NDA] = {};
            for (uint k = 0; k < info.w; k++) { tau[k] = J[r * NDA + k]; }
            links.solve_generalized(articulation, tau, y);
            float diagonal = 0;
            for (uint k = 0; k < info.w; k++) {
                art[o + DHDR + r * NDA + k] = J[r * NDA + k];
                art[o + DHDR + 3u * NDA + r * NDA + k] = y[k];
                diagonal += J[r * NDA + k] * y[k];
            }
            art[o + 5u + r] = diagonal > 1e-12f ? 1.0f / diagonal : 0.0f;
        }
        art[o] = float(articulation); art[o + 1u] = 0; art[o + 2u] = 0;
        art[o + 4u] = rhs.x; art[o + 22u] = rhs.y; art[o + 23u] = rhs.z;
        art[o + 9u] = 0; art[o + 10u] = 0; art[o + 11u] = 0;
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
            if (parent == r) { break; }
            r = parent;
        }
        return r;
    }
    void sleep_islands(uint thread) {
        device float* art = links.art;
        const Bodies table = bodies();
        const uint nodes = NB + NA;
        for (uint n = thread; n < nodes; n += PWG) { store(&schedule[S_UF + n], n); store(&schedule[S_UFF + n], 0u); }
        if (thread == 0u) { store(&schedule[S_META + 5u], 0u); }
        sync_device(); sync();
        const uint count = min(load(&counters[1]), uint(MAXC));
        for (uint c = thread; c < count; c += PWG) {
            const float4 ids = contacts[c * 5u + 2u];
            const int na = links.node_of(int(ids.x)), nb = links.node_of(int(ids.y));
            if ((na < 0 || nb < 0) && max(na, nb) >= 0 && contacts[c * 5u].w <= 1e-5f) {
                atomic_fetch_or_explicit(&schedule[S_UFF + uint(max(na, nb))], 1u, memory_order_relaxed);  // rests on static geometry
            }
        }
        while (true) {
            if (thread == 0u) { atomic_store_explicit(&islands_changed, 0u, memory_order_relaxed); }
            sync_device(); sync();
            for (uint c = thread; c < count; c += PWG) {
                const float4 ids = contacts[c * 5u + 2u];
                const int na = links.node_of(int(ids.x)), nb = links.node_of(int(ids.y));
                if (na < 0 || nb < 0) { continue; }
                const uint ra = island_root(uint(na)), rb = island_root(uint(nb));
                if (ra != rb) {
                    atomic_fetch_min_explicit(&schedule[S_UF + max(ra, rb)], min(ra, rb), memory_order_relaxed);
                    atomic_store_explicit(&islands_changed, 1u, memory_order_relaxed);
                }
            }
            sync_device(); sync();
            for (uint n = thread; n < nodes; n += PWG) { store(&schedule[S_UF + n], island_root(n)); }
            sync_device();
            if (publish(thread, atomic_load_explicit(&islands_changed, memory_order_relaxed)) == 0u) { break; }
        }
        for (uint n = thread; n < nodes; n += PWG) {
            bool moving = false, fixed = false, veto = false;
            if (n < NB) {
                if (table.kind(int(n)) != body_free) { continue; }
                if (art[A_SLP + n * 4u + 1u] < 0.5f) {
                    moving = length(twists[n * 2u].xyz) > F_SLEEP_LIN || length(twists[n * 2u + 1u].xyz) > F_SLEEP_ANG;
                }
                veto = params.pick_target.w > 0.5f && uint(params.pick_local.w) == n;
            } else {
                const uint4 info = links.articulation(n - NB);
                fixed = links.link_type(info.x) != JT_FREE;
                for (uint k = 0; k < info.y; k++) {
                    const uint link = info.x + k;
                    const Spatial v = links.load_spatial(links.block(link) + link_velocity);
                    if (art[A_SLP + n * 4u + 1u] < 0.5f && (length(v.linear) > F_SLEEP_LIN || length(v.angular) > F_SLEEP_ANG)) { moving = true; }
                    if (params.pick_target.w > 0.5f && uint(params.pick_local.w) == uint(links.link_body(link))) { veto = true; }
                }
                for (uint d = info.z; d < info.z + info.w; d++) { const float4 drive = links.dof_drive(d); if (drive.y > 0 || drive.z > 0) { veto = true; } }
                if (links.has_constraint(n - NB)) { veto = true; }
            }
            const uint flags = (fixed ? 1u : 0u) | ((moving || veto) ? 2u : 0u) | (load(&schedule[S_UFF + n]) & 1u);
            atomic_fetch_or_explicit(&schedule[S_UFF + load(&schedule[S_UF + n])], flags, memory_order_relaxed);
        }
        sync_device(); sync();
        // Ages reset in vetoed or unsupported islands and otherwise grow to the quiet time.
        for (uint n = thread; n < nodes; n += PWG) {
            if (n < NB && table.kind(int(n)) != body_free) { continue; }
            const uint root = load(&schedule[S_UF + n]);
            const uint flags = load(&schedule[S_UFF + root]);
            float age = art[A_SLP + n * 4u];
            if ((flags & 2u) != 0u || (flags & 1u) == 0u) { age = 0; } else { age = min(age + params.dt, F_SLEEP_TIME); }
            art[A_SLP + n * 4u] = age;
            if (age < F_SLEEP_TIME) { atomic_fetch_or_explicit(&schedule[S_UFF + root], 4u, memory_order_relaxed); }
        }
        sync_device(); sync();
        for (uint n = thread; n < nodes; n += PWG) {
            if (n < NB && table.kind(int(n)) != body_free) { continue; }
            const bool asleep = (load(&schedule[S_UFF + load(&schedule[S_UF + n])]) & 4u) == 0u;
            art[A_SLP + n * 4u + 1u] = asleep ? 1.0f : 0.0f;
            if (asleep) { fetch_add(&schedule[S_META + 5u], 1u); }
        }
    }

    // Body-pair contact reduction (Newton's ContactReductionConfig with body pairs, no hysteresis).
    // Contacts of a body pair are grouped by the shapes' reduction groups, the direction bin of the
    // normal and a cell of the position in that bin's plane; each group keeps its extremes.
    ReductionKey reduction_key(uint contact) const {
        const float4 c0 = contacts[contact * 5u], c1 = contacts[contact * 5u + 1u];
        const float4 ids = contacts[contact * 5u + 2u], c4 = contacts[contact * 5u + 4u];
        const int a = int(ids.x), b = int(ids.y);
        const uint ga = uint(c4.z), gb = uint(c4.w);
        const float3 normal = gb < ga ? -c1.xyz : c1.xyz;
        const int reference = a >= 0 ? a : b;
        float3 origin = float3(0);
        if (reference >= 0) {
            const float4 q = poses[P_BODY + uint(reference) * 2u + 1u];
            origin = poses[P_BODY + uint(reference) * 2u].xyz - rotate(q, bodies().centre_local(reference));
        }
        uint bin = 0u;
        float best = -2.0f;
        for (uint i = 0; i < 20u; i++) { const float d = dot(normal, reduction_bins[i]); if (d > best) { best = d; bin = i; } }
        const float3 axis = reduction_bins[bin];
        const float3 seed = abs(axis.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0);
        const float3 u = normalize(seed - dot(seed, axis) * axis), v = cross(axis, u);
        const float3 x = c0.xyz - origin;
        const float2 position = float2(dot(x, u), dot(x, v));
        const uint cx = uint(int(clamp(floor(position.x / F_BP_CELL + 0.5f), -31.0f, 31.0f)) + 31);
        const uint cy = uint(int(clamp(floor(position.y / F_BP_CELL + 0.5f), -31.0f, 31.0f)) + 31);
        const uint qx = uint(int(clamp(floor(position.x * 2000.0f), -32768.0f, 32767.0f)) + 32768);
        const uint qy = uint(int(clamp(floor(position.y * 2000.0f), -8192.0f, 8191.0f)) + 8192);
        return ReductionKey{uint3(min(ga, gb), max(ga, gb), bin | (cx << 5) | (cy << 11)), position, c0.w, (qx << 15) | (qy << 1) | 1u};
    }
    // The packed (score, identity) of slot q for a contact: slots 0-5 are the extremes along six
    // directions 60 degrees apart, 6 the deepest, 7-12 the extremes over touching contacts
    // (gap <= 0). Zero when the contact does not enter the slot.
    uint2 reduction_score(ReductionKey key, uint q) const {
        if (q == 6u) { return uint2(sortable(-key.gap), key.identity); }
        if (q > 6u && key.gap > 0) { return uint2(0u); }
        const float angle = float(q > 6u ? q - 7u : q) * 1.0471975511965976f;
        return uint2(sortable(dot(key.position, float2(cos(angle), sin(angle)))), key.identity);
    }

    // Schedule tables (in `schedule`): per unit its first row (S_USTART), size (S_USIZE) and body
    // pair key (S_UKEY); S_OSTART and S_KEPT map a unit's rows back to their contacts.
    uint unit_start(uint unit) const { return load(&schedule[S_USTART + unit]); }
    uint unit_size(uint unit) const { return load(&schedule[S_USIZE + unit]); }
    uint unit_pair(uint unit) const { return load(&schedule[S_UKEY + unit]); }

    // A contact unit's rows as Steel counts them: the contact row, its sliding pair unless it
    // carries no friction (a patch member), and its angular rows.
    uint row_count(uint row) const {
        const uint o = row * ROWS;
        uint n = 1u;
        const bool member = EXTRA == 1u && rows[o + PO].w == 0;
        if (rows[o + 2u].w > 0 && !member) { n += 2u; }
        if (ANG == 1u && (rows[o + 19u].x > 0 || rows[o + 19u].y > 0)) { n += 3u; }
        return min(n, 7u);
    }
    // The unit whose rows include position p: the last unit starting at or before p.
    uint unit_containing(uint p, uint units) const {
        uint lo = 0u, hi = units;
        for (uint it = 0; it < 32u && hi - lo > 1u; it++) {
            const uint mid = (lo + hi) / 2u;
            if (unit_start(mid) <= p) { lo = mid; } else { hi = mid; }
        }
        return lo;
    }
    // The unshared friction coefficients of a contact's two shapes, in body-pair order.
    float2 shape_friction(uint contact) const { return contacts[MAXC * 5u + contact].xy; }
    uint contact_pair(uint contact) const {
        const float4 ids = contacts[contact * 5u + 2u];
        return uint(int(ids.x) + 1) | (uint(int(ids.y) + 1) << 16);
    }
    bool pair_asleep(int a, int b) const {
        if (SLEEP == 0u) { return false; }
        const int na = links.node_of(a), nb = links.node_of(b);
        return (na < 0 || links.node_asleep(na)) && (nb < 0 || links.node_asleep(nb));
    }

    // Contact torsion: one spin row per articulated unit, about the normal of its touching coplanar
    // cluster, budgeted by r * (mu * N - sliding). Its header lives in the unit's first row:
    // (response of a linear, mu), (of a angular, 1/K), (of b linear, spin impulse), (of b angular, r),
    // (normal, member).
    void build_torsion(uint unit) {
        const uint first = unit_start(unit);
        const uint n = min(unit_size(unit), MAXC - min(first, uint(MAXC)));
        if (n == 0u) { return; }
        const uint pair = unit_pair(unit);
        const int a = int(pair & 0xffffu) - 1, b = int(pair >> 16) - 1;
        const uint L = first * ROWS;
        const Bodies table = bodies();
        const bool articulated = (a >= 0 && table.kind(a) >= 2u) || (b >= 0 && table.kind(b) >= 2u);
        uint seed = first;
        for (uint i = first; i < first + n; i++) { if (rows[i * ROWS + 1u].w < rows[seed * ROWS + 1u].w) { seed = i; } }
        const float3 normal = rows[seed * ROWS].xyz, point = rows[seed * ROWS + TO + 4u].xyz;
        float radius = 0;
        for (uint i = first; i < first + n; i++) {
            const uint o = i * ROWS;
            const bool member = articulated && rows[o + 6u].w <= 0 && dot(rows[o].xyz, normal) >= 0.995f
                && abs(dot(rows[o + TO + 4u].xyz - point, normal)) <= 0.002f;
            if (member) { radius = max(radius, rows[o + TO + 3u].w); }
            rows[o + TO + 4u].w = member ? 1.0f : 0.0f;
        }
        const float mu = rows[seed * ROWS + 2u].w;
        if (radius <= 0 || mu <= 0) { rows[L + TO] = float4(0); return; }
        const Twist Ma = respond(a, float3(0), -normal), Mb = respond(b, float3(0), normal);
        const float k = dot(-normal, Ma.angular) + dot(normal, Mb.angular);
        const float lead = rows[L + TO + 4u].w;
        rows[L + TO] = float4(Ma.linear, mu);
        rows[L + TO + 1u] = float4(Ma.angular, k > 1e-12f ? 1.0f / (k + F_CFM) : 0.0f);
        rows[L + TO + 2u] = float4(Mb.linear, 0);
        rows[L + TO + 3u] = float4(Mb.angular, radius);
        rows[L + TO + 4u] = float4(normal, lead);
    }

    // Persistent friction patches. A unit's coplanar contacts with agreeing normals and materials
    // form a region; the region's friction acts at one or two anchors that share its load, and each
    // anchor carries its tangential displacement and impulse from the matching anchor of the
    // previous step.
    void build_patch(uint unit) {
        const uint first_row = unit_start(unit);
        const uint n = min(unit_size(unit), MAXC - min(first_row, uint(MAXC)));
        if (n == 0u) { return; }
        const uint end = first_row + n;
        const uint pair = unit_pair(unit);
        const int a = int(pair & 0xffffu) - 1, b = int(pair >> 16) - 1;
        float3 ca = float3(0), cb = float3(0);
        float4 qa = float4(0, 0, 0, 1);
        if (a >= 0) { ca = poses[P_BODY + uint(a) * 2u].xyz; qa = poses[P_BODY + uint(a) * 2u + 1u]; }
        if (b >= 0) { cb = poses[P_BODY + uint(b) * 2u].xyz; }
        const Bodies table = bodies();
        const float r = max(min(table.radius(a), table.radius(b)), 1e-4f);
        uint seed = first_row;
        for (uint i = first_row; i < end; i++) { if (rows[i * ROWS + 1u].w < rows[seed * ROWS + 1u].w) { seed = i; } }
        const float3 ns = rows[seed * ROWS].xyz;
        const uint kept = S_KEPT + load(&schedule[S_OSTART + unit]) - first_row;
        const float2 mu_seed = shape_friction(load(&schedule[kept + seed]));

        // Region members lose their own friction; the first anchor is the lexicographically
        // smallest point. Steel's region rule: agreeing normal and shape coefficients, coplanar
        // with the seed and within two body radii.
        uint first = seed;
        for (uint i = first_row; i < end; i++) {
            const uint o = i * ROWS;
            const float3 from_seed = rows[o + PO + 2u].xyz - rows[seed * ROWS + PO + 2u].xyz;
            if (dot(rows[o].xyz, ns) < 0.995f || any(shape_friction(load(&schedule[kept + i])) != mu_seed)
                || abs(dot(from_seed, ns)) > 0.02f * r || length(from_seed) > 2.0f * r) { continue; }
            rows[o + PO].w = 0;
            const float3 p = rows[o + PO + 2u].xyz, pf = rows[first * ROWS + PO + 2u].xyz;
            if (p.x < pf.x || (p.x == pf.x && (p.y < pf.y || (p.y == pf.y && p.z < pf.z)))) { first = i; }
        }
        const float3 pf = rows[first * ROWS + PO + 2u].xyz;
        uint second = first;
        float farthest = 1e-8f * r * r;
        for (uint i = first_row; i < end; i++) {
            if (rows[i * ROWS + PO].w != 0) { continue; }
            const float3 d = rows[i * ROWS + PO + 2u].xyz - pf;
            if (dot(d, d) > farthest) { farthest = dot(d, d); second = i; }
        }
        const uint anchors = second != first ? 2u : 1u;
        float3 loc0 = rows[first * ROWS + PO + 2u].xyz, loc1 = rows[second * ROWS + PO + 2u].xyz;
        if (anchors == 2u) {
            // Steel's placement: along the footprint's principal axis, each anchor at an axial
            // extreme with the transverse offset and height of the members near that end (no
            // diagonal couple on a strip).
            float3 t0 = cross(ns, float3(1, 0, 0));
            if (dot(t0, t0) < 1e-6f) { t0 = cross(ns, float3(0, 1, 0)); }
            t0 = normalize(t0);
            const float3 t1 = normalize(cross(ns, t0));
            float sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0, members = 0;
            float3 sum = float3(0);
            for (uint i = first_row; i < end; i++) {
                if (rows[i * ROWS + PO].w != 0) { continue; }
                const float3 pc = rows[i * ROWS + PO + 2u].xyz, d = pc - pf;
                const float x = dot(d, t0), y = dot(d, t1);
                sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y; sum += pc; members += 1.0f;
            }
            const float xx = sxx - sx * sx / members, xy = sxy - sx * sy / members, yy = syy - sy * sy / members;
            const float spread = sqrt((xx - yy) * (xx - yy) + 4.0f * xy * xy);
            if (spread > 1e-6f * (xx + yy)) {
                const float big = 0.5f * (xx + yy + spread);
                float2 a2 = float2(xy, big - xx);
                if (xx >= yy) { a2 = float2(big - yy, xy); }
                a2 = normalize(a2);
                const float3 axis = a2.x * t0 + a2.y * t1;
                float lo = 1e30f, hi = -1e30f;
                for (uint i = first_row; i < end; i++) {
                    if (rows[i * ROWS + PO].w != 0) { continue; }
                    const float pr = dot(rows[i * ROWS + PO + 2u].xyz - pf, axis);
                    if (pr < lo) { lo = pr; first = i; }
                    if (pr > hi) { hi = pr; second = i; }
                }
                const float3 centroid = sum / members;
                loc0 = centroid + dot(rows[first * ROWS + PO + 2u].xyz - centroid, axis) * axis;
                loc1 = centroid + dot(rows[second * ROWS + PO + 2u].xyz - centroid, axis) * axis;
                const float3 across = normalize(cross(ns, axis));
                const float tolerance = max(1e-5f * r, 0.05f * (hi - lo));
                float3 e0 = float3(0), e1 = float3(0);
                float c0 = 0, c1 = 0;
                for (uint i = first_row; i < end; i++) {
                    if (rows[i * ROWS + PO].w != 0) { continue; }
                    const float3 pc = rows[i * ROWS + PO + 2u].xyz;
                    const float pr = dot(pc - pf, axis);
                    if (pr <= lo + tolerance) { e0 += pc; c0 += 1.0f; }
                    if (pr >= hi - tolerance) { e1 += pc; c1 += 1.0f; }
                }
                e0 /= max(c0, 1.0f); e1 /= max(c1, 1.0f);
                loc0 += dot(e0 - centroid, across) * across + dot(e0 - centroid, ns) * ns;
                loc1 += dot(e1 - centroid, across) * across + dot(e1 - centroid, ns) * ns;
            }
        }
        // Members keep no friction of their own; anchors keep their contact-matched warm start.
        float region_load = 0;
        for (uint i = first_row; i < end; i++) {
            if (rows[i * ROWS + PO].w != 0) { continue; }
            region_load += rows[i * ROWS + 6u].x;
            if (i != first && !(anchors == 2u && i == second)) { rows[i * ROWS + 6u] = float4(rows[i * ROWS + 6u].x, 0, 0, rows[i * ROWS + 6u].w); }
        }
        const uint table_base = AK + params.parity * AH;
        for (uint k = 0; k < anchors; k++) {
            const uint i = k == 1u ? second : first;
            const uint o = i * ROWS;
            const float3 location = k == 1u ? loc1 : loc0;
            const float3 nn = rows[o].xyz, t1 = rows[o + 1u].xyz, t2 = rows[o + 2u].xyz;
            const float3 fra = location - ca, frb = location - cb;
            // Tangent rows at the anchor.
            Twist Ma[2], Mb[2];
            const float3 directions[2] = {t1, t2};
            for (uint q = 0; q < 2u; q++) {
                Ma[q] = respond(a, -directions[q], -cross(fra, directions[q]));
                Mb[q] = respond(b, directions[q], cross(frb, directions[q]));
                rows[o + 11u + q * 4u] = float4(Ma[q].linear, 0); rows[o + 12u + q * 4u] = float4(Ma[q].angular, 0);
                rows[o + 13u + q * 4u] = float4(Mb[q].linear, 0); rows[o + 14u + q * 4u] = float4(Mb[q].angular, 0);
            }
            float K[4] = {};
            for (uint x = 0; x < 2u; x++) {
                for (uint y = 0; y < 2u; y++) {
                    const float3 d = directions[x];
                    K[x * 2u + y] = dot(-d, Ma[y].linear) + dot(-cross(fra, d), Ma[y].angular) + dot(d, Mb[y].linear) + dot(cross(frb, d), Mb[y].angular);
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
            float best = 4.0f * r * r;
            for (uint kk = 0; kk < 2u; kk++) {
                uint h = anchor_hash(pair, kk) % AH;
                for (uint probe = 0; probe < 32u; probe++) {
                    const uint key = atomic_load_explicit(&warm[table_base + h], memory_order_relaxed);
                    if (key == 0u) { break; }
                    const uint vo = AV + (params.parity * AH + h) * AVN;
                    if (key == anchor_hash(pair, kk) && warm_word(vo) == pair && warm_word(vo + 1u) == kk) {
                        const float3 previous_local = warm_vector(vo + 2u), displacement_local = warm_vector(vo + 5u);
                        const float3 moved = ca + rotate(qa, previous_local) - location;
                        if (dot(moved, moved) <= best && abs(dot(moved, nn)) <= 0.05f * r) {
                            // Parallel transport onto the current tangent plane keeps the spring's length.
                            float3 ew = rotate(qa, displacement_local);
                            const float3 old_normal = rotate(qa, warm_vector(vo + 11u));
                            const float cs = dot(old_normal, nn);
                            if (cs > 0) { const float3 ax = cross(old_normal, nn); const float3 ce = cross(ax, ew); ew += ce + cross(ax, ce) / (1.0f + cs); }
                            ew -= nn * dot(nn, ew);
                            if (dot(ew, ew) <= 0.01f * r * r) {
                                displacement = ew; best = dot(moved, moved); carried = true;
                                impulse = rotate(qa, warm_vector(vo + 8u));
                            }
                        }
                        break;
                    }
                    h = (h + 1u) % AH;
                }
            }
            // Warm start: the carried anchor impulse, else the contact's, projected onto the
            // anchor's share of the region's cone.
            if (params.warm_scale > 0) {
                float2 lw = rows[o + 6u].yz;
                if (carried) { lw = float2(dot(impulse, t1), dot(impulse, t2)) * params.warm_scale; }
                const float bound = max(rows[o + 2u].w * region_load, 0.0f);
                if (length(lw) > bound) { lw *= bound / length(lw); }
                rows[o + 6u] = float4(rows[o + 6u].x, lw, rows[o + 6u].w);
            }
            rows[o + PO] = float4(fra, 2.0f);
            rows[o + PO + 1u] = float4(frb, float(k));
            rows[o + PO + 2u] = float4(displacement, 0);
            rows[o + PO + 3u] = float4(rotate_inverse(qa, fra), as_type<float>(pair));
        }
    }
    uint warm_word(uint o) const { return atomic_load_explicit(&warm[o], memory_order_relaxed); }
    float3 warm_vector(uint o) const { return float3(as_type<float>(warm_word(o)), as_type<float>(warm_word(o + 1u)), as_type<float>(warm_word(o + 2u))); }

    // Colors are solved in parallel, so the order inside one does not matter. The overflow color
    // (past the palette) is solved serially in slot order, so its rows are sorted by contact index.
    void sort_overflow_color(uint thread, uint contact_count, uint row_total) {
        if (thread == 0u) {
            const uint start = min(load(&schedule[S_CSTART + NCOL]), uint(MAXC));
            overflow_range = uint2(start, min(load(&schedule[S_CSTART + NCOL + 1u]), uint(MAXC)) - start);
        }
        sync();
        const uint start = overflow_range.x, m = overflow_range.y;
        if (m < 2u) { return; }
        if (m > MAXU) {
            // Larger than the threadgroup's list: a serial walk in contact order.
            if (thread == 0u) {
                uint k = 0u;
                for (uint c = 0; c < contact_count; c++) {
                    const uint row = load(&schedule[S_ROWOF + c]);
                    if (row < row_total && load(&schedule[S_PCOL + row]) == NCOL && k < m) { store(&schedule[S_PORD + start + k], row); k++; }
                }
            }
            sync_device(); sync();
            return;
        }
        uint padded = 2u;
        for (uint t = 0; t < 12u && padded < m; t++) { padded <<= 1; }
        for (uint i = thread; i < padded; i += PWG) {
            uint v = 0xffffffffu;
            if (i < m) { const uint row = load(&schedule[S_PORD + start + i]); v = (load(&schedule[S_RCON + row]) << 13) | row; }
            unit_key[i] = v;
        }
        sync();
        for (uint k = 2u; k <= padded; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint t = thread; t < padded / 2u; t += PWG) {
                    const uint i = 2u * j * (t / j) + t % j, l = i + j;
                    const uint a = unit_key[i], b = unit_key[l];
                    if ((a > b) == ((i & k) == 0u)) { unit_key[i] = b; unit_key[l] = a; }
                }
                sync();
            }
        }
        for (uint i = thread; i < m; i += PWG) { store(&schedule[S_PORD + start + i], unit_key[i] & 0x1fffu); }
        sync_device(); sync();
    }

    // Steel's contact regularization: loaded rows (phi <= 0) are softened by 1 / (1 + g);
    // speculative rows stay rigid.
    float row_weight(float phi) const {
        if (phi > 0 || params.regularization <= 0) { return 1.0f; }
        return 1.0f / (1.0f + params.regularization);
    }

    // Clear the tables this substep writes.
    void clear_tables(uint thread) {
        for (uint i = thread; i < UH; i += PWG) { store(&schedule[S_HKEY + i], 0u); store(&schedule[S_HCNT + i], 0u); }
        const uint warm_base = (1u - params.parity) * WH;
        for (uint i = thread; i < WH; i += PWG) { atomic_store_explicit(&warm[warm_base + i], 0u, memory_order_relaxed); store(&schedule[S_WWIN + i], 0u); }
        if (PATCH == 1u) { for (uint i = thread; i < AH; i += PWG) { atomic_store_explicit(&warm[AK + (1u - params.parity) * AH + i], 0u, memory_order_relaxed); } }
        for (uint i = thread; i < NBP; i += PWG) { atomic_store_explicit(&link_touched[i], 0u, memory_order_relaxed); }
        for (uint i = thread; i < NBP * NCOLW; i += PWG) { body_colors[i] = 0u; }
        for (uint i = thread; i < NCOL + 2u; i += PWG) { atomic_store_explicit(&color_count[i], 0u, memory_order_relaxed); }
        if (thread == 0u) { store(&schedule[S_META + 3u], 0u); }
    }

    // Baked joint targets (60 Hz samples), interpolated at every substep so the drives see a smooth
    // path at any substep count. They are sampled at the substep's midpoint half a frame back, so a
    // frame's substeps average to that frame's sample: the timing of a target held per frame, as
    // Newton applies it. TGT_HELD scenes hold each frame's sample instead (paths tuned that way).
    // One thread per driven dof.
    void play_targets(uint thread) {
        device float* art = links.art;
        if (thread < params.driven) {
            const float ramp = (params.phase + (float(params.substep) + 0.5f) * params.dt) * 60.0f - 0.5f;
            const float frame = clamp(TGT_HELD == 1u ? params.phase * 60.0f : ramp, 0.0f, float(params.path_frames - 1u));
            const uint a = uint(frame);
            const uint b = min(a + 1u, params.path_frames - 1u);
            const float pa = scene_f[SF_PATH + (a * params.driven + thread) / 4u][(a * params.driven + thread) % 4u];
            const float pb = scene_f[SF_PATH + (b * params.driven + thread) / 4u][(b * params.driven + thread) % 4u];
            float value = mix(pa, pb, frame - float(a));
            if (thread < params.integral_count) {
                if (params.substep == 0u) {
                    const float error = clamp(value - art[A_Q + thread], -0.08f, 0.08f);
                    art[A_INT + thread] = clamp(art[A_INT + thread] + 3.0f * params.frame_dt * error, -0.12f, 0.12f);
                }
                value += art[A_INT + thread];
            }
            art[A_TGT + thread] = value;
        }
        // A scene's built-in controller, every substep.
        if (CTRL_KIND == 1u && thread == 0u) {
            const float4 c = scene_f[SF_CTRL];
            art[A_TGTV + CTRL_B] = c.y * clamp(art[A_Q + CTRL_A] / c.x, 0.0f, 1.0f);
        }
    }

    // One thread per articulation: velocity-limit prescale, the lists of limit and friction rows
    // that exist this step, then kinematics and the factorization.
    void prepare_articulation(uint a) {
        device float* art = links.art;
        const uint4 info = links.articulation(a);
        if (VLIM_ON == 1u) {
            // Scale the scalar dof velocities so the most exceeded limit is met. Driven dofs are
            // left to the fused clamp when drives are rows.
            float ratio = 1.0f;
            for (uint k = 0; k < info.w; k++) {
                const uint d = info.z + k;
                const float limit = links.dof_passive(d).z;
                if (limit < 0 || links.dof_is_fused(d)) { continue; }
                const float speed = abs(art[A_QD + d]);
                if (speed > limit) { ratio = min(ratio, limit / speed); }
            }
            if (ratio < 1.0f) {
                for (uint k = 0; k < info.w; k++) {
                    const uint d = info.z + k;
                    if (links.dof_is_scalar(d) && !links.dof_is_fused(d)) { art[A_QD + d] *= ratio; }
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
                const uint link = uint(limit.w);
                const float q = art[A_Q + links.link_coordinate(link) + d - links.link_dof(link)];
                const float gap = F_JL_GAP + F_JL_SPEED * params.dt * abs(art[A_QD + d]);
                on = q <= limit.x + gap || q >= limit.y - gap;
            }
            art[A_LG + d] = on ? 1.0f : 0.0f;
            const float4 drive = links.dof_drive(d);
            const bool row = on || links.dof_passive(d).y > 0 || JFL == 1u || (DRIVE_ROWS == 1u && (drive.y > 0 || drive.z > 0));
            if (row && links.dof_is_scalar(d)) { art[A_RL + info.z + listed] = float(d); listed++; }
        }
        art[A_RLN + a] = float(listed);
        links.forward_kinematics(a);
        links.factor(a);
    }

    // Free bodies: which velocity-limit rows exist this step.
    void gate_free_body_limits(uint thread) {
        device float* art = links.art;
        for (uint b = thread; b < NB; b += PWG) {
            if (bodies().kind(int(b)) != body_free) { continue; }
            const float4 limit = bodies().limits(int(b));
            const float3 v = twists[b * 2u].xyz, w = twists[b * 2u + 1u].xyz;
            for (uint k = 0; k < 3u; k++) {
                art[A_VLG + ND + b * 6u + k] = abs(v[k]) >= F_VLIM_FRAC * limit.y ? 1.0f : 0.0f;
                art[A_VLG + ND + b * 6u + 3u + k] = abs(w[k]) >= F_VLIM_FRAC * limit.z ? 1.0f : 0.0f;
            }
        }
    }
