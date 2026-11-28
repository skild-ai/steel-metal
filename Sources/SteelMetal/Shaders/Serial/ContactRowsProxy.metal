// A local derivative on the contact branch selected by Steel. Each accepted row
// stores its velocity constraint and the articulated response after eliminating
// earlier rows. The backward kernel applies these factors in reverse order.
struct ContactOptions {
    uint stride, sharedLoads;
    float beta, dt, responseTime, anchorBeta, regularization, cfm;
};

inline bool normal_supports(
    uint normal, int parent, int packed, constant ContactOptions& opt, device const int* links, uint maxRows) {
    if (!opt.sharedLoads || packed == 0)
        return int(normal) == parent;
    if (packed < 0) {
        for (int row = -1 - packed, visit = 0; row >= 0 && uint(row) < maxRows && visit < int(maxRows); ++visit) {
            if (uint(row) == normal)
                return true;
            row = links[row];
        }
        return false;
    }
    int bit = int(normal) - (packed >> 15);
    return bit >= 0 && bit < 15 && ((packed >> bit) & 1) != 0;
}

// Eliminate prior constraints using the same effective inverse mass used by the
// free-motion VJP. Dependent witness rows do not add another constraint.
inline void add_constraint(device float2* basis,
                           thread int& count,
                           thread const float* row,
                           thread float* response,
                           device const float* factor,
                           device const float4* active,
                           float compliance,
                           float gapSlope,
                           constant ContactOptions& opt, bool softenNormal = false) {
    for (int d = 0; d < N; ++d)
        if (active[d].w > 0)
            response[d] = 0;
    inverse_mass(factor, response);
    float initial = compliance;
    for (int d = 0; d < N; ++d)
        initial += row[d] * response[d];
    // A critically damped, implicit contact with stiffness m/tau^2
    // and damping 2m/tau. Zero response time retains the hard active set.
    if (softenNormal && opt.responseTime > 0) {
        float rate = opt.dt / opt.responseTime;
        float extra = max(initial - compliance, 0.f) / (rate * rate + 2 * rate);
        compliance += extra;
        initial += extra;
        gapSlope = max(gapSlope, -1.f / (opt.dt + 2 * opt.responseTime));
    }
    for (int k = 0; k < count; ++k) {
        device const float2* saved = basis + k * (N + 1);
        float coupling = 0;
        for (int d = 0; d < N; ++d)
            coupling += saved[d].x * response[d];
        for (int d = 0; d < N; ++d)
            response[d] -= coupling * saved[d].y;
    }
    float diag = compliance;
    for (int d = 0; d < N; ++d)
        diag += row[d] * response[d];
    if (!(diag > max(1e-7f, abs(initial) * 1e-4f)))
        return;
    device float2* dst = basis + count * (N + 1);
    for (int d = 0; d < N; ++d)
        dst[d] = float2(row[d], response[d] / diag);
    dst[N] = float2(gapSlope, 0);
    ++count;
}

inline float joint_row(device const float* jac, device const int* meta, uint r, int d, uint base, uint stride) {
    float v = 0;
    for (uint slot = 0; slot < 2; ++slot) {
        int start = meta[8 * r + 2 * slot], n = meta[8 * r + 2 * slot + 1];
        int k = int(base) + d - start;
        if (k >= 0 && k < n)
            v += jac[r * stride + slot * (stride / 2) + k];
    }
    return v;
}

// These tags are the serial solver's ROW_* values.
enum ProxyContactType { normalRow = 0, tangentRow = 2, rollingRow = 11, spinRow = 12, torsionRow = 14 };

struct ContactBranch {
    device const int *types, *parents, *meta, *links;
    device const float *lambda, *mu;
    uint first, count, maxRows;
    bool hasSpin;
};

inline bool friction_pair(thread const ContactBranch& b, uint i) {
    if (i + 1 >= b.count)
        return false;
    uint r = b.first + i;
    return (b.types[r] == tangentRow || b.types[r] == rollingRow) && b.types[r + 1] == b.types[r]
           && b.parents[r] == b.parents[r + 1];
}

inline float supporting_load(thread const ContactBranch& b, constant ContactOptions& opt, uint r) {
    float load = 0;
    for (uint i = 0; i < b.count; ++i)
        if (b.types[b.first + i] == normalRow
            && normal_supports(i, b.parents[r], b.meta[8 * r + 5], opt, b.links, b.maxRows))
            load += max(0.f, b.lambda[b.first + i]);
    return load;
}

// Articulated spin spends only the Coulomb budget left by its own patch's
// tangential impulses. normalDerivative is with respect to one normal impulse,
// tangentDerivative to a change of that normal's two tangential impulses.
struct SpinBudget {
    float radius, normalDerivative;
    float2 tangentDerivative;
};
inline SpinBudget spin_budget(thread const ContactBranch& b, constant ContactOptions& opt, uint r, int sourceNormal) {
    if (b.types[r] == spinRow) {
        bool supports =
            sourceNormal >= 0
            && normal_supports(uint(sourceNormal), b.parents[r], b.meta[8 * r + 5], opt, b.links, b.maxRows);
        return {b.mu[r] * supporting_load(b, opt, r), supports ? b.mu[r] : 0.f, float2(0)};
    }
    float lever = as_type<float>(b.meta[8 * r + 5]), budget = 0, slope = 0;
    float2 tangentSlope = 0;
    for (int n = b.meta[8 * r + 6], seen = 0; n >= 0 && uint(n) < b.count && seen < int(b.count); ++seen) {
        uint j = b.first + n;
        budget += b.mu[r] * max(0.f, b.lambda[j]);
        if (n == sourceNormal && b.lambda[j] > 0)
            slope = lever * b.mu[r];
        if (j + 2 < r && b.types[j + 1] == tangentRow && b.parents[j + 1] == n) {
            float2 t = float2(b.lambda[j + 1], b.lambda[j + 2]);
            budget -= length(t);
            if (n == sourceNormal && length(t) > 1e-8f)
                tangentSlope = -lever * normalize(t);
        }
        n = b.meta[8 * j + 6];
    }
    return {lever * max(0.f, budget), slope, tangentSlope};
}

inline void spin_response(thread float* response,
                          thread const ContactBranch& b,
                          constant ContactOptions& opt,
                          device const float* jac,
                          uint base,
                          int sourceNormal,
                          float dn,
                          float2 dt) {
    if (!b.hasSpin)
        return;
    for (uint i = 0; i < b.count; ++i) {
        uint r = b.first + i;
        if (b.types[r] != spinRow && b.types[r] != torsionRow)
            continue;
        SpinBudget spin = spin_budget(b, opt, r, sourceNormal);
        if (spin.radius <= 1e-7f || abs(b.lambda[r]) < 0.999f * spin.radius)
            continue;
        float slope = sign(b.lambda[r]) * (dn * spin.normalDerivative + dot(dt, spin.tangentDerivative));
        if (slope != 0)
            for (int d = 0; d < N; ++d)
                response[d] += slope * joint_row(jac, b.meta, r, d, base, opt.stride);
    }
}

kernel void proxy_contact_rows(constant Config& c [[buffer(0)]],
                               device const int* counts [[buffer(1)]],
                               device const int* types [[buffer(2)]],
                               device const int* parent [[buffer(3)]],
                               device const float* jac [[buffer(4)]],
                               device const int* meta [[buffer(5)]],
                               device const float* lambda [[buffer(6)]],
                               device const float* mu [[buffer(7)]],
                               device const float* phi [[buffer(8)]],
                               device const float* effective [[buffer(9)]],
                               device const float4* active [[buffer(10)]],
                               device const float* velocity [[buffer(11)]],
                               device float2* tape [[buffer(12)]],
                               constant ContactOptions& opt [[buffer(13)]],
#if CONTACT_GEOMETRY
                               device float4* sources [[buffer(14)]],
#endif
                               device const steel_patch::SteelFrictionPatch<Pose>* patches [[buffer(15)]],
                               device const float* rowDiag [[buffer(16)]],
                               device const uint* rowFlags [[buffer(17)]],
                               uint w [[thread_position_in_grid]]) {
    if (w >= c.worlds)
        return;
    uint base = w * N, first = w * c.maxRows, nr = uint(counts[w]);
    device float2* header = tape + w * (c.maxRows * (N + 1) + 1);
    device float2* basis = header + 1;
    device const float* factor = effective + w * N * N;
    device const int* links = meta + 8 * c.worlds * c.maxRows + first;
    bool hasSpin = false;
    for (uint i = 0; i < nr; ++i)
        hasSpin |= types[first + i] == spinRow || types[first + i] == torsionRow;
    ContactBranch branch = {types, parent, meta, links, lambda, mu, first, nr, c.maxRows, hasSpin};
    // One entry per native row, never per artificial sole sample.
    int accepted = 0;
    float constraint[N], response[N];
    for (uint i = 0; i < nr; ++i) {
        uint r = first + i;
        if (types[r] != 0 || lambda[r] <= 1e-7f)
            continue;
        for (int d = 0; d < N; ++d)
            constraint[d] = response[d] = joint_row(jac, meta, r, d, base, opt.stride);
        spin_response(response, branch, opt, jac, base, int(i), 1, float2(0));
        for (uint t = 0; t + 1 < nr; ++t) {
            uint a = first + t;
            if (!friction_pair(branch, t))
                continue;
            int packed = meta[8 * a + 5];
            if (normal_supports(i, parent[a], packed, opt, links, c.maxRows)) {
                float load = supporting_load(branch, opt, a);
                float2 impulse = float2(lambda[a], lambda[a + 1]);
                if (load > 0 && length(impulse) > 0 && length(impulse) >= 0.999f * mu[a] * load) {
                    if (types[a] == tangentRow)
                        spin_response(response, branch, opt, jac, base, parent[a], 0, impulse / load);
                    for (int d = 0; d < N; ++d)
                        response[d] += dot(impulse / load, float2(joint_row(jac, meta, a, d, base, opt.stride),
                                                                  joint_row(jac, meta, a + 1, d, base, opt.stride)));
                }
            }
            ++t;
        }
#if CONTACT_GEOMETRY
        sources[w * c.maxRows + accepted] = float4(i, i, 1, 0);
#endif
        // Steel applies alpha * lambda only to regularized position-pass
        // normals. CFM is part of the iteration denominator, not this residual.
        float alpha = (rowFlags[r] & CONTACT_HARD_TARGET) ? 0.f : opt.regularization * max(rowDiag[r] - opt.cfm, 0.f);
        add_constraint(basis, accepted, constraint, response, factor, active + base, alpha,
                       -(phi[r] < 0 ? opt.beta : 1.0f) / opt.dt, opt, true);
    }
    for (uint t = 0; t + 1 < nr; ++t) {
        uint a = first + t;
        if (!friction_pair(branch, t))
            continue;
        float radius = mu[a] * supporting_load(branch, opt, a);
        if (radius > 1e-7f) {
            float2 impulse = float2(lambda[a], lambda[a + 1]);
            float mag = length(impulse);
            bool sliding = mag >= 0.999f * radius && mag > 0;
            float2 slip = sliding ? impulse / mag : float2(0);
            // New anchors have zero displacement for any incoming pose. Only a
            // matched sticking anchor carries relative material motion from history.
            float anchorSlope = 0;
            int warm = meta[8 * a + 4];
            if (!sliding && types[a] == tangentRow && opt.sharedLoads && warm >= 0) {
                const device auto& patch = patches[warm / steel_patch::warmRows];
                for (int k = 0; k < steel_patch::slots; ++k) {
                    int4 record = patch.records[k].meta;
                    if (record.x && record.w && record.z == int(t)) {
                        anchorSlope = -opt.anchorBeta / opt.dt;
                        break;
                    }
                }
            }
            for (int axis = 0; axis < (sliding ? 1 : 2); ++axis) {
                float2 v = sliding ? float2(-slip.y, slip.x) : (axis == 0 ? float2(1, 0) : float2(0, 1));
                float along = 0;
                for (int d = 0; d < N; ++d) {
                    float2 J = float2(joint_row(jac, meta, a, d, base, opt.stride),
                                      joint_row(jac, meta, a + 1, d, base, opt.stride));
                    constraint[d] = response[d] = dot(v, J);
                    along += dot(slip, J) * velocity[base + d];
                }
                if (types[a] == tangentRow)
                    spin_response(response, branch, opt, jac, base, parent[a], 0, v);
                float compliance = sliding ? abs(along) / max(mag, 1e-7f) : 0;
#if CONTACT_GEOMETRY
                sources[w * c.maxRows + accepted] = float4(t, t + 1, v);
#endif
                add_constraint(basis, accepted, constraint, response, factor, active + base, compliance, anchorSlope, opt);
            }
        }
        ++t;
    }
    for (uint i = 0; i < nr; ++i) {
        uint r = first + i;
        if (types[r] != spinRow && types[r] != torsionRow)
            continue;
        SpinBudget spin = spin_budget(branch, opt, r, -1);
        if (spin.radius <= 1e-7f || abs(lambda[r]) >= 0.999f * spin.radius)
            continue;
        for (int d = 0; d < N; ++d)
            constraint[d] = response[d] = joint_row(jac, meta, r, d, base, opt.stride);
#if CONTACT_GEOMETRY
        sources[w * c.maxRows + accepted] = float4(i, i, 1, 0);
#endif
        add_constraint(basis, accepted, constraint, response, factor, active + base, 0, 0, opt);
    }
    header[0] = float2(accepted, 0);
}
