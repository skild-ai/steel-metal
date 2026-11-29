// Encode after Evaluate.metal. All history, point loads, and solves stay on device.

struct ReducedStep {
    float4 gravityAndTimeStep;
    uint dofs;
    uint internalDOFs;
    uint cubature;
    uint points;
    uint loads;
    uint framed;
    float regularization;
    float drag;
};

struct ReducedLoad {
    float4 forceAndStiffness;
    uint point;
    float damping;
};

inline float3 reducedLoad3(device const float *a) {
    return float3(a[0], a[1], a[2]);
}

inline void reducedStore3(device float *a, float3 value) {
    for (uint c = 0; c < 3; ++c) a[c] = value[c];
}

kernel void reducedInitialize(constant ReducedStep &s [[buffer(0)]],
                              device const float *out [[buffer(1)]],
                              device const float *points [[buffer(2)]],
                              device float *history [[buffer(3)]],
                              device float *pointHistory [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
    if (i < s.cubature) {
        const float3 x = reducedLoad3(out + 4 + 3*i);
        reducedStore3(history + 12*i, x);
        reducedStore3(history + 12*i + 3, x);
    }
    if (i < s.points) {
        const float3 x = reducedLoad3(points + (3 + 3*s.dofs)*i);
        reducedStore3(pointHistory + 6*i, x);     // support target
        reducedStore3(pointHistory + 6*i + 3, x); // previous committed position
    }
}

kernel void reducedBegin(constant ReducedStep &s [[buffer(0)]],
                         device float *state [[buffer(1)]],
                         device const float *masses [[buffer(2)]],
                         device const float *history [[buffer(3)]],
                         device float *inputs [[buffer(4)]],
                         device const uint *control [[buffer(5)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < s.dofs) state[s.dofs + i] = state[i];
    if (i >= s.cubature) return;
    const bool startup = control[0] < 2;
    const float h = s.gravityAndTimeStep.w, drag = s.drag*h;
    const float a = startup ? 1.f : 2.25f;
    device const float *p = history + 12*i;
    const float3 xn = reducedLoad3(p), xp = reducedLoad3(p + 3);
    const float3 vn = reducedLoad3(p + 6), vp = reducedLoad3(p + 9);
    const float3 target = startup ? xn + h*vn : (4.f*xn - xp)/3.f + (2.f*h/9.f)*(4.f*vn - vp);
    inputs[i] = (a + drag) * masses[i] / (h*h);
    reducedStore3(inputs + s.cubature + 3*i,
                  (a*target + drag*xn)/(a + drag) - reducedLoad3(state + 2*s.dofs + 9));
    reducedStore3(inputs + 4*s.cubature + 3*i, masses[i] * s.gravityAndTimeStep.xyz);
}

// Each thread owns one entry of the reduced matrix or gradient.
kernel void reducedPointLoads(constant ReducedStep &s [[buffer(0)]],
                               device const ReducedLoad *loads [[buffer(1)]],
                               device const float *points [[buffer(2)]],
                               device const float *pointHistory [[buffer(3)]],
                               device float *system [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    const uint n = s.dofs, k = n*n;
    if (i >= k + n) return;
    const bool gradient = i >= k;
    const uint r = gradient ? i - k : i/n, c = i%n;
    float total = 0;
    const float invH = 1.f/s.gravityAndTimeStep.w;
    for (uint l = 0; l < s.loads; ++l) {
        const ReducedLoad load = loads[l];
        device const float *p = points + (3 + 3*n)*load.point;
        const float stiffness = load.forceAndStiffness.w, damping = load.damping*invH;
        const float3 jr = float3(p[3 + r], p[3 + n + r], p[3 + 2*n + r]);
        if (gradient) {
            device const float *old = pointHistory + 6*load.point;
            const float3 x = reducedLoad3(p);
            total += dot(jr, stiffness*(x - reducedLoad3(old))
                              + damping*(x - reducedLoad3(old + 3)) - load.forceAndStiffness.xyz);
        } else {
            total += (stiffness + damping) * dot(jr, float3(p[3 + c], p[3 + n + c], p[3 + 2*n + c]));
        }
    }
    system[i] += total;
}

template<typename MatrixPointer>
void reducedSubstitute(constant ReducedStep &s, device const float *system,
                       MatrixPointer L, threadgroup const float *scale,
                       threadgroup float *delta, device float *state, device uint *control) {
    const uint n = s.dofs, count = n*n;
    for (uint r = 0; r < n; ++r) {
        float v = -scale[r]*system[count + r];
        for (uint c = 0; c < r; ++c) v -= L[r*n + c] * delta[c];
        delta[r] = v / L[r*n + r];
    }
    for (int r = int(n) - 1; r >= 0; --r) {
        float v = delta[r];
        for (uint c = uint(r) + 1; c < n; ++c) v -= L[c*n + r] * delta[c];
        delta[r] = v / L[r*n + r];
    }
    for (uint i = 0; i < n; ++i) {
        if (!isfinite(state[i] + scale[i]*delta[i])) {
            control[1] = 1;
            return;
        }
    }
    for (uint i = 0; i < n; ++i) state[i] += scale[i]*delta[i];
}

// Factor the leading panel on chip, then update the trailing matrix in device
// memory. Sixteen columns and a +1 stride fit the largest body in 32 KiB SRAM.
bool reducedFactorPanels(device float *L, threadgroup float *panel,
                         uint n, uint lane, uint width, threadgroup bool &valid) {
    constexpr uint tile = REDUCED_PANEL_COLUMNS, stride = tile + 1;
    for (uint k = 0; k < n; k += tile) {
        const uint size = min(tile, n-k), rows = n-k;
        for (uint i = lane; i < rows*size; i += width) {
            const uint r = i/size, c = i%size;
            if (r >= c) panel[r*stride + c] = L[(k+r)*n + k+c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            valid = true;
            for (uint c = 0; c < size; ++c) {
                float diagonal = panel[c*stride + c];
                for (uint j = 0; j < c; ++j)
                    diagonal -= panel[c*stride + j] * panel[c*stride + j];
                if (!(diagonal > 0) || !isfinite(diagonal)) {
                    valid = false;
                    break;
                }
                const float pivot = sqrt(diagonal);
                panel[c*stride + c] = pivot;
                for (uint r = c + 1; r < size; ++r) {
                    float v = panel[r*stride + c];
                    for (uint j = 0; j < c; ++j)
                        v -= panel[r*stride + j] * panel[c*stride + j];
                    panel[r*stride + c] = v/pivot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid) return false;
        for (uint r = size + lane; r < rows; r += width) {
            for (uint c = 0; c < size; ++c) {
                float v = panel[r*stride + c];
                for (uint j = 0; j < c; ++j)
                    v -= panel[r*stride + j] * panel[c*stride + j];
                panel[r*stride + c] = v/panel[c*stride + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < rows*size; i += width) {
            const uint r = i/size, c = i%size;
            if (r >= c) L[(k+r)*n + k+c] = panel[r*stride + c];
        }
        for (uint r = size + lane/32; r < rows; r += width/32) {
            for (uint c = size + lane%32; c <= r; c += 32) {
                float v = 0;
                for (uint j = 0; j < size; ++j) v += panel[r*stride + j] * panel[c*stride + j];
                L[(k+r)*n + k+c] -= v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    return true;
}

// Equilibrated on-chip Cholesky followed by triangular substitutions. One
// group handles an independent body. A failed solve leaves the prior substep intact.
kernel void reducedFactorAndUpdate(constant ReducedStep &s [[buffer(0)]],
                                   device const float *system [[buffer(1)]],
                                   device const float *out [[buffer(2)]],
                                   device float *state [[buffer(3)]],
                                   device uint *control [[buffer(4)]],
                                   device float *largeFactor [[buffer(5)]],
                                   threadgroup float *work [[threadgroup(0)]],
                                   uint lane [[thread_index_in_threadgroup]],
                                   uint width [[threads_per_threadgroup]]) {
    if (control[1]) return;
    const uint n = s.dofs, count = n*n;
    const bool large = n > REDUCED_ON_CHIP_LIMIT;
    threadgroup float *L = work, *scale = L + (large ? (REDUCED_PANEL_COLUMNS + 1)*n : count), *delta = scale + n;
    threadgroup float pivot;
    threadgroup bool panelValid;
    threadgroup atomic_uint invalid;
    if (lane == 0) atomic_store_explicit(&invalid, out[3] > 0 ? 1u : 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < n; i += width) {
        const float diagonal = system[i*n + i];
        if (!isfinite(diagonal) || diagonal <= 0 || !isfinite(system[count + i])) {
            atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
        }
        scale[i] = rsqrt(max(diagonal, 1e-20f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&invalid, memory_order_relaxed)) {
        if (lane == 0) control[1] = 1;
        return;
    }
    if (large) {
        for (uint i = lane; i < count; i += width) {
            const uint r = i/n, c = i%n;
            if (r >= c) largeFactor[i] = system[i] * scale[r] * scale[c] + (r == c ? s.regularization : 0.f);
        }
        threadgroup_barrier(mem_flags::mem_device);
        const bool valid = reducedFactorPanels(largeFactor, work, n, lane, width, panelValid);
        if (lane == 0) {
            if (valid) reducedSubstitute(s, system, largeFactor, scale, delta, state, control);
            else control[1] = 1;
        }
        return;
    }
    for (uint i = lane; i < count; i += width) {
        const uint r = i/n, c = i%n;
        if (r >= c) L[i] = system[i] * scale[r] * scale[c] + (r == c ? s.regularization : 0.f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < n; ++k) {
        if (lane == 0) {
            const float diagonal = L[k*n + k];
            pivot = diagonal > 0 && isfinite(diagonal) ? sqrt(diagonal) : 0.f;
            L[k*n + k] = pivot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pivot == 0) {
            if (lane == 0) control[1] = 1;
            return;
        }
        for (uint r = k + 1 + lane; r < n; r += width) L[r*n + k] /= pivot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = k + 1 + lane/32; r < n; r += width/32) {
            const float v = L[r*n + k];
            for (uint c = k + 1 + lane%32; c <= r; c += 32) L[r*n + c] -= v * L[c*n + k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) reducedSubstitute(s, system, L, scale, delta, state, control);

}

kernel void reducedCommit(constant ReducedStep &s [[buffer(0)]],
                           device float *state [[buffer(1)]],
                           device const float *out [[buffer(2)]],
                           device const float *points [[buffer(3)]],
                           device float *history [[buffer(4)]],
                           device float *pointHistory [[buffer(5)]],
                           device uint *control [[buffer(6)]],
                           uint lane [[thread_index_in_threadgroup]],
                           uint width [[threads_per_threadgroup]]) {
    threadgroup atomic_uint invalid;
    if (lane == 0) atomic_store_explicit(&invalid, control[1], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < s.cubature; i += width) {
        if (!all(isfinite(reducedLoad3(out + 4 + 3*i))))
            atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
    }
    for (uint i = lane; i < s.points; i += width) {
        if (!all(isfinite(reducedLoad3(points + (3 + 3*s.dofs)*i))))
            atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&invalid, memory_order_relaxed)) {
        for (uint i = lane; i < s.dofs; i += width) state[i] = state[s.dofs + i];
        if (lane == 0) control[1] = 1;
        return;
    }
    const bool startup = control[0] < 2;
    const float h = s.gravityAndTimeStep.w;
    for (uint i = lane; i < s.cubature; i += width) {
        device float *p = history + 12*i;
        const float3 x = reducedLoad3(out + 4 + 3*i);
        const float3 xn = reducedLoad3(p), xp = reducedLoad3(p + 3);
        const float3 v = startup ? (x - xn)/h : (3.f*(x - xn) - (xn - xp))*(0.5f/h);
        reducedStore3(p + 9, reducedLoad3(p + 6));
        reducedStore3(p + 6, v);
        reducedStore3(p + 3, xn);
        reducedStore3(p, x);
    }
    for (uint i = lane; i < s.points; i += width)
        reducedStore3(pointHistory + 6*i + 3, reducedLoad3(points + (3 + 3*s.dofs)*i));
    if (lane == 0 && s.framed) {
        device float *fr = state + 2*s.dofs, *pose = state + s.internalDOFs;
        const float3x3 R = rot_exp(reducedLoad3(fr + 15) + reducedLoad3(pose)) * ld33(fr);
        for (uint r = 0; r < 3; ++r)
            for (uint c = 0; c < 3; ++c) fr[3*r + c] = R[c][r];
        const float3 t = reducedLoad3(fr + 9) + reducedLoad3(fr + 12) + reducedLoad3(pose + 3);
        const float3 hi = floor(1024.f*t + 0.5f)/1024.f;
        reducedStore3(fr + 9, hi);
        reducedStore3(fr + 12, t - hi);
        reducedStore3(fr + 15, 0.f);
        for (uint i = 0; i < 6; ++i) pose[i] = 0;
    }
    // Every lane must read the old startup counter before lane 0 writes it.
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0) control[0] += 1;
}
