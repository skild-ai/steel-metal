// Substep history, loads, and the reduced linear solve. All cubatureHistory, point loads, and solves stay on device.

struct ReducedStep {
    float4 gravityAndTimeStep;
    uint coordinateCount;
    uint internalCoordinateCount;
    uint cubatureCount;
    uint probeCount;
    uint loadCount;
    uint framed;
    float regularization;
    float drag;
};

struct ReducedLoad {
    float4 forceAndStiffness;
    uint point;
    float damping;
};

inline float3 reducedLoad3(device const float* values) {
    return float3(values[0], values[1], values[2]);
}

inline void reducedStore3(device float* destination, float3 value) {
    for (uint c = 0; c < 3; ++c)
        destination[c] = value[c];
}

kernel void reducedInitialize(constant ReducedStep& parameters [[buffer(0)]],
                              device const float* evaluationOutput [[buffer(1)]],
                              device const float* points [[buffer(2)]],
                              device float* cubatureHistory [[buffer(3)]],
                              device float* probeHistory [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
    if (i < parameters.cubatureCount) {
        const float3 x = reducedLoad3(evaluationOutput + 4 + 3 * i);
        reducedStore3(cubatureHistory + 12 * i, x);
        reducedStore3(cubatureHistory + 12 * i + 3, x);
    }
    if (i < parameters.probeCount) {
        const float3 x = reducedLoad3(points + (3 + 3 * parameters.coordinateCount) * i);
        reducedStore3(probeHistory + 6 * i, x);     // support target
        reducedStore3(probeHistory + 6 * i + 3, x); // previous committed position
    }
}

kernel void reducedBegin(constant ReducedStep& parameters [[buffer(0)]],
                         device float* state [[buffer(1)]],
                         device const float* masses [[buffer(2)]],
                         device const float* cubatureHistory [[buffer(3)]],
                         device float* inputs [[buffer(4)]],
                         device const ReducedStepStatus* stepStatus [[buffer(5)]],
                         uint sample [[thread_position_in_grid]]) {
    if (stepStatus->failure != ReducedStepHealthy)
        return;
    // Keep a copy of the previous coordinates for rollback if this substep fails.
    if (sample < parameters.coordinateCount)
        state[parameters.coordinateCount + sample] = state[sample];
    if (sample >= parameters.cubatureCount)
        return;
    const bool startup = stepStatus->committedSubsteps < 2;
    const float timeStep = parameters.gravityAndTimeStep.w, drag = parameters.drag * timeStep;
    // In BDF2, the position coefficient is 3/(2h). Applying the same
    // derivative again gives 9/(4h²) in the inertial Hessian.
    const float inertiaMultiplier = startup ? 1.f : 2.25f;
    device const float* sampleHistory = cubatureHistory + 12 * sample;
    const float3 currentPosition = reducedLoad3(sampleHistory), previousPosition = reducedLoad3(sampleHistory + 3);
    const float3 currentVelocity = reducedLoad3(sampleHistory + 6), previousVelocity = reducedLoad3(sampleHistory + 9);
    const float3 target = startup ? currentPosition + timeStep * currentVelocity
                                  : (4.f * currentPosition - previousPosition) / 3.f
                                        + (2.f * timeStep / 9.f) * (4.f * currentVelocity - previousVelocity);
    inputs[sample] = (inertiaMultiplier + drag) * masses[sample] / (timeStep * timeStep);
    reducedStore3(inputs + parameters.cubatureCount + 3 * sample,
                  (inertiaMultiplier * target + drag * currentPosition) / (inertiaMultiplier + drag)
                      - reducedLoad3(state + 2 * parameters.coordinateCount + 9));
    reducedStore3(inputs + 4 * parameters.cubatureCount + 3 * sample,
                  masses[sample] * parameters.gravityAndTimeStep.xyz);
}

// Each thread owns one entry of the reduced matrix or gradient.
kernel void reducedPointLoads(constant ReducedStep& parameters [[buffer(0)]],
                              device const ReducedLoad* loads [[buffer(1)]],
                              device const float* points [[buffer(2)]],
                              device const float* probeHistory [[buffer(3)]],
                              device float* system [[buffer(4)]],
                              device const ReducedStepStatus* stepStatus [[buffer(5)]],
                              uint entry [[thread_position_in_grid]]) {
    if (stepStatus->failure != ReducedStepHealthy)
        return;
    const uint coordinateCount = parameters.coordinateCount, hessianEntries = coordinateCount * coordinateCount;
    if (entry >= hessianEntries + coordinateCount)
        return;
    const bool isGradient = entry >= hessianEntries;
    const uint row = isGradient ? entry - hessianEntries : entry / coordinateCount, column = entry % coordinateCount;
    float total = 0;
    const float inverseTimeStep = 1.f / parameters.gravityAndTimeStep.w;
    for (uint loadIndex = 0; loadIndex < parameters.loadCount; ++loadIndex) {
        const ReducedLoad load = loads[loadIndex];
        device const float* probe = points + (3 + 3 * coordinateCount) * load.point;
        const float stiffness = load.forceAndStiffness.w, damping = load.damping * inverseTimeStep;
        const float3 rowJacobian =
            float3(probe[3 + row], probe[3 + coordinateCount + row], probe[3 + 2 * coordinateCount + row]);
        if (isGradient) {
            device const float* probeStartPositions = probeHistory + 6 * load.point;
            const float3 position = reducedLoad3(probe);
            total += dot(rowJacobian, stiffness * (position - reducedLoad3(probeStartPositions))
                                          + damping * (position - reducedLoad3(probeStartPositions + 3))
                                          - load.forceAndStiffness.xyz);
        } else {
            total += (stiffness + damping)
                     * dot(rowJacobian, float3(probe[3 + column], probe[3 + coordinateCount + column],
                                               probe[3 + 2 * coordinateCount + column]));
        }
    }
    system[entry] += total;
}

template <typename MatrixPointer>
void reducedSubstitute(constant ReducedStep& parameters,
                       device const float* system,
                       MatrixPointer lowerFactor,
                       threadgroup const float* diagonalScale,
                       threadgroup float* coordinateIncrement,
                       device float* state,
                       device ReducedStepStatus* stepStatus) {
    const uint coordinateCount = parameters.coordinateCount, hessianEntries = coordinateCount * coordinateCount;
    for (uint row = 0; row < coordinateCount; ++row) {
        float rhs = -diagonalScale[row] * system[hessianEntries + row];
        for (uint column = 0; column < row; ++column)
            rhs -= lowerFactor[row * coordinateCount + column] * coordinateIncrement[column];
        coordinateIncrement[row] = rhs / lowerFactor[row * coordinateCount + row];
    }
    for (int row = int(coordinateCount) - 1; row >= 0; --row) {
        float rhs = coordinateIncrement[row];
        for (uint column = uint(row) + 1; column < coordinateCount; ++column)
            rhs -= lowerFactor[column * coordinateCount + row] * coordinateIncrement[column];
        coordinateIncrement[row] = rhs / lowerFactor[row * coordinateCount + row];
    }
    for (uint coordinate = 0; coordinate < coordinateCount; ++coordinate) {
        if (!isfinite(state[coordinate] + diagonalScale[coordinate] * coordinateIncrement[coordinate])) {
            stepStatus->failure = ReducedStepNeedsRollback;
            return;
        }
    }
    for (uint coordinate = 0; coordinate < coordinateCount; ++coordinate)
        state[coordinate] += diagonalScale[coordinate] * coordinateIncrement[coordinate];
}

// Factor the leading panel on chip, then update the trailing matrix in device
// memory. Sixteen columns and a +1 stride fit the largest body in 32 KiB SRAM.
bool reducedFactorPanels(device float* lowerFactor,
                         threadgroup float* panel,
                         uint coordinateCount,
                         uint lane,
                         uint width,
                         threadgroup bool& valid) {
    constexpr uint tile = REDUCED_PANEL_COLUMNS, stride = tile + 1;
    for (uint panelStart = 0; panelStart < coordinateCount; panelStart += tile) {
        const uint size = min(tile, coordinateCount - panelStart), rows = coordinateCount - panelStart;
        for (uint entryIndex = lane; entryIndex < rows * size; entryIndex += width) {
            const uint row = entryIndex / size, column = entryIndex % size;
            if (row >= column)
                panel[row * stride + column] = lowerFactor[(panelStart + row) * coordinateCount + panelStart + column];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            valid = true;
            for (uint column = 0; column < size; ++column) {
                float diagonal = panel[column * stride + column];
                for (uint priorColumn = 0; priorColumn < column; ++priorColumn)
                    diagonal -= panel[column * stride + priorColumn] * panel[column * stride + priorColumn];
                if (!(diagonal > 0) || !isfinite(diagonal)) {
                    valid = false;
                    break;
                }
                const float pivot = sqrt(diagonal);
                panel[column * stride + column] = pivot;
                for (uint row = column + 1; row < size; ++row) {
                    float entry = panel[row * stride + column];
                    for (uint priorColumn = 0; priorColumn < column; ++priorColumn)
                        entry -= panel[row * stride + priorColumn] * panel[column * stride + priorColumn];
                    panel[row * stride + column] = entry / pivot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid)
            return false;
        for (uint row = size + lane; row < rows; row += width) {
            for (uint column = 0; column < size; ++column) {
                float entry = panel[row * stride + column];
                for (uint priorColumn = 0; priorColumn < column; ++priorColumn)
                    entry -= panel[row * stride + priorColumn] * panel[column * stride + priorColumn];
                panel[row * stride + column] = entry / panel[column * stride + column];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint entryIndex = lane; entryIndex < rows * size; entryIndex += width) {
            const uint row = entryIndex / size, column = entryIndex % size;
            if (row >= column)
                lowerFactor[(panelStart + row) * coordinateCount + panelStart + column] = panel[row * stride + column];
        }
        for (uint row = size + lane / 32; row < rows; row += width / 32) {
            for (uint column = size + lane % 32; column <= row; column += 32) {
                float entry = 0;
                for (uint priorColumn = 0; priorColumn < size; ++priorColumn)
                    entry += panel[row * stride + priorColumn] * panel[column * stride + priorColumn];
                lowerFactor[(panelStart + row) * coordinateCount + panelStart + column] -= entry;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    return true;
}

// Equilibrated on-chip Cholesky followed by triangular substitutions. One
// group handles an independent body. A failed solve leaves the prior substep intact.
kernel void reducedFactorAndUpdate(constant ReducedStep& parameters [[buffer(0)]],
                                   device const float* system [[buffer(1)]],
                                   device const float* evaluationOutput [[buffer(2)]],
                                   device float* state [[buffer(3)]],
                                   device ReducedStepStatus* stepStatus [[buffer(4)]],
                                   device float* largeFactor [[buffer(5)]],
                                   threadgroup float* work [[threadgroup(0)]],
                                   uint lane [[thread_index_in_threadgroup]],
                                   uint width [[threads_per_threadgroup]]) {
    if (stepStatus->failure != ReducedStepHealthy)
        return;
    const uint coordinateCount = parameters.coordinateCount, hessianEntries = coordinateCount * coordinateCount;
    const bool large = coordinateCount > REDUCED_ON_CHIP_LIMIT;
    threadgroup float *lowerFactor = work,
                      *diagonalScale =
                          lowerFactor + (large ? (REDUCED_PANEL_COLUMNS + 1) * coordinateCount : hessianEntries),
                      *coordinateIncrement = diagonalScale + coordinateCount;
    threadgroup float pivot;
    threadgroup bool panelValid;
    threadgroup atomic_uint invalid;
    if (lane == 0)
        atomic_store_explicit(&invalid, evaluationOutput[3] > 0 ? 1u : 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint entry = lane; entry < coordinateCount; entry += width) {
        const float diagonal = system[entry * coordinateCount + entry];
        if (!isfinite(diagonal) || diagonal <= 0 || !isfinite(system[hessianEntries + entry])) {
            atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
        }
        diagonalScale[entry] = rsqrt(max(diagonal, 1e-20f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&invalid, memory_order_relaxed)) {
        if (lane == 0)
            stepStatus->failure = ReducedStepNeedsRollback;
        return;
    }
    if (large) {
        for (uint entry = lane; entry < hessianEntries; entry += width) {
            const uint row = entry / coordinateCount, column = entry % coordinateCount;
            if (row >= column)
                largeFactor[entry] = system[entry] * diagonalScale[row] * diagonalScale[column]
                                     + (row == column ? parameters.regularization : 0.f);
        }
        threadgroup_barrier(mem_flags::mem_device);
        const bool valid = reducedFactorPanels(largeFactor, work, coordinateCount, lane, width, panelValid);
        if (lane == 0) {
            if (valid)
                reducedSubstitute(parameters, system, largeFactor, diagonalScale, coordinateIncrement, state,
                                  stepStatus);
            else
                stepStatus->failure = ReducedStepNeedsRollback;
        }
        return;
    }
    for (uint entry = lane; entry < hessianEntries; entry += width) {
        const uint row = entry / coordinateCount, column = entry % coordinateCount;
        if (row >= column)
            lowerFactor[entry] = system[entry] * diagonalScale[row] * diagonalScale[column]
                                 + (row == column ? parameters.regularization : 0.f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pivotColumn = 0; pivotColumn < coordinateCount; ++pivotColumn) {
        if (lane == 0) {
            const float diagonal = lowerFactor[pivotColumn * coordinateCount + pivotColumn];
            pivot = diagonal > 0 && isfinite(diagonal) ? sqrt(diagonal) : 0.f;
            lowerFactor[pivotColumn * coordinateCount + pivotColumn] = pivot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pivot == 0) {
            if (lane == 0)
                stepStatus->failure = ReducedStepNeedsRollback;
            return;
        }
        for (uint row = pivotColumn + 1 + lane; row < coordinateCount; row += width)
            lowerFactor[row * coordinateCount + pivotColumn] /= pivot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = pivotColumn + 1 + lane / 32; row < coordinateCount; row += width / 32) {
            const float pivotEntry = lowerFactor[row * coordinateCount + pivotColumn];
            for (uint column = pivotColumn + 1 + lane % 32; column <= row; column += 32)
                lowerFactor[row * coordinateCount + column] -=
                    pivotEntry * lowerFactor[column * coordinateCount + pivotColumn];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0)
        reducedSubstitute(parameters, system, lowerFactor, diagonalScale, coordinateIncrement, state, stepStatus);
}

// Rebuild a right-handed orthonormal frame after accumulating a rotation in float32.
static inline float3x3 orthonormalizeRotation(float3x3 rotation) {
    const float3 firstAxis = normalize(rotation[0]);
    const float3 thirdAxis = normalize(cross(firstAxis, rotation[1]));
    const float3 secondAxis = cross(thirdAxis, firstAxis);
    return float3x3(firstAxis, secondAxis, thirdAxis);
}

kernel void reducedCommit(constant ReducedStep& parameters [[buffer(0)]],
                          device float* state [[buffer(1)]],
                          device const float* evaluationOutput [[buffer(2)]],
                          device const float* points [[buffer(3)]],
                          device float* cubatureHistory [[buffer(4)]],
                          device float* probeHistory [[buffer(5)]],
                          device ReducedStepStatus* stepStatus [[buffer(6)]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint width [[threads_per_threadgroup]]) {
    // Every lane reads the old status before any can publish a new one.
    const ReducedStepFailure failureAtEntry = stepStatus->failure;
    if (failureAtEntry == ReducedStepRolledBack)
        return;
    threadgroup atomic_uint invalid;
    if (lane == 0)
        atomic_store_explicit(&invalid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (failureAtEntry == ReducedStepHealthy) {
        for (uint sample = lane; sample < parameters.cubatureCount; sample += width) {
            if (!all(isfinite(reducedLoad3(evaluationOutput + 4 + 3 * sample))))
                atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
        }
        for (uint sample = lane; sample < parameters.probeCount; sample += width) {
            if (!all(isfinite(reducedLoad3(points + (3 + 3 * parameters.coordinateCount) * sample))))
                atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (failureAtEntry == ReducedStepNeedsRollback || atomic_load_explicit(&invalid, memory_order_relaxed)) {
        for (uint coordinate = lane; coordinate < parameters.coordinateCount; coordinate += width)
            state[coordinate] = state[parameters.coordinateCount + coordinate];
        threadgroup_barrier(mem_flags::mem_device);
        if (lane == 0)
            stepStatus->failure = ReducedStepRolledBack;
        return;
    }
    const bool startup = stepStatus->committedSubsteps < 2;
    const float timeStep = parameters.gravityAndTimeStep.w;
    for (uint sample = lane; sample < parameters.cubatureCount; sample += width) {
        device float* sampleHistory = cubatureHistory + 12 * sample;
        const float3 acceptedPosition = reducedLoad3(evaluationOutput + 4 + 3 * sample);
        const float3 currentPosition = reducedLoad3(sampleHistory), previousPosition = reducedLoad3(sampleHistory + 3);
        const float3 acceptedVelocity =
            startup ? (acceptedPosition - currentPosition) / timeStep
                    : (3.f * (acceptedPosition - currentPosition) - (currentPosition - previousPosition))
                          * (0.5f / timeStep);
        reducedStore3(sampleHistory + 9, reducedLoad3(sampleHistory + 6));
        reducedStore3(sampleHistory + 6, acceptedVelocity);
        reducedStore3(sampleHistory + 3, currentPosition);
        reducedStore3(sampleHistory, acceptedPosition);
    }
    for (uint sample = lane; sample < parameters.probeCount; sample += width)
        reducedStore3(probeHistory + 6 * sample + 3,
                      reducedLoad3(points + (3 + 3 * parameters.coordinateCount) * sample));
    if (lane == 0 && parameters.framed) {
        device float *committedFrame = state + 2 * parameters.coordinateCount,
                     *frameIncrement = state + parameters.internalCoordinateCount;
        const float3x3 rotation =
            orthonormalizeRotation(rotationExponential(reducedLoad3(committedFrame + 15) + reducedLoad3(frameIncrement))
                                   * loadRowMajorMatrix(committedFrame));
        for (uint r = 0; r < 3; ++r)
            for (uint c = 0; c < 3; ++c)
                committedFrame[3 * r + c] = rotation[c][r];
        const float3 translation =
            reducedLoad3(committedFrame + 9) + reducedLoad3(committedFrame + 12) + reducedLoad3(frameIncrement + 3);
        const float3 translationHigh = floor(1024.f * translation + 0.5f) / 1024.f;
        reducedStore3(committedFrame + 9, translationHigh);
        reducedStore3(committedFrame + 12, translation - translationHigh);
        reducedStore3(committedFrame + 15, 0.f);
        for (uint sample = 0; sample < 6; ++sample)
            frameIncrement[sample] = 0;
    }
    // Every lane must read the old startup counter before lane 0 writes it.
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0)
        stepStatus->committedSubsteps += 1;
}
