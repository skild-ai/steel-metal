// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Assemble the reduced Hessian and gradient as J^T [C J | r].
// Each SIMD group multiplies one sparse tile. The finish pass combines
// the partial products and mirrors the symmetric Hessian.

// Four SIMD groups cover a 64-by-64 output tile.
#define SM 32
#define SN 32
#ifndef BK
#define BK 32
#endif
template <typename JacobianTensor, typename ProductTensor, typename ResultTensor>
inline void multiplySparseTile(thread JacobianTensor& jacobian,
                               thread ProductTensor& weightedJacobian,
                               thread ResultTensor& partials,
                               int firstRow,
                               int firstColumn,
                               device const uint* sampleBlocks,
                               int blockCount) {
    constexpr auto descriptor =
        matmul2d_descriptor(SM, SN, BK, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> multiply;
    auto firstJacobianTile = jacobian.template slice<SM, BK>(firstRow, 0);
    auto firstWeightedTile = weightedJacobian.template slice<SN, BK>(firstColumn, 0);
    auto tileSums = multiply.template get_destination_cooperative_tensor<decltype(firstJacobianTile),
                                                                         decltype(firstWeightedTile), float>();
    for (uint16_t i = 0; i < tileSums.get_capacity(); ++i)
        if (tileSums.is_valid_element(i))
            tileSums[i] = 0.0f;
    for (int blockIndex = 0; blockIndex < blockCount; ++blockIndex) {
        const int sampleRow = int(sampleBlocks[blockIndex]) * BK;
        auto jacobianTile = jacobian.template slice<SM, BK>(firstRow, sampleRow);
        auto weightedTile = weightedJacobian.template slice<SN, BK>(firstColumn, sampleRow);
        multiply.run(jacobianTile, weightedTile, tileSums);
    }
    auto resultTile = partials.template slice<SN, SM>(firstColumn, firstRow);
    tileSums.store(resultTile);
}
// work: (instance, tile (tm | tn << 16), first entry of its K-block list, count | split << 16): the tile's partial for that split over the
// listed K-blocks (the blocks whose points touch both column ranges; every other block of J^T B is zero there)
kernel void reducedAssembleProducts(device const int* modelIntegers [[buffer(0)]],
                                    device const uint* instanceTable [[buffer(2)]],
                                    device float* scratch [[buffer(4)]],
                                    device const uint4* work [[buffer(5)]],
                                    device const uint* sampleBlocks [[buffer(6)]],
                                    device const ReducedStepStatus* stepStatus [[buffer(11)]],
                                    uint groupIndex [[threadgroup_position_in_grid]],
                                    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    if (stepStatus[work[groupIndex].x].failure != ReducedStepHealthy)
        return;
    const uint4 workItem = work[groupIndex];
    device const uint* instance = instanceTable + workItem.x * InstanceTableWords;

    device const int* modelHeader = modelIntegers + instance[InstanceModelOffset];
    const int rowCount = modelHeader[ModelCoordinateCount], columnCount = rowCount + 1,
              sampleRows = int(instance[InstanceSampleRowCount]),
              jacobianStride = int(instance[InstanceJacobianStride]),
              productStride = int(instance[InstanceProductStride]);
    const int tileRow = int(workItem.y) & 0xffff, tileColumn = int(workItem.y) >> 16,
              blockCount = int(workItem.w & 0xffff), split = int(workItem.w >> 16);
    // Padded operands let all SIMD groups use fixed-size slices, including at the edges.
    auto productTensor = tensor(scratch + instance[InstanceWeightedJacobian],
                                dextents<int, 2>(productStride, sampleRows), array<int, 2>{1, productStride});
    auto partialTensor =
        tensor(scratch + instance[InstanceSplitProducts] + long(split) * jacobianStride * productStride,
               dextents<int, 2>(productStride, jacobianStride), array<int, 2>{1, productStride});
    const int firstRow = tileRow * (2 * SM) + int(simdgroup / 2) * SM,
              firstColumn = tileColumn * (2 * SN) + int(simdgroup % 2) * SN;
    if (firstRow >= rowCount || firstColumn >= columnCount)
        return; // (a slice wholly past the result: nothing to add)
    // Skip the lower-left slice of a diagonal tile. The finish pass mirrors it.
    if (tileRow == tileColumn && firstRow > firstColumn)
        return;
    auto jacobianTensor = tensor(scratch + instance[InstanceJacobian], dextents<int, 2>(jacobianStride, sampleRows),
                                 array<int, 2>{1, jacobianStride});
    multiplySparseTile(jacobianTensor, productTensor, partialTensor, firstRow, firstColumn, sampleBlocks + workItem.z,
                       blockCount);
}

// The finish pass uses 16-by-16 blocks. Off-diagonal blocks read their
// upper-triangle counterparts. Diagonal blocks average both entries.
// Load split partials in batches while preserving their accumulation order.
#define SUMB 8
static inline float sumSplitPartials(device const float* entries, long stride, int splitCount) {
    float sum = 0;
    for (int split = 0; split < splitCount; split += SUMB) {
        float batch[SUMB];
        for (int offset = 0; offset < SUMB; ++offset)
            batch[offset] = split + offset < splitCount ? entries[long(split + offset) * stride] : 0.0f;
        for (int offset = 0; offset < SUMB; ++offset)
            sum += batch[offset];
    }
    return sum;
}
kernel void reducedFinishAssembly(device const int* modelIntegers [[buffer(0)]],
                                  device const uint* instanceTable [[buffer(2)]],
                                  device float* scratch [[buffer(4)]],
                                  device const uint2* work [[buffer(5)]],
                                  device float* assembledSystem [[buffer(6)]],
                                  device float* evaluationOutput [[buffer(7)]],
                                  device const ReducedStepStatus* stepStatus [[buffer(11)]],
                                  uint groupIndex [[threadgroup_position_in_grid]],
                                  uint threadIndex [[thread_index_in_threadgroup]]) {
    if (stepStatus[work[groupIndex].x].failure != ReducedStepHealthy)
        return;
    const uint2 workItem = work[groupIndex];
    device const uint* instance = instanceTable + workItem.x * InstanceTableWords;

    device const int* modelHeader = modelIntegers + instance[InstanceModelOffset];
    const int coordinateCount = modelHeader[ModelCoordinateCount], splitCount = int(instance[InstanceSplitCount]),
              cubatureCount = modelHeader[ModelCubatureCount], chunksPerAxis = (coordinateCount + 15) / 16;
    const long partialRows = long(instance[InstanceJacobianStride]);
    const long partialColumns = long(instance[InstanceProductStride]);
    device const float* partials = scratch + instance[InstanceSplitProducts];
    device float* reducedSystem = assembledSystem + instance[InstanceAssembledSystem];
    threadgroup float transposeTile[256 + 16];
    threadgroup float simdTotals[8 * 4];
    const int chunk = int(workItem.y);
    if (chunk < chunksPerAxis * chunksPerAxis) {
        const int firstRow = 16 * (chunk / chunksPerAxis), firstColumn = 16 * (chunk % chunksPerAxis),
                  localRow = int(threadIndex) / 16, localColumn = int(threadIndex) % 16, productTileRow = firstRow / SM,
                  productTileColumn = firstColumn / SM;
        float directEntry = 0, transposedEntry = 0;
        if (productTileRow <= productTileColumn && firstRow + localRow < coordinateCount
            && firstColumn + localColumn < coordinateCount)
            directEntry =
                sumSplitPartials(partials + long(firstRow + localRow) * partialColumns + firstColumn + localColumn,
                                 partialRows * partialColumns, splitCount);
        if (productTileColumn <= productTileRow && firstColumn + localRow < coordinateCount
            && firstRow + localColumn < coordinateCount)
            transposedEntry =
                sumSplitPartials(partials + long(firstColumn + localRow) * partialColumns + firstRow + localColumn,
                                 partialRows * partialColumns, splitCount);
        transposeTile[17 * localColumn + localRow] =
            transposedEntry; // H[firstRow + localColumn][firstColumn + localRow] from the mirror
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (firstRow + localRow < coordinateCount && firstColumn + localColumn < coordinateCount) {
            const float mirroredEntry = transposeTile[17 * localRow + localColumn];
            reducedSystem[long(firstRow + localRow) * coordinateCount + firstColumn + localColumn] =
                productTileRow < productTileColumn
                    ? directEntry
                    : (productTileRow > productTileColumn ? mirroredEntry : 0.5f * (directEntry + mirroredEntry));
        }
        return;
    }
    // The residual occupies the last column of the same product.
    const int gradientChunk = chunk - chunksPerAxis * chunksPerAxis,
              coordinate = 32 * gradientChunk + int(threadIndex % 32);
    if (threadIndex < 32 && coordinate < coordinateCount)
        reducedSystem[long(coordinateCount) * coordinateCount + coordinate] = sumSplitPartials(
            partials + long(coordinate) * partialColumns + coordinateCount, partialRows * partialColumns, splitCount);
    if (gradientChunk == 0) {
        device const float* sampleTotals = scratch + instance[InstanceSampleTotals];
        float elasticEnergy = 0, inertiaEnergy = 0, dampingEnergy = 0;
        float invalidSamples = 0;
        for (int p = int(threadIndex); p < cubatureCount; p += 256) {
            elasticEnergy += sampleTotals[4 * p];
            inertiaEnergy += sampleTotals[4 * p + 1];
            dampingEnergy += sampleTotals[4 * p + 2];
            invalidSamples += sampleTotals[4 * p + 3];
        }
        elasticEnergy = simd_sum(elasticEnergy);
        inertiaEnergy = simd_sum(inertiaEnergy);
        dampingEnergy = simd_sum(dampingEnergy);
        invalidSamples = simd_sum(invalidSamples);
        if (threadIndex % 32 == 0) {
            simdTotals[4 * (threadIndex / 32)] = elasticEnergy;
            simdTotals[4 * (threadIndex / 32) + 1] = inertiaEnergy;
            simdTotals[4 * (threadIndex / 32) + 2] = dampingEnergy;
            simdTotals[4 * (threadIndex / 32) + 3] = invalidSamples;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (threadIndex == 0) {
            float totalElasticEnergy = 0, totalInertiaEnergy = 0, totalDampingEnergy = 0, totalInvalidSamples = 0;
            for (int group = 0; group < 8; ++group) {
                totalElasticEnergy += simdTotals[4 * group];
                totalInertiaEnergy += simdTotals[4 * group + 1];
                totalDampingEnergy += simdTotals[4 * group + 2];
                totalInvalidSamples += simdTotals[4 * group + 3];
            }
            // evaluationOutput: E total (elastic + inertia + damping), elastic, inertia, points left out as non-finite
            device float* result = evaluationOutput + instance[InstanceEvaluationOutput];
            result[0] = totalElasticEnergy + totalInertiaEnergy + totalDampingEnergy;
            result[1] = totalElasticEnergy;
            result[2] = totalInertiaEnergy;
            result[3] = totalInvalidSamples;
            // Count assembly passes next to the stored Green strain.
            device float* evaluationCount = scratch + instance[InstanceGreenStrain] + 9 * cubatureCount + 1;
            evaluationCount[0] += 1.0f;
        }
    }
}
