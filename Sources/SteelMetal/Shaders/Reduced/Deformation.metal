// Contactless evaluator ported from CMG runtime/lab/lab_eval.metal at 6add693f.
// Evaluate the skeletal tree and local displacement charts, differentiate the
// resulting material point maps, and project the Stable Neo-Hookean and
// Kelvin–Voigt tangents into reduced coordinates. The split-K product computes
// the reduced Hessian and gradient together. A float4 carries each scalar
// value and its three rest-space derivatives.
#include <metal_stdlib>
// no floating-point contraction anywhere: an expression rounds the same wherever instance is inlined (a sample's position on either list,
// every world alike)
#pragma METAL fp contract(off)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef AXSPLIT
#define AXSPLIT 1 // 1: the frame's three angle partials on three lanes; 0: on one
#endif
#define AXT (AXSPLIT ? 3 : 1)
#define MAXPAIR 16
#define MAXNODE 48
#define TPB 128
#define NSG (TPB / 32)

enum ReducedStepFailure : uint {
    ReducedStepHealthy = 0,
    ReducedStepNeedsRollback = 1,
    ReducedStepRolledBack = 2,
};

struct ReducedStepStatus {
    uint committedSubsteps;
    ReducedStepFailure failure;
};

// Word offsets in the model header built by ReducedAsset.swift.
enum {
    ModelCubatureCount,
    ModelProbeCount,
    ModelNodeCount,
    ModelInternalCoordinateCount,
    ModelModeCount,
    ModelModeCoordinateStart,
    ModelHasFreeFrame,
    ModelCoordinateCount,
    ModelQuadratureOrder,
    ModelFrameRecordWords,
    ModelRestPositions,
    ModelCubatureWeights,
    ModelMaterialCoefficients,
    ModelDensities,
    ModelPointContributionOffsets,
    ModelContributionNodes,
    ModelBlendWeightDerivatives,
    ModelContributionFrames,
    ModelContributionChartBasis,
    ModelParentNodes,
    ModelClampedNodes,
    ModelNodeCoordinateIndices,
    ModelRestAttachments,
    ModelAttachmentFrames,
    ModelAttachmentRestFrames,
    ModelAttachmentChartBasis,
    ModelUnusedAnchorIndices,
    ModelUnusedAnchorCount,
    ModelPointNodeMask,
    ModelCoordinateNodes,
    ModelSortedCubatureRows,
    ModelMaxContributions,
    ModelContributionFrameValues,
    ModelTableWords = 48
};
// Word offsets in the instance table built by ReducedPlan.swift. Reserved words preserve the layout.
enum {
    InstanceModelOffset,
    InstanceCoordinates,
    InstanceStartCoordinates,
    InstanceCommittedFrame,
    InstanceTerms,
    InstanceDampingPerStep,
    InstanceInertiaStiffness,
    InstanceInertiaTarget,
    InstanceAppliedForce,
    InstanceAssembledSystem,
    InstanceProbeResults,
    InstanceEvaluationOutput,
    InstanceJacobian,
    InstanceWeightedJacobian,
    InstanceSplitProducts,
    InstancePlacement,
    InstanceSampleTotals,
    InstanceJacobianStride,
    InstanceProductStride,
    InstanceSampleRowCount,
    InstanceSplitCount,
    InstanceUnusedSplitCount,
    InstanceProductTileColumns,
    InstanceProductTileRows,
    InstanceCubaturePositions,
    InstanceUnusedRecord,
    InstanceMapWork,
    InstanceEvaluationGate,
    InstanceUnusedGrowth,
    InstanceUnusedGradient,
    InstanceUnusedSlots,
    InstanceUnusedSampleCount,
    InstanceUnusedActiveOffset,
    InstanceUnusedActiveCapacity,
    InstanceGreenStrain,
    InstanceRefreshGate,
    InstancePaddedOperands,
    InstanceStiffnessScale,
    InstanceUnusedPlasticHistory,
    InstanceUnusedYield,
    InstanceUnusedHardening,
    InstanceContributionsPerGroup,
    InstanceAttachmentWork,
    InstanceUnusedPackedSamples,
    InstanceUnusedLaneWidth,
    InstanceTableWords = 48
};
enum MaterialTerms { MaterialElastic = 1, MaterialDamping = 4, MaterialProjectTangent = 8 };

typedef float4 RestDual;
static inline RestDual constantDual(float c) {
    return RestDual(c, 0, 0, 0);
}
static inline float
readSkeletalCoordinate(device const float* coordinates, device const int* skeletalCoordinateIndices, int idx) {
    int qi = skeletalCoordinateIndices[idx];
    return qi >= 0 ? coordinates[qi] : 0.0f;
}
static inline int findSkeletalCoordinateSlot(device const int* skeletalCoordinateIndices, int node, int j) {
    const int base = 12 * node;
    for (int s = 0; s < 12; ++s)
        if (skeletalCoordinateIndices[base + s] == j)
            return s;
    return -1;
}
static inline RestDual dualProduct(RestDual a, RestDual b) {
    return RestDual(a.x * b.x, a.yzw * b.x + a.x * b.yzw);
}
static inline RestDual dualChain(RestDual a, float f, float f1) {
    return RestDual(f, f1 * a.yzw);
}
static inline RestDual dualExp(RestDual a) {
    float e = exp(a.x);
    return dualChain(a, e, e);
}

struct SwingSeries {
    float sincValue, sincFirstDerivative, sincSecondDerivative, coscValue, coscFirstDerivative, coscSecondDerivative;
};
static SwingSeries evaluateSwingSeries(float angleSquared) {
    if (angleSquared < 0.04f) {
        // Exact float32 Horner expansion (< 1e-11 error for |angle| <= 11.5 deg, ZERO loops/divisions!)
        float sincValue =
            1.0f + angleSquared * (-1.0f / 6.0f + angleSquared * (1.0f / 120.0f - angleSquared * (1.0f / 5040.0f)));
        float sincFirstDerivative =
            -1.0f / 6.0f
            + angleSquared * (1.0f / 60.0f + angleSquared * (-1.0f / 1680.0f + angleSquared * (1.0f / 90720.0f)));
        float sincSecondDerivative = 1.0f / 60.0f + angleSquared * (-1.0f / 840.0f + angleSquared * (1.0f / 30240.0f));
        float coscValue =
            0.5f + angleSquared * (-1.0f / 24.0f + angleSquared * (1.0f / 720.0f - angleSquared * (1.0f / 40320.0f)));
        float coscFirstDerivative =
            -1.0f / 24.0f
            + angleSquared * (1.0f / 360.0f + angleSquared * (-1.0f / 13440.0f + angleSquared * (1.0f / 907200.0f)));
        float coscSecondDerivative =
            1.0f / 360.0f + angleSquared * (-1.0f / 6720.0f + angleSquared * (1.0f / 302400.0f));
        return {sincValue, sincFirstDerivative, sincSecondDerivative,
                coscValue, coscFirstDerivative, coscSecondDerivative};
    }
    SwingSeries series = {0, 0, 0, 0, 0, 0};
    float sincCoefficient = 1.0f, coscCoefficient = 0.5f, power = 1.0f, previousPower = 0.0f,
          secondPreviousPower = 0.0f;
    for (int k = 0; k < 14; ++k) {
        float degree = float(k);
        const float sincTerm = sincCoefficient * power, sincDerivativeTerm = sincCoefficient * degree * previousPower,
                    sincSecondDerivativeTerm = sincCoefficient * degree * (degree - 1.0f) * secondPreviousPower,
                    coscTerm = coscCoefficient * power, coscDerivativeTerm = coscCoefficient * degree * previousPower,
                    coscSecondDerivativeTerm = coscCoefficient * degree * (degree - 1.0f) * secondPreviousPower;
        // (map.c evaluateSwingSeries'angleSquared stop: past k = 1, once the terms shrink and none can move its sum - every later term is smaller still)
        if (k >= 2 && 3.0f * angleSquared < (2.0f * degree + 2.0f) * (2.0f * degree + 3.0f)
            && fabs(sincTerm) <= 0x1p-25f * fabs(series.sincValue)
            && fabs(sincDerivativeTerm) <= 0x1p-25f * fabs(series.sincFirstDerivative)
            && fabs(sincSecondDerivativeTerm) <= 0x1p-25f * fabs(series.sincSecondDerivative)
            && fabs(coscTerm) <= 0x1p-25f * fabs(series.coscValue)
            && fabs(coscDerivativeTerm) <= 0x1p-25f * fabs(series.coscFirstDerivative)
            && fabs(coscSecondDerivativeTerm) <= 0x1p-25f * fabs(series.coscSecondDerivative))
            break;
        series.sincValue += sincTerm;
        series.sincFirstDerivative += sincDerivativeTerm;
        series.sincSecondDerivative += sincSecondDerivativeTerm;
        series.coscValue += coscTerm;
        series.coscFirstDerivative += coscDerivativeTerm;
        series.coscSecondDerivative += coscSecondDerivativeTerm;
        secondPreviousPower = previousPower;
        previousPower = power;
        power *= angleSquared;
        sincCoefficient = -sincCoefficient / ((2.0f * degree + 2.0f) * (2.0f * degree + 3.0f));
        coscCoefficient = -coscCoefficient / ((2.0f * degree + 3.0f) * (2.0f * degree + 4.0f));
    }
    return series;
}
// Value and skeletal derivatives of a contribution at a node attachment.
struct ContributionEvaluation {
    RestDual deformedFrame[9];
    RestDual displacement[3];
    RestDual skeletalDerivatives[36];
};
static inline float3x3 loadRowMajorMatrix(device const float* a) {
    return float3x3(float3(a[0], a[3], a[6]), float3(a[1], a[4], a[7]), float3(a[2], a[5], a[8]));
} // columns
static float3x3 rotationJacobian(float3 rotationVector) {
    float angle = length(rotationVector);
    float3x3 skew =
        float3x3(float3(0, rotationVector.z, -rotationVector.y), float3(-rotationVector.z, 0, rotationVector.x),
                 float3(rotationVector.y, -rotationVector.x, 0)); // Cross-product matrix, specified by columns.
    float a, b;
    if (angle < 0.1f) {
        float angleSquared = angle * angle;
        a = 0.5f - angleSquared / 24 + angleSquared * angleSquared / 720;
        b = 1.0f / 6 - angleSquared / 120 + angleSquared * angleSquared / 5040;
    } else {
        float sinHalfAngle = sin(0.5f * angle);
        a = 2 * sinHalfAngle * sinHalfAngle / (angle * angle);
        b = (angle - sin(angle)) / (angle * angle * angle);
    }
    return float3x3(1.0f) + a * skew + b * (skew * skew);
}
static float3x3 rotationExponential(float3 rotationVector) {
    float angle = length(rotationVector);
    float3x3 skew =
        float3x3(float3(0, rotationVector.z, -rotationVector.y), float3(-rotationVector.z, 0, rotationVector.x),
                 float3(rotationVector.y, -rotationVector.x, 0));
    float a, b;
    if (angle < 1e-3f) {
        a = 1 - angle * angle / 6;
        b = 0.5f - angle * angle / 24;
    } else {
        float sinHalfAngle = sin(0.5f * angle);
        a = sin(angle) / angle;
        b = 2 * sinHalfAngle * sinHalfAngle / (angle * angle);
    }
    return float3x3(1.0f) + a * skew + b * (skew * skew);
}
// the runtime's rotateBodyPoint: rotation point + (exp(rotationVector) - I) rotation point, continuous at rotationVector = 0
static float3 rotateBodyPoint(float3x3 rotation, float3 rotationVector, float3 point) {
    float3 rotatedPoint = rotation * point;
    float angle = length(rotationVector);
    if (angle < 1e-20f)
        return rotatedPoint;
    float3 axis = rotationVector / angle, axisCrossPoint = cross(axis, rotatedPoint);
    float sinHalfAngle = sin(0.5f * angle);
    return rotatedPoint
           + (sin(angle) * axisCrossPoint + (2 * sinHalfAngle * sinHalfAngle) * cross(axis, axisCrossPoint));
}
// -[v]point J  (columns)
static float3x3 pointRotationJacobian(float3 v, float3x3 J) {
    float3x3 negativePointSkew = float3x3(float3(0, -v.z, v.y), float3(v.z, 0, -v.x), float3(-v.y, v.x, 0));
    return negativePointSkew * J;
}

// placement scratch (floats from InstancePlacement): currentRotation (9, row-major), rotationLeftJacobian (9, row-major), per node R (9 row-major) t (3), then PT (nodeCount x 12 x coordinateCount)
#define PlacementRotation 0
#define PlacementRotationJacobian 9
#define PlacementNodePoses 18

// a pair's intermediates (device scratch InstanceMapWork, 84 + 21 order duals a pair): deformedFrame 9 | frameDerivatives 27 | stretch 3 | stretchDerivatives 6 | skeletalDerivatives 36 | displacement 3 | gauss order x 21
#define MapFrame 0
#define MapFrameDerivatives 9
#define MapStretch 36
#define MapStretchDerivatives 39
#define MapCenterlineQuadrature 84
#define MapSkeletalDerivatives 45
#define MapDisplacement 81
static void evaluateFrameComponent(device const float* frameRecord,
                                   bool isClamped,
                                   thread const float* nodeCoordinates,
                                   int axis,
                                   device RestDual* result);
static void evaluateCenterlineQuadraturePoint(device const float* frameRecord,
                                              bool isClamped,
                                              thread const float* nodeCoordinates,
                                              int g,
                                              device RestDual* result);
static void assembleContributionComponent(device const float* frameRecord,
                                          int order,
                                          int i,
                                          thread const RestDual* modalDisplacement,
                                          device RestDual* result);
struct NodeAttachmentWork {
    float localRotation[9], localRotationDerivatives[6 * 9], attachmentDisplacement[3], attachmentDerivatives[36],
        deformedFrame[9];
};
// Position-only work needs placements. The derivative pass also propagates their Jacobians.
static void evaluateTreePlacement(device const int* modelIntegers,
                                  device const float* modelScalars,
                                  device const uint* instance,
                                  device const float* bodyState,
                                  device float* scratch,
                                  uint threadIndex,
                                  uint threadCount,
                                  bool tangents) {
    device const int* modelHeader = modelIntegers + instance[InstanceModelOffset];
    const int nodeCount = modelHeader[ModelNodeCount],
              internalCoordinateCount = modelHeader[ModelInternalCoordinateCount],
              modeCount = modelHeader[ModelModeCount], modeCoordinateStart = modelHeader[ModelModeCoordinateStart],
              coordinateCount = modelHeader[ModelCoordinateCount], order = modelHeader[ModelQuadratureOrder],
              frameRecordWords = modelHeader[ModelFrameRecordWords];
    device const float* coordinates = bodyState + instance[InstanceCoordinates];
    device const float* committedFrame = bodyState + instance[InstanceCommittedFrame];
    device float* placementScratch = scratch + instance[InstancePlacement];
    device const int *parentNodes = modelIntegers + modelHeader[ModelParentNodes],
                     *clampedNodes = modelIntegers + modelHeader[ModelClampedNodes],
                     *skeletalCoordinateIndices = modelIntegers + modelHeader[ModelNodeCoordinateIndices];
    device NodeAttachmentWork* attachments =
        (device NodeAttachmentWork*)(placementScratch + PlacementNodePoses + 12 * nodeCount
                                     + long(nodeCount) * 12 * coordinateCount); // staging after nodePlacementJacobians
    device float* attachmentModalDisplacement = (device float*)(attachments + nodeCount);
    device float* nodePlacements = placementScratch + PlacementNodePoses;
    if (threadIndex == 0) {
        float3 rotationVector = float3(committedFrame[15], committedFrame[16], committedFrame[17]);
        if (modelHeader[ModelHasFreeFrame])
            rotationVector += float3(coordinates[internalCoordinateCount], coordinates[internalCoordinateCount + 1],
                                     coordinates[internalCoordinateCount + 2]);
        float3x3 committedRotation = float3x3(float3(committedFrame[0], committedFrame[3], committedFrame[6]),
                                              float3(committedFrame[1], committedFrame[4], committedFrame[7]),
                                              float3(committedFrame[2], committedFrame[5], committedFrame[8]));
        float3x3 currentRotation = rotationExponential(rotationVector) * committedRotation,
                 rotationLeftJacobian = rotationJacobian(rotationVector);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                placementScratch[PlacementRotation + 3 * a + b] = currentRotation[b][a];
                placementScratch[PlacementRotationJacobian + 3 * a + b] = rotationLeftJacobian[b][a];
            }
    }
    { // Record whether the sample is at the start of the substep.
        device const float* startCoordinates = bodyState + instance[InstanceStartCoordinates];
        bool same = true;
        for (int j = int(threadIndex); j < internalCoordinateCount; j += int(threadCount))
            same = same && (coordinates[j] == startCoordinates[j]);
        same = simd_all(same);
        if (threadIndex == 0)
            scratch[instance[InstanceGreenStrain] + 9 * modelHeader[ModelCubatureCount]] = same ? 1.0f : 0.0f;
    }
    if (nodeCount == 1) {
        if (threadIndex < 12)
            placementScratch[PlacementNodePoses + threadIndex] =
                (threadIndex % 4 == 0 && threadIndex < 9) ? 1.0f : 0.0f;
        return;
    }
    // Each SIMD group evaluates one component of the modal displacement at an attachment.
    const uint simdgroup = threadIndex / 32, lane = threadIndex % 32, simdgroupCount = threadCount / 32;
    for (int row = int(simdgroup); row < 3 * nodeCount; row += int(simdgroupCount)) {
        const int node = row / 3;
        float acc = 0;
        if (parentNodes[node] >= 0) {
            device const float* attachmentModeBasis =
                modelScalars + modelHeader[ModelAttachmentChartBasis] + long(row) * modeCount;
            for (int j = int(lane); j < modeCount; j += 32)
                acc += attachmentModeBasis[j] * coordinates[modeCoordinateStart + j];
        }
        acc = simd_sum(acc);
        if (lane == 0)
            attachmentModalDisplacement[row] = acc;
    }
    threadgroup_barrier(mem_flags::mem_device);
    // Evaluate the parent's deformation at each attachment point. Each SIMD
    // lane handles one frame component, quadrature point, or displacement component.
    device RestDual* attachmentWork = (device RestDual*)(scratch + instance[InstanceAttachmentWork]);
    const int mapWorkStride = 84 + 21 * order;
    for (int t = int(threadIndex); t < nodeCount * AXT; t += int(threadCount)) {
        const int node = t / AXT, rotationComponent = t % AXT, parent = parentNodes[node];
        if (parent < 0)
            continue;
        float nodeCoordinates[12];
        for (int s = 0; s < 12; ++s)
            nodeCoordinates[s] = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * parent + s);
        for (int a2 = AXSPLIT ? rotationComponent : 0; a2 < (AXSPLIT ? rotationComponent + 1 : 3); ++a2)
            evaluateFrameComponent(modelScalars + modelHeader[ModelAttachmentFrames] + long(node) * frameRecordWords,
                                   clampedNodes[parent] != 0, nodeCoordinates, a2,
                                   attachmentWork + long(mapWorkStride) * node);
    }
    for (int t = int(threadIndex); t < nodeCount * order; t += int(threadCount)) {
        const int node = t / order, g = t % order, parent = parentNodes[node];
        if (parent < 0)
            continue;
        float nodeCoordinates[12];
        for (int s = 0; s < 12; ++s)
            nodeCoordinates[s] = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * parent + s);
        evaluateCenterlineQuadraturePoint(
            modelScalars + modelHeader[ModelAttachmentFrames] + long(node) * frameRecordWords,
            clampedNodes[parent] != 0, nodeCoordinates, g,
            attachmentWork + long(mapWorkStride) * node + MapCenterlineQuadrature + 21 * g);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int t = int(threadIndex); t < 3 * nodeCount; t += int(threadCount)) {
        const int node = t / 3, k = t % 3;
        if (parentNodes[node] < 0)
            continue;
        RestDual modalDisplacement[3] = {constantDual(attachmentModalDisplacement[3 * node]),
                                         constantDual(attachmentModalDisplacement[3 * node + 1]),
                                         constantDual(attachmentModalDisplacement[3 * node + 2])};
        assembleContributionComponent(modelScalars + modelHeader[ModelAttachmentFrames] + long(node) * frameRecordWords,
                                      order, k, modalDisplacement, attachmentWork + long(mapWorkStride) * node);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int node = int(threadIndex); node < nodeCount; node += int(threadCount)) {
        const int parent = parentNodes[node];
        if (parent < 0)
            continue;
        ContributionEvaluation result;
        RestDual frameDerivatives[27];
        float arcParameterPowers[2];
        device const RestDual* a =
            (device const RestDual*)(scratch + instance[InstanceAttachmentWork]) + long(84 + 21 * order) * node;
        const float attachmentParameter =
            modelScalars[modelHeader[ModelAttachmentFrames] + long(node) * frameRecordWords];
        for (int e = 0; e < 9; ++e)
            result.deformedFrame[e] = a[MapFrame + e];
        for (int e = 0; e < 27; ++e)
            frameDerivatives[e] = a[MapFrameDerivatives + e];
        for (int e = 0; e < 3; ++e)
            result.displacement[e] = a[MapDisplacement + e];
        for (int e = 0; e < 36; ++e)
            result.skeletalDerivatives[e] = a[MapSkeletalDerivatives + e];
        arcParameterPowers[0] = attachmentParameter;
        arcParameterPowers[1] = attachmentParameter * attachmentParameter;
        device const float* restAttachmentFrame = modelScalars + modelHeader[ModelAttachmentRestFrames] + 9 * node;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                float v = 0;
                for (int k = 0; k < 3; ++k)
                    v += result.deformedFrame[3 * a + k].x * restAttachmentFrame[3 * k + b];
                attachments[node].localRotation[3 * a + b] = v;
            }
        for (int d = 0; d < 6; ++d) {
            const int axis = d % 3;
            const float sd = arcParameterPowers[d < 3 ? 0 : 1];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    float v = 0;
                    for (int k = 0; k < 3; ++k)
                        v += frameDerivatives[9 * axis + 3 * a + k].x * sd * restAttachmentFrame[3 * k + b];
                    attachments[node].localRotationDerivatives[9 * d + 3 * a + b] = v;
                }
        }
        for (int a = 0; a < 3; ++a) {
            attachments[node].attachmentDisplacement[a] = result.displacement[a].x;
            for (int d = 0; d < 12; ++d)
                attachments[node].attachmentDerivatives[3 * d + a] = result.skeletalDerivatives[3 * d + a].x;
        }
        for (int e = 0; e < 9; ++e)
            attachments[node].deformedFrame[e] = result.deformedFrame[e].x;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (threadIndex == 0) {
        for (int node = 0; node < nodeCount; ++node) {
            device float* result = nodePlacements + 12 * node;
            const int parent = parentNodes[node];
            if (parent < 0) {
                for (int e = 0; e < 12; ++e)
                    result[e] = (e < 9 && e % 4 == 0) ? 1.0f : 0.0f;
                continue;
            }
            device float* parentPlacement = nodePlacements + 12 * parent;
            device const float* restAttachment = modelScalars + modelHeader[ModelRestAttachments] + 3 * node;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    float v = 0;
                    for (int k = 0; k < 3; ++k)
                        v += parentPlacement[3 * a + k] * attachments[node].localRotation[3 * k + b];
                    result[3 * a + b] = v;
                }
            for (int a = 0; a < 3; ++a) {
                float v = parentPlacement[9 + a];
                for (int k = 0; k < 3; ++k)
                    v += parentPlacement[3 * a + k] * (restAttachment[k] + attachments[node].attachmentDisplacement[k])
                         - result[3 * a + k] * restAttachment[k];
                result[9 + a] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    // tangents: one thread a column, down the tree (a node's parent is earlier)
    device float* nodePlacementJacobians = placementScratch + PlacementNodePoses + 12 * nodeCount;
    for (int j = int(threadIndex); j < (tangents ? coordinateCount : 0); j += int(threadCount)) {
        for (int node = 0; node < nodeCount; ++node) {
            const int parent = parentNodes[node];
            if (parent < 0)
                continue;
            device const float* restAttachment = modelScalars + modelHeader[ModelRestAttachments] + 3 * node;
            device float* parentPlacement = nodePlacements + 12 * parent;
            float parentRotationDerivative[9], parentTranslationDerivative[3];
            for (int e = 0; e < 9; ++e)
                parentRotationDerivative[e] = nodePlacementJacobians[(long(parent) * 12 + e) * coordinateCount + j];
            for (int e = 0; e < 3; ++e)
                parentTranslationDerivative[e] =
                    nodePlacementJacobians[(long(parent) * 12 + 9 + e) * coordinateCount + j];
            const int s = findSkeletalCoordinateSlot(skeletalCoordinateIndices, parent, j),
                      modeIndex = j - modeCoordinateStart;
            const bool isParentCoordinate = s >= 0;
            float localRotationDerivatives[9], attachmentDerivatives[3];
            for (int e = 0; e < 9; ++e)
                localRotationDerivatives[e] =
                    (isParentCoordinate && s < 6) ? attachments[node].localRotationDerivatives[9 * s + e] : 0.0f;
            for (int a = 0; a < 3; ++a)
                attachmentDerivatives[a] =
                    isParentCoordinate ? attachments[node].attachmentDerivatives[3 * s + a] : 0.0f;
            if (modeIndex >= 0 && modeIndex < modeCount) {
                device const float* attachmentModeBasis =
                    modelScalars + modelHeader[ModelAttachmentChartBasis] + long(3 * node) * modeCount + modeIndex;
                const float e0 = attachmentModeBasis[0], e1 = attachmentModeBasis[modeCount],
                            e2 = attachmentModeBasis[2 * modeCount];
                for (int a = 0; a < 3; ++a)
                    attachmentDerivatives[a] += attachments[node].deformedFrame[3 * a] * e0
                                                + attachments[node].deformedFrame[3 * a + 1] * e1
                                                + attachments[node].deformedFrame[3 * a + 2] * e2;
            }
            float rotationDerivative[9];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    float v = 0;
                    for (int k = 0; k < 3; ++k)
                        v += parentRotationDerivative[3 * a + k] * attachments[node].localRotation[3 * k + b]
                             + parentPlacement[3 * a + k] * localRotationDerivatives[3 * k + b];
                    rotationDerivative[3 * a + b] = v;
                }
            for (int a = 0; a < 3; ++a) {
                float v = parentTranslationDerivative[a];
                for (int k = 0; k < 3; ++k)
                    v += parentRotationDerivative[3 * a + k]
                             * (restAttachment[k] + attachments[node].attachmentDisplacement[k])
                         + parentPlacement[3 * a + k] * attachmentDerivatives[k]
                         - rotationDerivative[3 * a + k] * restAttachment[k];
                nodePlacementJacobians[(long(node) * 12 + 9 + a) * coordinateCount + j] = v;
            }
            for (int e = 0; e < 9; ++e)
                nodePlacementJacobians[(long(node) * 12 + e) * coordinateCount + j] = rotationDerivative[e];
        }
    }
}

// Packed frame records store each value followed by its rest-space gradient.
static inline RestDual loadFrameDual(device const float* frameRecord, int word) {
    return RestDual(frameRecord[word], frameRecord[word + 1], frameRecord[word + 2], frameRecord[word + 3]);
}

// the swing's first row S e0 and its derivatives along wz (dA) and -wy (dB): all a Gauss node reads (map.c hswing_row0 / dswing_row0_ab)
static void evaluateFirstSwingRow(RestDual wy,
                                  RestDual wz,
                                  thread RestDual* swingRow,
                                  thread RestDual* bendDerivativeA,
                                  thread RestDual* bendDerivativeB) {
    RestDual s = dualProduct(wy, wy) + dualProduct(wz, wz);
    SwingSeries series = evaluateSwingSeries(s.x);
    RestDual a = dualChain(s, series.sincValue, series.sincFirstDerivative),
             b = dualChain(s, series.coscValue, series.coscFirstDerivative),
             a1 = dualChain(s, series.sincFirstDerivative, series.sincSecondDerivative),
             b1 = dualChain(s, series.coscFirstDerivative, series.coscSecondDerivative);
    swingRow[0] = constantDual(1) - dualProduct(b, s);
    swingRow[1] = dualProduct(a, wz);
    swingRow[2] = -dualProduct(a, wy);
    {
        RestDual ds = 2.0f * wz, da = dualProduct(a1, ds), db = dualProduct(b1, ds);
        bendDerivativeA[0] = -(dualProduct(db, s) + dualProduct(b, ds));
        bendDerivativeA[1] = dualProduct(da, wz) + a;
        bendDerivativeA[2] = -dualProduct(da, wy);
    }
    {
        RestDual ds = -2.0f * wy, da = dualProduct(a1, ds), db = dualProduct(b1, ds);
        bendDerivativeB[0] = -(dualProduct(db, s) + dualProduct(b, ds));
        bendDerivativeB[1] = dualProduct(da, wz);
        bendDerivativeB[2] = -(dualProduct(da, wy) - a);
    }
}
// the full swing S and its derivative along one direction: dir 0 along wz (authored a), 1 along -wy (authored b)
static void evaluateSwingDirection(RestDual wy,
                                   RestDual wz,
                                   int dir,
                                   thread const SwingSeries& series,
                                   thread RestDual* swingMatrix,
                                   thread RestDual* swingDerivative) {
    RestDual angleSquared = dualProduct(wy, wy) + dualProduct(wz, wz);
    RestDual sinc = dualChain(angleSquared, series.sincValue, series.sincFirstDerivative),
             cosc = dualChain(angleSquared, series.coscValue, series.coscFirstDerivative),
             sincDerivative = dualChain(angleSquared, series.sincFirstDerivative, series.sincSecondDerivative),
             coscDerivative = dualChain(angleSquared, series.coscFirstDerivative, series.coscSecondDerivative);
    RestDual yy = dualProduct(wy, wy), zz = dualProduct(wz, wz), yz = dualProduct(wy, wz),
             diagonal = constantDual(1) - dualProduct(cosc, angleSquared), byz = dualProduct(cosc, yz),
             awz = dualProduct(sinc, wz), awy = dualProduct(sinc, wy);
    swingMatrix[0] = diagonal;
    swingMatrix[1] = awz;
    swingMatrix[2] = -awy;
    swingMatrix[3] = -awz;
    swingMatrix[4] = diagonal + dualProduct(cosc, yy);
    swingMatrix[5] = byz;
    swingMatrix[6] = awy;
    swingMatrix[7] = byz;
    swingMatrix[8] = diagonal + dualProduct(cosc, zz);
    if (dir == 0) {
        RestDual angleSquaredDerivative = 2.0f * wz, sincChange = dualProduct(sincDerivative, angleSquaredDerivative),
                 coscChange = dualProduct(coscDerivative, angleSquaredDerivative),
                 diagonalDerivative =
                     -(dualProduct(coscChange, angleSquared) + dualProduct(cosc, angleSquaredDerivative)),
                 derivativeAlongZ = dualProduct(sincChange, wz) + sinc, derivativeAlongY = dualProduct(sincChange, wy),
                 crossDerivative = dualProduct(coscChange, yz) + dualProduct(cosc, wy);
        swingDerivative[0] = diagonalDerivative;
        swingDerivative[1] = derivativeAlongZ;
        swingDerivative[2] = -derivativeAlongY;
        swingDerivative[3] = -derivativeAlongZ;
        swingDerivative[4] = diagonalDerivative + dualProduct(coscChange, yy);
        swingDerivative[5] = crossDerivative;
        swingDerivative[6] = derivativeAlongY;
        swingDerivative[7] = crossDerivative;
        swingDerivative[8] = diagonalDerivative + dualProduct(coscChange, zz) + 2.0f * dualProduct(cosc, wz);
    } else {
        RestDual angleSquaredDerivative = -2.0f * wy, sincChange = dualProduct(sincDerivative, angleSquaredDerivative),
                 coscChange = dualProduct(coscDerivative, angleSquaredDerivative),
                 diagonalDerivative =
                     -(dualProduct(coscChange, angleSquared) + dualProduct(cosc, angleSquaredDerivative)),
                 derivativeAlongZ = dualProduct(sincChange, wz), derivativeAlongY = dualProduct(sincChange, wy) - sinc,
                 crossDerivative = dualProduct(coscChange, yz) - dualProduct(cosc, wz);
        swingDerivative[0] = diagonalDerivative;
        swingDerivative[1] = derivativeAlongZ;
        swingDerivative[2] = -derivativeAlongY;
        swingDerivative[3] = -derivativeAlongZ;
        swingDerivative[4] = diagonalDerivative + dualProduct(coscChange, yy) - 2.0f * dualProduct(cosc, wy);
        swingDerivative[5] = crossDerivative;
        swingDerivative[6] = derivativeAlongY;
        swingDerivative[7] = crossDerivative;
        swingDerivative[8] = diagonalDerivative + dualProduct(coscChange, zz);
    }
}
// the frame's partial along one angle (axis 0: a, also the frame itself; 1: b; 2: the twist, also the stretch): one lane a task, no
// rotation arrays beyond the swing's rows (register pressure sets how many simdgroups are resident)
static void evaluateFrameComponent(device const float* frameRecord,
                                   bool isClamped,
                                   thread const float* nodeCoordinates,
                                   int axis,
                                   device RestDual* result) {
    const RestDual arcParameter = loadFrameDual(frameRecord, 0), arcSquared = dualProduct(arcParameter, arcParameter);
    const RestDual bendA = arcParameter * nodeCoordinates[0] + arcSquared * nodeCoordinates[3],
                   bendB = -(arcParameter * nodeCoordinates[1] + arcSquared * nodeCoordinates[4]),
                   twist = arcParameter * nodeCoordinates[2] + arcSquared * nodeCoordinates[5];
    const RestDual cosTwist = dualChain(twist, cos(twist.x), -sin(twist.x)),
                   sinTwist = dualChain(twist, sin(twist.x), cos(twist.x));
    const SwingSeries series = evaluateSwingSeries(bendB.x * bendB.x + bendA.x * bendA.x);
    RestDual swingMatrix[9], swingDerivative[9];
    evaluateSwingDirection(bendB, bendA, axis == 1 ? 1 : 0, series, swingMatrix, swingDerivative);
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            RestDual frameEntry = constantDual(0), derivativeEntry = constantDual(0);
            for (int k = 0; k < 3; ++k) {
                const RestDual restFrameEntry = loadFrameDual(frameRecord, 16 + 4 * (3 * k + row));
                RestDual row, entryDerivative;
                if (column == 0) {
                    row = swingMatrix[k];
                    entryDerivative = axis < 2 ? swingDerivative[k] : constantDual(0);
                } else if (column == 1) {
                    row = dualProduct(swingMatrix[3 + k], cosTwist) + dualProduct(swingMatrix[6 + k], sinTwist);
                    entryDerivative = axis < 2 ? dualProduct(swingDerivative[3 + k], cosTwist)
                                                     + dualProduct(swingDerivative[6 + k], sinTwist)
                                               : dualProduct(swingMatrix[6 + k], cosTwist)
                                                     - dualProduct(swingMatrix[3 + k], sinTwist);
                } else {
                    row = dualProduct(swingMatrix[6 + k], cosTwist) - dualProduct(swingMatrix[3 + k], sinTwist);
                    entryDerivative =
                        axis < 2
                            ? dualProduct(swingDerivative[6 + k], cosTwist)
                                  - dualProduct(swingDerivative[3 + k], sinTwist)
                            : -(dualProduct(swingMatrix[6 + k], sinTwist) + dualProduct(swingMatrix[3 + k], cosTwist));
                }
                frameEntry += dualProduct(restFrameEntry, row);
                derivativeEntry += dualProduct(restFrameEntry, entryDerivative);
            }
            if (axis == 0)
                result[MapFrame + 3 * row + column] = frameEntry;
            result[MapFrameDerivatives + 9 * axis + 3 * row + column] = derivativeEntry;
        }
    if (axis == 2) {
        const RestDual stretchSeed0 = isClamped ? arcParameter : constantDual(1),
                       stretchSeed1 = isClamped ? arcSquared : arcParameter;
        for (int k = 0; k < 3; ++k) {
            const RestDual stretchAlongAxis =
                dualExp(stretchSeed0 * nodeCoordinates[6 + k] + stretchSeed1 * nodeCoordinates[9 + k]);
            result[MapStretch + k] = stretchAlongAxis;
            result[MapStretchDerivatives + k] = dualProduct(stretchAlongAxis, stretchSeed0);
            result[MapStretchDerivatives + 3 + k] = dualProduct(stretchAlongAxis, stretchSeed1);
        }
    }
}
static void evaluateCenterlineQuadraturePoint(device const float* frameRecord,
                                              bool isClamped,
                                              thread const float* nodeCoordinates,
                                              int gaussPoint,
                                              device RestDual* result) {
    const int gaussOffset = 52 + 48 * gaussPoint;
    const RestDual gaussParameter = loadFrameDual(frameRecord, gaussOffset),
                   gaussWeight = loadFrameDual(frameRecord, gaussOffset + 4),
                   restSpeed = loadFrameDual(frameRecord, gaussOffset + 44),
                   gaussParameterSquared = dualProduct(gaussParameter, gaussParameter);
    const RestDual gaussBendA = gaussParameter * nodeCoordinates[0] + gaussParameterSquared * nodeCoordinates[3],
                   gaussBendB = -(gaussParameter * nodeCoordinates[1] + gaussParameterSquared * nodeCoordinates[4]);
    RestDual swingRow[3], bendDerivativeA[3], bendDerivativeB[3];
    evaluateFirstSwingRow(gaussBendB, gaussBendA, swingRow, bendDerivativeA, bendDerivativeB);
    const RestDual stretchSeed0 = isClamped ? gaussParameter : constantDual(1),
                   stretchSeed1 = isClamped ? gaussParameterSquared : gaussParameter,
                   axialStretch = dualExp(stretchSeed0 * nodeCoordinates[6] + stretchSeed1 * nodeCoordinates[9]),
                   arcLengthWeight = dualProduct(gaussWeight, restSpeed),
                   stretchedWeight = dualProduct(axialStretch, arcLengthWeight);
    for (int component = 0; component < 3; ++component) {
        RestDual turned = constantDual(0), bendAEntry = constantDual(0), bendBEntry = constantDual(0);
        for (int k = 0; k < 3; ++k) {
            const RestDual row = loadFrameDual(frameRecord, gaussOffset + 8 + 4 * (3 * component + k));
            turned += dualProduct(row, swingRow[k]);
            bendAEntry += dualProduct(row, bendDerivativeA[k]);
            bendBEntry += dualProduct(row, bendDerivativeB[k]);
        }
        result[component] = dualProduct(dualProduct(turned, axialStretch)
                                            - loadFrameDual(frameRecord, gaussOffset + 8 + 4 * (3 * component)),
                                        arcLengthWeight);
        result[3 + component] = dualProduct(dualProduct(bendAEntry, gaussParameter), stretchedWeight);
        result[6 + component] = dualProduct(dualProduct(bendBEntry, gaussParameter), stretchedWeight);
        result[9 + component] = dualProduct(dualProduct(bendAEntry, gaussParameterSquared), stretchedWeight);
        result[12 + component] = dualProduct(dualProduct(bendBEntry, gaussParameterSquared), stretchedWeight);
        result[15 + component] = dualProduct(dualProduct(turned, stretchSeed0), stretchedWeight);
        result[18 + component] = dualProduct(dualProduct(turned, stretchSeed1), stretchedWeight);
    }
}
// Assemble one displacement component and its twelve skeletal derivatives.
static void assembleContributionComponent(device const float* frameRecord,
                                          int order,
                                          int component,
                                          thread const RestDual* modalDisplacement,
                                          device RestDual* result) {
    const RestDual arcParameter = loadFrameDual(frameRecord, 0), arcSquared = dualProduct(arcParameter, arcParameter);
    RestDual restOffset[3];
    for (int k = 0; k < 3; ++k)
        restOffset[k] = loadFrameDual(frameRecord, 4 + 4 * k);
    RestDual centerlineDisplacement = constantDual(0),
             centerlineDerivatives[6] = {constantDual(0), constantDual(0), constantDual(0),
                                         constantDual(0), constantDual(0), constantDual(0)};
    for (int g = 0; g < order; ++g) {
        device const RestDual* gaussWork = result + MapCenterlineQuadrature + 21 * g;
        centerlineDisplacement += gaussWork[component];
        for (int row = 0; row < 6; ++row)
            centerlineDerivatives[row] += gaussWork[3 + 3 * row + component];
    }
    RestDual deformedChartOffset[3];
    for (int k = 0; k < 3; ++k)
        deformedChartOffset[k] = dualProduct(restOffset[k], result[MapStretch + k]) + modalDisplacement[k];
    RestDual displacement = centerlineDisplacement;
    for (int k = 0; k < 3; ++k)
        displacement += dualProduct(result[MapFrame + 3 * component + k], deformedChartOffset[k])
                        - dualProduct(loadFrameDual(frameRecord, 16 + 4 * (3 * k + component)), restOffset[k]);
    result[MapDisplacement + component] = displacement;
    for (int coordinate = 0; coordinate < 6; ++coordinate) {
        const int axis = coordinate % 3;
        const RestDual seed = coordinate < 3 ? arcParameter : arcSquared;
        RestDual derivative = axis < 2 ? centerlineDerivatives[axis + (coordinate >= 3 ? 2 : 0)] : constantDual(0);
        for (int k = 0; k < 3; ++k)
            derivative += dualProduct(dualProduct(result[MapFrameDerivatives + 9 * axis + 3 * component + k], seed),
                                      deformedChartOffset[k]);
        result[MapSkeletalDerivatives + 3 * coordinate + component] = derivative;
    }
    for (int coordinate = 6; coordinate < 12; ++coordinate) {
        const int k = (coordinate - 6) % 3;
        RestDual derivative = k == 0 ? centerlineDerivatives[4 + (coordinate >= 9 ? 1 : 0)] : constantDual(0);
        derivative += dualProduct(result[MapFrame + 3 * component + k],
                                  dualProduct(restOffset[k], result[MapStretchDerivatives + coordinate - 6]));
        result[MapSkeletalDerivatives + 3 * coordinate + component] = derivative;
    }
}

// Static map contributions, shared by cubature samples and material probes.
struct MapContributionTables {
    device const int* nodes;
    device const float *weights, *frames, *frameValues, *modes;
    int frameWords, modeCount;
};

static inline MapContributionTables mapContributionTables(device const int* modelIntegers,
                                                          device const float* modelScalars,
                                                          device const int* modelHeader) {
    return {modelIntegers + modelHeader[ModelContributionNodes],
            modelScalars + modelHeader[ModelBlendWeightDerivatives],
            modelScalars + modelHeader[ModelContributionFrames],
            modelScalars + modelHeader[ModelContributionFrameValues],
            modelScalars + modelHeader[ModelContributionChartBasis],
            modelHeader[ModelFrameRecordWords],
            modelHeader[ModelModeCount]};
}
static inline int contributionNode(thread const MapContributionTables& s, int e) {
    return s.nodes[e];
}
static inline device const float* contributionBlendWeight(thread const MapContributionTables& s, int e) {
    return s.weights + 4 * e;
}
static inline device const float* contributionRestFrame(thread const MapContributionTables& s, int e) {
    return s.frames + long(e) * s.frameWords;
}
static inline device const float* contributionChartBasis(thread const MapContributionTables& s, int e) {
    return s.modes + long(e) * 12 * s.modeCount;
}

// For a position-only query, evaluate each contributing node's frame and stretch at the
// material coordinate, centerline quadrature, modal displacement, and the blend weight.
// The derivative pass uses these same value routines to reproduce probe positions.
static inline float loadFrameValue(device const float* frameValues, int word) {
    return frameValues[word / 4];
}

static inline float evaluateModalComponent(thread const MapContributionTables& contributions,
                                           int e,
                                           int k,
                                           device const float* coordinates,
                                           int modeCoordinateStart,
                                           int modeCount) {
    device const float* chartBasisRow = contributionChartBasis(contributions, e) + long(k) * modeCount;
    float sum = 0;
    for (int j = 0; j < modeCount; ++j)
        sum += chartBasisRow[j] * coordinates[modeCoordinateStart + j];
    return sum;
}
static inline float3 evaluateCenterlineValue(thread const MapContributionTables& contributions,
                                             int contribution,
                                             int gaussPoint,
                                             device const float* coordinates,
                                             device const int* skeletalCoordinateIndices,
                                             device const int* clampedNodes) {
    device const float* frameValues = contributions.frameValues + long(contribution) * (contributions.frameWords / 4);
    const int node = contributionNode(contributions, contribution);
    const bool isClamped = clampedNodes[node] != 0;
    const float bendALinear = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * node),
                bendBLinear = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * node + 1),
                bendAQuadratic = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * node + 3),
                bendBQuadratic = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * node + 4),
                stretchConstant = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * node + 6),
                stretchLinear = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * node + 9);
    const int gaussOffset = 52 + 48 * gaussPoint;
    const float parameter = loadFrameValue(frameValues, gaussOffset),
                gaussWeight = loadFrameValue(frameValues, gaussOffset + 4),
                restSpeed = loadFrameValue(frameValues, gaussOffset + 44), parameterSquared = parameter * parameter;
    const float bendA = parameter * bendALinear + parameterSquared * bendAQuadratic,
                bendB = -(parameter * bendBLinear + parameterSquared * bendBQuadratic),
                angleSquared = bendB * bendB + bendA * bendA;
    const SwingSeries series = evaluateSwingSeries(angleSquared);
    const float swingRow[3] = {1 - series.coscValue * angleSquared, series.sincValue * bendA,
                               -series.sincValue * bendB};
    const float axialStretch = exp((isClamped ? parameter : 1.0f) * stretchConstant
                                   + (isClamped ? parameterSquared : parameter) * stretchLinear),
                arcLengthWeight = gaussWeight * restSpeed;
    float3 integralEntry;
    for (int ii = 0; ii < 3; ++ii) {
        float turned = 0;
        for (int k = 0; k < 3; ++k)
            turned += loadFrameValue(frameValues, gaussOffset + 8 + 4 * (3 * ii + k)) * swingRow[k];
        integralEntry[ii] =
            (turned * axialStretch - loadFrameValue(frameValues, gaussOffset + 8 + 4 * (3 * ii))) * arcLengthWeight;
    }
    return integralEntry;
}
// Blend the placed node's displacement relative to the rest point.
static inline float3 evaluateContributionValue(thread const MapContributionTables& contributions,
                                               int contribution,
                                               float3 restPoint,
                                               thread const float* modalDisplacement,
                                               float3 centerlineDisplacement,
                                               device const float* coordinates,
                                               device const int* skeletalCoordinateIndices,
                                               device const int* clampedNodes,
                                               device const float* placementScratch) {
    device const float* frameValues = contributions.frameValues + long(contribution) * (contributions.frameWords / 4);
    const int node = contributionNode(contributions, contribution);
    device const float* blendWeightData = contributionBlendWeight(contributions, contribution);
    const bool isClamped = clampedNodes[node] != 0;
    float nodeCoordinates[12];
    for (int k = 0; k < 12; ++k)
        nodeCoordinates[k] = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * node + k);
    const float arcParameter = loadFrameValue(frameValues, 0), arcSquared = arcParameter * arcParameter;
    const float bendA = arcParameter * nodeCoordinates[0] + arcSquared * nodeCoordinates[3],
                bendB = -(arcParameter * nodeCoordinates[1] + arcSquared * nodeCoordinates[4]),
                twist = arcParameter * nodeCoordinates[2] + arcSquared * nodeCoordinates[5], cosTwist = cos(twist),
                sinTwist = sin(twist);
    // swing at (swingY, swingZ) = (bendB, bendA)
    float swingMatrix[9];
    {
        const float angleSquared = bendB * bendB + bendA * bendA;
        const SwingSeries series = evaluateSwingSeries(angleSquared);
        const float sinc = series.sincValue, cosc = series.coscValue, diagonal = 1 - cosc * angleSquared;
        swingMatrix[0] = diagonal;
        swingMatrix[1] = sinc * bendA;
        swingMatrix[2] = -sinc * bendB;
        swingMatrix[3] = -sinc * bendA;
        swingMatrix[4] = diagonal + cosc * bendB * bendB;
        swingMatrix[5] = cosc * bendB * bendA;
        swingMatrix[6] = sinc * bendB;
        swingMatrix[7] = cosc * bendB * bendA;
        swingMatrix[8] = diagonal + cosc * bendA * bendA;
    }
    float bendTwistFrame[9];
    for (int ii = 0; ii < 3; ++ii) {
        bendTwistFrame[3 * ii] = swingMatrix[ii];
        bendTwistFrame[3 * ii + 1] = swingMatrix[3 + ii] * cosTwist + swingMatrix[6 + ii] * sinTwist;
        bendTwistFrame[3 * ii + 2] = swingMatrix[6 + ii] * cosTwist - swingMatrix[3 + ii] * sinTwist;
    }
    const float stretchSeed0 = isClamped ? arcParameter : 1.0f, stretchSeed1 = isClamped ? arcSquared : arcParameter;
    float deformedChartOffset[3], restOffset[3];
    for (int k = 0; k < 3; ++k) {
        restOffset[k] = loadFrameValue(frameValues, 4 + 4 * k);
        deformedChartOffset[k] =
            restOffset[k] * exp(stretchSeed0 * nodeCoordinates[6 + k] + stretchSeed1 * nodeCoordinates[9 + k])
            + modalDisplacement[k];
    }
    float3 displacement;
    for (int ii = 0; ii < 3; ++ii) {
        float v = centerlineDisplacement[ii];
        for (int k = 0; k < 3; ++k) {
            float frameEntry = 0;
            for (int kk = 0; kk < 3; ++kk)
                frameEntry += loadFrameValue(frameValues, 16 + 4 * (3 * kk + ii)) * bendTwistFrame[3 * kk + k];
            v += frameEntry * deformedChartOffset[k]
                 - loadFrameValue(frameValues, 16 + 4 * (3 * k + ii)) * restOffset[k];
        }
        displacement[ii] = v;
    }
    device const float* nodePlacement = placementScratch + PlacementNodePoses + 12 * node;
    float3 placedDisplacement;
    for (int aa = 0; aa < 3; ++aa) {
        float v = nodePlacement[9 + aa] - restPoint[aa];
        for (int k = 0; k < 3; ++k)
            v += nodePlacement[3 * aa + k] * (displacement[k] + restPoint[k]);
        placedDisplacement[aa] = v;
    }
    return blendWeightData[0] * placedDisplacement;
}
// Sum the modal, centerline and skeletal contributions in node order.
static float3 evaluateMaterialPosition(thread const MapContributionTables& contributions,
                                       int firstContribution,
                                       int contributionCount,
                                       float3 restPoint,
                                       device const float* coordinates,
                                       device const int* skeletalCoordinateIndices,
                                       device const int* clampedNodes,
                                       device const float* placementScratch,
                                       int modeCoordinateStart,
                                       int modeCount,
                                       int order) {
    float3 weightedDisplacement = float3(0);
    for (int localContribution = 0; localContribution < contributionCount; ++localContribution) {
        const int contribution = firstContribution + localContribution;
        float modalDisplacement[3];
        for (int k = 0; k < 3; ++k)
            modalDisplacement[k] =
                evaluateModalComponent(contributions, contribution, k, coordinates, modeCoordinateStart, modeCount);
        float3 centerlineDisplacement = float3(0);
        for (int gaussPoint = 0; gaussPoint < order; ++gaussPoint)
            centerlineDisplacement += evaluateCenterlineValue(contributions, contribution, gaussPoint, coordinates,
                                                              skeletalCoordinateIndices, clampedNodes);
        weightedDisplacement +=
            evaluateContributionValue(contributions, contribution, restPoint, modalDisplacement, centerlineDisplacement,
                                      coordinates, skeletalCoordinateIndices, clampedNodes, placementScratch);
    }
    return restPoint + weightedDisplacement;
}

// localContribution listed point's (or localContribution contact sample's) world x by the value-only map - one function, contraction off, for both of its callers
static inline float3 toWorldPosition(float3 bodyPosition,
                                     device const float* committedFrame,
                                     float3 rotationVector,
                                     float3 translationIncrement,
                                     float3x3 committedRotation) {
    float3 rotatedPoint = committedRotation * bodyPosition;
    const float angle = length(rotationVector);
    if (angle >= 1e-20f) {
        const float3 k = rotationVector / angle, axisCrossPoint = cross(k, rotatedPoint);
        const float sinHalfAngle = sin(0.5f * angle);
        rotatedPoint =
            rotatedPoint + (sin(angle) * axisCrossPoint + (2 * sinHalfAngle * sinHalfAngle) * cross(k, axisCrossPoint));
    }
    return float3(committedFrame[9], committedFrame[10], committedFrame[11])
           + float3(committedFrame[12], committedFrame[13], committedFrame[14]) + translationIncrement + rotatedPoint;
}
static float3 evaluateWorldPosition(thread const MapContributionTables& contributions,
                                    int firstContribution,
                                    int contributionCount,
                                    float3 restPoint,
                                    device const float* coordinates,
                                    device const int* skeletalCoordinateIndices,
                                    device const int* clampedNodes,
                                    device const float* placementScratch,
                                    int modeCoordinateStart,
                                    int modeCount,
                                    int order,
                                    device const float* committedFrame,
                                    float3 rotationVector,
                                    float3 translationIncrement,
                                    float3x3 committedRotation) {
    const float3 bodyPosition = evaluateMaterialPosition(contributions, firstContribution, contributionCount, restPoint,
                                                         coordinates, skeletalCoordinateIndices, clampedNodes,
                                                         placementScratch, modeCoordinateStart, modeCount, order);
    return toWorldPosition(bodyPosition, committedFrame, rotationVector, translationIncrement, committedRotation);
}

// A workgroup computes either the node tree placements or a range of material-point contributions.
// Both read the same reduced coordinates and write separate scratch regions.
static inline void evaluateMapWork(device const int* modelIntegers,
                                   device const float* modelScalars,
                                   device const uint* instanceTable,
                                   device const float* bodyState,
                                   device float* scratch,
                                   device const uint2* work,
                                   uint groupIndex,
                                   uint threadIndex,
                                   uint threadCount,
                                   threadgroup float* modalDerivativeRows) {
    const uint2 workItem = work[groupIndex];
    device const uint* instance = instanceTable + workItem.x * InstanceTableWords;

    if (workItem.y >= 0xfffffffeu) {
        evaluateTreePlacement(modelIntegers, modelScalars, instance, bodyState, scratch, threadIndex, threadCount,
                              workItem.y == 0xffffffffu);
        return;
    }

    // Each group handles a consecutive run of map contributions.
    device const int* modelHeader = modelIntegers + instance[InstanceModelOffset];
    const int modeCount = modelHeader[ModelModeCount], modeCoordinateStart = modelHeader[ModelModeCoordinateStart],
              order = modelHeader[ModelQuadratureOrder];
    device const float* coordinates = bodyState + instance[InstanceCoordinates];
    device const int *pointContributionOffsets = modelIntegers + modelHeader[ModelPointContributionOffsets],
                     *clampedNodes = modelIntegers + modelHeader[ModelClampedNodes],
                     *skeletalCoordinateIndices = modelIntegers + modelHeader[ModelNodeCoordinateIndices];
    const MapContributionTables contributions = mapContributionTables(modelIntegers, modelScalars, modelHeader);
    // The CPU prepares the group size when loading the asset.
    const int ppc = int(instance[InstanceContributionsPerGroup]);
    const int end = pointContributionOffsets[modelHeader[ModelCubatureCount] + modelHeader[ModelProbeCount]],
              firstContribution = int(workItem.y);
    const int contributionCount = min(ppc, end - firstContribution);
    if (contributionCount <= 0)
        return;
    const int mapWorkStride = 84 + 21 * order;
    device RestDual* mapWork =
        (device RestDual*)(scratch + instance[InstanceMapWork]) + long(firstContribution) * mapWorkStride;
    const uint lane = threadIndex;
    // 1. the chart sums modalDisplacement(a, k): one lane a row
    for (int chartRow = int(lane); chartRow < 12 * contributionCount; chartRow += 32) {
        device const float* chartBasisRow =
            contributionChartBasis(contributions, firstContribution + chartRow / 12) + (chartRow % 12) * modeCount;
        device const float* qm = coordinates + modeCoordinateStart;
        float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
        int mode = 0;
        for (; mode + 3 < modeCount; mode += 4) {
            sum0 += chartBasisRow[mode] * qm[mode];
            sum1 += chartBasisRow[mode + 1] * qm[mode + 1];
            sum2 += chartBasisRow[mode + 2] * qm[mode + 2];
            sum3 += chartBasisRow[mode + 3] * qm[mode + 3];
        }
        for (; mode < modeCount; ++mode)
            sum0 += chartBasisRow[mode] * qm[mode];
        modalDerivativeRows[chartRow] = (sum0 + sum1) + (sum2 + sum3);
    }
    // 2. the pairs' maps: the frame's angle partials (and the stretch), then each Gauss node - one angleIndex kind a pass over the lanes, so
    // a simdgroup runs one branch at a time with its lanes full (the stage is issue-bound: a branch costs its length whatever lanes instance uses)
    for (int taskIndex = int(lane); taskIndex < contributionCount * AXT; taskIndex += 32) {
        const int localContribution = taskIndex / AXT, angleIndex = taskIndex % AXT,
                  contribution = firstContribution + localContribution,
                  node = contributionNode(contributions, contribution);
        float nodeCoordinates[12];
        for (int s = 0; s < 12; ++s)
            nodeCoordinates[s] = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * node + s);
        for (int angle = AXSPLIT ? angleIndex : 0; angle < (AXSPLIT ? angleIndex + 1 : 3); ++angle)
            evaluateFrameComponent(contributionRestFrame(contributions, contribution), clampedNodes[node] != 0,
                                   nodeCoordinates, angle, mapWork + mapWorkStride * localContribution);
    }
    for (int taskIndex = int(lane); taskIndex < contributionCount * order; taskIndex += 32) {
        const int localContribution = taskIndex / order, gaussPoint = taskIndex % order,
                  contribution = firstContribution + localContribution,
                  node = contributionNode(contributions, contribution);
        float nodeCoordinates[12];
        for (int s = 0; s < 12; ++s)
            nodeCoordinates[s] = readSkeletalCoordinate(coordinates, skeletalCoordinateIndices, 12 * node + s);
        evaluateCenterlineQuadraturePoint(
            contributionRestFrame(contributions, contribution), clampedNodes[node] != 0, nodeCoordinates, gaussPoint,
            mapWork + mapWorkStride * localContribution + MapCenterlineQuadrature + 21 * gaussPoint);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (int taskIndex = int(lane); taskIndex < 3 * contributionCount; taskIndex += 32) {
        const int localContribution = taskIndex / 3, node = taskIndex % 3,
                  contribution = firstContribution + localContribution;
        threadgroup const float* chartComponents = modalDerivativeRows + 12 * localContribution;
        RestDual modalDisplacement[3];
        for (int k = 0; k < 3; ++k)
            modalDisplacement[k] =
                RestDual(chartComponents[k], chartComponents[3 + k], chartComponents[6 + k], chartComponents[9 + k]);
        assembleContributionComponent(contributionRestFrame(contributions, contribution), order, node,
                                      modalDisplacement, mapWork + mapWorkStride * localContribution);
    }
}

kernel void reducedEvaluateTreeAndMaps(device const int* modelIntegers [[buffer(0)]],
                                       device const float* modelScalars [[buffer(1)]],
                                       device const uint* instanceTable [[buffer(2)]],
                                       device const float* bodyState [[buffer(3)]],
                                       device float* scratch [[buffer(4)]],
                                       device const uint2* work [[buffer(5)]],
                                       device const ReducedStepStatus* stepStatus [[buffer(11)]],
                                       uint groupIndex [[threadgroup_position_in_grid]],
                                       uint threadIndex [[thread_index_in_threadgroup]],
                                       uint threadCount [[threads_per_threadgroup]]) {
    if (stepStatus->failure != ReducedStepHealthy)
        return;
    threadgroup float modalDerivativeRows[32 * 12];
    evaluateMapWork(modelIntegers, modelScalars, instanceTable, bodyState, scratch, work, groupIndex, threadIndex,
                    threadCount, modalDerivativeRows);
}
