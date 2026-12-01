// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef STEEL_REDUCED_UTIL_H
#define STEEL_REDUCED_UTIL_H

#include <metal_stdlib>
// Position-only and derivative kernels must round the same expression the same way.
#pragma METAL fp contract(off)
using namespace metal;

// Buffer vectors occupy three consecutive floats.
static inline float3 loadPackedFloat3(device const float* values) {
    return float3(values[0], values[1], values[2]);
}

static inline void storePackedFloat3(device float* destination, float3 value) {
    for (uint component = 0; component < 3; ++component)
        destination[component] = value[component];
}

// Buffers hold rows. Metal matrix constructors and subscripts use columns.
static inline float3x3 loadRowMajor3x3(device const float* values) {
    return float3x3(float3(values[0], values[3], values[6]), float3(values[1], values[4], values[7]),
                    float3(values[2], values[5], values[8]));
}

static inline void storeRowMajor3x3(device float* destination, float3x3 matrix) {
    for (uint row = 0; row < 3; ++row)
        for (uint column = 0; column < 3; ++column)
            destination[3 * row + column] = matrix[column][row];
}

// crossProductMatrix(axis) * point == cross(axis, point).
static inline float3x3 crossProductMatrix(float3 axis) {
    return float3x3(float3(0, axis.z, -axis.y), float3(-axis.z, 0, axis.x), float3(axis.y, -axis.x, 0));
}

static float3x3 rotationLeftJacobian(float3 rotationVector) {
    const float angle = length(rotationVector);
    const float3x3 skew = crossProductMatrix(rotationVector);
    float linearCoefficient, quadraticCoefficient;
    if (angle < 0.1f) {
        const float angleSquared = angle * angle;
        linearCoefficient = 0.5f - angleSquared / 24 + angleSquared * angleSquared / 720;
        quadraticCoefficient = 1.0f / 6 - angleSquared / 120 + angleSquared * angleSquared / 5040;
    } else {
        const float sinHalfAngle = sin(0.5f * angle);
        linearCoefficient = 2 * sinHalfAngle * sinHalfAngle / (angle * angle);
        quadraticCoefficient = (angle - sin(angle)) / (angle * angle * angle);
    }
    return float3x3(1.0f) + linearCoefficient * skew + quadraticCoefficient * (skew * skew);
}

static float3x3 rotationExponential(float3 rotationVector) {
    const float angle = length(rotationVector);
    const float3x3 skew = crossProductMatrix(rotationVector);
    float linearCoefficient, quadraticCoefficient;
    if (angle < 1e-3f) {
        linearCoefficient = 1 - angle * angle / 6;
        quadraticCoefficient = 0.5f - angle * angle / 24;
    } else {
        const float sinHalfAngle = sin(0.5f * angle);
        linearCoefficient = sin(angle) / angle;
        quadraticCoefficient = 2 * sinHalfAngle * sinHalfAngle / (angle * angle);
    }
    return float3x3(1.0f) + linearCoefficient * skew + quadraticCoefficient * (skew * skew);
}

// Rodrigues' formula using cross products for the point-only path.
static float3 rotateByRotationVector(float3 rotationVector, float3 point) {
    const float angle = length(rotationVector);
    if (angle < 1e-20f)
        return point;
    const float3 axis = rotationVector / angle;
    const float3 axisCrossPoint = cross(axis, point);
    const float sinHalfAngle = sin(0.5f * angle);
    return point + (sin(angle) * axisCrossPoint + (2 * sinHalfAngle * sinHalfAngle) * cross(axis, axisCrossPoint));
}

static float3x3 pointRotationJacobian(float3 rotatedPoint, float3x3 leftJacobian) {
    return crossProductMatrix(-rotatedPoint) * leftJacobian;
}

// Repair float32 drift while keeping the frame right-handed.
static inline float3x3 orthonormalizeRotation(float3x3 rotation) {
    const float3 firstAxis = normalize(rotation[0]);
    const float3 thirdAxis = normalize(cross(firstAxis, rotation[1]));
    const float3 secondAxis = cross(thirdAxis, firstAxis);
    return float3x3(firstAxis, secondAxis, thirdAxis);
}

#endif
