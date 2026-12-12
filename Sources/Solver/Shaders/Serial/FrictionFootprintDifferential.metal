// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

namespace friction_anchor {
struct FootprintInput {
    int2 anchors; // staged slots of the two support edges, or -1
    int tangentRow; // first tangent of this slot, in the recorded row buffer
    int padding;
    float2 edgeWeights; // derivative of edge mean minus extremal point
    float4 axis, arm;   // principal axis and extremal point minus its edge mean
    float4 centerColumns[3]; // xyz = d(axis)/d(center[j]), w = d(axis[j])/d(gap)
    float4 normalColumns[3]; // derivative wrt the seed's row normal
};

#if STEEL_RECORD_PULLBACK
// L = edgeMean + axis * dot(axis, extreme - edgeMean). Record only the
// correction to following the extreme witness, and only on nontrivial edges.
template<typename Entry>
struct RecordFootprint {
    device Entry* entries;
    float normalSign;

    template<typename Data>
    void projection(thread Data& data, uint seed, uint end, uint members, uint2 extreme, float3 axis, float3 centroid,
                    float3 origin, float spread, float2 limits, float tolerance, float3 lowMean, float3 highMean,
                    int2 count, int4 square) const {
        const float3 normal = data.normal(seed), across = cross(normal, axis);
        float2 normalCovariance = 0;
        float3 u = 0, v = 0;
        float gapU = 0, gapV = 0, side = 0, invLength = 0;
        if (square.x >= 0) {
            side = square.w == 0 ? .5f : -.5f;
            gapU = side * (data.gap(square.y) - data.gap(square.x));
            gapV = side * (data.gap(square.z) - data.gap(square.x));
            u = data.center(square.y) - data.center(square.x) + gapU * normal;
            v = data.center(square.z) - data.center(square.x) + gapV * normal;
            float3 raw = cross(cross(u, v), normal);
            invLength = (dot(raw, axis) < 0 ? -1.f : 1.f) / length(raw);
        }
        const int2 destinations(count.x > 1 ? int(data.slot(extreme.x)) : -1,
                                count.y > 1 ? int(data.slot(extreme.y)) : -1);
        for (uint bits = members, c = seed; c < end; c = next_member(data, c, seed, end, bits)) {
            bool active = data.eligible(c);
            if (!active && c != seed) continue;
            device auto& rec = entries[data.slot(c)].footprint;
            rec.anchors = destinations;
            float3 y = data.center(c) - centroid;
            float projection = dot(data.center(c) - origin, axis);
            rec.edgeWeights = float2(active && projection <= limits.x + tolerance ? 1.f / count.x : 0.f,
                                     active && projection >= limits.y - tolerance ? 1.f / count.y : 0.f)
                              - float2(c == extreme.x, c == extreme.y);
            float3 gapColumn = 0;
            float3 centerGain = 0;
            float du = float(int(c) == square.y) - float(int(c) == square.x);
            float dv = float(int(c) == square.z) - float(int(c) == square.x);
            if (square.x >= 0) {
                float3 raw = cross(cross(du * side * normal, v) + cross(u, dv * side * normal), normal);
                gapColumn = invLength * (raw - axis * dot(axis, raw));
            } else if (active) {
                // Covariance eigenvector derivative in the plane tangent to the seed normal.
                float2 along(dot(y, axis), dot(y, across));
                centerGain = (along.x * across + along.y * axis) / spread;
                normalCovariance += dot(y, normal) * along;
            }
            for (int j = 0; j < 3; ++j) {
                float3 basis = 0;
                basis[j] = 1;
                float3 column = across * centerGain[j];
                if (square.x >= 0) {
                    float3 raw = cross(cross(du * basis, v) + cross(u, dv * basis), normal);
                    column = invLength * (raw - axis * dot(axis, raw));
                }
                rec.centerColumns[j] = float4(column, gapColumn[j]);
                rec.normalColumns[j] = 0;
            }
        }
        device auto& root = entries[data.slot(seed)].footprint;
        for (int j = 0; j < 3; ++j) {
            float3 basis = 0;
            basis[j] = 1;
            float3 column;
            if (square.x >= 0) {
                float3 raw = cross(cross(gapU * basis, v) + cross(u, gapV * basis), normal) + cross(cross(u, v), basis);
                column = invLength * (raw - axis * dot(axis, raw));
            } else {
                column = -normal * axis[j] - across * (normalCovariance.x * across[j] + normalCovariance.y * axis[j]) / spread;
            }
            root.normalColumns[j] = float4(normalSign * column, 0);
        }
        for (int k = 0; k < 2; ++k) {
            if (destinations[k] < 0) continue;
            device auto& rec = entries[destinations[k]].footprint;
            rec.axis = float4(axis, 0);
            rec.arm = float4(data.center(extreme[k]) - (k == 0 ? lowMean : highMean), 0);
        }
    }
};
#endif
}
