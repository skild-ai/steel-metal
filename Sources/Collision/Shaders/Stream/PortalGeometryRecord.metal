// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

struct PortalGeometryColumn {
    float4 normal, witnessA, witnessB;
};

struct PortalGeometryRecord {
    // Original collider order. center[0].w is zero for an unused row or +/-1
    // for the internal hull order. center[1].w is the inflated query distance.
    float4 center[2];
    float4 linearReach, angularReach[2];
    PortalGeometryColumn column[7];
};
static_assert(sizeof(PortalGeometryRecord) == 26 * 16, "portal tape layout");
