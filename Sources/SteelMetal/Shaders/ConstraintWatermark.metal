#include <metal_stdlib>
using namespace metal;

// The global peak is the sum sampled at one substep, even if individual worlds peak at different times.
kernel void colored_contact_watermark(device uint* counters [[buffer(0)]],
                                      constant uint3& dimensions [[buffer(1)]]) {
    uint sum = 0;
    for (uint w = 0; w < dimensions.x; w++) sum += counters[w * dimensions.y + dimensions.z + 17u];
    counters[dimensions.z + 16u] = max(counters[dimensions.z + 16u], sum);
}
