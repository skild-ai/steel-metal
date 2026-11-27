#include <metal_stdlib>
using namespace metal;

kernel void proxy_root_snapshot(device const float* q [[buffer(0)]],
                                device float4* saved [[buffer(1)]],
                                constant uint2& layout [[buffer(2)]],
                                constant uint& worlds [[buffer(3)]],
                                uint w [[thread_position_in_grid]]) {
    if (w < worlds) {
        uint i = w * layout.x + layout.y;
        saved[w] = float4(q[i], q[i + 1], q[i + 2], q[i + 3]);
    }
}
