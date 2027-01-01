#include <metal_stdlib>
using namespace metal;

/// copy 32-bit values
kernel void copy_u32(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    dst[i] = src[i];
}
