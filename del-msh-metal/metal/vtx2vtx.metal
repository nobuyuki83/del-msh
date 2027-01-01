#include <metal_stdlib>
using namespace metal;

kernel void graph_screened_poisson(
    device const uint* vtx2idx_offset [[buffer(0)]],
    device const uint* idx2vtx [[buffer(1)]],
    constant float& lambda [[buffer(2)]],
    constant uint& num_vdim [[buffer(3)]],
    device float* vtx2lhs_next [[buffer(4)]], // does not overlap with vtx2lhs_prev
    device const float* vtx2lhs_prev [[buffer(5)]],
    device const float* vtx2rhs [[buffer(6)]],
    uint i_vtx [[thread_position_in_grid]])
{
    device float* lhs = vtx2lhs_next + i_vtx * num_vdim;
    const uint idx0 = vtx2idx_offset[i_vtx];
    const uint idx1 = vtx2idx_offset[i_vtx + 1];
    for (uint i = 0; i < num_vdim; ++i) {
        lhs[i] = vtx2rhs[i_vtx * num_vdim + i];
    }
    for (uint idx = idx0; idx < idx1; ++idx) {
        const uint j_vtx = idx2vtx[idx];
        for (uint i = 0; i < num_vdim; ++i) {
            lhs[i] += lambda * vtx2lhs_prev[j_vtx * num_vdim + i];
        }
    }
    const float inv_dia = 1.f / (1.f + lambda * float(idx1 - idx0));
    for (uint i = 0; i < num_vdim; ++i) {
        lhs[i] *= inv_dia;
    }
}

kernel void laplacian_smoothing(
    device const uint* vtx2idx_offset [[buffer(0)]],
    device const uint* idx2vtx [[buffer(1)]],
    constant float& lambda [[buffer(2)]],
    constant uint& num_vdim [[buffer(3)]],
    device const float* vtx2val [[buffer(4)]],
    device float* vtx2ave [[buffer(5)]],
    uint i_vtx [[thread_position_in_grid]])
{
    device float* ave = vtx2ave + i_vtx * num_vdim;
    const uint idx0 = vtx2idx_offset[i_vtx];
    const uint idx1 = vtx2idx_offset[i_vtx + 1];
    for (uint i = 0; i < num_vdim; ++i) {
        ave[i] *= lambda;
    }
    for (uint idx = idx0; idx < idx1; ++idx) {
        const uint j_vtx = idx2vtx[idx];
        for (uint i = 0; i < num_vdim; ++i) {
            ave[i] += vtx2val[j_vtx * num_vdim + i];
        }
    }
    const float inv_dia = 1.f / (lambda + float(idx1 - idx0));
    for (uint i = 0; i < num_vdim; ++i) {
        ave[i] *= inv_dia;
    }
}

kernel void multiply_graph_laplacian(
    device const uint* vtx2idx_offset [[buffer(0)]],
    device const uint* idx2vtx [[buffer(1)]],
    constant uint& num_vdim [[buffer(2)]],
    device const float* vtx2rhs [[buffer(3)]],
    device float* vtx2lhs [[buffer(4)]],
    uint i_vtx [[thread_position_in_grid]])
{
    device float* lhs = vtx2lhs + i_vtx * num_vdim;
    const uint idx0 = vtx2idx_offset[i_vtx];
    const uint idx1 = vtx2idx_offset[i_vtx + 1];
    const float valence = float(idx1 - idx0);
    for (uint i = 0; i < num_vdim; ++i) {
        lhs[i] = valence * vtx2rhs[i_vtx * num_vdim + i];
    }
    for (uint idx = idx0; idx < idx1; ++idx) {
        const uint j_vtx = idx2vtx[idx];
        for (uint i = 0; i < num_vdim; ++i) {
            lhs[i] -= vtx2rhs[j_vtx * num_vdim + i];
        }
    }
}
