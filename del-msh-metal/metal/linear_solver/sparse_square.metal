#include <metal_stdlib>
using namespace metal;

// The blocks of the matrices are column-major

kernel void set_zero(
    device float* vals [[buffer(0)]],
    uint i [[thread_position_in_grid]])
{
    vals[i] = 0.f;
}

/// Each thread computes a block of the sparse matrix, by gathering the blocks of the element matrices.
/// The threads do not write to the same block, and the order of the summation is always the same
template <uint NDIM>
kernel void merge(
    device const uint* blk2jdx_offset [[buffer(0)]],
    device const uint* jdx2eblk [[buffer(1)]],
    device const packed_vec<float, NDIM>* eblk2val [[buffer(2)]],
    device packed_vec<float, NDIM>* blk2val [[buffer(3)]],
    uint i_blk [[thread_position_in_grid]])
{
    matrix<float, NDIM, NDIM> sum(0.f);
    for (uint jdx = blk2jdx_offset[i_blk]; jdx < blk2jdx_offset[i_blk + 1]; ++jdx) {
        const uint i_eblk = jdx2eblk[jdx];
        for (uint k = 0; k < NDIM; ++k) {
            sum[k] += vec<float, NDIM>(eblk2val[i_eblk * NDIM + k]);
        }
    }
    for (uint k = 0; k < NDIM; ++k) {
        blk2val[i_blk * NDIM + k] = vec<float, NDIM>(blk2val[i_blk * NDIM + k]) + sum[k];
    }
}

/// add `scale * row2coeff[i_row]` to the diagonal components
template <uint NDIM>
kernel void add_diagonal(
    constant float& scale [[buffer(0)]],
    device const float* row2coeff [[buffer(1)]],
    device float* row2val [[buffer(2)]],
    uint i_row [[thread_position_in_grid]])
{
    for (uint k = 0; k < NDIM; ++k) {
        row2val[i_row * NDIM * NDIM + k * (NDIM + 1)] += scale * row2coeff[i_row];
    }
}

/// remove the rows and the columns of the fixed degrees of freedom except for the diagonal components
template <uint NDIM>
kernel void set_fixed(
    constant float& val_dia [[buffer(0)]],
    device const packed_vec<int, NDIM>* blk2isfix [[buffer(1)]],
    device const uint* row2idx_offset [[buffer(2)]],
    device const uint* idx2col [[buffer(3)]],
    device packed_vec<float, NDIM>* idx2val [[buffer(4)]],
    device packed_vec<float, NDIM>* row2val [[buffer(5)]],
    uint i_row [[thread_position_in_grid]])
{
    const vec<bool, NDIM> isfix_row = vec<int, NDIM>(blk2isfix[i_row]) != 0;
    for (uint k = 0; k < NDIM; ++k) {
        vec<float, NDIM> col = row2val[i_row * NDIM + k];
        col = select(col, vec<float, NDIM>(0.f), isfix_row || vec<bool, NDIM>(isfix_row[k]));
        if (isfix_row[k]) { col[k] = val_dia; }
        row2val[i_row * NDIM + k] = col;
    }
    for (uint idx = row2idx_offset[i_row]; idx < row2idx_offset[i_row + 1]; ++idx) {
        const vec<bool, NDIM> isfix_col = vec<int, NDIM>(blk2isfix[idx2col[idx]]) != 0;
        for (uint k = 0; k < NDIM; ++k) {
            const vec<float, NDIM> col = idx2val[idx * NDIM + k];
            idx2val[idx * NDIM + k] =
                select(col, vec<float, NDIM>(0.f), isfix_row || vec<bool, NDIM>(isfix_col[k]));
        }
    }
}

// kernels for the number of the degrees of freedom of a vertex
#define INSTANTIATE(name, ndim) \
    template [[host_name(#name "_" #ndim)]] kernel decltype(name<ndim>) name<ndim>;
#define INSTANTIATE_ALL(ndim) \
    INSTANTIATE(merge, ndim) \
    INSTANTIATE(add_diagonal, ndim) \
    INSTANTIATE(set_fixed, ndim)
INSTANTIATE_ALL(2)
INSTANTIATE_ALL(3)
