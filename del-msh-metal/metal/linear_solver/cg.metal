#include <metal_stdlib>
using namespace metal;

/// Number of the threads in a group, which compute a part of the dot products.
/// This should be the same as the one in "cg.rs"
constant uint GROUP_SIZE = 256;

constant uint RUNNING = 0;
constant uint FINISHED = 1;
constant uint NOT_POSITIVE_DEFINITE = 2;

/// The coefficients stay on the GPU, so the CPU does not need to wait for every iteration.
/// The kernels do nothing unless the status is RUNNING. The layout should be consistent with "cg.rs"
struct State {
    uint status;
    uint num_iter;
    float sqnorm_res_ini;
    float rpr; // ({r}, {Pr})
    float alpha;
    float beta;
};

/// The matrix is column-major
template <uint NDIM>
inline vec<float, NDIM> mult_matn(device const packed_vec<float, NDIM>* col, vec<float, NDIM> v)
{
    vec<float, NDIM> res = 0.f;
    for (uint k = 0; k < NDIM; ++k) {
        res += vec<float, NDIM>(col[k]) * v[k];
    }
    return res;
}

inline float2x2 inverse(float2x2 m)
{
    return float2x2(m[1][1], -m[0][1], -m[1][0], m[0][0]) * (1.f / determinant(m));
}

inline float3x3 inverse(float3x3 m)
{
    const float3 bc = cross(m[1], m[2]);
    return transpose(float3x3(bc, cross(m[2], m[0]), cross(m[0], m[1]))) * (1.f / dot(m[0], bc));
}

/// sum of the values of the threads in a group
inline void sum_in_group(
    float2 val,
    device float2* group2sum,
    threadgroup float2* simd2sum,
    uint i_group,
    uint i_simd,
    uint num_simd,
    uint i_thread)
{
    simd2sum[i_simd] = simd_sum(val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i_thread == 0) {
        float2 sum = 0.f;
        for (uint k = 0; k < num_simd; ++k) {
            sum += simd2sum[k];
        }
        group2sum[i_group] = sum;
    }
}

/// `{u} = 0`, and the inverse of the diagonal blocks for the block Jacobi preconditioner
template <uint NDIM>
kernel void initialize(
    device const packed_vec<float, NDIM>* row2val [[buffer(0)]],
    device packed_vec<float, NDIM>* row2inv [[buffer(1)]],
    device packed_vec<float, NDIM>* u_vec [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    u_vec[i] = vec<float, NDIM>(0.f);
    // scaled to avoid the overflow of the determinant
    float scale = 0.f;
    for (uint k = 0; k < NDIM; ++k) {
        scale = max(scale, abs(row2val[i * NDIM + k][k]));
    }
    scale = 1.f / scale;
    matrix<float, NDIM, NDIM> mat;
    for (uint k = 0; k < NDIM; ++k) {
        mat[k] = vec<float, NDIM>(row2val[i * NDIM + k]) * scale;
    }
    mat = inverse(mat);
    for (uint k = 0; k < NDIM; ++k) {
        row2inv[i * NDIM + k] = mat[k] * scale;
    }
}

/// `{Ap} = [A]{p}` and `({p}, {Ap})`
template <uint NDIM>
kernel void mult_mat(
    device const State& state [[buffer(0)]],
    constant uint& num_blk [[buffer(1)]],
    device const uint* row2idx_offset [[buffer(2)]],
    device const uint* idx2col [[buffer(3)]],
    device const packed_vec<float, NDIM>* idx2val [[buffer(4)]],
    device const packed_vec<float, NDIM>* row2val [[buffer(5)]],
    device const packed_vec<float, NDIM>* p_vec [[buffer(6)]],
    device packed_vec<float, NDIM>* ap_vec [[buffer(7)]],
    device float2* group2sum [[buffer(8)]],
    threadgroup float2* simd2sum [[threadgroup(0)]],
    uint i [[thread_position_in_grid]],
    uint i_group [[threadgroup_position_in_grid]],
    uint i_thread [[thread_index_in_threadgroup]],
    uint i_simd [[simdgroup_index_in_threadgroup]],
    uint num_simd [[simdgroups_per_threadgroup]])
{
    float2 val = 0.f;
    if (i < num_blk && state.status == RUNNING) {
        const vec<float, NDIM> p = p_vec[i];
        vec<float, NDIM> ap = mult_matn<NDIM>(row2val + i * NDIM, p);
        for (uint idx = row2idx_offset[i]; idx < row2idx_offset[i + 1]; ++idx) {
            ap += mult_matn<NDIM>(idx2val + idx * NDIM, p_vec[idx2col[idx]]);
        }
        ap_vec[i] = ap;
        val.x = dot(p, ap);
    }
    sum_in_group(val, group2sum, simd2sum, i_group, i_simd, num_simd, i_thread);
}

/// `alpha = ({r}, {Pr}) / ({p}, {Ap})`
kernel void set_alpha(
    device State& state [[buffer(0)]],
    constant uint& num_group [[buffer(1)]],
    device const float2* group2sum [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (state.status != RUNNING) { return; }
    float pap = 0.f;
    for (uint k = 0; k < num_group; ++k) {
        pap += group2sum[k].x;
    }
    if (pap <= 0.f) {
        state.status = NOT_POSITIVE_DEFINITE;
        return;
    }
    state.alpha = state.rpr / pap;
}

/// `{u} += alpha * {p}` and `{r} -= alpha * {Ap}`
template <uint NDIM>
kernel void update_solution(
    device const State& state [[buffer(0)]],
    device const packed_vec<float, NDIM>* p_vec [[buffer(1)]],
    device const packed_vec<float, NDIM>* ap_vec [[buffer(2)]],
    device packed_vec<float, NDIM>* u_vec [[buffer(3)]],
    device packed_vec<float, NDIM>* r_vec [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (state.status != RUNNING) { return; }
    u_vec[i] = vec<float, NDIM>(u_vec[i]) + state.alpha * vec<float, NDIM>(p_vec[i]);
    r_vec[i] = vec<float, NDIM>(r_vec[i]) - state.alpha * vec<float, NDIM>(ap_vec[i]);
}

/// `{Pr} = [P]{r}`, `({r}, {Pr})` and `({r}, {r})`
template <uint NDIM>
kernel void precondition(
    device const State& state [[buffer(0)]],
    constant uint& num_blk [[buffer(1)]],
    device const packed_vec<float, NDIM>* row2inv [[buffer(2)]],
    device const packed_vec<float, NDIM>* r_vec [[buffer(3)]],
    device packed_vec<float, NDIM>* pr_vec [[buffer(4)]],
    device float2* group2sum [[buffer(5)]],
    threadgroup float2* simd2sum [[threadgroup(0)]],
    uint i [[thread_position_in_grid]],
    uint i_group [[threadgroup_position_in_grid]],
    uint i_thread [[thread_index_in_threadgroup]],
    uint i_simd [[simdgroup_index_in_threadgroup]],
    uint num_simd [[simdgroups_per_threadgroup]])
{
    float2 val = 0.f;
    if (i < num_blk && state.status == RUNNING) {
        const vec<float, NDIM> r = r_vec[i];
        const vec<float, NDIM> pr = mult_matn<NDIM>(row2inv + i * NDIM, r);
        pr_vec[i] = pr;
        val = float2(dot(r, pr), dot(r, r));
    }
    sum_in_group(val, group2sum, simd2sum, i_group, i_simd, num_simd, i_thread);
}

/// Check the convergence, and compute `beta`, which is the ratio of `({r}, {Pr})` to the previous one
kernel void set_beta(
    device State& state [[buffer(0)]],
    constant uint& num_group [[buffer(1)]],
    device const float2* group2sum [[buffer(2)]],
    constant uint& is_first [[buffer(3)]],
    constant float& conv_ratio_tol [[buffer(4)]],
    device float* iter2ratio [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (state.status != RUNNING) { return; }
    float2 sum = 0.f;
    for (uint k = 0; k < num_group; ++k) {
        sum += group2sum[k];
    }
    const float rpr = sum.x;
    const float sqnorm_res = sum.y;
    if (is_first) {
        state.sqnorm_res_ini = sqnorm_res;
        state.beta = 0.f;
        if (sqnorm_res < FLT_MIN) {
            state.status = FINISHED;
            return;
        }
    } else {
        const float ratio = sqrt(sqnorm_res / state.sqnorm_res_ini);
        iter2ratio[state.num_iter] = ratio;
        state.num_iter += 1;
        state.beta = rpr / state.rpr;
        if (ratio < conv_ratio_tol || sqnorm_res == 0.f) {
            state.status = FINISHED;
            return;
        }
    }
    state.rpr = rpr;
    if (rpr <= 0.f) {
        state.status = NOT_POSITIVE_DEFINITE;
    }
}

/// `{p} = {Pr} + beta * {p}`
template <uint NDIM>
kernel void update_direction(
    device const State& state [[buffer(0)]],
    device const packed_vec<float, NDIM>* pr_vec [[buffer(1)]],
    device packed_vec<float, NDIM>* p_vec [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (state.status != RUNNING) { return; }
    // `p_vec` is not initialized before the first iteration
    const vec<float, NDIM> p = state.num_iter == 0 ? vec<float, NDIM>(0.f) : vec<float, NDIM>(p_vec[i]);
    p_vec[i] = vec<float, NDIM>(pr_vec[i]) + state.beta * p;
}

// kernels for the number of the degrees of freedom of a vertex
#define INSTANTIATE(name, ndim) \
    template [[host_name(#name "_" #ndim)]] kernel decltype(name<ndim>) name<ndim>;
#define INSTANTIATE_ALL(ndim) \
    INSTANTIATE(initialize, ndim) \
    INSTANTIATE(mult_mat, ndim) \
    INSTANTIATE(update_solution, ndim) \
    INSTANTIATE(precondition, ndim) \
    INSTANTIATE(update_direction, ndim)
INSTANTIATE_ALL(2)
INSTANTIATE_ALL(3)
