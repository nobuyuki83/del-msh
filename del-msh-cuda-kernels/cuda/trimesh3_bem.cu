#include <cstdint> // for uint32_t
#include <limits.h>
#include <cuda_runtime.h>
//
#include "del_geo/vec3.h"
#include "del_geo/tri3_kelvinlet.h"
#include "del_geo/point3_kelvinlet.h"

/// Multipole data of a BVH node (the force density integrated over the triangles in the node)
/// layout of the 17 floats per node:
///   [0]: area, [1..4]: area-weighted center, [4]: radius of the bounding sphere around center,
///   [5..8]: force `\int f(y) dA`, [8..17]: dipole `\int f(y) (y - center)^T dA` (row-major)
constexpr uint32_t NUM_MOMENT = 17;

__device__ void set_moment_of_triangle(
    float *m,
    const float *p0,
    const float *p1,
    const float *p2,
    const float *rhs0,
    const float *rhs1,
    const float *rhs2)
{
    const float *p[3] = {p0, p1, p2};
    const float *rhs[3] = {rhs0, rhs1, rhs2};
    const auto e01 = vec3::sub(p1, p0);
    const auto e02 = vec3::sub(p2, p0);
    const auto n = vec3::cross(e01.data(), e02.data());
    const float area = 0.5f * vec3::norm(n.data());
    float center[3];
    for (int i = 0; i < 3; ++i) { center[i] = (p0[i] + p1[i] + p2[i]) / 3.f; }
    float radius = 0.f;
    for (int k = 0; k < 3; ++k) {
        const auto d = vec3::sub(p[k], center);
        radius = fmaxf(radius, vec3::norm(d.data()));
    }
    m[0] = area;
    for (int i = 0; i < 3; ++i) { m[1 + i] = center[i]; }
    m[4] = radius;
    for (int j = 0; j < 3; ++j) {
        m[5 + j] = (rhs0[j] + rhs1[j] + rhs2[j]) * area / 3.f;
    }
    // \int phi_k (y - c) dA = A/12 (p_k - c)
    for (int j = 0; j < 3; ++j) {
        for (int l = 0; l < 3; ++l) {
            float s = 0.f;
            for (int k = 0; k < 3; ++k) { s += rhs[k][j] * (p[k][l] - center[l]); }
            m[8 + j * 3 + l] = s * area / 12.f;
        }
    }
}

/// merge the moments of two child nodes `m0` and `m1` into `m`
__device__ void set_moment_merged(float *m, const float *m0, const float *m1)
{
    const float area = m0[0] + m1[0];
    float center[3];
    for (int i = 0; i < 3; ++i) {
        center[i] = (area > 0.f)
            ? (m0[1 + i] * m0[0] + m1[1 + i] * m1[0]) / area
            : 0.5f * (m0[1 + i] + m1[1 + i]);
    }
    const auto d0 = vec3::sub(m0 + 1, center);
    const auto d1 = vec3::sub(m1 + 1, center);
    m[0] = area;
    for (int i = 0; i < 3; ++i) { m[1 + i] = center[i]; }
    m[4] = fmaxf(vec3::norm(d0.data()) + m0[4], vec3::norm(d1.data()) + m1[4]);
    for (int j = 0; j < 3; ++j) { m[5 + j] = m0[5 + j] + m1[5 + j]; }
    // shift the first moments of the children to the new center
    for (int j = 0; j < 3; ++j) {
        for (int l = 0; l < 3; ++l) {
            m[8 + j * 3 + l] = m0[8 + j * 3 + l] + m0[5 + j] * d0[l]
                             + m1[8 + j * 3 + l] + m1[5 + j] * d1[l];
        }
    }
}

extern "C" {

/// Kelvinlet displacement at each evaluation point by summing up all the triangles.
/// One thread per evaluation point.
__global__
void eval_kelvinlet_bruteforce(
    const uint32_t num_tri,
    const uint32_t *tri2vtx,
    const float *vtx2xyz,
    const float *vtx2rhs,
    const uint32_t num_wtx,
    const float *wtx2xyz,
    float *wtx2lhs,
    const float mu,
    const float nu)
{
    const uint32_t i_wtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_wtx >= num_wtx) { return; }
    //
    const float *xyz_wtx = wtx2xyz + i_wtx * 3;
    float acc[3] = {0.f, 0.f, 0.f};
    for (uint32_t i_tri = 0; i_tri < num_tri; ++i_tri) {
        const uint32_t i0 = tri2vtx[i_tri * 3 + 0];
        const uint32_t i1 = tri2vtx[i_tri * 3 + 1];
        const uint32_t i2 = tri2vtx[i_tri * 3 + 2];
        const auto lhs = tri3_kelvinlet::eval_lhs_triangle_kelvinlet(
            vtx2xyz + i0 * 3, vtx2xyz + i1 * 3, vtx2xyz + i2 * 3,
            vtx2rhs + i0 * 3, vtx2rhs + i1 * 3, vtx2rhs + i2 * 3,
            xyz_wtx, mu, nu);
        vec3::add_inplace(acc, lhs.data());
    }
    wtx2lhs[i_wtx * 3 + 0] = acc[0];
    wtx2lhs[i_wtx * 3 + 1] = acc[1];
    wtx2lhs[i_wtx * 3 + 2] = acc[2];
}

/// Compute the multipole moments of all the BVH nodes bottom-up.
/// One thread per BVH node; only the threads of the leaf nodes do the work and climb up the tree.
/// `bvhnodes` - `[parent, child0, child1]` per node, root at 0, leaf if `child1 == UINT_MAX`
/// `bvhnode2flag` - zero-initialized, one per node
__global__
void kelvinlet_moments(
    const uint32_t num_bvhnode,
    const uint32_t *bvhnodes,
    const uint32_t *tri2vtx,
    const float *vtx2xyz,
    const float *vtx2rhs,
    float *bvhnode2moment,
    int *bvhnode2flag)
{
    uint32_t i_bvhnode = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_bvhnode >= num_bvhnode) { return; }
    if (bvhnodes[i_bvhnode * 3 + 2] != UINT_MAX) { return; } // not a leaf
    {
        const uint32_t i_tri = bvhnodes[i_bvhnode * 3 + 1];
        const uint32_t i0 = tri2vtx[i_tri * 3 + 0];
        const uint32_t i1 = tri2vtx[i_tri * 3 + 1];
        const uint32_t i2 = tri2vtx[i_tri * 3 + 2];
        set_moment_of_triangle(
            bvhnode2moment + i_bvhnode * NUM_MOMENT,
            vtx2xyz + i0 * 3, vtx2xyz + i1 * 3, vtx2xyz + i2 * 3,
            vtx2rhs + i0 * 3, vtx2rhs + i1 * 3, vtx2rhs + i2 * 3);
    }
    while (true) {
        const uint32_t i_parent = bvhnodes[i_bvhnode * 3 + 0];
        if (i_parent == UINT_MAX) { return; } // root
        __threadfence(); // make this node's moment visible before raising the flag
        if (atomicCAS(bvhnode2flag + i_parent, 0, 1) == 0) {
            return; // let the thread of the other child merge them
        }
        __threadfence();
        i_bvhnode = i_parent;
        const uint32_t i_child0 = bvhnodes[i_bvhnode * 3 + 1];
        const uint32_t i_child1 = bvhnodes[i_bvhnode * 3 + 2];
        // read the children bypassing L1, as they may be written by other SMs
        float m0[NUM_MOMENT];
        float m1[NUM_MOMENT];
        for (uint32_t i = 0; i < NUM_MOMENT; ++i) {
            m0[i] = __ldcg(bvhnode2moment + i_child0 * NUM_MOMENT + i);
            m1[i] = __ldcg(bvhnode2moment + i_child1 * NUM_MOMENT + i);
        }
        set_moment_merged(bvhnode2moment + i_bvhnode * NUM_MOMENT, m0, m1);
    }
}

/// Barnes-Hut accelerated version of `eval_kelvinlet_bruteforce`.
/// One thread per evaluation point. The BVH is traversed depth-first without a stack
/// using the parent pointers. A node is approximated by its multipole (monopole + dipole)
/// if `radius < theta * distance`; otherwise its triangles are integrated exactly.
__global__
void eval_kelvinlet_barnes_hut(
    const uint32_t *tri2vtx,
    const float *vtx2xyz,
    const float *vtx2rhs,
    const uint32_t num_wtx,
    const float *wtx2xyz,
    float *wtx2lhs,
    const float mu,
    const float nu,
    const uint32_t *bvhnodes,
    const float *bvhnode2moment,
    const float theta)
{
    const uint32_t i_wtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_wtx >= num_wtx) { return; }
    //
    const float *xyz_wtx = wtx2xyz + i_wtx * 3;
    float acc[3] = {0.f, 0.f, 0.f};
    uint32_t i_bvhnode = 0;
    uint32_t i_bvhnode_prev = UINT_MAX;
    while (i_bvhnode != UINT_MAX) {
        const uint32_t i_parent = bvhnodes[i_bvhnode * 3 + 0];
        const uint32_t i_child0 = bvhnodes[i_bvhnode * 3 + 1];
        const uint32_t i_child1 = bvhnodes[i_bvhnode * 3 + 2];
        uint32_t i_bvhnode_next;
        if (i_bvhnode_prev == i_parent) { // arrived from the parent
            const float *m = bvhnode2moment + i_bvhnode * NUM_MOMENT;
            const auto d = vec3::sub(xyz_wtx, m + 1);
            if (m[4] < theta * vec3::norm(d.data())) { // far enough
                const auto lhs = point3_kelvinlet::eval_lhs_point_kelvinlet_with_dipole(
                    m + 1, m + 5, m + 8, xyz_wtx, mu, nu);
                vec3::add_inplace(acc, lhs.data());
                i_bvhnode_next = i_parent;
            } else if (i_child1 == UINT_MAX) { // leaf
                const uint32_t i0 = tri2vtx[i_child0 * 3 + 0];
                const uint32_t i1 = tri2vtx[i_child0 * 3 + 1];
                const uint32_t i2 = tri2vtx[i_child0 * 3 + 2];
                const auto lhs = tri3_kelvinlet::eval_lhs_triangle_kelvinlet(
                    vtx2xyz + i0 * 3, vtx2xyz + i1 * 3, vtx2xyz + i2 * 3,
                    vtx2rhs + i0 * 3, vtx2rhs + i1 * 3, vtx2rhs + i2 * 3,
                    xyz_wtx, mu, nu);
                vec3::add_inplace(acc, lhs.data());
                i_bvhnode_next = i_parent;
            } else {
                i_bvhnode_next = i_child0;
            }
        } else if (i_bvhnode_prev == i_child0) { // finished the first child
            i_bvhnode_next = i_child1;
        } else { // finished the second child
            i_bvhnode_next = i_parent;
        }
        i_bvhnode_prev = i_bvhnode;
        i_bvhnode = i_bvhnode_next;
    }
    wtx2lhs[i_wtx * 3 + 0] = acc[0];
    wtx2lhs[i_wtx * 3 + 1] = acc[1];
    wtx2lhs[i_wtx * 3 + 2] = acc[2];
}

}  // extern "C"
