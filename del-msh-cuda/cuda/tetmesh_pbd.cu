#include <cstdint> // for uint32_t
#include <cuda_runtime.h>
//
#include "del_geo/aabb3.h"
#include "del_geo/edge3.h"
#include "del_geo/mat3_col_major.h"
#include "del_geo/tet.h"
#include "del_geo/tri3.h"
#include "del_geo/vec3.h"

// CUDA version of `del-msh-cpu/src/tetmesh_pbd.rs`

namespace tetmesh_pbd {

using V3f = cuda::std::array<float, 3>;

/// This needs to be the same as `DeviceParams` in `tetmesh_pbd.rs`
struct Params {
    float dt;
    float gravity[3];
    float lambda;
    float myu;
    float thickness;
    float stiff_contact;
    float friction;
    float eps_velocity;
    float container_center[3];
    float container_rad;
    float omega;
};

struct DepthNormal {
    float depth;
    V3f normal;
};

/// how much a vertex violates the constraint of the container, and the outward normal
__device__
DepthNormal container_depth(const Params& params, const float* p)
{
    const V3f v = vec3::sub(p, params.container_center);
    const float r = vec3::norm(v.data());
    return {
        r - (params.container_rad - params.thickness),
        vec3::scale(v.data(), r > 0.f ? 1.f / r : 0.f)};
}

/// remove the component along the unit vector `n`
__device__
V3f tangent(const V3f& v, const float* n)
{
    return vec3::axpy(-vec3::dot(v.data(), n), n, v.data());
}

__device__
float friction_stiff(const Params& params, float force_normal, const V3f& disp)
{
    return params.friction * force_normal
        / fmaxf(vec3::norm(disp.data()), params.eps_velocity * params.dt);
}

/// `m += a * I + b * n * n^T`
__device__
void add_isotropic_and_normal(float* m, float a, float b, const float* n)
{
    for (int i = 0; i < 3; ++i) { m[i * 4] += a; }
    mat3_col_major::add_in_place_scaled_outer_product(m, b, n, n);
}

/// weighted sum of the positions of the four nodes
__device__
V3f relative_vector(const uint32_t* node2vtx, const float* coeff, const float* vtx2xyz)
{
    V3f v = {0.f, 0.f, 0.f};
    for (int i_node = 0; i_node < 4; ++i_node) {
        const float* p = vtx2xyz + node2vtx[i_node] * 3;
        for (int i = 0; i < 3; ++i) { v[i] += coeff[i_node] * p[i]; }
    }
    return v;
}

struct DepthDisp {
    float depth;
    V3f disp;
};

/// How much the constraint is violated and the displacement in the time step at the contact point
__device__
DepthDisp pair_depth_and_disp(
    const Params& params,
    const uint32_t* node2vtx,
    const float* coeff,
    const float* normal,
    const float* vtx2xyz_start,
    const float* vtx2xyz)
{
    const V3f v1 = relative_vector(node2vtx, coeff, vtx2xyz);
    // This is more accurate than the difference of the relative vectors
    V3f disp = {0.f, 0.f, 0.f};
    for (int i_node = 0; i_node < 4; ++i_node) {
        const uint32_t i_vtx = node2vtx[i_node];
        const V3f d = vec3::sub(vtx2xyz + i_vtx * 3, vtx2xyz_start + i_vtx * 3);
        for (int i = 0; i < 3; ++i) { disp[i] += coeff[i_node] * d[i]; }
    }
    return {params.thickness - vec3::dot(v1.data(), normal), tangent(disp, normal)};
}

__device__
auto deformation_gradient(const uint32_t* node2vtx, const float* dndx, const float* vtx2xyz)
{
    return tet::deformation_gradient(
        dndx,
        vtx2xyz + node2vtx[0] * 3, vtx2xyz + node2vtx[1] * 3,
        vtx2xyz + node2vtx[2] * 3, vtx2xyz + node2vtx[3] * 3);
}

/// coefficients of the nearest points between a point and a triangle
__device__
void node2coeff_point_tri(const uint32_t* node2vtx, const float* vtx2xyz, float* coeff)
{
    const auto bc = tri3::nearest_to_point3(
        vtx2xyz + node2vtx[1] * 3, vtx2xyz + node2vtx[2] * 3, vtx2xyz + node2vtx[3] * 3,
        vtx2xyz + node2vtx[0] * 3);
    coeff[0] = 1.f;
    for (int i = 0; i < 3; ++i) { coeff[i + 1] = -bc[i]; }
}

/// coefficients of the nearest points between two edges
__device__
void node2coeff_edge_edge(const uint32_t* node2vtx, const float* vtx2xyz, float* coeff)
{
    const auto r = edge3::nearest_to_edge3(
        vtx2xyz + node2vtx[0] * 3, vtx2xyz + node2vtx[1] * 3,
        vtx2xyz + node2vtx[2] * 3, vtx2xyz + node2vtx[3] * 3);
    coeff[0] = 1.f - r[0];
    coeff[1] = r[0];
    coeff[2] = r[1] - 1.f;
    coeff[3] = -r[1];
}

/// Find the elements `b` that can be in contact with an element `a` of the other bodies.
/// * `pair2vtx` - if this is null, the number of the pairs is written in `elem2idx`.
///   Otherwise, the pairs of the element `i` are written from `elem2idx[i]`
template <int NODE_A, int NODE_B>
__device__
void find_pairs(
    const uint32_t i_elem_a,
    const uint32_t* elem2vtx_a,
    const uint32_t* elem2vtx_b,
    const uint32_t* node2elem_btree,
    const float* node2aabb,
    const uint32_t* vtx2body,
    const float* vtx2xyz0,
    const float* vtx2xyz1,
    const float margin,
    uint32_t* elem2idx,
    uint32_t* pair2vtx,
    float* pair2coeff,
    float* pair2normal)
{
    static_assert(NODE_A + NODE_B == 4, "a pair has four vertices");
    uint32_t node2vtx[4];
    float aabb[6];
    for (int i_node = 0; i_node < NODE_A; ++i_node) {
        const uint32_t i_vtx = elem2vtx_a[i_elem_a * NODE_A + i_node];
        node2vtx[i_node] = i_vtx;
        if (i_node == 0) { aabb3::set_point(aabb, vtx2xyz0 + i_vtx * 3, margin); }
        aabb3::add_point(aabb, vtx2xyz0 + i_vtx * 3, margin);
        aabb3::add_point(aabb, vtx2xyz1 + i_vtx * 3, margin);
    }
    const uint32_t i_body = vtx2body[node2vtx[0]];
    uint32_t num_pair = 0;
    // The depth of the tree is at most the length of the Morton code plus the depth of
    // the sub-tree of the elements with the same code
    constexpr int MAX_STACK = 128;
    uint32_t stack[MAX_STACK];
    int num_stack = 1;
    stack[0] = 0;
    while (num_stack > 0) {
        const uint32_t i_node_bvh = stack[--num_stack];
        const float* b = node2aabb + i_node_bvh * 6;
        if (aabb[0] >= b[3] || b[0] >= aabb[3] ||
            aabb[1] >= b[4] || b[1] >= aabb[4] ||
            aabb[2] >= b[5] || b[2] >= aabb[5]) { continue; }
        const uint32_t i0 = node2elem_btree[i_node_bvh * 3 + 1];
        const uint32_t i1 = node2elem_btree[i_node_bvh * 3 + 2];
        if (i1 != UINT32_MAX) {
            if (num_stack + 2 > MAX_STACK) { __trap(); } // the kernel ends with an error
            stack[num_stack++] = i1;
            stack[num_stack++] = i0;
            continue;
        }
        const uint32_t j_body = vtx2body[elem2vtx_b[i0 * NODE_B]];
        if (i_body == j_body) { continue; }
        // an edge-edge pair is found twice
        if (NODE_A == 2 && i_body > j_body) { continue; }
        for (int i = 0; i < NODE_B; ++i) { node2vtx[NODE_A + i] = elem2vtx_b[i0 * NODE_B + i]; }
        float coeff[4];
        if (NODE_A == 1) { node2coeff_point_tri(node2vtx, vtx2xyz0, coeff); }
        else { node2coeff_edge_edge(node2vtx, vtx2xyz0, coeff); }
        const V3f v0 = relative_vector(node2vtx, coeff, vtx2xyz0);
        const V3f v1 = relative_vector(node2vtx, coeff, vtx2xyz1);
        const float dist = vec3::norm(v0.data());
        if (dist >= margin + vec3::norm(vec3::sub(v1.data(), v0.data()).data())) { continue; }
        if (pair2vtx != nullptr) {
            const uint32_t i_pair = elem2idx[i_elem_a] + num_pair;
            for (int i = 0; i < 4; ++i) {
                pair2vtx[i_pair * 4 + i] = node2vtx[i];
                pair2coeff[i_pair * 4 + i] = coeff[i];
            }
            for (int i = 0; i < 3; ++i) { pair2normal[i_pair * 3 + i] = v0[i] / dist; }
        }
        num_pair += 1;
    }
    if (pair2vtx == nullptr) { elem2idx[i_elem_a] = num_pair; }
}

}

extern "C" {

/// positions after the time step without the constraints
__global__
void tetmesh_pbd_predict(
    const uint32_t num_vtx,
    const tetmesh_pbd::Params* params,
    const float* vtx2xyz,
    const float* vtx2velo,
    float* vtx2trg)
{
    const uint32_t i_vtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_vtx >= num_vtx) { return; }
    const float dt = params->dt;
    for (uint32_t i = i_vtx * 3; i < i_vtx * 3 + 3; ++i) {
        vtx2trg[i] = vtx2xyz[i] + (vtx2velo[i] + params->gravity[i - i_vtx * 3] * dt) * dt;
    }
}

__global__
void tetmesh_pbd_velocity(
    const uint32_t num_vtx,
    const tetmesh_pbd::Params* params,
    const float* vtx2xyz_start,
    const float* vtx2xyz,
    float* vtx2velo)
{
    const uint32_t i_vtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_vtx >= num_vtx) { return; }
    for (uint32_t i = i_vtx * 3; i < i_vtx * 3 + 3; ++i) {
        vtx2velo[i] = (vtx2xyz[i] - vtx2xyz_start[i]) / params->dt;
    }
}

__global__
void tetmesh_pbd_find_pairs_vtx_tri(
    const uint32_t num_elem,
    const uint32_t* elem2vtx_a,
    const uint32_t* elem2vtx_b,
    const uint32_t* node2elem_btree,
    const float* node2aabb,
    const uint32_t* vtx2body,
    const float* vtx2xyz0,
    const float* vtx2xyz1,
    const float margin,
    uint32_t* elem2idx,
    uint32_t* pair2vtx,
    float* pair2coeff,
    float* pair2normal)
{
    const uint32_t i_elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_elem >= num_elem) { return; }
    tetmesh_pbd::find_pairs<1, 3>(
        i_elem, elem2vtx_a, elem2vtx_b, node2elem_btree, node2aabb, vtx2body,
        vtx2xyz0, vtx2xyz1, margin, elem2idx, pair2vtx, pair2coeff, pair2normal);
}

__global__
void tetmesh_pbd_find_pairs_edge_edge(
    const uint32_t num_elem,
    const uint32_t* elem2vtx_a,
    const uint32_t* elem2vtx_b,
    const uint32_t* node2elem_btree,
    const float* node2aabb,
    const uint32_t* vtx2body,
    const float* vtx2xyz0,
    const float* vtx2xyz1,
    const float margin,
    uint32_t* elem2idx,
    uint32_t* pair2vtx,
    float* pair2coeff,
    float* pair2normal)
{
    const uint32_t i_elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_elem >= num_elem) { return; }
    tetmesh_pbd::find_pairs<2, 2>(
        i_elem, elem2vtx_a, elem2vtx_b, node2elem_btree, node2aabb, vtx2body,
        vtx2xyz0, vtx2xyz1, margin, elem2idx, pair2vtx, pair2coeff, pair2normal);
}

/// rotations of the tetrahedra
__global__
void tetmesh_pbd_tet2rot(
    const uint32_t num_tet,
    const uint32_t* tet2vtx,
    const float* tet2dndx,
    const float* vtx2xyz,
    float* tet2rot)
{
    const uint32_t i_tet = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_tet >= num_tet) { return; }
    const auto f = tetmesh_pbd::deformation_gradient(tet2vtx + i_tet * 4, tet2dndx + i_tet * 12, vtx2xyz);
    const auto r = mat3_col_major::closest_rotation(f.data());
    for (int i = 0; i < 9; ++i) { tet2rot[i_tet * 9 + i] = r[i]; }
}

/// stiffness of the friction between the bodies
__global__
void tetmesh_pbd_pair2stiff(
    const uint32_t num_pair,
    const tetmesh_pbd::Params* params,
    const uint32_t* pair2vtx,
    const float* pair2coeff,
    const float* pair2normal,
    const float* vtx2xyz_start,
    const float* vtx2xyz,
    float* pair2stiff)
{
    const uint32_t i_pair = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_pair >= num_pair) { return; }
    const auto c = tetmesh_pbd::pair_depth_and_disp(
        *params, pair2vtx + i_pair * 4, pair2coeff + i_pair * 4, pair2normal + i_pair * 3,
        vtx2xyz_start, vtx2xyz);
    pair2stiff[i_pair] = tetmesh_pbd::friction_stiff(
        *params, params->stiff_contact * fmaxf(c.depth, 0.f), c.disp);
}

/// stiffness of the friction with the container
__global__
void tetmesh_pbd_vtx2stiff(
    const uint32_t num_vtx,
    const tetmesh_pbd::Params* params,
    const uint32_t* vtx2issurf,
    const float* vtx2xyz_start,
    const float* vtx2xyz,
    float* vtx2stiff)
{
    const uint32_t i_vtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_vtx >= num_vtx) { return; }
    const float* p = vtx2xyz + i_vtx * 3;
    const auto c = tetmesh_pbd::container_depth(*params, p);
    if (c.depth <= 0.f || vtx2issurf[i_vtx] == 0) {
        vtx2stiff[i_vtx] = 0.f;
        return;
    }
    const auto disp = tetmesh_pbd::tangent(vec3::sub(p, vtx2xyz_start + i_vtx * 3), c.normal.data());
    vtx2stiff[i_vtx] = tetmesh_pbd::friction_stiff(*params, params->stiff_contact * c.depth, disp);
}

/// number of the constraints around the vertices in the order of the color
__global__
void tetmesh_pbd_jdx2nkdx(
    const uint32_t num_jdx,
    const uint32_t* jdx2vtx,
    const uint32_t* vtx2idx,
    uint32_t* jdx2nkdx)
{
    const uint32_t jdx = blockDim.x * blockIdx.x + threadIdx.x;
    if (jdx >= num_jdx) { return; }
    const uint32_t i_vtx = jdx2vtx[jdx];
    jdx2nkdx[jdx] = vtx2idx[i_vtx + 1] - vtx2idx[i_vtx];
}

/// constraints around the vertices in the order of the color, and the node of the vertex in them
__global__
void tetmesh_pbd_kdx2elem(
    const uint32_t num_jdx,
    const uint32_t* jdx2vtx,
    const uint32_t* vtx2idx,
    const uint32_t* idx2elem,
    const uint32_t* elem2vtx,
    const uint32_t* jdx2kdx,
    uint32_t* kdx2elemnode)
{
    const uint32_t jdx = blockDim.x * blockIdx.x + threadIdx.x;
    if (jdx >= num_jdx) { return; }
    const uint32_t i_vtx = jdx2vtx[jdx];
    uint32_t kdx = jdx2kdx[jdx];
    for (uint32_t idx = vtx2idx[i_vtx]; idx < vtx2idx[i_vtx + 1]; ++idx, ++kdx) {
        const uint32_t i_elem = idx2elem[idx];
        uint32_t i_node = 0;
        while (i_node < 3 && elem2vtx[i_elem * 4 + i_node] != i_vtx) { ++i_node; }
        kdx2elemnode[kdx * 2 + 0] = i_elem;
        kdx2elemnode[kdx * 2 + 1] = i_node;
    }
}

/// Gradient and hessian of a constraint w.r.t. the position of one of its nodes for the vertices of
/// a color. The symmetric hessian is stored as `xx, yy, zz, yz, zx, xy` after the gradient.
__global__
void tetmesh_pbd_kdx2dwddw(
    const uint32_t kdx_begin,
    const uint32_t num_kdx,
    const uint32_t* kdx2elemnode,
    const tetmesh_pbd::Params* params,
    const uint32_t num_tet,
    const uint32_t* elem2vtx,
    const float* tet2dndx,
    const float* tet2volume,
    const float* pair2coeff,
    const float* pair2normal,
    const float* tet2rot,
    const float* pair2stiff,
    const float* vtx2xyz_start,
    const float* vtx2xyz,
    float* kdx2dwddw)
{
    const uint32_t i_thread = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_thread >= num_kdx) { return; }
    const uint32_t kdx = kdx_begin + i_thread;
    const uint32_t i_elem = kdx2elemnode[kdx * 2 + 0];
    const uint32_t i_node = kdx2elemnode[kdx * 2 + 1];
    const uint32_t* node2vtx = elem2vtx + i_elem * 4;
    float dw[3] = {0.f, 0.f, 0.f};
    float ddw[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (i_elem < num_tet) {
        const float* dndx = tet2dndx + i_elem * 12;
        const auto f = tetmesh_pbd::deformation_gradient(node2vtx, dndx, vtx2xyz);
        tet::add_dwddw_corotated_wrt_node(
            dw, ddw, f.data(), tet2rot + i_elem * 9, dndx + i_node * 3,
            params->lambda, params->myu, tet2volume[i_elem]);
    } else {
        const uint32_t i_pair = i_elem - num_tet;
        const float coeff = pair2coeff[i_pair * 4 + i_node];
        const float* normal = pair2normal + i_pair * 3;
        const auto q = tetmesh_pbd::pair_depth_and_disp(
            *params, node2vtx, pair2coeff + i_pair * 4, normal, vtx2xyz_start, vtx2xyz);
        const float stiff = q.depth > 0.f ? params->stiff_contact : 0.f;
        const float stiff_friction = pair2stiff[i_pair];
        for (int i = 0; i < 3; ++i) {
            dw[i] = coeff * (stiff_friction * q.disp[i] - stiff * q.depth * normal[i]);
        }
        tetmesh_pbd::add_isotropic_and_normal(
            ddw, coeff * coeff * stiff_friction, coeff * coeff * (stiff - stiff_friction), normal);
    }
    float* o = kdx2dwddw + kdx * 9;
    for (int i = 0; i < 3; ++i) { o[i] = dw[i]; }
    o[3] = ddw[0]; o[4] = ddw[4]; o[5] = ddw[8];
    o[6] = ddw[5]; o[7] = ddw[2]; o[8] = ddw[1];
}

/// Move the vertices of a color
__global__
void tetmesh_pbd_update_vertices(
    const uint32_t jdx_begin,
    const uint32_t num_jdx,
    const uint32_t* jdx2vtx,
    const uint32_t* jdx2kdx,
    const uint32_t* kdx2elemnode,
    const float* kdx2dwddw,
    const tetmesh_pbd::Params* params,
    const uint32_t num_tet,
    const float* vtx2mass,
    const uint32_t* vtx2issurf,
    const float* vtx2stiff,
    const float* vtx2xyz_start,
    const float* vtx2trg,
    float* vtx2xyz)
{
    const uint32_t i_thread = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_thread >= num_jdx) { return; }
    const uint32_t jdx = jdx_begin + i_thread;
    const uint32_t i_vtx = jdx2vtx[jdx];
    float* p = vtx2xyz + i_vtx * 3;
    const float inertia = vtx2mass[i_vtx] / (params->dt * params->dt);
    float dw[3];
    for (int i = 0; i < 3; ++i) { dw[i] = inertia * (p[i] - vtx2trg[i_vtx * 3 + i]); }
    float ddw[9] = {inertia, 0.f, 0.f, 0.f, inertia, 0.f, 0.f, 0.f, inertia};
    const auto c = tetmesh_pbd::container_depth(*params, p);
    if (vtx2issurf[i_vtx] != 0) {
        const float stiff = c.depth > 0.f ? params->stiff_contact : 0.f;
        const float stiff_friction = vtx2stiff[i_vtx];
        const auto disp = tetmesh_pbd::tangent(vec3::sub(p, vtx2xyz_start + i_vtx * 3), c.normal.data());
        for (int i = 0; i < 3; ++i) {
            dw[i] += stiff * c.depth * c.normal[i] + stiff_friction * disp[i];
        }
        tetmesh_pbd::add_isotropic_and_normal(ddw, stiff_friction, stiff - stiff_friction, c.normal.data());
    }
    const uint32_t kdx0 = jdx2kdx[jdx], kdx1 = jdx2kdx[jdx + 1];
    float sum[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t kdx = kdx0; kdx < kdx1; ++kdx) {
        for (int i = 0; i < 9; ++i) { sum[i] += kdx2dwddw[kdx * 9 + i]; }
    }
    for (int i = 0; i < 3; ++i) { dw[i] += sum[i]; ddw[i * 4] += sum[i + 3]; }
    ddw[5] += sum[6]; ddw[7] += sum[6];
    ddw[2] += sum[7]; ddw[6] += sum[7];
    ddw[1] += sum[8]; ddw[3] += sum[8];
    const auto inv = mat3_col_major::try_inverse(ddw);
    if (!inv) { return; } // the matrix is positive definite because of the inertia
    const auto step = mat3_col_major::mult_vec(inv->data(), dw);
    // The pairs are after the tetrahedra
    const bool has_pair = kdx1 > kdx0 && kdx2elemnode[(kdx1 - 1) * 2] >= num_tet;
    const bool is_near = has_pair || c.depth > -params->thickness;
    const float omega = is_near ? 1.f : params->omega;
    for (int i = 0; i < 3; ++i) { p[i] -= omega * step[i]; }
}

}
