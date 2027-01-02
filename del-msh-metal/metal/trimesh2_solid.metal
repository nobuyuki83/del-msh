#include <metal_stdlib>
using namespace metal;

/// 2nd Piola-Kirchhoff stress `[sxx, syy, sxy]` from the strain `[exx, eyy, 2 * exy]`
inline float3 stress(float3 e, float lambda, float myu)
{
    const float tr = lambda * (e.x + e.y);
    return float3(tr + 2.f * myu * e.x, tr + 2.f * myu * e.y, myu * e.z);
}

/// remove the compression (i.e., the negative eigenvalues) from the stress `[sxx, syy, sxy]`
inline float3 project_spd(float3 s)
{
    const float mean = 0.5f * (s.x + s.y);
    const float2 dev = float2(0.5f * (s.x - s.y), s.z);
    const float rad = length(dev);
    if (mean >= rad) { return s; }
    if (mean <= -rad) { return 0.f; }
    // only the larger eigenvalue `mean + rad` is positive. `rad` is not zero here
    return (0.5f * (mean + rad) / rad) * float3(rad + dev.x, rad - dev.x, dev.y);
}

/// Hessian of the elastic energy of the St.Venant-Kirchhoff material for each triangle.
/// This is the 2D version of `del_geo_core::tri3_cst::wdwddw_stvk`.
/// `tri2ddw[i_tri][i_node][j_node]` is a column-major 2x2 matrix
kernel void tri2ddw_stvk(
    device const packed_uint3* tri2vtx [[buffer(0)]],
    device const packed_float2* vtx2xy_ini [[buffer(1)]],
    device const packed_float2* vtx2xy_def [[buffer(2)]],
    constant float& lambda [[buffer(3)]],
    constant float& myu [[buffer(4)]],
    constant uint& is_spd_projection [[buffer(5)]],
    device packed_float2* tri2ddw [[buffer(6)]],
    uint i_tri [[thread_position_in_grid]])
{
    const uint3 node2vtx = tri2vtx[i_tri];
    // gradient of the shape functions. This is independent of the orientation of the triangle
    const float2 e1 = float2(vtx2xy_ini[node2vtx.y]) - float2(vtx2xy_ini[node2vtx.x]);
    const float2 e2 = float2(vtx2xy_ini[node2vtx.z]) - float2(vtx2xy_ini[node2vtx.x]);
    const float det = e1.x * e2.y - e1.y * e2.x;
    const float area = 0.5f * abs(det);
    const float2 g1 = float2(e2.y, -e2.x) / det;
    const float2 g2 = float2(-e1.y, e1.x) / det;
    const float2 dndx[3] = {-g1 - g2, g1, g2};
    // deformation gradient
    const float2 d1 = float2(vtx2xy_def[node2vtx.y]) - float2(vtx2xy_def[node2vtx.x]);
    const float2 d2 = float2(vtx2xy_def[node2vtx.z]) - float2(vtx2xy_def[node2vtx.x]);
    const float2x2 f = float2x2(d1 * g1.x + d2 * g2.x, d1 * g1.y + d2 * g2.y);
    const float3 strain =
        float3(0.5f * (dot(f[0], f[0]) - 1.f), 0.5f * (dot(f[1], f[1]) - 1.f), dot(f[0], f[1]));
    float3 s = stress(strain, lambda, myu);
    if (is_spd_projection) { s = project_spd(s); }
    // derivative of the strain `[i_node][i_strain]`
    float3x2 b[3];
    for (uint i_node = 0; i_node < 3; ++i_node) {
        const float2 g = dndx[i_node];
        b[i_node] = float3x2(f[0] * g.x, f[1] * g.y, f[0] * g.y + f[1] * g.x);
    }
    for (uint i_node = 0; i_node < 3; ++i_node) {
        for (uint j_node = 0; j_node < 3; ++j_node) {
            const float2 gi = dndx[i_node];
            const float2 gj = dndx[j_node];
            const float geo =
                s.x * gi.x * gj.x + s.y * gi.y * gj.y + s.z * (gi.x * gj.y + gi.y * gj.x);
            for (uint j_dim = 0; j_dim < 2; ++j_dim) {
                const float3 de = float3(b[j_node][0][j_dim], b[j_node][1][j_dim], b[j_node][2][j_dim]);
                float2 col = b[i_node] * stress(de, lambda, myu);
                col[j_dim] += geo;
                tri2ddw[((i_tri * 3 + i_node) * 3 + j_node) * 2 + j_dim] = col * area;
            }
        }
    }
}
