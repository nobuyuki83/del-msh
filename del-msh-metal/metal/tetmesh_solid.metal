#include <metal_stdlib>
using namespace metal;

/// Jacobi method for a symmetric matrix. `s` becomes the eigenvalues in the diagonal components.
/// The eigenvectors are the columns of the returned matrix
inline float3x3 eigen_decomposition(thread float3x3& s)
{
    float3x3 u(1.f);
    // the convergence is quadratic, so this number of sweeps is enough for `float`
    for (uint i_sweep = 0; i_sweep < 6; ++i_sweep) {
        bool is_diagonal = true;
        for (uint k = 0; k < 3; ++k) {
            const uint p = k == 2 ? 1 : 0;
            const uint q = k == 0 ? 1 : 2;
            const float spq = s[q][p];
            if (abs(spq) <= 1.0e-7f * (abs(s[p][p]) + abs(s[q][q]))) { continue; }
            is_diagonal = false;
            const float theta = 0.5f * (s[q][q] - s[p][p]) / spq;
            const float t = (theta < 0.f ? -1.f : 1.f) / (abs(theta) + sqrt(theta * theta + 1.f));
            const float cs = 1.f / sqrt(t * t + 1.f);
            const float sn = t * cs;
            const uint r = 3 - p - q;
            const float srp = s[p][r];
            const float srq = s[q][r];
            s[p][p] -= t * spq;
            s[q][q] += t * spq;
            s[q][p] = s[p][q] = 0.f;
            s[p][r] = s[r][p] = cs * srp - sn * srq;
            s[q][r] = s[r][q] = sn * srp + cs * srq;
            const float3 up = u[p];
            const float3 uq = u[q];
            u[p] = cs * up - sn * uq;
            u[q] = sn * up + cs * uq;
        }
        if (is_diagonal) { break; }
    }
    return u;
}

/// remove the compression (i.e., the negative eigenvalues) from the symmetric matrix
inline float3x3 project_spd(float3x3 s)
{
    const float3x3 u = eigen_decomposition(s);
    float3x3 res(0.f);
    for (uint k = 0; k < 3; ++k) {
        const float3 v = max(s[k][k], 0.f) * u[k];
        res += float3x3(v * u[k].x, v * u[k].y, v * u[k].z);
    }
    return res;
}

/// Compute the gradient of the shape functions and the deformation gradient, and return the undeformed volume
inline float deformation_gradient(
    uint4 node2vtx,
    device const packed_float3* vtx2xyz_ini,
    device const packed_float3* vtx2xyz_def,
    thread float3* dndx,
    thread float3x3& f)
{
    // edges from the first node
    float3x3 e_ini, e_def;
    for (uint k = 0; k < 3; ++k) {
        e_ini[k] = float3(vtx2xyz_ini[node2vtx[k + 1]]) - float3(vtx2xyz_ini[node2vtx[0]]);
        e_def[k] = float3(vtx2xyz_def[node2vtx[k + 1]]) - float3(vtx2xyz_def[node2vtx[0]]);
    }
    const float3 e12 = cross(e_ini[1], e_ini[2]);
    const float det = dot(e_ini[0], e12);
    dndx[1] = e12 / det;
    dndx[2] = cross(e_ini[2], e_ini[0]) / det;
    dndx[3] = cross(e_ini[0], e_ini[1]) / det;
    dndx[0] = -dndx[1] - dndx[2] - dndx[3];
    f = e_def * transpose(float3x3(dndx[1], dndx[2], dndx[3]));
    return det / 6.f;
}

/// Hessian of the elastic energy of the St.Venant-Kirchhoff material for each tetrahedron.
/// This is the same as `del_geo_core::tet::wdwddw_stvk`.
/// `tet2ddw[i_tet][i_node][j_node]` is a column-major 3x3 matrix
kernel void tet2ddw_stvk(
    device const packed_uint4* tet2vtx [[buffer(0)]],
    device const packed_float3* vtx2xyz_ini [[buffer(1)]],
    device const packed_float3* vtx2xyz_def [[buffer(2)]],
    constant float& lambda [[buffer(3)]],
    constant float& myu [[buffer(4)]],
    constant uint& is_spd_projection [[buffer(5)]],
    device packed_float3* tet2ddw [[buffer(6)]],
    uint i_tet [[thread_position_in_grid]])
{
    float3 dndx[4];
    float3x3 f;
    const float vol =
        deformation_gradient(tet2vtx[i_tet], vtx2xyz_ini, vtx2xyz_def, dndx, f);
    const float3x3 ft = transpose(f);
    // Green-Lagrange strain and 2nd Piola-Kirchhoff stress
    const float3x3 e = 0.5f * (ft * f - float3x3(1.f));
    float3x3 s = 2.f * myu * e + float3x3(lambda * (e[0][0] + e[1][1] + e[2][2]));
    if (is_spd_projection) { s = project_spd(s); }
    const float3x3 b = f * ft;
    for (uint i_node = 0; i_node < 4; ++i_node) {
        const float3 gi = dndx[i_node];
        const float3 fi = f * gi;
        for (uint j_node = 0; j_node < 4; ++j_node) {
            const float3 gj = dndx[j_node];
            const float3 fj = f * gj;
            const float gg = dot(gi, gj);
            const float gsg = dot(gi, s * gj);
            for (uint j_dim = 0; j_dim < 3; ++j_dim) {
                float3 col = lambda * fj[j_dim] * fi + myu * (fi[j_dim] * fj + gg * b[j_dim]);
                col[j_dim] += gsg;
                tet2ddw[((i_tet * 4 + i_node) * 4 + j_node) * 3 + j_dim] = col * vol;
            }
        }
    }
}

/// One-sided Jacobi method for the singular value decomposition `F = U * S * V^T`, where `F` is overwritten by `U`.
/// This is accurate for the small singular values, because `F^T * F` is not computed.
/// `U` and `V` are rotations, and the singular values are positive if `det(F)` is positive
inline float3x3 svd(thread float3x3& f, thread float3& s)
{
    float3x3 v(1.f);
    for (uint i_sweep = 0; i_sweep < 8; ++i_sweep) {
        bool is_orthogonal = true;
        for (uint k = 0; k < 3; ++k) {
            const uint p = k == 2 ? 1 : 0;
            const uint q = k == 0 ? 1 : 2;
            const float3 fp = f[p];
            const float3 fq = f[q];
            const float pp = dot(fp, fp);
            const float qq = dot(fq, fq);
            const float pq = dot(fp, fq);
            if (abs(pq) <= 2.0e-7f * sqrt(pp * qq)) { continue; }
            is_orthogonal = false;
            const float theta = 0.5f * (qq - pp) / pq;
            const float t = (theta < 0.f ? -1.f : 1.f) / (abs(theta) + sqrt(theta * theta + 1.f));
            const float cs = 1.f / sqrt(t * t + 1.f);
            const float sn = t * cs;
            f[p] = cs * fp - sn * fq;
            f[q] = sn * fp + cs * fq;
            const float3 vp = v[p];
            const float3 vq = v[q];
            v[p] = cs * vp - sn * vq;
            v[q] = sn * vp + cs * vq;
        }
        if (is_orthogonal) { break; }
    }
    for (uint k = 0; k < 3; ++k) {
        s[k] = length(f[k]);
        f[k] /= s[k];
    }
    return v;
}

/// Add `coeff * b[i_node] * b[j_node]^T` to the element matrix where `b[i_node] = M * dndx[i_node]`
inline void add_mode(
    thread float3x3 (&ddw)[4][4],
    float coeff,
    float3x3 m,
    thread const float3* dndx)
{
    float3 b[4];
    for (uint i_node = 0; i_node < 4; ++i_node) { b[i_node] = m * dndx[i_node]; }
    for (uint i_node = 0; i_node < 4; ++i_node) {
        for (uint j_node = 0; j_node < 4; ++j_node) {
            const float3 bj = coeff * b[j_node];
            ddw[i_node][j_node] += float3x3(b[i_node] * bj.x, b[i_node] * bj.y, b[i_node] * bj.z);
        }
    }
}

/// `a * b^T`
inline float3x3 outer_product(float3 a, float3 b)
{
    return float3x3(a * b.x, a * b.y, a * b.z);
}

/// Hessian of the elastic energy of the compressible Neo-Hookean material for each tetrahedron.
/// The result is the same as `del_geo_core::tet::wdwddw_neohookean`, but the singular value decomposition is
/// used only to remove the negative eigenvalues, because it increases the rounding error.
/// `is_inverted` becomes 1 if there is a tetrahedron where the energy is not defined
kernel void tet2ddw_neohookean(
    device const packed_uint4* tet2vtx [[buffer(0)]],
    device const packed_float3* vtx2xyz_ini [[buffer(1)]],
    device const packed_float3* vtx2xyz_def [[buffer(2)]],
    constant float& lambda [[buffer(3)]],
    constant float& myu [[buffer(4)]],
    constant uint& is_spd_projection [[buffer(5)]],
    device packed_float3* tet2ddw [[buffer(6)]],
    device atomic_uint* is_inverted [[buffer(7)]],
    uint i_tet [[thread_position_in_grid]])
{
    float3 dndx[4];
    float3x3 f;
    const float vol =
        deformation_gradient(tet2vtx[i_tet], vtx2xyz_ini, vtx2xyz_def, dndx, f);
    const float3x3 cofactor(cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1]));
    const float det = dot(f[0], cofactor[0]);
    float3x3 ddw[4][4];
    if (vol == 0.f || det <= 0.f) {
        atomic_store_explicit(is_inverted, 1, memory_order_relaxed);
        for (uint k = 0; k < 16; ++k) { ddw[k / 4][k % 4] = float3x3(0.f); }
    } else {
        // derivative of the 1st Piola-Kirchhoff stress `myu * F - c * F^-T`
        const float c = myu - lambda * log(det);
        float3 h[4]; // `F^-T * dndx`
        for (uint i_node = 0; i_node < 4; ++i_node) { h[i_node] = cofactor * dndx[i_node] / det; }
        for (uint i_node = 0; i_node < 4; ++i_node) {
            for (uint j_node = 0; j_node < 4; ++j_node) {
                ddw[i_node][j_node] = float3x3(myu * dot(dndx[i_node], dndx[j_node]))
                    + c * outer_product(h[j_node], h[i_node])
                    + lambda * outer_product(h[i_node], h[j_node]);
            }
        }
        if (is_spd_projection) {
            // The eigenvectors w.r.t. `F` are `U * Q * V^T`. Cancel the ones with the negative eigenvalues
            float3 s;
            float3x3 u = f;
            const float3x3 v = svd(u, s);
            // off-diagonal `Q`: symmetric and anti-symmetric
            for (uint i = 0; i < 3; ++i) {
                const uint j = (i + 1) % 3;
                const float r = c / (s[i] * s[j]);
                for (float sign = -1.f; sign < 2.f; sign += 2.f) {
                    const float eigenvalue = myu + r * sign;
                    if (eigenvalue >= 0.f) { continue; }
                    // `Q` is divided by `sqrt(2)`
                    const float3x3 m =
                        outer_product(u[i], v[j]) + sign * outer_product(u[j], v[i]);
                    add_mode(ddw, -0.5f * eigenvalue, m, dndx);
                }
            }
            // diagonal `Q`
            const float3 s_inv = 1.f / s;
            float3x3 a = lambda * outer_product(s_inv, s_inv);
            for (uint k = 0; k < 3; ++k) { a[k][k] += myu + c * s_inv[k] * s_inv[k]; }
            const float3x3 q = eigen_decomposition(a);
            for (uint k = 0; k < 3; ++k) {
                if (a[k][k] >= 0.f) { continue; }
                const float3x3 m = outer_product(u[0], q[k][0] * v[0])
                    + outer_product(u[1], q[k][1] * v[1]) + outer_product(u[2], q[k][2] * v[2]);
                add_mode(ddw, -a[k][k], m, dndx);
            }
        }
    }
    for (uint k = 0; k < 48; ++k) {
        tet2ddw[i_tet * 48 + k] = vol * ddw[k / 12][k / 3 % 4][k % 3];
    }
}
