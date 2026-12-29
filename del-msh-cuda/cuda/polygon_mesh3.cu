#include <cstdint>
#include <cuda_runtime.h>
#include <cfloat>
#include "del_geo/tet.h"
#include "del_geo/vec3.h"

namespace {
using Vec = cuda::std::array<float, 3>;

__device__ Vec operator+(const Vec& a, const Vec& b) {
    return vec3::add(a.data(), b.data());
}
__device__ Vec operator-(const Vec& a, const Vec& b) {
    return vec3::sub(a.data(), b.data());
}
__device__ Vec operator*(float s, const Vec& a) {
    return vec3::scale(a.data(), s);
}
__device__ float dot(const Vec& a, const Vec& b) {
    return vec3::dot(a.data(), b.data());
}
__device__ float norm(const Vec& p) {
    return sqrtf(dot(p, p));
}
__device__ Vec load_point(const float* xyz, size_t i) {
    return {xyz[3*i], xyz[3*i + 1], xyz[3*i + 2]};
}
__device__ float clamp01(float t) {
    return fminf(1.f, fmaxf(0.f, t));
}
__device__ float edge_param(const Vec& a, const Vec& b, const Vec& q) {
    const Vec d = b - a;
    const float length2 = dot(d, d);
    return length2 > FLT_EPSILON ? clamp01(-dot(d, a - q) / length2) : 0.5f;
}

struct Projection {
    Vec point;
    float u, v;
};

// Match del_geo_core::tri3::nearest_to_point3, including its edge tie order.
__device__ Projection nearest_triangle(const Vec& a, const Vec& b, const Vec& c, const Vec& q) {
    const Vec s = q + vec3::cross((b - a).data(), (c - a).data());
    const float x = tet::tet_vol6(b.data(), c.data(), q.data(), s.data()) * (1.f / 6.f);
    const float y = tet::tet_vol6(c.data(), a.data(), q.data(), s.data()) * (1.f / 6.f);
    const float z = tet::tet_vol6(a.data(), b.data(), q.data(), s.data()) * (1.f / 6.f);
    const float inv = 1.f / (x + y + z);
    const float r0 = x * inv, r1 = y * inv, r2 = z * inv;
    if (r0 >= 0.f && r1 >= 0.f && r2 >= 0.f)
        return {r0*a + r1*b + r2*c, r1, 1.f - r0 - r1};

    const Vec ab = a + edge_param(a, b, q) * (b - a);
    const Vec bc = b + edge_param(b, c, q) * (c - b);
    const Vec ca = c + edge_param(c, a, q) * (a - c);
    const float dab = norm(ab - q), dbc = norm(bc - q), dca = norm(ca - q);
    if (dbc < dca && dbc < dab) {
        const float u = norm(bc - c) / norm(b - c);
        return {bc, u, 1.f - u};
    }
    if (dca < dab) {
        const float v = 1.f - norm(ca - c) / norm(a - c);
        return {ca, 0.f, v};
    }
    const float u = 1.f - norm(ab - b) / norm(a - b);
    return {ab, u, 0.f};
}

__device__ Vec bilinear(const Vec* p, float u, float v) {
    return (1.f-u)*(1.f-v)*p[0] + u*(1.f-v)*p[1] + u*v*p[2] + (1.f-u)*v*p[3];
}

// Work in query-relative coordinates, as in del_geo_core::quad3::nearest_to_origin.
__device__ Projection nearest_quad(const Vec* p) {
    const float2 seeds[] = {{0,0}, {1,0}, {1,1}, {0,1}, {0.5f,0.5f}};
    const Vec duv = p[0] - p[1] + p[2] - p[3];
    Projection best{};
    float distance = FLT_MAX;
    for (const auto& seed : seeds) {
        float u = seed.x, v = seed.y;
        for (int iter = 0; iter < 4; ++iter) {
            const Vec q = bilinear(p, u, v);
            const Vec du = -(1.f-v)*p[0] + (1.f-v)*p[1] + v*p[2] - v*p[3];
            const Vec dv = -(1.f-u)*p[0] - u*p[1] + u*p[2] + (1.f-u)*p[3];
            const float a = dot(du, du), b = dot(dv, du) + dot(duv, q), c = dot(dv, dv);
            const float det = a*c - b*b;
            if (fabsf(det) < 1.e-30f) break;
            const float inv = 1.f / det, f = -dot(du, q), g = -dot(dv, q);
            u += c*inv*f + (-b*inv)*g;
            v += (-b*inv)*f + a*inv*g;
        }
        constexpr float tol = 1.e-4f;
        if (u > -tol && u < 1.f+tol && v > -tol && v < 1.f+tol) {
            const Vec q = bilinear(p, u, v);
            const float d = norm(q);
            if (d < distance) {
                distance = d;
                best = {q, clamp01(u), clamp01(v)};
            }
        }
    }
    if (distance < FLT_MAX) return best;

    // The closest point is on a boundary edge.
    for (int j = 0; j < 4; ++j) {
        const Vec a = p[j], b = p[(j + 1) % 4];
        const float t = edge_param(a, b, Vec{});
        const Vec q = (1.f-t)*a + t*b;
        const float d = norm(q);
        if (d < distance) {
            distance = d;
            const float u = j == 0 ? t : j == 1 ? 1.f : j == 2 ? 1.f-t : 0.f;
            const float v = j == 0 ? 0.f : j == 1 ? t : j == 2 ? 1.f : 1.f-t;
            best = {q, u, v};
        }
    }
    return best;
}
struct Nearest {
    float dist = FLT_MAX, u = 0.f, v = 0.f;
    uint32_t face = UINT32_MAX;

    __device__ void consider(uint32_t f, const Vec& q, uint32_t num_idx, uint32_t num_vtx,
                             const uint32_t* elem2idx_offset, const uint32_t* idx2vtx,
                             const float* vtx2xyz) {
        const uint32_t start = elem2idx_offset[f], end = elem2idx_offset[f+1];
        if (end > num_idx || start > end) return;
        const uint32_t n = end - start;
        if (n != 3 && n != 4) return;
        const uint32_t* ids = idx2vtx + start;
        if (ids[0] >= num_vtx || ids[1] >= num_vtx || ids[2] >= num_vtx ||
            (n == 4 && ids[3] >= num_vtx)) return;
        const Vec a = load_point(vtx2xyz, ids[0]), b = load_point(vtx2xyz, ids[1]);
        const Vec c = load_point(vtx2xyz, ids[2]);
        Projection hit;
        if (n == 3) {
            hit = nearest_triangle(a, b, c, q);
        } else {
            const Vec p[] = {a-q, b-q, c-q, load_point(vtx2xyz, ids[3])-q};
            hit = nearest_quad(p);
            hit.point = hit.point + q;
        }
        const float d = norm(hit.point - q);
        if (d < dist || (d == dist && f < face)) {
            dist = d;
            face = f;
            u = hit.u;
            v = hit.v;
        }
    }
};

// The quad solver accepts parameters up to 1e-4 outside each end of [0,1].
// Allow for extrapolation in both directions and floating-point roundoff.
__device__ float box_distance(const float* box, const Vec& q) {
    Vec delta;
    for (int k = 0; k < 3; ++k) {
        const float lo = box[k], hi = box[k+3];
        const float scale = fmaxf(fabsf(q[k]), fmaxf(fabsf(lo), fabsf(hi)));
        const float pad = 2.01e-4f * (hi - lo) + 8.f * FLT_EPSILON * scale;
        delta[k] = fmaxf(0.f, fmaxf(lo - q[k], q[k] - hi) - pad);
    }
    return norm(delta);
}
} // namespace

// One warp per query. Reduce by (distance, face index) so equal distances
// select the first face in CSR order, just like the serial CPU scan.
extern "C" __global__ void find_nearest_bruteforce(
    uint32_t num_wtx, uint32_t num_elem, uint32_t num_idx, uint32_t num_vtx,
    const uint32_t* elem2idx_offset, const uint32_t* idx2vtx,
    const float* vtx2xyz, const float* wtx2xyz, uint32_t* wtx2elem, float* wtx2uv)
{
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (i >= num_wtx) return;
    const int lane = threadIdx.x % 32;
    const Vec q = load_point(wtx2xyz, i);
    Nearest best;
    for (size_t f = lane; f < num_elem; f += 32) {
        best.consider(f, q, num_idx, num_vtx, elem2idx_offset, idx2vtx, vtx2xyz);
    }
    for (int delta = 16; delta > 0; delta /= 2) {
        const float d = __shfl_down_sync(0xffffffff, best.dist, delta);
        const uint32_t f = __shfl_down_sync(0xffffffff, best.face, delta);
        const float x = __shfl_down_sync(0xffffffff, best.u, delta);
        const float y = __shfl_down_sync(0xffffffff, best.v, delta);
        if (d < best.dist || (d == best.dist && f < best.face)) {
            best.dist = d;
            best.face = f;
            best.u = x;
            best.v = y;
        }
    }
    if (lane == 0) {
        wtx2elem[i] = best.face;
        wtx2uv[2*i] = best.u;
        wtx2uv[2*i+1] = best.v;
    }
}

// One query per thread. Parent links allow traversal without a fixed-depth stack.
extern "C" __global__ void find_nearest_with_bvh(
    uint32_t num_wtx, uint32_t num_elem, uint32_t num_idx, uint32_t num_vtx,
    const uint32_t* elem2idx_offset, const uint32_t* idx2vtx,
    const float* vtx2xyz, const float* wtx2xyz, uint32_t* wtx2elem, float* wtx2uv,
    const uint32_t* nodes, const float* boxes)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_wtx) return;
    const Vec q = load_point(wtx2xyz, i);
    Nearest best;
    const size_t count = num_elem ? 2 * size_t(num_elem) - 1 : 0;
    uint32_t node = 0, prev = UINT32_MAX;
    while (node < count) {
        const uint32_t* row = nodes + 3 * size_t(node);
        const uint32_t parent = row[0], left = row[1], right = row[2];
        uint32_t next = parent;
        if (right == UINT32_MAX) {
            if (left < num_elem)
                best.consider(left, q, num_idx, num_vtx, elem2idx_offset, idx2vtx, vtx2xyz);
        } else if (left < count && right < count) {
            const float dl = box_distance(boxes + 6 * size_t(left), q);
            const float dr = box_distance(boxes + 6 * size_t(right), q);
            const uint32_t first = dl <= dr ? left : right;
            // On return from the nearer child, recheck the farther one against the new best.
            if (prev == parent && fminf(dl, dr) <= best.dist)
                next = first;
            else if (prev == first && fmaxf(dl, dr) <= best.dist)
                next = dl <= dr ? right : left;
        }
        prev = node;
        node = next;
    }
    wtx2elem[i] = best.face;
    wtx2uv[2*i] = best.u;
    wtx2uv[2*i+1] = best.v;
}

extern "C" __global__ void interpolate_values_at_points(
    uint32_t num_wtx, uint32_t num_elem, uint32_t num_idx, uint32_t num_vtx,
    uint32_t num_value_dim,
    const uint32_t* elem2idx_offset, const uint32_t* idx2vtx,
    const float* vtx2value, const uint32_t* wtx2elem, const float* wtx2uv,
    float* wtx2value)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_wtx) return;
    float* out = wtx2value + i * num_value_dim;
    for (uint32_t d = 0; d < num_value_dim; ++d) out[d] = 0.f;

    const uint32_t elem = wtx2elem[i];
    if (elem >= num_elem) return; // includes UINT32_MAX for a missing face
    const uint32_t begin = elem2idx_offset[elem], end = elem2idx_offset[elem + 1];
    if (end > num_idx || begin > end) return;
    const uint32_t n = end - begin;
    if (n != 3 && n != 4) return;
    const float u = wtx2uv[2*i], v = wtx2uv[2*i + 1];
    const float w[4] = {
        n == 3 ? 1.f-u-v : (1.f-u)*(1.f-v),
        n == 3 ? u : u*(1.f-v),
        n == 3 ? v : u*v,
        (1.f-u)*v
    };
    for (uint32_t j = 0; j < n; ++j) {
        if (idx2vtx[begin + j] >= num_vtx) return;
    }
    for (uint32_t j = 0; j < n; ++j) {
        const size_t vtx = idx2vtx[begin + j];
        for (uint32_t d = 0; d < num_value_dim; ++d)
            out[d] += w[j] * vtx2value[vtx * num_value_dim + d];
    }
}
