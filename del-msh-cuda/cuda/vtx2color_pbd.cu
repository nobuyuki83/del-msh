#include <cstdint> // for uint32_t
#include <cuda_runtime.h>

// The functions here need to be the same as the ones in `del-msh-cpu/src/vtx2color_pbd.rs`
// such that the colors are the same as the ones computed on CPU

namespace vtx2color_pbd {

/// color (or tentative color) of a vertex that is not assigned
constexpr uint32_t UNASSIGNED = UINT32_MAX;

__device__
uint32_t mix(uint32_t h)
{
    // finalizer of MurmurHash3
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}

/// Stateless random number, such that the result is independent of the order of the computation.
__device__
uint32_t hash(uint32_t seed, uint32_t i_vtx, uint32_t i_round)
{
    uint32_t h = mix(seed + 0x9e3779b9u);
    h = mix(h ^ i_vtx) + 0x9e3779b9u;
    return mix(h ^ i_round);
}

/// Choose a random color that is not used by the neighbors from the palette `{0, .., num_palette-1}`.
/// If there is no such color, the palette is extended to the smallest unused color.
/// Returns `UNASSIGNED` if all the 64 colors are used.
__device__
uint32_t choose_color(uint64_t used, uint32_t* num_palette, uint32_t rnd)
{
    uint64_t available = ~used & (UINT64_MAX >> (64 - *num_palette));
    if (available == 0) {
        // "feed the hungry"
        if (used == UINT64_MAX) { return UNASSIGNED; }
        const uint32_t i_color = __ffsll(~used) - 1;
        *num_palette = i_color + 1;
        return i_color;
    }
    const uint32_t num_skip = rnd % __popcll(available);
    for (uint32_t i = 0; i < num_skip; ++i) {
        available &= available - 1; // remove the lowest bit
    }
    return __ffsll(available) - 1;
}

}

extern "C" {

/// Compute the degree of the vertices and the minimum degree except for the isolated vertices.
/// The color of the isolated vertices is 0, and the others are not colored.
__global__
void vtx2color_pbd_initialize(
    const uint32_t num_vtx,
    const uint32_t* vtx2idx,
    const uint32_t* idx2vtx,
    uint32_t* vtx2degree,
    uint32_t* vtx2color,
    uint32_t* min_degree)
{
    const uint32_t i_vtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_vtx >= num_vtx) { return; }
    //
    uint32_t degree = 0;
    for (uint32_t idx = vtx2idx[i_vtx]; idx < vtx2idx[i_vtx + 1]; ++idx) {
        if (idx2vtx[idx] != i_vtx) { degree += 1; }
    }
    vtx2degree[i_vtx] = degree;
    vtx2color[i_vtx] = degree == 0 ? 0 : vtx2color_pbd::UNASSIGNED;
    if (degree != 0 && degree < *min_degree) { atomicMin(min_degree, degree); }
}

/// Compute the size of the initial palette from the degree in place
__global__
void vtx2color_pbd_degree_to_npalette(
    const uint32_t num_vtx,
    uint32_t* vtx2npalette,
    const uint32_t* min_degree)
{
    const uint32_t i_vtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_vtx >= num_vtx) { return; }
    // For a graph without edges, `min_degree` is UINT32_MAX and all the degrees are zero
    const uint32_t num_palette = vtx2npalette[i_vtx] / *min_degree + 1;
    vtx2npalette[i_vtx] = num_palette < 64 ? num_palette : 64;
}

/// Choose a tentative color for the vertices that are not colored
__global__
void vtx2color_pbd_choose_tentative_color(
    const uint32_t num_vtx,
    const uint32_t* vtx2idx,
    const uint32_t* idx2vtx,
    const uint32_t seed,
    const uint32_t i_round,
    const uint32_t* vtx2color,
    uint32_t* vtx2npalette,
    uint32_t* vtx2tentative,
    uint32_t* is_failed)
{
    const uint32_t i_vtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_vtx >= num_vtx) { return; }
    //
    if (vtx2color[i_vtx] != vtx2color_pbd::UNASSIGNED) {
        vtx2tentative[i_vtx] = vtx2color_pbd::UNASSIGNED;
        return;
    }
    uint64_t used = 0;
    for (uint32_t idx = vtx2idx[i_vtx]; idx < vtx2idx[i_vtx + 1]; ++idx) {
        const uint32_t j_vtx = idx2vtx[idx];
        if (j_vtx == i_vtx) { continue; }
        const uint32_t color = vtx2color[j_vtx];
        if (color != vtx2color_pbd::UNASSIGNED) { used |= uint64_t(1) << color; }
    }
    const uint32_t tentative = vtx2color_pbd::choose_color(
        used, vtx2npalette + i_vtx, vtx2color_pbd::hash(seed, i_vtx, i_round));
    vtx2tentative[i_vtx] = tentative;
    if (tentative == vtx2color_pbd::UNASSIGNED) { *is_failed = 1; }
}

/// Accept the tentative color if no neighbor with a larger index has the same one.
/// `last_round` becomes `i_round + 1` if there is a vertex that is still not colored.
__global__
void vtx2color_pbd_resolve_conflict(
    const uint32_t num_vtx,
    const uint32_t* vtx2idx,
    const uint32_t* idx2vtx,
    const uint32_t i_round,
    const uint32_t* vtx2tentative,
    uint32_t* vtx2color,
    uint32_t* last_round)
{
    const uint32_t i_vtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_vtx >= num_vtx) { return; }
    //
    const uint32_t tentative = vtx2tentative[i_vtx];
    if (tentative == vtx2color_pbd::UNASSIGNED) { return; }
    for (uint32_t idx = vtx2idx[i_vtx]; idx < vtx2idx[i_vtx + 1]; ++idx) {
        const uint32_t j_vtx = idx2vtx[idx];
        if (j_vtx > i_vtx && vtx2tentative[j_vtx] == tentative) {
            *last_round = i_round + 1;
            return;
        }
    }
    vtx2color[i_vtx] = tentative;
}

/// Set the bits of the colors that have vertices
__global__
void vtx2color_pbd_used_colors(
    const uint32_t num_vtx,
    const uint32_t* vtx2color,
    uint64_t* used)
{
    const uint32_t i_vtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_vtx >= num_vtx) { return; }
    //
    const uint64_t bit = uint64_t(1) << vtx2color[i_vtx];
    // skip the atomic operation in most cases
    if ((*static_cast<volatile uint64_t*>(used) & bit) == 0) {
        atomicOr(reinterpret_cast<unsigned long long*>(used), static_cast<unsigned long long>(bit));
    }
}

/// Renumber the colors to skip the ones without vertices
__global__
void vtx2color_pbd_renumber(
    const uint32_t num_vtx,
    uint32_t* vtx2color,
    const uint64_t* used)
{
    const uint32_t i_vtx = blockDim.x * blockIdx.x + threadIdx.x;
    if (i_vtx >= num_vtx) { return; }
    vtx2color[i_vtx] = __popcll(*used & ((uint64_t(1) << vtx2color[i_vtx]) - 1));
}

}
