//! randomized graph coloring of vertices for the parallel Gauss-Seidel method (e.g., PBD on GPU)
//!
//! Vertices sharing an element never have the same color,
//! so the vertices of one color can be updated in parallel.
//!
//! The algorithm is based on Algorithm 2 of
//! "Vivace: a Practical Gauss-Seidel Method for Stable Soft Body Dynamics",
//! Marco Fratarcangeli, Valentina Tibaldo, Fabio Pellacini, SIGGRAPH Asia 2016

use num_traits::AsPrimitive;

/// the maximum number of colors (the colors used around a vertex are stored in the bits of `u64`)
pub const MAX_NUM_COLOR: usize = u64::BITS as usize;

/// color (or tentative color) of a vertex that is not assigned
const UNASSIGNED: u32 = u32::MAX;

/// Stateless random number, such that the result is independent of the order of the computation.
fn hash(seed: u32, i_vtx: u32, i_round: u32) -> u32 {
    // finalizer of MurmurHash3
    let mix = |mut h: u32| {
        h ^= h >> 16;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
        h = h.wrapping_mul(0xc2b2_ae35);
        h ^ (h >> 16)
    };
    let h = mix(seed.wrapping_add(0x9e37_79b9));
    let h = mix(h ^ i_vtx).wrapping_add(0x9e37_79b9);
    mix(h ^ i_round)
}

/// Choose a random color that is not used by the neighbors from the palette `{0, .., num_palette-1}`.
/// If there is no such color, the palette is extended to the smallest unused color.
/// * `used` - bit flags of the colors of the neighbors
///
/// Returns `None` if all the `MAX_NUM_COLOR` colors are used.
fn choose_color(used: u64, num_palette: &mut u32, rnd: u32) -> Option<u32> {
    let mut available = !used & (u64::MAX >> (u64::BITS - *num_palette));
    if available == 0 {
        // "feed the hungry"
        let i_color = used.trailing_ones();
        if i_color == u64::BITS {
            return None;
        }
        *num_palette = i_color + 1;
        return Some(i_color);
    }
    for _ in 0..rnd % available.count_ones() {
        available &= available - 1; // remove the lowest bit
    }
    Some(available.trailing_zeros())
}

/// Color the vertices of a graph such that adjacent vertices have different colors.
/// * `vtx2idx`, `idx2vtx` - adjacent vertices of each vertex. This needs to be symmetric.
///   To handle several types of elements, combine their adjacency with `vtx2vtx::merge`.
/// * `seed` - seed of the random number. The result is deterministic for the same seed.
///
/// Returns `(num_color, vtx2color)`. The number of colors is at most the maximum degree plus one.
/// Every color has at least one vertex. Isolated vertices have color 0.
///
/// Returns an error if more than `MAX_NUM_COLOR` colors are necessary.
/// This never happens when the maximum degree is less than `MAX_NUM_COLOR`.
pub fn from_vtx2vtx<Index>(
    vtx2idx: &[Index],
    idx2vtx: &[Index],
    seed: u32,
) -> anyhow::Result<(usize, Vec<u32>)>
where
    Index: AsPrimitive<usize> + Sync,
{
    use rayon::prelude::*;
    let num_vtx = vtx2idx.len() - 1;
    let neighbors = |i_vtx: usize| {
        idx2vtx[vtx2idx[i_vtx].as_()..vtx2idx[i_vtx + 1].as_()]
            .iter()
            .map(|&j_vtx| -> usize { j_vtx.as_() })
            .filter(move |&j_vtx| j_vtx != i_vtx)
    };
    // The palette of a vertex is `{0, .., num_palette-1}` without the colors of its neighbors.
    let mut vtx2npalette: Vec<u32> = {
        let vtx2degree: Vec<usize> = (0..num_vtx)
            .into_par_iter()
            .map(|i_vtx| neighbors(i_vtx).count())
            .collect();
        // the minimum degree is the shrinking factor of the palette
        let min_degree = vtx2degree.iter().copied().filter(|&d| d > 0).min();
        let shrink = min_degree.unwrap_or(1);
        vtx2degree
            .iter()
            .map(|&degree| (degree / shrink + 1).min(MAX_NUM_COLOR) as u32)
            .collect()
    };
    let mut vtx2color: Vec<u32> = (0..num_vtx)
        .into_par_iter()
        .map(|i_vtx| match neighbors(i_vtx).next() {
            Some(_) => UNASSIGNED,
            None => 0,
        })
        .collect();
    let mut vtx2tentative = vec![UNASSIGNED; num_vtx];
    let mut i_round = 0u32;
    // Every round ends with at least one more colored vertex: the one with the largest index.
    while vtx2color.par_iter().any(|&c| c == UNASSIGNED) {
        // tentative coloring
        vtx2tentative
            .par_iter_mut()
            .zip(vtx2npalette.par_iter_mut())
            .enumerate()
            .try_for_each(|(i_vtx, (tentative, num_palette))| {
                if vtx2color[i_vtx] != UNASSIGNED {
                    *tentative = UNASSIGNED;
                    return Some(());
                }
                let used = neighbors(i_vtx)
                    .map(|j_vtx| vtx2color[j_vtx])
                    .filter(|&color| color != UNASSIGNED)
                    .fold(0u64, |used, color| used | (1u64 << color));
                *tentative = choose_color(used, num_palette, hash(seed, i_vtx as u32, i_round))?;
                Some(())
            })
            .ok_or_else(|| anyhow::anyhow!("more than {MAX_NUM_COLOR} colors are necessary"))?;
        // conflict resolution: the vertex with the largest index takes the color
        vtx2color
            .par_iter_mut()
            .enumerate()
            .for_each(|(i_vtx, color)| {
                let tentative = vtx2tentative[i_vtx];
                if tentative != UNASSIGNED
                    && neighbors(i_vtx)
                        .all(|j_vtx| j_vtx < i_vtx || vtx2tentative[j_vtx] != tentative)
                {
                    *color = tentative;
                }
            });
        i_round += 1;
    }
    // renumber the colors to skip the ones without vertices
    let used = vtx2color.iter().fold(0u64, |used, c| used | (1u64 << c));
    vtx2color
        .par_iter_mut()
        .for_each(|c| *c = (used & ((1u64 << *c) - 1)).count_ones());
    Ok((used.count_ones() as usize, vtx2color))
}

/// Color the vertices of a uniform mesh such that vertices sharing an element have different colors.
/// * `vtx2idx`, `idx2elem` - elements around each vertex (see `vtx2elem::from_uniform_mesh`)
///
/// See `from_vtx2vtx` for the other argument and the return value.
pub fn from_uniform_mesh_with_vtx2elem<Index, const NNODE: usize>(
    elem2vtx: &[[Index; NNODE]],
    num_vtx: usize,
    vtx2idx: &[Index],
    idx2elem: &[Index],
    seed: u32,
) -> anyhow::Result<(usize, Vec<u32>)>
where
    Index: num_traits::PrimInt + AsPrimitive<usize> + Sync,
    usize: AsPrimitive<Index>,
{
    let (vtx2jdx, jdx2vtx) = crate::vtx2vtx::from_uniform_mesh_with_vtx2elem(
        elem2vtx, num_vtx, vtx2idx, idx2elem, false,
    );
    from_vtx2vtx(&vtx2jdx, &jdx2vtx, seed)
}

/// Color the vertices of a uniform mesh such that vertices sharing an element have different colors.
///
/// See `from_vtx2vtx` for the other argument and the return value.
pub fn from_uniform_mesh<Index, const NNODE: usize>(
    elem2vtx: &[[Index; NNODE]],
    num_vtx: usize,
    seed: u32,
) -> anyhow::Result<(usize, Vec<u32>)>
where
    Index: num_traits::PrimInt + AsPrimitive<usize> + Sync,
    usize: AsPrimitive<Index>,
{
    let (vtx2idx, idx2elem) = crate::vtx2elem::from_uniform_mesh(elem2vtx, num_vtx);
    from_uniform_mesh_with_vtx2elem(elem2vtx, num_vtx, &vtx2idx, &idx2elem, seed)
}

/// List the vertices of each color in ascending order.
///
/// Returns `(color2idx_offset, idx2vtx)`.
/// The vertices of `i_color` are `idx2vtx[color2idx_offset[i_color]..color2idx_offset[i_color+1]]`.
pub fn color2vtx(vtx2color: &[u32], num_color: usize) -> (Vec<u32>, Vec<u32>) {
    // regard a vertex as an element with one node that is the color
    crate::vtx2elem::from_uniform_mesh(vtx2color.as_chunks::<1>().0, num_color)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// color the mesh, check the result, and return `(num_color, vtx2color)`
    fn color_and_check<const NNODE: usize>(
        name: &str,
        elem2vtx: &[[usize; NNODE]],
        num_vtx: usize,
        seed: u32,
    ) -> (usize, Vec<u32>) {
        let (num_color, vtx2color) = from_uniform_mesh(elem2vtx, num_vtx, seed).unwrap();
        assert_eq!(vtx2color.len(), num_vtx);
        assert!(vtx2color.iter().all(|&c| (c as usize) < num_color));
        for node2vtx in elem2vtx {
            for i_node in 0..NNODE {
                for j_node in 0..i_node {
                    let (i_vtx, j_vtx) = (node2vtx[i_node], node2vtx[j_node]);
                    assert_ne!(vtx2color[i_vtx], vtx2color[j_vtx]);
                }
            }
        }
        let (vtx2idx, _) = crate::vtx2vtx::from_uniform_mesh(elem2vtx, num_vtx, false);
        let max_degree = vtx2idx.windows(2).map(|w| w[1] - w[0]).max().unwrap();
        assert!(num_color <= max_degree + 1);
        // the list of vertices for each color
        let (color2idx_offset, idx2vtx) = color2vtx(&vtx2color, num_color);
        assert_eq!(color2idx_offset.len(), num_color + 1);
        assert_eq!(idx2vtx.len(), num_vtx);
        for i_color in 0..num_color {
            let vtxs = &idx2vtx
                [color2idx_offset[i_color] as usize..color2idx_offset[i_color + 1] as usize];
            assert!(vtxs.is_sorted_by(|a, b| a < b));
            assert!(vtxs
                .iter()
                .all(|&i_vtx| vtx2color[i_vtx as usize] == i_color as u32));
        }
        let color2nvtx: Vec<u32> = color2idx_offset.windows(2).map(|w| w[1] - w[0]).collect();
        println!(
            "{name}: #vtx {num_vtx}, max degree {max_degree}, #color {num_color}, {color2nvtx:?}"
        );
        assert!(color2nvtx.iter().all(|&n| n > 0));
        // deterministic for the same seed
        assert_eq!(
            from_uniform_mesh(elem2vtx, num_vtx, seed).unwrap(),
            (num_color, vtx2color.clone())
        );
        (num_color, vtx2color)
    }

    #[test]
    fn test_trimesh() {
        let (tri2vtx, vtx2xyz) =
            crate::trimesh3_primitive::torus_zup::<usize, f32>(1.0, 0.3, 64, 32);
        for seed in 1..5 {
            color_and_check("torus", &tri2vtx, vtx2xyz.len(), seed);
        }
        let (num_color, vtx2color) = color_and_check("torus", &tri2vtx, vtx2xyz.len(), 0);
        let vtx2rgb: Vec<[f32; 3]> = vtx2color
            .iter()
            .map(|&i_color| {
                let hue = i_color as f32 / num_color as f32;
                [0f32, 1. / 3., 2. / 3.]
                    .map(|shift| 0.5 + 0.5 * (std::f32::consts::TAU * (hue - shift)).cos())
            })
            .collect();
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out).unwrap();
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz_vtx2rgb(
            path_dir_out.join("vtx2color_pbd__trimesh.obj"),
            &tri2vtx,
            &vtx2xyz,
            &vtx2rgb,
        )
        .unwrap();
    }

    #[test]
    fn test_irregular_trimesh() {
        // the degree of the poles is much larger than that of the other vertices
        let sphere = crate::trimesh3_primitive::sphere_yup::<usize, f32>(1.0, 32, 128);
        color_and_check("sphere", &sphere.tri2vtx, sphere.vtx2xyz.len(), 0);
    }

    #[test]
    fn test_tetmesh() {
        let (tet2vtx, vtx2xyz) =
            crate::isosurface_stuffing::bcc_lattice::<f32>(16, 1. / 16., &[0.; 3]);
        for seed in 0..5 {
            color_and_check("bcc lattice", &tet2vtx, vtx2xyz.len(), seed);
        }
    }

    #[test]
    fn test_isolated_vertices() {
        let (_, vtx2color) = color_and_check("isolated", &[[1, 2, 4]], 6, 0);
        assert_eq!([vtx2color[0], vtx2color[3], vtx2color[5]], [0; 3]);
        // no element
        assert_eq!(
            from_vtx2vtx(&[0usize; 4], &[], 0).unwrap(),
            (1, vec![0u32; 3])
        );
        // no vertex
        assert_eq!(from_vtx2vtx(&[0usize], &[], 0).unwrap(), (0, vec![]));
    }

    #[test]
    fn test_complete_graph() {
        let (num_color, _) = color_and_check("k8", &[std::array::from_fn::<_, 8, _>(|i| i)], 8, 0);
        assert_eq!(num_color, 8);
        let k64: [usize; MAX_NUM_COLOR] = std::array::from_fn(|i| i);
        assert_eq!(color_and_check("k64", &[k64], k64.len(), 0).0, 64);
        // too many colors are necessary
        let k65: [usize; MAX_NUM_COLOR + 1] = std::array::from_fn(|i| i);
        assert!(from_uniform_mesh(&[k65], k65.len(), 0).is_err());
    }
}
