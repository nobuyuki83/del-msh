//! partition of vertices into clusters (e.g., the blocks of the additive Schwarz preconditioner)
//!
//! For the graph coloring where adjacent vertices have different colors, see `vtx2color_pbd`.

/// Partition the vertices into clusters by sorting them with the Morton codes
/// and cutting the sorted list at every `max_num_vtx_per_cluster` vertices.
/// * `vtx2morton` - Morton code of each vertex (see `mortons::vtx2morton_from_vtx2co`)
/// * `max_num_vtx_per_cluster` - maximum number of vertices in a cluster. This needs to be positive.
///
/// Returns `(vtx2cluster, cluster2idx_offset, idx2vtx)`.
/// The vertices of `i_cluster` are `idx2vtx[cluster2idx_offset[i_cluster]..cluster2idx_offset[i_cluster+1]]`,
/// sorted by the Morton code (by the vertex index if the codes are the same).
/// The number of clusters is `cluster2idx_offset.len() - 1`.
/// Every cluster has exactly `max_num_vtx_per_cluster` vertices, except that the last one may have fewer.
///
/// The connectivity of the mesh is not considered, so the vertices in a cluster may not be connected.
pub fn from_vtx2morton(
    vtx2morton: &[u32],
    max_num_vtx_per_cluster: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    use rayon::prelude::*;
    assert!(max_num_vtx_per_cluster > 0);
    let num_vtx = vtx2morton.len();
    assert!(u32::try_from(num_vtx).is_ok());
    let mut idx2vtx: Vec<u32> = (0..num_vtx as u32).collect();
    // the vertex index makes the order unique
    idx2vtx.par_sort_unstable_by_key(|&i_vtx| (vtx2morton[i_vtx as usize], i_vtx));
    let num_cluster = num_vtx.div_ceil(max_num_vtx_per_cluster);
    let cluster2idx_offset: Vec<u32> = (0..num_cluster)
        .map(|i_cluster| (i_cluster * max_num_vtx_per_cluster) as u32)
        .chain(std::iter::once(num_vtx as u32))
        .collect();
    let mut vtx2cluster = vec![0u32; num_vtx];
    for (i_cluster, vtxs) in idx2vtx.chunks(max_num_vtx_per_cluster).enumerate() {
        for &i_vtx in vtxs {
            vtx2cluster[i_vtx as usize] = i_cluster as u32;
        }
    }
    (vtx2cluster, cluster2idx_offset, idx2vtx)
}

/// Partition the vertices into clusters using the connectivity of the mesh.
///
/// The seeds of the clusters are chosen one by one (starting from the vertex 0) as the vertex
/// furthest from the existing seeds, and each vertex belongs to the cluster of the nearest seed.
/// The distance is the number of edges along the shortest path.
/// * `vtx2idx`, `idx2vtx` - adjacent vertices of each vertex
/// * `num_cluster` - number of clusters
///
/// Returns `vtx2cluster`. The number of vertices in a cluster is not bounded.
pub fn from_vtx2vtx_voronoi_furthest(
    vtx2idx: &[usize],
    idx2vtx: &[usize],
    num_cluster: usize,
) -> Vec<usize> {
    let num_vtx = vtx2idx.len() - 1;
    let mut vtx2cluster = vec![0; num_vtx];
    let (mut vtx2dist0, _) = crate::dijkstra::vtx2dist_for_vtx2vtx(0, vtx2idx, idx2vtx, None);
    for i_cluster in 1..num_cluster {
        let (i_vtx_max_dist, &max_dist) = vtx2dist0
            .iter()
            .enumerate()
            .max_by_key(|(_i_vtx, &i_dist)| i_dist)
            .unwrap();
        assert_eq!(max_dist, vtx2dist0[i_vtx_max_dist]);
        let (vtx2dist1, _) =
            crate::dijkstra::vtx2dist_for_vtx2vtx(i_vtx_max_dist, vtx2idx, idx2vtx, Some(max_dist));
        vtx2dist0
            .iter_mut()
            .enumerate()
            .zip(vtx2dist1.iter())
            .for_each(|((i_vtx, dist0), &dist1)| {
                if dist1 < *dist0 {
                    *dist0 = dist1;
                    vtx2cluster[i_vtx] = i_cluster
                }
            });
    }
    vtx2cluster
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_vtx2morton_small() {
        // vertices 1 and 4 have the same code
        let (vtx2cluster, cluster2idx_offset, idx2vtx) = from_vtx2morton(&[7, 3, 9, 0, 3], 2);
        assert_eq!(idx2vtx, [3, 1, 4, 0, 2]);
        assert_eq!(cluster2idx_offset, [0, 2, 4, 5]);
        assert_eq!(vtx2cluster, [1, 0, 2, 0, 1]);
        // the number of vertices is a multiple of the cluster size
        assert_eq!(from_vtx2morton(&[1, 0], 2).1, [0, 2]);
        // a cluster is larger than the number of vertices
        assert_eq!(from_vtx2morton(&[1, 0], usize::MAX).1, [0, 2]);
        // no vertex
        assert_eq!(from_vtx2morton(&[], 2), (vec![], vec![0], vec![]));
    }

    #[test]
    fn test_from_vtx2morton() {
        let (tri2vtx, vtx2xyz) =
            crate::trimesh3_primitive::torus_zup::<usize, f32>(1.0, 0.3, 64, 33);
        let num_vtx = vtx2xyz.len();
        let mut vtx2morton = vec![0u32; num_vtx];
        let aabb = crate::vtx2xyz::aabb3(&vtx2xyz, 0f32);
        let transform_co2unit =
            del_geo_core::mat4_col_major::from_aabb3_fit_into_unit_preserve_asp(&aabb);
        crate::mortons::vtx2morton_from_vtx2co(&vtx2xyz, &transform_co2unit, &mut vtx2morton);
        for max_num_vtx in [1, 16, 31, 32] {
            let (vtx2cluster, cluster2idx_offset, idx2vtx) =
                from_vtx2morton(&vtx2morton, max_num_vtx);
            let num_cluster = cluster2idx_offset.len() - 1;
            assert_eq!(num_cluster, num_vtx.div_ceil(max_num_vtx));
            assert_eq!(cluster2idx_offset[0], 0);
            assert_eq!(cluster2idx_offset[num_cluster] as usize, num_vtx);
            assert!(idx2vtx.is_sorted_by_key(|&i_vtx| vtx2morton[i_vtx as usize]));
            let mut vtx2flag = vec![false; num_vtx];
            for i_cluster in 0..num_cluster {
                let vtxs = &idx2vtx[cluster2idx_offset[i_cluster] as usize
                    ..cluster2idx_offset[i_cluster + 1] as usize];
                assert!(!vtxs.is_empty() && vtxs.len() <= max_num_vtx);
                assert!(i_cluster + 1 == num_cluster || vtxs.len() == max_num_vtx);
                for &i_vtx in vtxs {
                    assert_eq!(vtx2cluster[i_vtx as usize], i_cluster as u32);
                    assert!(!vtx2flag[i_vtx as usize]);
                    vtx2flag[i_vtx as usize] = true;
                }
            }
            assert!(vtx2flag.iter().all(|&flag| flag));
        }
        // output the clusters for visualization
        let (vtx2cluster, _, _) = from_vtx2morton(&vtx2morton, 32);
        let vtx2rgb: Vec<[f32; 3]> = vtx2cluster
            .iter()
            .map(|&i_cluster| {
                // golden ratio makes the hues of successive clusters different
                let hue = (i_cluster as f32 * 0.618_034).fract();
                [0f32, 1. / 3., 2. / 3.]
                    .map(|shift| 0.5 + 0.5 * (std::f32::consts::TAU * (hue - shift)).cos())
            })
            .collect();
        let path_dir_out = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir_out).unwrap();
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz_vtx2rgb(
            path_dir_out.join("vtx2cluster__from_vtx2morton.obj"),
            &tri2vtx,
            &vtx2xyz,
            &vtx2rgb,
        )
        .unwrap();
    }

    #[test]
    fn test_from_vtx2vtx_voronoi_furthest() {
        let path_dir = std::path::Path::new("../target/out_del_msh_cpu");
        std::fs::create_dir_all(path_dir).unwrap();
        let trimesh3 = crate::trimesh3_primitive::sphere_yup::<usize, f64>(1.0, 64, 64);
        let (vtx2idx, idx2vtx) =
            crate::vtx2vtx::from_uniform_mesh(&trimesh3.tri2vtx, trimesh3.vtx2xyz.len(), false);
        let num_cluster = 30;
        let vtx2cluster = from_vtx2vtx_voronoi_furthest(&vtx2idx, &idx2vtx, num_cluster);
        let vtx2rgb: Vec<[f32; 3]> = {
            use rand::RngExt;
            use rand::SeedableRng;
            let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0u64);
            let cluster2rgb: Vec<_> = (0..num_cluster * 3).map(|_| rng.random::<f32>()).collect();
            vtx2cluster
                .iter()
                .map(|&i_cluster| {
                    [
                        cluster2rgb[i_cluster * 3],
                        cluster2rgb[i_cluster * 3 + 1],
                        cluster2rgb[i_cluster * 3 + 2],
                    ]
                })
                .collect()
        };
        crate::io::wavefront_obj::save_tri2vtx_vtx2xyz_vtx2rgb(
            path_dir.join("vtx2cluster__from_vtx2vtx_voronoi_furthest.obj"),
            &trimesh3.tri2vtx,
            &trimesh3.vtx2xyz,
            &vtx2rgb,
        )
        .unwrap();
    }
}
